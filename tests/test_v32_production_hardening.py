"""Adversarial production-hardening test suite for Avishkar-Core v3.2.

Covers all 4 production upgrades:
  1. Hardware-Aware Auto-Dtype (T4/V100 sm_70..75 -> fp16 vs A100/L4 sm_80+ -> bf16,
     P100/CPU -> fp32, MODEL_DTYPE override, SDPA preference + safe fallback).
  2. Zero-Truncation Long-Sequence OOM Shield (7,000-token integrity, exact gradient
     parity with suffix gradient checkpointing, FP32-mastered optimization under FP16
     model weights, CUDA OOM retry guard).
  3. Stage-Chained & Configurable Trust-Region (Stage 0 -> Stage 1 -> Stage 2 fresh
     trust-region room without undoing Stage 0 pruning, VerificationGate blocking
     NaN/Inf, shape/dtype corruption, excessive Stage 2 drift, and untouched MoE mutations).
  4. Atomic Macro-Batch Checkpointing & Mid-Stage Crash-and-Resume Parity + main.py
     CLI `--resume`, `--checkpoint-dir`, `--json-summary` pure stdout & secret masking.
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from compiler.language_pruner import LanguagePruningConfig
from compiler.stage_pipeline import (
    PipelineConfig,
    TwoStageCompilerPipeline,
    _build_finetune_training_items,
)
import compiler.target_value_solver as tvs_mod
from compiler.target_value_solver import (
    SequenceTrainingItem,
    TargetValueSolveConfig,
    TargetValueSolver,
    _module_device,
)
from compiler.verification_gate import (
    VerificationThresholds,
    audit_weight_locality,
)
from compiler.weight_compiler import WeightUpdateConfig
from config.env_loader import load_config
from core.device_probe import RawHardwareSnapshot, probe_device, resolve_device_profile
from io_hf.model_fetcher import build_model_manifest
import main as main_mod
from runtime.checkpoint_manager import CheckpointManager
from runtime.hf_forward_bridge import HFForwardBridge, resolve_torch_dtype
from runtime.layer_streamer import LayerStreamer
from runtime.memory_pool import DoubleBufferPool
from scanner.model_scanner import scan_model


def _make_cuda_snapshot(
    cc: tuple[int, int] | None,
    *,
    bf16_supported: bool = True,
    gpu_name: str = "MockGPU",
    gpu_count: int = 1,
    cuda_available: bool = True,
) -> RawHardwareSnapshot:
    return RawHardwareSnapshot(
        os_name="linux",
        os_release="6.1",
        arch="x86_64",
        python_version="3.11.0",
        cpu_cores=8,
        total_ram_gb=32.0,
        available_ram_gb=24.0,
        is_termux=False,
        torch_installed=True,
        torch_version=torch.__version__,
        cuda_available=cuda_available,
        is_rocm=False,
        mps_available=False,
        triton_installed=cuda_available,
        triton_version="2.0" if cuda_available else None,
        safetensors_installed=True,
        tokenizers_installed=True,
        rust_native_ext_installed=False,
        gpu_name=gpu_name if cuda_available else None,
        gpu_count=gpu_count if cuda_available else 0,
        total_vram_gb=16.0 if cuda_available else 0.0,
        free_vram_gb=14.5 if cuda_available else 0.0,
        bf16_supported=bf16_supported if cuda_available else False,
        cuda_compute_capability=cc if cuda_available else None,
    )


def _create_tiny_qwen2(model_dir: Path, seed: int = 17, num_layers: int = 4) -> None:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(model_dir, safe_serialization=True)


class TestV32ProductionHardening(unittest.TestCase):
    def test_upgrade1_hardware_aware_auto_dtype_and_sdpa_fallback(self) -> None:
        cfg_auto = load_config(env_file=".env.example", environ={"MODEL_DTYPE": "auto"})
        cfg_bf16 = load_config(env_file=".env.example", environ={"MODEL_DTYPE": "bf16"})
        cfg_fp16 = load_config(env_file=".env.example", environ={"MODEL_DTYPE": "fp16"})

        # T4 sm_75 & V100 sm_70 MUST resolve to float16 under auto (even if bf16_supported=True)
        prof_t4 = resolve_device_profile(
            _make_cuda_snapshot((7, 5), bf16_supported=True, gpu_name="Tesla T4"),
            config=cfg_auto,
        )
        self.assertEqual(prof_t4.recommended_dtype, "float16")
        self.assertEqual(prof_t4.cuda_compute_capability, (7, 5))
        self.assertEqual(resolve_torch_dtype(torch, device_profile=prof_t4), torch.float16)

        prof_v100 = resolve_device_profile(
            _make_cuda_snapshot((7, 0), bf16_supported=False, gpu_name="Tesla V100"),
            config=cfg_auto,
        )
        self.assertEqual(prof_v100.recommended_dtype, "float16")

        # Ampere/Ada/Hopper sm_80+ MUST resolve to bfloat16 under auto
        for cc, name in [((8, 0), "A100"), ((8, 6), "RTX 3090"), ((8, 9), "L4"), ((9, 0), "H100")]:
            prof = resolve_device_profile(
                _make_cuda_snapshot(cc, bf16_supported=True, gpu_name=name),
                config=cfg_auto,
            )
            self.assertEqual(prof.recommended_dtype, "bfloat16")
            self.assertEqual(resolve_torch_dtype(torch, device_profile=prof), torch.bfloat16)

        # Pascal sm_60 & CPU MUST resolve to float32 under auto
        prof_p100 = resolve_device_profile(
            _make_cuda_snapshot((6, 0), bf16_supported=False, gpu_name="Tesla P100"),
            config=cfg_auto,
        )
        self.assertEqual(prof_p100.recommended_dtype, "float32")

        prof_cpu = resolve_device_profile(
            _make_cuda_snapshot(None, cuda_available=False),
            config=cfg_auto,
        )
        self.assertEqual(prof_cpu.recommended_dtype, "float32")

        # Explicit overrides honored + warning emitted when forcing bf16 on sm_75
        prof_forced = resolve_device_profile(
            _make_cuda_snapshot((7, 5), gpu_name="Tesla T4"),
            config=cfg_bf16,
        )
        self.assertEqual(prof_forced.recommended_dtype, "bfloat16")
        self.assertTrue(any("sm_75" in w for w in prof_forced.warnings))

        prof_a100_fp16 = resolve_device_profile(
            _make_cuda_snapshot((8, 0), gpu_name="A100"),
            config=cfg_fp16,
        )
        self.assertEqual(prof_a100_fp16.recommended_dtype, "float16")

        # SDPA preference + graceful fallback if an older/custom architecture rejects attn_implementation='sdpa'
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "tiny_qwen2"
            _create_tiny_qwen2(model_dir, num_layers=2)

            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br_sdpa:
                self.assertEqual(br_sdpa.attn_implementation, "sdpa")
                self.assertEqual(br_sdpa.model_dtype, torch.float32)

            import transformers

            orig_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained
            calls = {"sdpa_attempted": 0, "fallback_used": 0}

            def mock_from_pretrained(*args, **kwargs):
                if kwargs.get("attn_implementation") == "sdpa":
                    calls["sdpa_attempted"] += 1
                    raise ValueError("Custom architecture does not support SDPA")
                calls["fallback_used"] += 1
                return orig_from_pretrained(*args, **kwargs)

            with mock.patch.object(
                transformers.AutoModelForCausalLM,
                "from_pretrained",
                side_effect=mock_from_pretrained,
            ):
                with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br_fb:
                    self.assertEqual(calls["sdpa_attempted"], 1)
                    self.assertEqual(calls["fallback_used"], 1)
                    loss, ppl = br_fb.compute_sequence_loss_and_perplexity([1, 4, 8, 12])
                    self.assertGreater(loss, 0.0)
                    self.assertGreater(ppl, 1.0)

    def test_upgrade2_zero_truncation_grad_checkpoint_fp16_master_and_oom_shield(self) -> None:
        # 1. Verify ZERO token truncation even on 7,000-token Max_Thinking records
        long_tokens = tuple((i % 50) + 5 for i in range(7000))
        long_sample = SimpleNamespace(
            record_id="max-thinking-7000",
            token_ids=long_tokens,
            context_token_indices=tuple(range(0, 120)),
            thinking_token_indices=tuple(range(120, 6600)),
            assistant_token_indices=tuple(range(6600, 7000)),
        )
        items = _build_finetune_training_items(
            [long_sample],
            target_mode="thinking_and_assistant",
            max_tokens=512,
        )
        self.assertEqual(len(items), 1)
        self.assertEqual(len(items[0].token_ids), 7000)
        self.assertEqual(len(items[0].loss_token_indices or ()), 6880)

        # 2. Exact gradient parity with suffix gradient checkpointing + OOM retry + FP16 stability
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "tiny_qwen2"
            _create_tiny_qwen2(model_dir, seed=21, num_layers=4)

            seq_tokens = tuple((i * 5 + 7) % 58 + 2 for i in range(64))
            item = SequenceTrainingItem(
                sample_id="seq-64",
                token_ids=seq_tokens,
                loss_token_indices=tuple(range(24, 64)),
            )

            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as bridge:
                s_plain = TargetValueSolver(
                    bridge,
                    config=TargetValueSolveConfig(
                        steps=5, min_steps=5, lr=0.1, grad_checkpoint_seq_len=99999
                    ),
                )
                rep_plain = s_plain.solve_band_residuals(
                    items=[item], target_layer_index=1, stage_label="plain"
                )
                self.assertTrue(rep_plain.used_suffix_autograd)
                self.assertFalse(rep_plain.used_grad_checkpointing)

                s_ckpt = TargetValueSolver(
                    bridge,
                    config=TargetValueSolveConfig(
                        steps=5, min_steps=5, lr=0.1, grad_checkpoint_seq_len=32
                    ),
                )
                rep_ckpt = s_ckpt.solve_band_residuals(
                    items=[item], target_layer_index=1, stage_label="ckpt"
                )
                self.assertTrue(rep_ckpt.used_suffix_autograd)
                self.assertTrue(rep_ckpt.used_grad_checkpointing)
                self.assertEqual(len(rep_ckpt.samples[0].token_ids), len(seq_tokens))

                max_diff = float(
                    (rep_plain.samples[0].target_hidden - rep_ckpt.samples[0].target_hidden)
                    .abs()
                    .max()
                    .item()
                )
                self.assertLess(max_diff, 1e-5)
                self.assertLess(rep_ckpt.mean_final_loss, rep_ckpt.mean_initial_loss)

                # Simulated CUDA OOM on first attempt -> retries with forced checkpointing & 0 token loss
                orig_batch_fn = s_plain._solve_prepared_batch
                attempts = {"count": 0}

                def oom_once(*args, **kwargs):
                    attempts["count"] += 1
                    if attempts["count"] == 1:
                        raise RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")
                    return orig_batch_fn(*args, **kwargs)

                s_plain._solve_prepared_batch = oom_once
                rep_oom = s_plain.solve_band_residuals(
                    items=[item], target_layer_index=1, stage_label="oom"
                )
                self.assertEqual(rep_oom.oom_retries, 1)
                self.assertTrue(rep_oom.used_grad_checkpointing)
                self.assertEqual(len(rep_oom.samples[0].token_ids), len(seq_tokens))

            # FP16 model weights with FP32-mastered optimization & normal equations
            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp16") as br16:
                s16 = TargetValueSolver(
                    br16,
                    config=TargetValueSolveConfig(steps=6, min_steps=3, lr=0.1, grad_checkpoint_seq_len=0),
                )
                rep16 = s16.solve_band_residuals(items=[item], target_layer_index=1, stage_label="fp16")
                self.assertEqual(len(rep16.samples), 1)
                self.assertEqual(rep16.samples[0].target_hidden.dtype, torch.float32)
                self.assertTrue(bool(torch.isfinite(rep16.samples[0].target_hidden).all().item()))
                self.assertLess(rep16.mean_final_loss, rep16.mean_initial_loss)

                p_name = "model.layers.1.mlp.down_proj.weight"
                p_w = dict(br16.model.named_parameters())[p_name].detach().cpu().clone()
                diag_c0: dict[str, torch.Tensor] = {}
                solved, _ = s16.accumulate_and_solve_layer(
                    layer_index=1,
                    target_layer_index=1,
                    remaining_layers=1,
                    band_samples=rep16.samples,
                    param_weights={p_name: p_w},
                    max_relative_delta=0.15,
                    running_diag_c0=diag_c0,
                )
                self.assertEqual(len(solved), 1)
                self.assertEqual(solved[0].updated_weight.dtype, torch.float16)
                self.assertTrue(bool(torch.isfinite(solved[0].updated_weight).all().item()))
                self.assertEqual(diag_c0[p_name].dtype, torch.float32)

    def test_upgrade3_stage_chained_trust_region_and_verification_guards(self) -> None:
        # Preserve 0.12 direct-function default while AvishkarConfig defaults to 0.18
        self.assertEqual(VerificationThresholds().max_weight_drift_ratio, 0.12)
        cfg_def = load_config(env_file=".env.example", environ={})
        self.assertEqual(VerificationThresholds.from_config(cfg_def).max_weight_drift_ratio, 0.18)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_dir = tmp / "tiny_qwen2"
            _create_tiny_qwen2(model_dir, seed=33, num_layers=4)

            pretrain_file = tmp / "pretrain.jsonl"
            pretrain_file.write_text(
                "\n".join(
                    json.dumps({"text": f"Pretrain fact {i}: Avishkar engine builds model weights {i}."})
                    for i in range(4)
                ) + "\n",
                encoding="utf-8",
            )
            finetune_file = tmp / "finetune.jsonl"
            finetune_file.write_text(
                "\n".join(
                    json.dumps({
                        "id": f"ft-{i:02d}",
                        "mode": "direct",
                        "system": "Be accurate.",
                        "user": f"Explain rule {i}.",
                        "Max_Thinking": "",
                        "assistant": f"Rule {i} compiles cleanly into layer weights.",
                    })
                    for i in range(4)
                ) + "\n",
                encoding="utf-8",
            )

            cfg = load_config(
                env_file=".env.example",
                environ={
                    "BASE_MODEL_ID": str(model_dir),
                    "HF_PRETRAIN_REPO": str(pretrain_file),
                    "HF_FINETUNE_REPO": str(finetune_file),
                    "ENABLE_LANGUAGE_PRUNING": "true",
                    "STAGE1_MAX_RELATIVE_DELTA": "0.15",
                    "STAGE2_MAX_RELATIVE_DELTA": "0.08",
                    "ANCHOR_STAGE2_ON_STAGE1": "true",
                    "MAX_WEIGHT_DRIFT_RATIO": "0.18",
                },
            )
            dev_prof = probe_device(config=cfg)
            manifest = build_model_manifest(model_dir, source=str(model_dir))

            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br:
                prof = scan_model(manifest, hf_bridge=br)
                with LayerStreamer(manifest, prof, DoubleBufferPool(dev_prof)) as streamer:
                    pipe = TwoStageCompilerPipeline(
                        config=cfg,
                        profile=prof,
                        streamer=streamer,
                        pipeline_config=PipelineConfig(
                            target_solve_config=TargetValueSolveConfig(
                                steps=4, min_steps=2, batch_size=2, macro_batch_size=2, max_tokens=64
                            ),
                            language_pruning_config=LanguagePruningConfig(enabled=True),
                        ),
                        hf_bridge=br,
                    )
                    report = pipe.run(stage0_perplexity_override_fn=lambda _layer: 10.0)
                    self.assertIsNotNone(report.stage0)
                    self.assertTrue(report.stage1.executed)
                    self.assertTrue(report.stage2.executed)
                    self.assertGreater(len(report.stage1_reference_weights), 0)
                    self.assertGreaterEqual(
                        len(report.final_reference_weights),
                        len(report.stage1_reference_weights),
                    )

                    # Healthy Stage 2 passes VerificationGate against chained final_reference_weights
                    thresholds = VerificationThresholds.from_config(cfg)
                    healthy_audit = audit_weight_locality(
                        streamer=streamer,
                        profile=prof,
                        thresholds=thresholds,
                        reference_weights=report.final_reference_weights,
                    )
                    self.assertTrue(healthy_audit.finite_weights_ok)
                    self.assertLessEqual(healthy_audit.max_relative_weight_drift, 0.0805)

                    # Adversarial guard 1: excessive Stage 2 drift (> 0.18) MUST be detected
                    target_key = sorted(report.stage1_reference_weights.keys())[0]
                    orig_t, _ = streamer.store.read_tensor(target_key)
                    streamer.store.write_overlay(target_key, orig_t * 2.5)
                    drift_audit = audit_weight_locality(
                        streamer=streamer,
                        profile=prof,
                        thresholds=thresholds,
                        reference_weights=report.final_reference_weights,
                    )
                    self.assertGreater(drift_audit.max_relative_weight_drift, thresholds.max_weight_drift_ratio)

                    # Adversarial guard 2: NaN corruption MUST fail finite_weights_ok
                    nan_t = orig_t.clone()
                    nan_t.view(-1)[0] = float("nan")
                    streamer.store.write_overlay(target_key, nan_t)
                    nan_audit = audit_weight_locality(
                        streamer=streamer,
                        profile=prof,
                        thresholds=thresholds,
                        reference_weights=report.final_reference_weights,
                    )
                    self.assertFalse(nan_audit.finite_weights_ok)
                    self.assertEqual(nan_audit.locality_score, 0.0)

                    # Adversarial guard 3: dtype corruption MUST fail finite_weights_ok
                    streamer.store.write_overlay(target_key, orig_t.to(dtype=torch.float16))
                    dtype_audit = audit_weight_locality(
                        streamer=streamer,
                        profile=prof,
                        thresholds=thresholds,
                        reference_weights=report.final_reference_weights,
                    )
                    self.assertFalse(dtype_audit.finite_weights_ok)

    def test_upgrade4_atomic_checkpoint_resume_parity_and_cli_json_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_dir = tmp / "tiny_qwen2"
            _create_tiny_qwen2(model_dir, seed=41, num_layers=4)

            pretrain_file = tmp / "pretrain.jsonl"
            pretrain_file.write_text(
                "\n".join(
                    json.dumps({"text": f"Resume pretrain record {i} value {i*11}."})
                    for i in range(4)
                ) + "\n",
                encoding="utf-8",
            )
            finetune_file = tmp / "finetune.jsonl"
            finetune_file.write_text(
                "\n".join(
                    json.dumps({
                        "id": f"ft-{i:02d}",
                        "mode": "direct",
                        "system": "Answer briefly.",
                        "user": f"What is item {i}?",
                        "Max_Thinking": "",
                        "assistant": f"Item {i} equals {i*5}.",
                    })
                    for i in range(4)
                ) + "\n",
                encoding="utf-8",
            )

            cfg = load_config(
                env_file=".env.example",
                environ={
                    "BASE_MODEL_ID": str(model_dir),
                    "HF_PRETRAIN_REPO": str(pretrain_file),
                    "HF_FINETUNE_REPO": str(finetune_file),
                    "ENABLE_LANGUAGE_PRUNING": "false",
                    "STAGE1_MAX_RELATIVE_DELTA": "0.15",
                    "STAGE2_MAX_RELATIVE_DELTA": "0.08",
                    "CHECKPOINT_EVERY_BATCHES": "1",
                },
            )
            dev_prof = probe_device(config=cfg)
            manifest = build_model_manifest(model_dir, source=str(model_dir))

            shared_update_cfg = WeightUpdateConfig(
                mode="add",
                step_scale=0.65,
                max_relative_delta=0.08,
            )
            shared_solve_cfg = TargetValueSolveConfig(
                steps=4,
                batch_size=2,
                macro_batch_size=2,
                target_loss=0.35,
            )

            # Reference uninterrupted run
            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br_ref:
                prof = scan_model(manifest, hf_bridge=br_ref)
                with LayerStreamer(manifest, prof, DoubleBufferPool(dev_prof)) as st_ref:
                    pipe_ref = TwoStageCompilerPipeline(
                        config=cfg,
                        profile=prof,
                        streamer=st_ref,
                        pipeline_config=PipelineConfig(
                            update_config=shared_update_cfg,
                            target_solve_config=shared_solve_cfg,
                            language_pruning_config=LanguagePruningConfig(enabled=False),
                            stage1_max_relative_delta=0.15,
                            stage2_max_relative_delta=0.08,
                        ),
                        hf_bridge=br_ref,
                    )
                    pipe_ref.run()
                    ref_overlay = {
                        k: st_ref.store.read_tensor(k)[0].detach().cpu().clone()
                        for k in st_ref.store.dirty_tensor_names
                    }

            # Crash mid-Stage-2 after batch 1
            ckpt_dir = tmp / "ckpts_mid_crash"
            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br_1:
                prof = scan_model(manifest, hf_bridge=br_1)
                with LayerStreamer(manifest, prof, DoubleBufferPool(dev_prof)) as st_1:
                    mgr1 = CheckpointManager(ckpt_dir, model_id=prof.model_source)
                    pipe_1 = TwoStageCompilerPipeline(
                        config=cfg,
                        profile=prof,
                        streamer=st_1,
                        pipeline_config=PipelineConfig(
                            update_config=shared_update_cfg,
                            target_solve_config=shared_solve_cfg,
                            language_pruning_config=LanguagePruningConfig(enabled=False),
                            stage1_max_relative_delta=0.15,
                            stage2_max_relative_delta=0.08,
                            checkpoint_every_batches=1,
                        ),
                        hf_bridge=br_1,
                        checkpoint_manager=mgr1,
                    )
                    orig_save = pipe_1._save_checkpoint

                    def crash_hook(reason: str) -> None:
                        orig_save(reason)
                        if reason == "stage2_batch_1":
                            raise RuntimeError("Simulated VPS power loss")

                    pipe_1._save_checkpoint = crash_hook
                    with self.assertRaisesRegex(RuntimeError, "Simulated VPS power loss"):
                        pipe_1.run()

            # Verify no .tmp artifacts remain after atomic commit
            for p in ckpt_dir.iterdir():
                self.assertNotIn(".tmp.", p.name)
                self.assertGreater(p.stat().st_size, 0)

            # Resume via main.py CLI with --resume, --checkpoint-dir, --json-summary
            secret_hf = "hf_secret_v32_token_xyz999"
            secret_tg = "998877:SECRET_TG_TOKEN_ABC"
            env_file = tmp / "run.env"
            env_file.write_text(
                "\n".join([
                    f"HF_TOKEN={secret_hf}",
                    f"TELEGRAM_BOT_TOKEN={secret_tg}",
                    f"BASE_MODEL_ID={model_dir}",
                    f"HF_PRETRAIN_REPO={pretrain_file}",
                    f"HF_FINETUNE_REPO={finetune_file}",
                    "HF_OUTPUT_REPO=test-org/out-v32",
                    f"TEMP_STORAGE_DIR={tmp / 'scratch'}",
                    f"ARTIFACTS_DIR={tmp / 'artifacts'}",
                    "ENABLE_LANGUAGE_PRUNING=false",
                    "MODEL_DTYPE=fp32",
                    "STAGE1_MAX_RELATIVE_DELTA=0.15",
                    "STAGE2_MAX_RELATIVE_DELTA=0.08",
                    "CHECKPOINT_EVERY_BATCHES=1",
                ]) + "\n",
                encoding="utf-8",
            )

            env_keys_to_isolate = {
                "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN",
                "TELEGRAM_BOT_TOKEN",
                "BASE_MODEL_ID",
                "HF_PRETRAIN_REPO",
                "HF_FINETUNE_REPO",
                "HF_OUTPUT_REPO",
                "TEMP_STORAGE_DIR",
                "ARTIFACTS_DIR",
                "ENABLE_LANGUAGE_PRUNING",
                "MODEL_DTYPE",
                "STAGE1_MAX_RELATIVE_DELTA",
                "STAGE2_MAX_RELATIVE_DELTA",
                "CHECKPOINT_EVERY_BATCHES",
                "AUTO_RESUME",
                "CHECKPOINT_DIR",
            }
            clean_env = {k: v for k, v in os.environ.items() if k not in env_keys_to_isolate}

            stdout_buf = io.StringIO()
            with mock.patch.dict(os.environ, clean_env, clear=True):
                with redirect_stdout(stdout_buf):
                    rc = main_mod.main([
                        "--env-file", str(env_file),
                        "--dry-run",
                        "--no-interactive",
                        "--execution-tier", "cpu_resident",
                        "--solve-steps", "4",
                        "--batch-size", "2",
                        "--macro-batch-size", "2",
                        "--step-scale", "0.65",
                        "--target-loss", "0.35",
                        "--resume",
                        "--checkpoint-dir", str(ckpt_dir),
                        "--json-summary",
                    ])
            self.assertEqual(rc, 0)

            raw_stdout = stdout_buf.getvalue()
            # Pure JSON on stdout and zero secret leakage
            self.assertNotIn(secret_hf, raw_stdout)
            self.assertNotIn(secret_tg, raw_stdout)
            parsed = json.loads(raw_stdout)
            self.assertTrue(parsed["compile_report"]["resumed_from_checkpoint"])
            self.assertEqual(parsed["compile_report"]["stage1"]["resumed_from_records"], 4)
            self.assertEqual(parsed["compile_report"]["stage2"]["resumed_from_records"], 2)
            self.assertEqual(parsed["compile_report"]["stage2"]["records_processed"], 4)

            # Verify resumed checkpoint's final overlay matches uninterrupted run bit-closely
            final_loaded = CheckpointManager(ckpt_dir, model_id=str(model_dir)).load(
                strict_model_match=False
            )
            self.assertIsNotNone(final_loaded)
            assert final_loaded is not None
            self.assertTrue(final_loaded.state.stage2_done)
            self.assertEqual(sorted(final_loaded.overlay_weights.keys()), sorted(ref_overlay.keys()))
            for k, ref_t in ref_overlay.items():
                diff = float((final_loaded.overlay_weights[k].cpu() - ref_t).abs().max().item())
                self.assertLess(diff, 1e-5, f"Mismatch after CLI resume on {k}: {diff}")


    def test_hotfix2_multigpu_sharded_cross_device_alignment_and_tied_head(self) -> None:
        """Verify multi-GPU sharded device alignment across layers, final_norm, masks, and tied lm_head."""
        # 1. Direct unit checks for _module_device (real params, meta params + real buffer, parameterless fallback)
        cpu_linear = torch.nn.Linear(8, 8)
        self.assertEqual(_module_device(cpu_linear, "cpu", torch), torch.device("cpu"))

        class _MetaParamWithCpuBuffer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(4, 4, device="meta"), requires_grad=False)
                self.register_buffer("scale", torch.ones(4, device="cpu"))

        self.assertEqual(
            _module_device(_MetaParamWithCpuBuffer(), "cpu", torch),
            torch.device("cpu"),
        )
        self.assertEqual(
            _module_device(torch.nn.Identity(), "cuda:1", torch),
            torch.device("cuda:1"),
        )

        class _FakeCudaParamModule:
            def parameters(self):
                return iter([SimpleNamespace(device=torch.device("cuda:1"))])

            def buffers(self):
                return iter([])

        self.assertEqual(
            _module_device(_FakeCudaParamModule(), "cpu", torch),
            torch.device("cuda:1"),
        )

        # 2. Multi-device spy sharded model simulating SmolLM3-3B on Kaggle T4 x2:
        #    embed_tokens + layers[0] + layers[1] on DEV_A ("cuda:0")
        #    layers[2] + final_norm               on DEV_B ("cuda:1")
        #    lm_head (tied to embed_tokens)       on DEV_A ("cuda:0")
        torch.manual_seed(109)
        DEV_A = torch.device("cuda:0")
        DEV_B = torch.device("cuda:1")
        vocab_size = 48
        hidden_size = 24

        logical_dev_by_ptr: dict[int, torch.device] = {}
        keep_refs: list[torch.Tensor] = []
        bool_mask_moves: list[tuple[torch.device, torch.device]] = []
        layer_invocations: dict[str, int] = {"layer1": 0, "layer2": 0, "final_norm": 0, "lm_head": 0}
        ce_device_checks: list[tuple[torch.device, torch.device]] = []

        def _tag(t: torch.Tensor, dev_tag: torch.device) -> torch.Tensor:
            keep_refs.append(t)
            logical_dev_by_ptr[t.data_ptr()] = dev_tag
            return t

        def _get_dev(t: Any, fallback: Any = DEV_A) -> Any:
            if isinstance(t, torch.Tensor):
                return logical_dev_by_ptr.get(t.data_ptr(), fallback)
            return fallback

        def _spy_move(obj: Any, target_dev: Any, torch_mod: Any) -> Any:
            if target_dev is None:
                return obj
            if isinstance(obj, torch_mod.Tensor):
                ptr = obj.data_ptr()
                src_dev = logical_dev_by_ptr.get(ptr, DEV_A)
                if ptr in logical_dev_by_ptr and src_dev == target_dev:
                    return obj
                out = obj.clone()
                _tag(out, target_dev)
                if obj.dtype == torch_mod.bool:
                    bool_mask_moves.append((src_dev, target_dev))
                return out
            if isinstance(obj, tuple):
                return tuple(_spy_move(x, target_dev, torch_mod) for x in obj)
            if isinstance(obj, list):
                return [_spy_move(x, target_dev, torch_mod) for x in obj]
            if isinstance(obj, dict):
                return {k: _spy_move(v, target_dev, torch_mod) for k, v in obj.items()}
            return obj

        class _SpyDecoderLayer(torch.nn.Module):
            def __init__(self, name: str, expected_dev: torch.device) -> None:
                super().__init__()
                self.layer_name = name
                self.expected_dev = expected_dev
                self.proj = torch.nn.Linear(hidden_size, hidden_size)
                self.gate = torch.nn.Linear(hidden_size, hidden_size)

            def forward(
                self,
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None,
                cache_position: torch.Tensor | None = None,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False,
            ) -> tuple[torch.Tensor]:
                assert not use_cache, "use_cache must remain False during suffix solve"
                assert _get_dev(hidden_states) == self.expected_dev, (
                    f"{self.layer_name} received hidden_states on {_get_dev(hidden_states)} "
                    f"instead of {self.expected_dev}"
                )
                assert attention_mask is not None
                assert _get_dev(attention_mask) == self.expected_dev, (
                    f"{self.layer_name} received attention_mask on {_get_dev(attention_mask)}"
                )
                assert position_ids is not None and position_ids.dtype == torch.long
                assert _get_dev(position_ids) == self.expected_dev, (
                    f"{self.layer_name} received position_ids on {_get_dev(position_ids)}"
                )
                assert cache_position is not None and cache_position.dtype == torch.long
                assert _get_dev(cache_position) == self.expected_dev, (
                    f"{self.layer_name} received cache_position on {_get_dev(cache_position)}"
                )
                assert position_embeddings is not None and len(position_embeddings) == 2
                cos, sin = position_embeddings
                assert cos.dtype == hidden_states.dtype and sin.dtype == hidden_states.dtype
                assert _get_dev(cos) == self.expected_dev, (
                    f"{self.layer_name} received cos on {_get_dev(cos)}"
                )
                assert _get_dev(sin) == self.expected_dev, (
                    f"{self.layer_name} received sin on {_get_dev(sin)}"
                )
                if self.layer_name in layer_invocations:
                    layer_invocations[self.layer_name] += 1
                rot_bias = (cos + sin).unsqueeze(0).expand_as(hidden_states) * 0.05
                out = hidden_states + 0.1 * torch.tanh(self.proj(hidden_states) + rot_bias)
                out = out + 0.05 * self.gate(out) * attention_mask.unsqueeze(-1).to(out.dtype)
                _tag(out, self.expected_dev)
                return (out,)

        class _SpyFinalNorm(torch.nn.Module):
            def __init__(self, expected_dev: torch.device) -> None:
                super().__init__()
                self.expected_dev = expected_dev
                self.norm = torch.nn.LayerNorm(hidden_size)

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                assert _get_dev(hidden_states) == self.expected_dev, (
                    f"final_norm received hidden_states on {_get_dev(hidden_states)} "
                    f"instead of {self.expected_dev}"
                )
                layer_invocations["final_norm"] += 1
                out = self.norm(hidden_states)
                _tag(out, self.expected_dev)
                return out

        class _SpyTiedLMHead(torch.nn.Module):
            def __init__(self, tied_weight: torch.nn.Parameter, expected_dev: torch.device) -> None:
                super().__init__()
                self.expected_dev = expected_dev
                self.weight = tied_weight

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                assert _get_dev(hidden_states) == self.expected_dev, (
                    f"lm_head received chunk_h on {_get_dev(hidden_states)} "
                    f"instead of {self.expected_dev}"
                )
                layer_invocations["lm_head"] += 1
                out = torch.nn.functional.linear(hidden_states, self.weight)
                _tag(out, self.expected_dev)
                return out

        class _SpyBaseModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
                self.layers = torch.nn.ModuleList([
                    _SpyDecoderLayer("layer0", DEV_A),
                    _SpyDecoderLayer("layer1", DEV_A),
                    _SpyDecoderLayer("layer2", DEV_B),
                ])
                self.norm = _SpyFinalNorm(DEV_B)

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                use_cache: bool = False,
            ) -> SimpleNamespace:
                bsz_l, seq_l = input_ids.shape
                if attention_mask is None:
                    attention_mask = torch.ones((bsz_l, seq_l), dtype=torch.long, device=input_ids.device)
                _tag(input_ids, DEV_A)
                _tag(attention_mask, DEV_A)
                h = _tag(self.embed_tokens(input_ids), DEV_A)
                pos_ids = _tag(
                    torch.arange(seq_l, dtype=torch.long, device=input_ids.device)
                    .unsqueeze(0)
                    .expand(bsz_l, -1)
                    .contiguous(),
                    DEV_A,
                )
                cache_pos = _tag(torch.arange(seq_l, dtype=torch.long, device=input_ids.device), DEV_A)
                angles = torch.arange(seq_l, dtype=torch.float32).unsqueeze(-1) / float(hidden_size)
                dims = torch.arange(hidden_size, dtype=torch.float32).unsqueeze(0) / float(hidden_size)
                cos = _tag(torch.cos(angles + dims), DEV_A)
                sin = _tag(torch.sin(angles + dims), DEV_A)

                kw_a = {
                    "attention_mask": attention_mask,
                    "position_ids": pos_ids,
                    "cache_position": cache_pos,
                    "position_embeddings": (cos, sin),
                    "use_cache": False,
                }
                h = self.layers[0](h, **kw_a)[0]
                h = self.layers[1](h, **kw_a)[0]

                # Cross-GPU shard transition: DEV_A -> DEV_B for layer2 + final_norm
                h = _spy_move(h, DEV_B, torch)
                kw_b = _spy_move(kw_a, DEV_B, torch)
                h = self.layers[2](h, **kw_b)[0]
                h = self.norm(h)
                return SimpleNamespace(last_hidden_state=h)

        class _SpyShardedCausalLM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(
                    vocab_size=vocab_size,
                    use_cache=True,
                    tie_word_embeddings=True,
                    final_logit_softcapping=None,
                    pad_token_id=0,
                    eos_token_id=1,
                )
                self.base_model = _SpyBaseModel()
                self.lm_head = _SpyTiedLMHead(self.base_model.embed_tokens.weight, DEV_A)

            def get_input_embeddings(self) -> torch.nn.Module:
                return self.base_model.embed_tokens

            def get_output_embeddings(self) -> torch.nn.Module:
                return self.lm_head

        spy_model = _SpyShardedCausalLM()
        spy_model.eval()
        module_dev_map: dict[int, torch.device] = {
            id(spy_model.base_model.embed_tokens): DEV_A,
            id(spy_model.base_model.layers[0]): DEV_A,
            id(spy_model.base_model.layers[1]): DEV_A,
            id(spy_model.base_model.layers[2]): DEV_B,
            id(spy_model.base_model.norm): DEV_B,
            id(spy_model.lm_head): DEV_A,
        }

        def _spy_module_device(mod: Any, fallback: Any = "cpu", torch_mod: Any = None) -> Any:
            if mod is not None and id(mod) in module_dev_map:
                return module_dev_map[id(mod)]
            return _module_device(mod, fallback, torch_mod)

        orig_ce = torch.nn.functional.cross_entropy

        def _spy_ce(inp: torch.Tensor, target: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            d_in = _get_dev(inp)
            d_tgt = _get_dev(target)
            assert d_in == DEV_A and d_tgt == DEV_A, (
                f"cross_entropy expected tied lm_head device {DEV_A}, got logits={d_in}, labels={d_tgt}"
            )
            ce_device_checks.append((d_in, d_tgt))
            return orig_ce(inp, target, *args, **kwargs)

        class _SpyBridge:
            def __init__(self, model: torch.nn.Module) -> None:
                self.torch = torch
                self.model = model
                self.decoder_layers = list(model.base_model.layers)
                self.model_device = "cpu"
                self.vocab_size = vocab_size
                self.execution_tier = "multi_gpu_sharded"
                self.model_dtype = torch.float32

            def sequential_layer_offload(self):
                return mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)

            def _sanitize_token_ids(self, ids: list[int]) -> list[int]:
                return [int(x) % vocab_size for x in ids]

            def get_named_module(self, param_name: str) -> tuple[str, Any]:
                mod_name = param_name.removesuffix(".weight").removesuffix(".bias")
                return mod_name, dict(self.model.named_modules())[mod_name]

        spy_bridge = _SpyBridge(spy_model)
        seq = tuple((i * 7 + 3) % (vocab_size - 2) + 2 for i in range(20))
        batch_rows = [("sharded-0", seq, list(range(6, 19)), list(range(0, 6)))]

        with (
            mock.patch.object(tvs_mod, "_module_device", side_effect=_spy_module_device),
            mock.patch.object(tvs_mod, "_tensor_device", side_effect=_get_dev),
            mock.patch.object(tvs_mod, "_move_to_device", side_effect=_spy_move),
            mock.patch.object(torch.nn.functional, "cross_entropy", side_effect=_spy_ce),
            mock.patch.object(TargetValueSolver, "_resolve_input_device", return_value="cpu"),
        ):
            solver = TargetValueSolver(
                spy_bridge,
                config=TargetValueSolveConfig(
                    steps=5,
                    min_steps=5,
                    lr=0.12,
                    lm_head_chunk_tokens=16,
                    grad_checkpoint_seq_len=99999,
                ),
            )
            # 2a. Plain suffix forward across DEV_A -> DEV_B -> tied DEV_A lm_head
            plain_samples, plain_init, plain_fin, plain_suf, plain_ckpt = solver._solve_prepared_batch(
                batch_rows=batch_rows,
                target_layer_index=0,
                pad_id=0,
                force_grad_checkpoint=False,
            )
            self.assertEqual(len(plain_samples), 1)
            self.assertTrue(plain_suf)
            self.assertFalse(plain_ckpt)
            self.assertLess(plain_fin, plain_init)
            self.assertIn((DEV_A, DEV_B), bool_mask_moves)
            self.assertGreater(layer_invocations["layer1"], 0)
            self.assertGreater(layer_invocations["layer2"], 0)
            self.assertGreater(layer_invocations["final_norm"], 0)
            self.assertGreater(layer_invocations["lm_head"], 0)
            self.assertGreater(len(ce_device_checks), 0)

            # 2b. Forced gradient checkpointing (use_reentrant=False) across DEV_A -> DEV_B -> DEV_A
            bool_mask_moves.clear()
            ce_device_checks.clear()
            ckpt_samples, ckpt_init, ckpt_fin, ckpt_suf, ckpt_used = solver._solve_prepared_batch(
                batch_rows=batch_rows,
                target_layer_index=0,
                pad_id=0,
                force_grad_checkpoint=True,
            )
            self.assertEqual(len(ckpt_samples), 1)
            self.assertTrue(ckpt_suf)
            self.assertTrue(ckpt_used)
            self.assertLess(ckpt_fin, ckpt_init)
            self.assertIn((DEV_A, DEV_B), bool_mask_moves)
            self.assertGreater(len(ce_device_checks), 0)

            diff_plain_vs_ckpt = float(
                (plain_samples[0].target_hidden - ckpt_samples[0].target_hidden).abs().max().item()
            )
            self.assertLess(diff_plain_vs_ckpt, 1e-5)

            # 2c. Target layer itself on DEV_B (final layer -> final_norm on DEV_B -> tied lm_head on DEV_A)
            bool_mask_moves.clear()
            fin_samples, fin_init, fin_final, fin_suf, _ = solver._solve_prepared_batch(
                batch_rows=batch_rows,
                target_layer_index=2,
                pad_id=0,
                force_grad_checkpoint=True,
            )
            self.assertEqual(len(fin_samples), 1)
            self.assertTrue(fin_suf)
            self.assertLess(fin_final, fin_init)
            self.assertIn((DEV_A, DEV_B), bool_mask_moves)

            # 2d. Single-module solve_for_param across DEV_A -> DEV_B -> DEV_A
            sfp_sol = solver.solve_for_param(
                param_name="base_model.layers.0.proj.weight",
                layer_index=0,
                token_ids=seq,
                loss_token_indices=tuple(range(7, 20)),
            )
            self.assertIsNotNone(sfp_sol)
            assert sfp_sol is not None
            self.assertTrue(sfp_sol.loss_improved)

        # 3. Real end-to-end verification: live cuda:0 + cuda:1 if >=2 GPUs, else real Qwen2ForCausalLM on CPU
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "tiny_qwen2_sharded"
            _create_tiny_qwen2(model_dir, seed=77, num_layers=2)
            seq_e2e = tuple((i * 5 + 3) % 58 + 2 for i in range(28))
            e2e_rows = [("e2e-0", seq_e2e, list(range(8, 27)), list(range(0, 8)))]

            if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
                with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp16") as br_2gpu:
                    br_2gpu.execution_tier = "multi_gpu_sharded"
                    br_2gpu.model.model.embed_tokens.to("cuda:0")
                    br_2gpu.model.model.layers[0].to("cuda:0")
                    br_2gpu.model.model.layers[1].to("cuda:1")
                    br_2gpu.model.model.norm.to("cuda:1")
                    br_2gpu.model.lm_head.to("cuda:0")
                    solver_2gpu = TargetValueSolver(
                        br_2gpu,
                        config=TargetValueSolveConfig(steps=4, min_steps=3, lr=0.1, grad_checkpoint_seq_len=0),
                    )
                    s_out, l_init, l_fin, suf_ok, ckpt_ok = solver_2gpu._solve_prepared_batch(
                        batch_rows=e2e_rows,
                        target_layer_index=0,
                        pad_id=0,
                        force_grad_checkpoint=True,
                    )
                    self.assertEqual(len(s_out), 1)
                    self.assertTrue(suf_ok)
                    self.assertTrue(ckpt_ok)
                    self.assertTrue(bool(torch.isfinite(s_out[0].target_hidden).all().item()))
                    self.assertLess(l_fin, l_init)
            else:
                with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br_cpu:
                    solver_cpu = TargetValueSolver(
                        br_cpu,
                        config=TargetValueSolveConfig(steps=4, min_steps=4, lr=0.1, grad_checkpoint_seq_len=0),
                    )
                    s_plain, p_init, p_fin, p_suf, p_ck = solver_cpu._solve_prepared_batch(
                        batch_rows=e2e_rows,
                        target_layer_index=0,
                        pad_id=0,
                        force_grad_checkpoint=False,
                    )
                    s_ckpt, c_init, c_fin, c_suf, c_ck = solver_cpu._solve_prepared_batch(
                        batch_rows=e2e_rows,
                        target_layer_index=0,
                        pad_id=0,
                        force_grad_checkpoint=True,
                    )
                    self.assertEqual(len(s_plain), 1)
                    self.assertEqual(len(s_ckpt), 1)
                    self.assertTrue(p_suf and c_suf and p_ck and c_ck)
                    self.assertLess(p_fin, p_init)
                    self.assertLess(c_fin, c_init)
                    self.assertLess(
                        float((s_plain[0].target_hidden - s_ckpt[0].target_hidden).abs().max().item()),
                        1e-5,
                    )


    def test_hotfix3_diagonal_fallback_no_indim_overshoot(self) -> None:
        """Verify max_exact_in_dim >= 16384 and coherence-calibrated diagonal fallback has zero in_dim overshoot."""
        default_cfg = TargetValueSolveConfig()
        self.assertGreaterEqual(default_cfg.max_exact_in_dim, 16384)
        self.assertLessEqual(11008, default_cfg.max_exact_in_dim)  # SmolLM3-3B down_proj
        self.assertLessEqual(14336, default_cfg.max_exact_in_dim)  # Llama-3-8B / Mistral-7B

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "tiny_qwen2_wide"
            torch.manual_seed(307)
            wide_cfg = Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=128,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
            Qwen2ForCausalLM(wide_cfg).save_pretrained(model_dir, safe_serialization=True)

            p_name = "model.layers.1.mlp.down_proj.weight"
            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br:
                # Force exact_mode=False on in_dim=128 via max_exact_in_dim=4
                diag_solver = TargetValueSolver(
                    br,
                    config=TargetValueSolveConfig(
                        max_exact_in_dim=4,
                        ridge_lambda=0.50,
                        preserve_alpha=2.0,
                        prev_macro_preserve_alpha=1.0,
                    ),
                )
                down_mod = br.model.model.layers[1].mlp.down_proj
                layer_mod = br.model.model.layers[1]
                orig_w = down_mod.weight.detach().cpu().clone()
                self.assertEqual(int(orig_w.shape[1]), 128)

                def _capture_keys_and_h(seq: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
                    cap: dict[str, torch.Tensor] = {}
                    h1 = down_mod.register_forward_hook(
                        lambda _m, inp, _o: cap.__setitem__("x", inp[0].detach().cpu().float()[0])
                    )
                    h2 = layer_mod.register_forward_hook(
                        lambda _m, _i, out: cap.__setitem__(
                            "h", (out[0] if isinstance(out, tuple) else out).detach().cpu().float()[0]
                        )
                    )
                    try:
                        with torch.no_grad():
                            ids_t = torch.tensor([list(seq)], dtype=torch.long)
                            _ = br.model.base_model(input_ids=ids_t, use_cache=False)
                    finally:
                        h1.remove()
                        h2.remove()
                    return cap["x"], cap["h"]

                # Regime A: Correlated / collinear repeated keys (old formula blows up by ~in_dim=128x)
                seq_col = tuple([7] * 12)
                x_col, h_col = _capture_keys_and_h(seq_col)
                loss_pos_col = tuple(range(2, 11))
                torch.manual_seed(11)
                r_vec = torch.randn((1, 32), dtype=torch.float32)
                r_col = r_vec.expand(len(loss_pos_col), 32).clone()
                sample_col = tvs_mod.TargetBandSample(
                    sample_id="collinear-0",
                    token_ids=seq_col,
                    loss_positions=loss_pos_col,
                    preserve_positions=(0, 1),
                    target_hidden=h_col[list(loss_pos_col)] + r_col,
                    initial_loss=3.0,
                    final_loss=1.0,
                )
                solved_col, _ = diag_solver.accumulate_and_solve_layer(
                    layer_index=1,
                    target_layer_index=1,
                    remaining_layers=1,
                    band_samples=[sample_col, sample_col, sample_col],
                    param_weights={p_name: orig_w},
                    step_scale=1.0,
                    max_relative_delta=50.0,  # Unclipped to verify raw diagonal solver math
                )
                self.assertEqual(len(solved_col), 1)
                dw_col = solved_col[0].updated_weight.float() - orig_w.float()
                self.assertTrue(bool(torch.isfinite(dw_col).all().item()))
                self.assertTrue(bool(torch.isfinite(torch.tensor(solved_col[0].relative_delta_norm)).item()))
                for idx_i, pos in enumerate(loss_pos_col):
                    k_t = x_col[pos]
                    r_t = r_col[idx_i]
                    pred_norm = float(torch.linalg.norm(dw_col @ k_t).item())
                    r_norm = float(torch.linalg.norm(r_t).item())
                    self.assertLessEqual(pred_norm, 2.5 * r_norm)

                # Regime B: Multi-token diverse / random keys
                diverse_samples = []
                diverse_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                torch.manual_seed(29)
                for s_i in range(6):
                    seq_div = tuple(((s_i * 13 + j * 7 + 3) % 58) + 2 for j in range(16))
                    x_div, h_div = _capture_keys_and_h(seq_div)
                    l_pos = tuple(range(4, 15))
                    p_pos = tuple(range(0, 4))
                    h_scale = max(0.05, float(torch.linalg.norm(h_div[list(l_pos)], dim=-1).mean().item()))
                    r_div = torch.randn((len(l_pos), 32), dtype=torch.float32) * (0.05 * h_scale)
                    diverse_samples.append(
                        tvs_mod.TargetBandSample(
                            sample_id=f"diverse-{s_i}",
                            token_ids=seq_div,
                            loss_positions=l_pos,
                            preserve_positions=p_pos,
                            target_hidden=h_div[list(l_pos)] + r_div,
                            initial_loss=3.0,
                            final_loss=1.0,
                        )
                    )
                    for idx_i, pos in enumerate(l_pos):
                        diverse_pairs.append((x_div[pos], r_div[idx_i]))

                solved_div, _ = diag_solver.accumulate_and_solve_layer(
                    layer_index=1,
                    target_layer_index=1,
                    remaining_layers=1,
                    band_samples=diverse_samples,
                    param_weights={p_name: orig_w},
                    step_scale=1.0,
                    max_relative_delta=50.0,
                )
                self.assertEqual(len(solved_div), 1)
                dw_div = solved_div[0].updated_weight.float() - orig_w.float()
                self.assertTrue(bool(torch.isfinite(dw_div).all().item()))
                self.assertLess(solved_div[0].relative_delta_norm, 5.0)
                ratios = [
                    float(torch.linalg.norm(dw_div @ k_t).item())
                    / max(float(torch.linalg.norm(r_t).item()), 1e-6)
                    for k_t, r_t in diverse_pairs
                ]
                self.assertLessEqual(max(ratios), 2.5)

    def test_hotfix3_base_c0_seeding_protects_stage1_batch1(self) -> None:
        """Verify seed_base_preservation_c0 seeds finite positive float32 C_0 without overwriting resume state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "tiny_qwen2_c0"
            _create_tiny_qwen2(model_dir, seed=53, num_layers=4)

            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br:
                solver = TargetValueSolver(br)
                named_params = dict(br.model.named_parameters())
                running_c0: dict[str, torch.Tensor] = {}

                seeded = solver.seed_base_preservation_c0(
                    layer_indices=[1, 2],
                    running_diag_c0=running_c0,
                )
                self.assertGreaterEqual(seeded, 4)

                expected_keys = (
                    "model.layers.1.mlp.down_proj.weight",
                    "model.layers.1.self_attn.o_proj.weight",
                    "model.layers.2.mlp.down_proj.weight",
                    "model.layers.2.self_attn.o_proj.weight",
                )
                for p_name in expected_keys:
                    self.assertIn(p_name, running_c0)
                    vec = running_c0[p_name]
                    self.assertEqual(vec.dtype, torch.float32)
                    self.assertEqual(vec.device.type, "cpu")
                    self.assertEqual(tuple(vec.shape), (int(named_params[p_name].shape[1]),))
                    self.assertTrue(bool(torch.isfinite(vec).all().item()))
                    self.assertTrue(bool((vec > 0.0).all().item()))

                # Resume preservation: existing entries MUST NOT be overwritten
                sentinel_key = "model.layers.1.mlp.down_proj.weight"
                missing_key = "model.layers.2.mlp.down_proj.weight"
                sentinel = torch.full_like(running_c0[sentinel_key], 777.25)
                running_c0[sentinel_key] = sentinel.clone()
                del running_c0[missing_key]

                reseeded = solver.seed_base_preservation_c0(
                    layer_indices=[1, 2],
                    running_diag_c0=running_c0,
                )
                self.assertEqual(reseeded, 1)
                self.assertTrue(torch.equal(running_c0[sentinel_key], sentinel))
                self.assertIn(missing_key, running_c0)
                self.assertTrue(bool((running_c0[missing_key] > 0.0).all().item()))

    def test_hotfix3_stage1_chunk_driven_macro_batching_and_resume_parity(self) -> None:
        """Verify Stage 1 packs 200 short lines into <=4 chunk macro-batches with exact resume parity."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_dir = tmp / "tiny_qwen2_s1"
            _create_tiny_qwen2(model_dir, seed=67, num_layers=4)

            pretrain_file = tmp / "short_200.jsonl"
            pretrain_file.write_text(
                "\n".join(
                    json.dumps(
                        {"text": f"Fact {i}: fast clean weights."}
                    )
                    for i in range(200)
                )
                + "\n",
                encoding="utf-8",
            )

            cfg = load_config(
                env_file=".env.example",
                environ={
                    "BASE_MODEL_ID": str(model_dir),
                    "HF_PRETRAIN_REPO": str(pretrain_file),
                    "HF_FINETUNE_REPO": "",
                    "ENABLE_LANGUAGE_PRUNING": "false",
                    "STAGE1_MAX_RELATIVE_DELTA": "0.05",
                    "CHECKPOINT_EVERY_BATCHES": "1",
                },
            )
            dev_prof = probe_device(config=cfg)
            manifest = build_model_manifest(model_dir, source=str(model_dir))
            solve_cfg = TargetValueSolveConfig(
                steps=2,
                min_steps=1,
                batch_size=4,
                macro_batch_size=16,
                max_tokens=64,
                chunk_stride=48,
            )

            # 1. Uninterrupted Stage 1 run
            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br_full:
                prof = scan_model(manifest, hf_bridge=br_full)
                with LayerStreamer(manifest, prof, DoubleBufferPool(dev_prof)) as st_full:
                    pipe_full = TwoStageCompilerPipeline(
                        config=cfg,
                        profile=prof,
                        streamer=st_full,
                        pipeline_config=PipelineConfig(
                            target_solve_config=solve_cfg,
                            language_pruning_config=LanguagePruningConfig(enabled=False),
                            stage1_max_relative_delta=0.05,
                        ),
                        hf_bridge=br_full,
                    )
                    rep_full = pipe_full.run_stage1_precompile()
                    self.assertTrue(rep_full.executed)
                    self.assertEqual(rep_full.records_processed, 200)
                    self.assertGreater(rep_full.tokens_processed, 0)
                    # Old raw-line batching produced ceil(200/16)=13 batches; chunk-driven packs into <=4!
                    self.assertLessEqual(rep_full.macro_batches_processed, 4)
                    self.assertGreater(len(pipe_full._running_diag_c0), 0)
                    ref_tokens = rep_full.tokens_processed
                    ref_batches = rep_full.macro_batches_processed
                    ref_overlay = {
                        k: st_full.store.read_tensor(k)[0].detach().cpu().clone()
                        for k in st_full.store.dirty_tensor_names
                    }

            # 2. Crash right after Stage 1 macro-batch 1 and resume cleanly
            ckpt_dir = tmp / "s1_ckpts"
            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br_crash:
                prof = scan_model(manifest, hf_bridge=br_crash)
                with LayerStreamer(manifest, prof, DoubleBufferPool(dev_prof)) as st_crash:
                    mgr_crash = CheckpointManager(ckpt_dir, model_id=prof.model_source)
                    pipe_crash = TwoStageCompilerPipeline(
                        config=cfg,
                        profile=prof,
                        streamer=st_crash,
                        pipeline_config=PipelineConfig(
                            target_solve_config=solve_cfg,
                            language_pruning_config=LanguagePruningConfig(enabled=False),
                            stage1_max_relative_delta=0.05,
                            checkpoint_every_batches=1,
                        ),
                        hf_bridge=br_crash,
                        checkpoint_manager=mgr_crash,
                    )
                    orig_save = pipe_crash._save_checkpoint

                    def _crash_after_b1(reason: str) -> None:
                        orig_save(reason)
                        if reason == "stage1_batch_1":
                            raise RuntimeError("Simulated Stage 1 mid-run crash")

                    pipe_crash._save_checkpoint = _crash_after_b1
                    with self.assertRaisesRegex(RuntimeError, "Simulated Stage 1 mid-run crash"):
                        pipe_crash.run_stage1_precompile()

            mid_loaded = CheckpointManager(ckpt_dir, model_id=prof.model_source).load(
                strict_model_match=False
            )
            self.assertIsNotNone(mid_loaded)
            assert mid_loaded is not None
            self.assertFalse(mid_loaded.state.stage1_done)
            self.assertGreater(mid_loaded.state.stage1_records_done, 0)
            self.assertLess(mid_loaded.state.stage1_records_done, 200)

            with HFForwardBridge(model_dir, execution_tier="cpu_resident", model_dtype="fp32") as br_res:
                prof = scan_model(manifest, hf_bridge=br_res)
                with LayerStreamer(manifest, prof, DoubleBufferPool(dev_prof)) as st_res:
                    mgr_res = CheckpointManager(ckpt_dir, model_id=prof.model_source)
                    pipe_res = TwoStageCompilerPipeline(
                        config=cfg,
                        profile=prof,
                        streamer=st_res,
                        pipeline_config=PipelineConfig(
                            target_solve_config=solve_cfg,
                            language_pruning_config=LanguagePruningConfig(enabled=False),
                            stage1_max_relative_delta=0.05,
                            checkpoint_every_batches=1,
                            resume_from_checkpoint=True,
                        ),
                        hf_bridge=br_res,
                        checkpoint_manager=mgr_res,
                    )
                    self.assertTrue(pipe_res._maybe_restore_checkpoint())
                    rep_res = pipe_res.run_stage1_precompile()
                    self.assertTrue(rep_res.executed)
                    self.assertEqual(rep_res.records_processed, 200)
                    self.assertEqual(rep_res.tokens_processed, ref_tokens)
                    self.assertEqual(rep_res.macro_batches_processed, ref_batches)
                    self.assertEqual(
                        sorted(st_res.store.dirty_tensor_names),
                        sorted(ref_overlay.keys()),
                    )
                    for k, ref_t in ref_overlay.items():
                        cur_t = st_res.store.read_tensor(k)[0].detach().cpu()
                        diff = float((cur_t - ref_t).abs().max().item())
                        self.assertLess(diff, 1e-5, f"Stage 1 resume mismatch on {k}: {diff}")


if __name__ == "__main__":
    unittest.main()
