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
from compiler.target_value_solver import (
    SequenceTrainingItem,
    TargetValueSolveConfig,
    TargetValueSolver,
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


if __name__ == "__main__":
    unittest.main()
