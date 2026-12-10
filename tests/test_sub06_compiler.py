"""Subsystem 6 Integration Test: WeightCompiler + TwoStagePipeline + VerificationGate."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from compiler.stage_pipeline import PipelineConfig, TwoStageCompilerPipeline
from compiler.verification_gate import (
    AntiParrotVerificationGate,
    VerificationCase,
    VerificationThresholds,
    build_default_verification_cases,
)
from compiler.weight_compiler import WeightUpdateConfig
from config.env_loader import load_config
from core.device_probe import probe_device
from io_hf.model_fetcher import build_model_manifest
from runtime.layer_streamer import LayerStreamer
from runtime.memory_pool import DoubleBufferPool
from scanner.model_scanner import scan_model


def _build_thinking_moe_model(root: Path) -> Path:
    model_dir = root / "thinking_moe_6l"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "num_hidden_layers": 6,
                "hidden_size": 16,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 128,
                "num_experts": 6,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": (
                    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
                ),
                "added_tokens_decoder": {
                    "100": {"content": "<think>"},
                    "101": {"content": "</think>"},
                },
            }
        ),
        encoding="utf-8",
    )

    torch.manual_seed(123)
    # Deterministic router weights favoring experts 0 and 4
    gate = torch.full((6, 16), -4.0, dtype=torch.float32)
    gate[0, :] = 4.0
    gate[4, :] = 3.5

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 16),
        "lm_head.weight": torch.randn(128, 16),
    }
    for li in range(6):
        tensors[f"model.layers.{li}.self_attn.q_proj.weight"] = torch.randn(16, 16)
        tensors[f"model.layers.{li}.mlp.gate.weight"] = gate.clone()
        tensors[f"model.layers.{li}.mlp.shared_experts.down_proj.weight"] = torch.randn(16, 16)
        for eid in range(6):
            tensors[f"model.layers.{li}.mlp.experts.{eid}.down_proj.weight"] = torch.randn(16, 16)

    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir


def _build_nonthinking_dense_model(root: Path) -> Path:
    model_dir = root / "nonthink_dense_4l"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 4,
                "hidden_size": 16,
                "num_attention_heads": 4,
                "vocab_size": 128,
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": (
                    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
                )
            }
        ),
        encoding="utf-8",
    )

    torch.manual_seed(456)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 16),
        "lm_head.weight": torch.randn(128, 16),
    }
    for li in range(4):
        tensors[f"model.layers.{li}.self_attn.q_proj.weight"] = torch.randn(16, 16)
        tensors[f"model.layers.{li}.mlp.down_proj.weight"] = torch.randn(16, 16)

    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir


class TestSubsystem06Integration(unittest.TestCase):
    """End-to-end integration tests for WeightCompiler, TwoStagePipeline, and VerificationGate."""

    def test_two_stage_thinking_moe_preserves_untouched_experts_and_passes_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = _build_thinking_moe_model(root)

            pre_file = root / "pretrain.jsonl"
            pre_file.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "pre-1", "text": "Superconductors expel magnetic flux via the Meissner effect."}),
                        json.dumps({"id": "pre-2", "text": "Cooper pairs form below the critical temperature Tc."}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            ft_records = [
                {
                    "id": "idn-000601",
                    "mode": "Max_Thinking",
                    "system": "Be scientifically accurate.",
                    "user": "Why do superconductors levitate magnets?",
                    "Max_Thinking": "Below Tc Cooper pairs create screening currents expelling magnetic flux via the Meissner effect.",
                    "assistant": "Superconductors expel magnetic fields through the Meissner effect, producing magnetic levitation.",
                }
            ]
            ft_file = root / "finetune.jsonl"
            ft_file.write_text("\n".join(json.dumps(r) for r in ft_records) + "\n", encoding="utf-8")

            cfg = load_config(
                env_file=".env.example",
                environ={
                    "BASE_MODEL_ID": str(model_dir),
                    "HF_PRETRAIN_REPO": str(pre_file),
                    "HF_FINETUNE_REPO": str(ft_file),
                },
            )
            dev = probe_device(config=cfg)
            manifest = build_model_manifest(model_dir, source="org/thinking-moe-6l")
            profile = scan_model(manifest)
            pool = DoubleBufferPool(dev, slot_capacity_bytes=8 * 1024 * 1024, enforce_budget=True)

            with LayerStreamer(manifest, profile, pool) as streamer:
                pipe = TwoStageCompilerPipeline(
                    config=cfg,
                    profile=profile,
                    streamer=streamer,
                    pipeline_config=PipelineConfig(
                        max_active_experts_per_layer=2,
                        update_config=WeightUpdateConfig(mode="add", max_relative_delta=0.04),
                    ),
                )
                compile_report = pipe.run()

                self.assertTrue(compile_report.stage1.executed)
                self.assertFalse(compile_report.stage1.skipped)
                self.assertEqual(compile_report.stage1.records_processed, 2)
                self.assertTrue(compile_report.stage2.executed)
                self.assertEqual(compile_report.stage2.thinking_records_kept, 1)
                self.assertEqual(compile_report.stage2.thinking_records_dropped, 0)
                self.assertEqual(compile_report.final_resident_bytes, 0)
                self.assertGreater(len(compile_report.all_modified_tensors), 0)

                # Determine exact untouched experts from the live router trace
                self.assertIsNotNone(pipe._last_moe_trace)
                untouched_map = {
                    li: trace.untouched_experts
                    for li, trace in pipe._last_moe_trace.layer_traces.items()
                    if trace.untouched_experts
                }
                self.assertGreater(len(untouched_map), 0)

                # Build verification cases directly from Stage 2 records
                cases = build_default_verification_cases(ft_records)
                self.assertEqual(len(cases), 3)

                def good_thinking_responder(case: VerificationCase) -> str:
                    return (
                        "<think>\nBelow critical temperature Tc, Cooper pairs generate screening "
                        "currents that expel internal magnetic flux via the Meissner effect.\n</think>\n"
                        "Superconductors expel magnetic fields via the Meissner effect, resulting in stable magnetic levitation."
                    )

                gate = AntiParrotVerificationGate(profile)
                verify_report = gate.evaluate(
                    streamer=streamer,
                    cases=cases,
                    responder=good_thinking_responder,
                    expected_untouched_experts=untouched_map,
                )

                self.assertTrue(verify_report.passed, msg=f"Failures: {verify_report.failure_reasons}")
                self.assertTrue(verify_report.upload_allowed)
                self.assertTrue(verify_report.locality_audit.finite_weights_ok)
                self.assertTrue(verify_report.locality_audit.untouched_moe_experts_preserved)
                self.assertLessEqual(verify_report.locality_audit.max_relative_weight_drift, 0.12)
                self.assertEqual(pool.stats.current_resident_bytes, 0)

    def test_nonthinking_dense_autoskip_and_tag_leak_blocks_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = _build_nonthinking_dense_model(root)

            ft_file = root / "finetune_nt.jsonl"
            ft_file.write_text(
                json.dumps(
                    {
                        "id": "idn-000701",
                        "mode": "Max_Thinking",
                        "system": "Answer directly.",
                        "user": "What causes ocean tides?",
                        "Max_Thinking": "SECRET_CHAIN_MUST_BE_DROPPED",
                        "assistant": "Gravitational pull from the Moon and Sun creates ocean tides.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            cfg = load_config(
                env_file=".env.example",
                environ={
                    "BASE_MODEL_ID": str(model_dir),
                    "HF_PRETRAIN_REPO": "",
                    "HF_FINETUNE_REPO": str(ft_file),
                },
            )
            dev = probe_device(config=cfg)
            manifest = build_model_manifest(model_dir, source="org/nonthink-dense-4l")
            profile = scan_model(manifest)
            self.assertFalse(profile.thinking.is_thinking_model)

            pool = DoubleBufferPool(dev, slot_capacity_bytes=8 * 1024 * 1024, enforce_budget=True)
            with LayerStreamer(manifest, profile, pool) as streamer:
                pipe = TwoStageCompilerPipeline(
                    config=cfg,
                    profile=profile,
                    streamer=streamer,
                    pipeline_config=PipelineConfig(
                        update_config=WeightUpdateConfig(mode="replace", max_relative_delta=0.04)
                    ),
                )
                rep = pipe.run()
                self.assertTrue(rep.stage1.skipped)
                self.assertTrue(rep.stage2.executed)
                self.assertEqual(rep.stage2.thinking_records_kept, 0)
                self.assertEqual(rep.stage2.thinking_records_dropped, 1)

                cases = [
                    VerificationCase(
                        case_id="nt-direct",
                        category="direct",
                        prompt="What causes ocean tides?",
                        expected_keywords=("gravitational", "moon", "sun", "tides"),
                        forbidden_substrings=("SECRET_CHAIN_MUST_BE_DROPPED",),
                    ),
                    VerificationCase(
                        case_id="nt-para",
                        category="paraphrased",
                        prompt="Explain the astronomical forces behind Earth's tidal cycles.",
                        expected_keywords=("gravitational", "moon", "tides"),
                    ),
                ]
                gate = AntiParrotVerificationGate(profile)

                # Leaking <think> tag on a Non-Thinking model MUST fail gate and block upload
                leaked = gate.evaluate(
                    streamer=streamer,
                    cases=cases,
                    responder=lambda _: "<think>Thinking leaked.</think>\nGravitational pull from the Moon and Sun creates tides.",
                )
                self.assertFalse(leaked.passed)
                self.assertFalse(leaked.upload_allowed)
                self.assertFalse(leaked.tag_discipline_ok)

                # Clean direct non-thinking response MUST pass
                clean = gate.evaluate(
                    streamer=streamer,
                    cases=cases,
                    responder=lambda _: "Ocean tides are driven by gravitational pull from the Moon and Sun.",
                )
                self.assertTrue(clean.passed, msg=f"Failures: {clean.failure_reasons}")
                self.assertTrue(clean.upload_allowed)
                self.assertTrue(clean.tag_discipline_ok)

    def test_weak_multihop_micro_polish_and_perplexity_or_nan_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = _build_nonthinking_dense_model(root)
            ft_file = root / "ft.jsonl"
            ft_file.write_text(
                json.dumps(
                    {
                        "id": "idn-000801",
                        "mode": "Direct",
                        "system": "",
                        "user": "Why do metals conduct electricity?",
                        "Max_Thinking": "",
                        "assistant": "Delocalized free electrons move easily through the metallic lattice.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            cfg = load_config(
                env_file=".env.example",
                environ={"BASE_MODEL_ID": str(model_dir), "HF_FINETUNE_REPO": str(ft_file)},
            )
            dev = probe_device(config=cfg)
            manifest = build_model_manifest(model_dir, source="org/dense-polish")
            profile = scan_model(manifest)
            pool = DoubleBufferPool(dev, slot_capacity_bytes=8 * 1024 * 1024, enforce_budget=True)

            cases = [
                VerificationCase(
                    case_id="mh-1",
                    category="multihop",
                    prompt="Link metallic atomic bonding to electrical conductivity.",
                    expected_keywords=("electrons", "lattice", "conduct"),
                    reasoning_hops=("delocalized", "free"),
                )
            ]

            with LayerStreamer(manifest, profile, pool) as streamer:
                pipe = TwoStageCompilerPipeline(cfg, profile, streamer, PipelineConfig())
                pipe.run()
                gate = AntiParrotVerificationGate(
                    profile,
                    thresholds=VerificationThresholds(max_perplexity_delta_ratio=0.20),
                )

                # 1. Weak multi-hop recovered by automatic single-layer micro-polish
                calls = {"n": 0}

                def improving_responder(case: VerificationCase) -> str:
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return "Metals are shiny solids."
                    return "Delocalized free electrons flow through the metallic lattice to conduct current."

                polished_rep = gate.verify_and_polish(
                    pipeline=pipe,
                    cases=cases,
                    responder=improving_responder,
                    auto_rollback_on_fail=True,
                )
                self.assertTrue(polished_rep.passed)
                self.assertTrue(polished_rep.upload_allowed)
                self.assertEqual(len(polished_rep.micro_polish_applied), 1)
                self.assertTrue(polished_rep.micro_polish_applied[0].committed)
                self.assertFalse(polished_rep.rolled_back)

                # 2. Excessive perplexity regression blocks upload and rolls back overlay
                ppl_fail = gate.verify_and_polish(
                    pipeline=pipe,
                    cases=cases,
                    responder=lambda _: "Delocalized free electrons flow through the metallic lattice to conduct current.",
                    perplexity_fn=lambda _: (10.0, 16.5),  # +65% regression > 20% limit
                    auto_rollback_on_fail=True,
                )
                self.assertFalse(ppl_fail.passed)
                self.assertFalse(ppl_fail.upload_allowed)
                self.assertTrue(ppl_fail.rolled_back)
                self.assertEqual(streamer.store.dirty_tensor_names, ())

                # 3. Corrupted NaN tensor in overlay strictly blocks upload
                corrupt_t = torch.full((16, 16), float("nan"), dtype=torch.float32)
                streamer.commit_layer_updates({"model.layers.1.mlp.down_proj.weight": corrupt_t})
                nan_fail = gate.evaluate(
                    streamer=streamer,
                    cases=cases,
                    responder=lambda _: "Delocalized free electrons flow through the metallic lattice to conduct current.",
                )
                self.assertFalse(nan_fail.passed)
                self.assertFalse(nan_fail.upload_allowed)
                self.assertFalse(nan_fail.locality_audit.finite_weights_ok)
                pipe.rollback_all()
                self.assertEqual(pool.stats.current_resident_bytes, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
