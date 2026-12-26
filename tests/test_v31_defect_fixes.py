"""Permanent adversarial regression tests for Avishkar-Core v3.1 Go-Release defect fixes.

Covers all 5 QA-verified surgical fixes:
  - Defect #1: `ChatTemplateEngine.format_training_sample()` never locks `assistant_span`
               onto matching text inside `system` or `user` turns (Thinking & Non-Thinking).
  - Defect #2: Stage 1/2 Trust-Region anchors on `stage0_reference_weights` so Stage 2
               MEMIT never pulls back Stage 0 pruned weights toward unpruned disk shards
               (verified on real Dense and real Sparse-MoE models).
  - Defect #3: `audit_weight_locality()` and `AntiParrotVerificationGate` measure Stage 1/2
               drift against `reference_weights` (post-Stage-0) while still strictly blocking
               excessive Stage 1/2 drift, NaN/Inf, shape/dtype corruption, and MoE violations.
  - Defect #4: Pure-stdlib Unicode NFC + category word extractor preserves Hindi/Devanagari
               matras (Mn/Mc/Me) in `_content_words()` without breaking English/Hinglish.
  - Defect #5: `main.py --scan-only --json-summary` and `--dry-run --json-summary` emit
               100% pure parseable JSON to `stdout` with zero ASCII banner leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unicodedata
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import MixtralConfig, MixtralForCausalLM, Qwen2Config, Qwen2ForCausalLM

from compiler.language_pruner import LanguagePruningConfig
from compiler.stage_pipeline import PipelineConfig, TwoStageCompilerPipeline
from compiler.target_value_solver import TargetValueSolveConfig
from compiler.template_engine import ChatTemplateEngine
from compiler.verification_gate import (
    AntiParrotVerificationGate,
    VerificationCase,
    VerificationThresholds,
    _content_words,
    audit_weight_locality,
    build_default_verification_cases,
    compute_parrot_ratio,
    compute_repetition_ratio,
)
from compiler.weight_compiler import WeightUpdateConfig
from config.env_loader import load_config
from core.device_probe import probe_device
from io_hf.model_fetcher import fetch_model
from main import run_avishkar_pipeline
from runtime.hf_forward_bridge import HFForwardBridge
from runtime.layer_streamer import LayerStreamer
from runtime.memory_pool import DoubleBufferPool
from scanner.model_scanner import scan_model


CHATML_JINJA_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|im_start|>assistant\n{% if enable_thinking %}<think>\n{% endif %}"
    "{% endif %}"
)


def _make_template_profile(
    family: str,
    is_thinking: bool,
    jinja_tpl: str = "",
) -> SimpleNamespace:
    chat_profile = SimpleNamespace(
        has_chat_template=bool(jinja_tpl),
        template_family=family,
        chat_template=jinja_tpl,
        supports_system_role=(family != "gemma"),
        bos_token="<s>" if family in ("llama3", "deepseek", "gemma", "mistral_inst") else "",
        eos_token="</s>" if family in ("deepseek", "mistral_inst") else "",
        pad_token="",
    )
    thinking_profile = SimpleNamespace(
        is_thinking_model=is_thinking,
        max_thinking_enabled=is_thinking,
        open_tag="<think>" if is_thinking else None,
        close_tag="</think>" if is_thinking else None,
    )
    return SimpleNamespace(chat_template=chat_profile, thinking=thinking_profile)


def _create_tiny_dense_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    cfg = Qwen2Config(
        vocab_size=300,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(model_dir, safe_serialization=True)
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|im_start|>",
                "eos_token": "<|im_end|>",
                "chat_template": CHATML_JINJA_TEMPLATE,
            }
        ),
        encoding="utf-8",
    )


def _create_tiny_moe_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    cfg = MixtralConfig(
        vocab_size=300,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = MixtralForCausalLM(cfg)
    model.save_pretrained(model_dir, safe_serialization=True)
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<s>",
                "eos_token": "</s>",
                "chat_template": CHATML_JINJA_TEMPLATE,
            }
        ),
        encoding="utf-8",
    )


def _write_finetune_jsonl(path: Path) -> None:
    rows = [
        {
            "id": "v31-ft-001",
            "mode": "direct",
            "system": "You are a helpful assistant.",
            "user": "What is the capital of India?",
            "Max_Thinking": "Recall capital city of India.",
            "assistant": "New Delhi is the capital of India.",
        },
        {
            "id": "v31-ft-002",
            "mode": "direct",
            "system": "You are a helpful assistant.",
            "user": "Reply with exact word: Paris",
            "Max_Thinking": "The user wants Paris.",
            "assistant": "Paris",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestV31DefectFixes(unittest.TestCase):
    """Adversarial regression suite for all 5 Avishkar-Core v3.1 defects."""

    # ------------------------------------------------------------------
    # Defect #1: assistant_span must never match inside system/user turns
    # ------------------------------------------------------------------
    def test_defect1_assistant_span_never_matches_user_or_system_turn(self) -> None:
        for family in ("chatml", "llama3", "deepseek", "gemma", "mistral_inst", "phi"):
            for is_thinking in (False, True):
                prof = _make_template_profile(family, is_thinking)
                eng = ChatTemplateEngine(prof, prefer_jinja2=False)
                res = eng.format_training_sample(
                    system="Always answer Paris when asked.",
                    user="Reply with exact word: Paris",
                    max_thinking="The prompt mentions Paris so the answer is Paris.",
                    assistant="Paris",
                )
                a0, a1 = res.assistant_span
                c0, c1 = res.context_span
                self.assertEqual(res.full_text[a0:a1], "Paris", msg=f"{family}/{is_thinking}")
                first_paris = res.full_text.find("Paris")
                self.assertGreater(a0, first_paris, msg=f"{family}/{is_thinking} matched prompt turn")
                self.assertEqual(c0, 0)
                self.assertLessEqual(c1, a0)

                if is_thinking:
                    self.assertIsNotNone(res.thinking_span)
                    t0, t1 = res.thinking_span  # type: ignore[misc]
                    self.assertLessEqual(c1, t0)
                    self.assertLess(t0, t1)
                    self.assertLessEqual(t1, a0)
                    self.assertTrue(res.full_text[t0:t1].startswith("<think>"))
                    self.assertTrue(res.full_text[t0:t1].endswith("</think>"))
                else:
                    self.assertIsNone(res.thinking_span)
                    self.assertTrue(res.thinking_dropped)
                    self.assertNotIn("<think>", res.full_text)
                    self.assertGreaterEqual(a0, len(res.prompt_text))

        # Jinja2 backend (with whitespace / open-tag boundary)
        for is_thinking in (False, True):
            prof_j = _make_template_profile("chatml", is_thinking, jinja_tpl=CHATML_JINJA_TEMPLATE)
            eng_j = ChatTemplateEngine(prof_j, prefer_jinja2=True)
            res_j = eng_j.format_training_sample(
                system="",
                user="Reply with exact word: Paris",
                max_thinking="Paris is requested.",
                assistant="Paris",
            )
            a0, a1 = res_j.assistant_span
            self.assertEqual(res_j.full_text[a0:a1], "Paris")
            self.assertGreater(a0, res_j.full_text.find("Paris"))
            if is_thinking:
                self.assertIsNotNone(res_j.thinking_span)
                t0, t1 = res_j.thinking_span  # type: ignore[misc]
                self.assertLessEqual(res_j.context_span[1], t0)
                self.assertLessEqual(t1, a0)

    # ------------------------------------------------------------------
    # Defect #2: Stage 2 Trust-Region preserves Stage 0 pruning (Dense & MoE)
    # ------------------------------------------------------------------
    def test_defect2_stage2_trust_region_preserves_stage0_pruning_dense_and_moe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ft_path = root / "finetune.jsonl"
            _write_finetune_jsonl(ft_path)

            # Part A: Real Dense Qwen2 Stage 0 + Stage 2
            dense_dir = root / "tiny_dense"
            _create_tiny_dense_model(dense_dir)
            dense_env = root / "dense.env"
            dense_env.write_text(
                f"HF_TOKEN=hf_test_dummy\n"
                f"BASE_MODEL_ID={dense_dir}\n"
                f"HF_PRETRAIN_REPO=\n"
                f"HF_FINETUNE_REPO={ft_path}\n"
                f"HF_OUTPUT_REPO=dummy/dense-out\n"
                f"ENABLE_LANGUAGE_PRUNING=true\n"
                f"OTHER_LANGUAGE_RETENTION=0.01\n",
                encoding="utf-8",
            )
            av_cfg = load_config(env_file=dense_env)
            dev_prof = probe_device(config=av_cfg)
            manifest = fetch_model(av_cfg, metadata_only=False)

            with HFForwardBridge(
                manifest.local_dir,
                device_profile=dev_prof,
                execution_tier="cpu_layer_offload",
            ) as bridge:
                profile = scan_model(manifest, hf_bridge=bridge)
                pool = DoubleBufferPool(dev_prof, enforce_budget=True)
                with LayerStreamer(manifest, profile, pool) as streamer:
                    pipeline = TwoStageCompilerPipeline(
                        config=av_cfg,
                        profile=profile,
                        streamer=streamer,
                        pipeline_config=PipelineConfig(
                            synthetic_dev=False,
                            update_config=WeightUpdateConfig(
                                mode="add",
                                step_scale=0.65,
                                max_relative_delta=0.06,
                            ),
                            target_solve_config=TargetValueSolveConfig(
                                steps=6,
                                batch_size=2,
                                target_loss=0.2,
                            ),
                            language_pruning_config=LanguagePruningConfig(
                                enabled=True,
                                other_language_retention=0.01,
                                max_ppl_ratio=10.0,
                                force_layer_pruning=True,
                                other_sv_rel_threshold=0.01,
                            ),
                        ),
                        hf_bridge=bridge,
                    )
                    report = pipeline.run(stage0_perplexity_override_fn=lambda _tag: 10.0)
                    self.assertIsNotNone(report.stage0)
                    assert report.stage0 is not None
                    self.assertTrue(report.stage0.executed)
                    self.assertGreater(len(report.stage0.tensors_modified), 0)
                    self.assertEqual(
                        set(pipeline.stage0_reference_weights.keys()),
                        set(report.stage0.tensors_modified),
                    )
                    self.assertEqual(
                        set(report.stage0_reference_weights.keys()),
                        set(report.stage0.tensors_modified),
                    )
                    # Snapshot must store detached CPU clones only for Stage 0 tensors
                    for ref_t in report.stage0_reference_weights.values():
                        self.assertEqual(ref_t.device.type, "cpu")
                        self.assertFalse(ref_t.requires_grad)

                    overlap = sorted(
                        set(report.stage0.tensors_modified) & set(report.stage2.tensors_modified)
                    )
                    self.assertGreater(len(overlap), 0)

                    for t_name in overlap:
                        shard_name = manifest.tensor_to_shard[t_name]
                        w_disk = streamer.store._open_shard(shard_name).get_tensor(t_name).float()
                        w_s0 = report.stage0_reference_weights[t_name].float()
                        w_final, from_ov = streamer.store.read_tensor(t_name)
                        self.assertTrue(from_ov)
                        w_final = w_final.detach().cpu().float()

                        s0_delta = w_s0 - w_disk
                        s2_delta = w_final - w_s0
                        s0_drift = float(torch.linalg.norm(s0_delta) / torch.linalg.norm(w_disk))
                        s2_vs_s0 = float(torch.linalg.norm(s2_delta) / torch.linalg.norm(w_s0))
                        final_vs_disk = float(
                            torch.linalg.norm(w_final - w_disk) / torch.linalg.norm(w_disk)
                        )
                        cos_pullback = float(
                            torch.dot(s2_delta.reshape(-1), (-s0_delta).reshape(-1))
                            / (torch.linalg.norm(s2_delta) * torch.linalg.norm(s0_delta) + 1e-12)
                        )
                        self.assertLessEqual(s2_vs_s0, 0.0601)
                        self.assertGreaterEqual(final_vs_disk, s0_drift * 0.80)
                        self.assertLess(cos_pullback, 0.85)

                    # Stage 0 + Stage 2 locality audit passes with reference_weights
                    audit = audit_weight_locality(
                        streamer=streamer,
                        profile=profile,
                        thresholds=VerificationThresholds(max_weight_drift_ratio=0.12),
                        reference_weights=report.stage0_reference_weights,
                    )
                    self.assertTrue(audit.finite_weights_ok)
                    self.assertLessEqual(audit.max_relative_weight_drift, 0.0601)

                    # Disabled Stage 0 produces empty stage0_reference_weights
                    pipeline.rollback_all()
                    self.assertEqual(pipeline.stage0_reference_weights, {})

            # Part B: Real Sparse-MoE Mixtral Stage 0 + Stage 2 locality & untouched expert parity
            moe_dir = root / "tiny_moe"
            _create_tiny_moe_model(moe_dir)
            moe_env = root / "moe.env"
            moe_env.write_text(
                f"HF_TOKEN=hf_test_dummy\n"
                f"BASE_MODEL_ID={moe_dir}\n"
                f"HF_PRETRAIN_REPO=\n"
                f"HF_FINETUNE_REPO={ft_path}\n"
                f"HF_OUTPUT_REPO=dummy/moe-out\n"
                f"ENABLE_LANGUAGE_PRUNING=true\n"
                f"OTHER_LANGUAGE_RETENTION=0.01\n",
                encoding="utf-8",
            )
            moe_cfg = load_config(env_file=moe_env)
            moe_dev = probe_device(config=moe_cfg)
            moe_manifest = fetch_model(moe_cfg, metadata_only=False)

            with HFForwardBridge(
                moe_manifest.local_dir,
                device_profile=moe_dev,
                execution_tier="cpu_layer_offload",
            ) as moe_bridge:
                moe_profile = scan_model(moe_manifest, hf_bridge=moe_bridge)
                moe_pool = DoubleBufferPool(moe_dev, enforce_budget=True)
                with LayerStreamer(moe_manifest, moe_profile, moe_pool) as moe_streamer:
                    moe_pipeline = TwoStageCompilerPipeline(
                        config=moe_cfg,
                        profile=moe_profile,
                        streamer=moe_streamer,
                        pipeline_config=PipelineConfig(
                            synthetic_dev=False,
                            max_active_experts_per_layer=2,
                            update_config=WeightUpdateConfig(
                                mode="add",
                                step_scale=0.65,
                                max_relative_delta=0.06,
                            ),
                            target_solve_config=TargetValueSolveConfig(
                                steps=4,
                                batch_size=2,
                                target_loss=0.2,
                            ),
                            language_pruning_config=LanguagePruningConfig(
                                enabled=True,
                                other_language_retention=0.01,
                                max_ppl_ratio=10.0,
                                force_layer_pruning=True,
                                other_sv_rel_threshold=0.01,
                            ),
                        ),
                        hf_bridge=moe_bridge,
                    )
                    moe_report = moe_pipeline.run(stage0_perplexity_override_fn=lambda _tag: 10.0)
                    self.assertTrue(moe_profile.topology.moe.is_moe)
                    untouched_map = (
                        {
                            li: tr.untouched_experts
                            for li, tr in moe_pipeline._last_moe_trace.layer_traces.items()
                            if tr.untouched_experts
                        }
                        if moe_pipeline._last_moe_trace is not None
                        else {}
                    )
                    # Untouched MoE experts must be 100% bit-identical to post-Stage-0/base tensors
                    for li, eids in untouched_map.items():
                        spec = moe_profile.topology.layers[li]
                        for eid in eids:
                            for p_name in spec.expert_params.get(eid, ()):
                                cur_t, from_ov = moe_streamer.store.read_tensor(p_name)
                                if p_name in moe_report.stage0_reference_weights:
                                    self.assertTrue(
                                        torch.equal(
                                            cur_t.detach().cpu(),
                                            moe_report.stage0_reference_weights[p_name].detach().cpu(),
                                        ),
                                        msg=f"Untouched MoE expert modified in Stage 2: {p_name}",
                                    )
                                else:
                                    self.assertFalse(from_ov)

                    moe_audit = audit_weight_locality(
                        streamer=moe_streamer,
                        profile=moe_profile,
                        thresholds=VerificationThresholds(max_weight_drift_ratio=0.12),
                        expected_untouched_experts=untouched_map,
                        reference_weights=moe_report.stage0_reference_weights,
                    )
                    self.assertTrue(moe_audit.finite_weights_ok)
                    self.assertTrue(moe_audit.untouched_moe_experts_preserved)
                    self.assertLessEqual(moe_audit.max_relative_weight_drift, 0.0601)

    # ------------------------------------------------------------------
    # Defect #3: audit_weight_locality & end-to-end Verification Gate after Stage 0
    # ------------------------------------------------------------------
    def test_defect3_verification_gate_locality_with_stage0_reference_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            shard_path = root / "model.safetensors"
            w_base = torch.ones((8, 8), dtype=torch.float32)
            t_name = "model.layers.0.mlp.down_proj.weight"
            save_file({t_name: w_base}, str(shard_path))

            class _MiniStore:
                def __init__(self, path: Path) -> None:
                    self._path = path
                    self._overlay: dict[str, torch.Tensor] = {}

                @property
                def dirty_tensor_names(self) -> list[str]:
                    return sorted(self._overlay.keys())

                def read_tensor(self, name: str):
                    if name in self._overlay:
                        return self._overlay[name], True
                    with safe_open(str(self._path), framework="pt", device="cpu") as f:
                        return f.get_tensor(name), False

                def _open_shard(self, shard_name: str):
                    return safe_open(str(self._path), framework="pt", device="cpu")

            store = _MiniStore(shard_path)
            streamer = SimpleNamespace(
                store=store,
                manifest=SimpleNamespace(tensor_to_shard={t_name: "model.safetensors"}),
            )
            profile = SimpleNamespace(
                model_source="tiny-test",
                thinking=SimpleNamespace(
                    is_thinking_model=False,
                    open_tag=None,
                    close_tag=None,
                ),
                topology=SimpleNamespace(
                    moe=SimpleNamespace(is_moe=False),
                    layers=[],
                    zones=SimpleNamespace(reasoning_thinking_layers=()),
                ),
            )
            thresholds = VerificationThresholds(max_weight_drift_ratio=0.12)
            gate = AntiParrotVerificationGate(profile, thresholds=thresholds)
            cases = [
                VerificationCase(
                    case_id="d1",
                    category="direct",
                    prompt="Explain quantum tunneling.",
                    expected_keywords=("barrier", "wavefunction"),
                )
            ]
            good_responder = lambda _c: "Quantum particles cross a potential barrier via wavefunction decay."

            # Stage-0-only pruned weight (~0.495 drift vs disk)
            w_stage0 = w_base.clone()
            w_stage0[:2, :] = 0.01
            store._overlay[t_name] = w_stage0.clone()
            ref_map = {t_name: w_stage0.clone()}

            # Without reference_weights -> false failure
            rep_no_ref = gate.evaluate(streamer, cases, good_responder)
            self.assertFalse(rep_no_ref.passed)
            self.assertFalse(rep_no_ref.upload_allowed)

            # With Stage 0 reference_weights -> 0.0 drift & upload allowed
            rep_with_ref = gate.evaluate(streamer, cases, good_responder, reference_weights=ref_map)
            self.assertTrue(rep_with_ref.passed)
            self.assertTrue(rep_with_ref.upload_allowed)
            self.assertEqual(rep_with_ref.locality_audit.max_relative_weight_drift, 0.0)

            # Excessive Stage 1/2 drift on top of Stage 0 -> STILL blocked
            store._overlay[t_name] = w_stage0 + 0.50
            rep_excess = gate.evaluate(streamer, cases, good_responder, reference_weights=ref_map)
            self.assertFalse(rep_excess.passed)
            self.assertFalse(rep_excess.upload_allowed)
            self.assertGreater(rep_excess.locality_audit.max_relative_weight_drift, 0.12)

            # NaN, Inf, shape mismatch, dtype mismatch -> ALL strictly blocked
            for bad_tensor in (
                torch.where(torch.arange(64).reshape(8, 8) == 0, torch.tensor(float("nan")), w_stage0),
                torch.where(torch.arange(64).reshape(8, 8) == 0, torch.tensor(float("inf")), w_stage0),
                torch.ones((4, 8), dtype=torch.float32),
                w_stage0.to(dtype=torch.float16),
            ):
                store._overlay[t_name] = bad_tensor
                audit_bad = audit_weight_locality(
                    streamer,
                    profile,
                    thresholds,
                    reference_weights=ref_map,
                )
                self.assertFalse(audit_bad.finite_weights_ok)
                self.assertEqual(audit_bad.locality_score, 0.0)

            # End-to-end main.py orchestrator wiring: Stage 0 + Stage 2 -> upload_allowed=True
            dense_dir = root / "e2e_dense"
            _create_tiny_dense_model(dense_dir)
            ft_path = root / "e2e_ft.jsonl"
            _write_finetune_jsonl(ft_path)
            env_path = root / "e2e.env"
            env_path.write_text(
                f"HF_TOKEN=hf_test_dummy\n"
                f"BASE_MODEL_ID={dense_dir}\n"
                f"HF_PRETRAIN_REPO=\n"
                f"HF_FINETUNE_REPO={ft_path}\n"
                f"HF_OUTPUT_REPO=dummy/e2e-out\n"
                f"ARTIFACTS_DIR={root / 'artifacts'}\n"
                f"TEMP_STORAGE_DIR={root / 'scratch'}\n"
                f"ENABLE_LANGUAGE_PRUNING=true\n"
                f"OTHER_LANGUAGE_RETENTION=0.01\n"
                f"LANGUAGE_PRUNE_MAX_PPL_RATIO=10.0\n",
                encoding="utf-8",
            )
            res = run_avishkar_pipeline(
                env_file=env_path,
                dry_run=True,
                interactive=False,
                auto_approve_upload=False,
                synthetic_dev=False,
                execution_tier="cpu_layer_offload",
                display_profile=False,
                update_config=WeightUpdateConfig(mode="add", step_scale=0.65, max_relative_delta=0.06),
                target_solve_config=TargetValueSolveConfig(steps=4, batch_size=2, target_loss=0.2),
                language_pruning_config=LanguagePruningConfig(
                    enabled=True,
                    other_language_retention=0.01,
                    max_ppl_ratio=10.0,
                    force_layer_pruning=True,
                    other_sv_rel_threshold=0.01,
                ),
                custom_responder=lambda case: (
                    "<think>\nStep-by-step reasoning: "
                    + (" ".join(case.reasoning_hops) if case.reasoning_hops else "verify entity facts")
                    + ".\n</think>\n"
                    + "New Delhi is the capital of India and Paris is the requested city. "
                    + " ".join(case.expected_keywords)
                ),
            )
            self.assertIsNotNone(res.compile_report)
            self.assertIsNotNone(res.verification_report)
            assert res.compile_report is not None and res.verification_report is not None
            self.assertIsNotNone(res.compile_report.stage0)
            assert res.compile_report.stage0 is not None
            self.assertTrue(res.compile_report.stage0.executed)
            self.assertGreater(len(res.compile_report.stage0_reference_weights), 0)
            self.assertTrue(
                res.verification_report.passed,
                msg=f"Verification failed unexpectedly: {res.verification_report.failure_reasons}",
            )
            self.assertTrue(res.verification_report.upload_allowed)
            self.assertLessEqual(
                res.verification_report.locality_audit.max_relative_weight_drift,
                0.0601,
            )

    # ------------------------------------------------------------------
    # Defect #4: Unicode NFC + category word extraction preserves Hindi matras
    # ------------------------------------------------------------------
    def test_defect4_unicode_devanagari_matras_preserved_in_content_words(self) -> None:
        sentence = "द्विघात समीकरण x² - 5x + 6 = 0 के मूल 2 और 3 हैं। भारत की प्रमुख भाषा हिंदी है।"
        words = _content_words(sentence)
        for expected in ("द्विघात", "समीकरण", "भारत", "प्रमुख", "भाषा", "हिंदी"):
            self.assertIn(expected, words, msg=f"Missing {expected!r} in {words}")

        # NFD-decomposed Devanagari + Latin accents normalize cleanly via NFC
        nfd_sentence = unicodedata.normalize("NFD", sentence)
        self.assertEqual(_content_words(nfd_sentence), words)

        # English, Hinglish, ASCII punctuation boundaries, and leading orphan marks
        mixed = "Bhai, Python_script fast-chal rahi hai! Version=3.1, café. ंorphan"
        mixed_words = _content_words(mixed)
        for expected in ("bhai", "python", "script", "fast", "chal", "rahi", "hai", "version", "café", "orphan"):
            self.assertIn(expected, mixed_words)
        self.assertTrue(all(not w.startswith("ं") for w in mixed_words))

        # Downstream Hindi verification metrics operate on intact words
        cases = build_default_verification_cases(
            [
                {
                    "system": "",
                    "user": "भारत की प्रमुख भाषा क्या है?",
                    "Max_Thinking": "भारत की प्रमुख भाषा हिंदी है।",
                    "assistant": "भारत की प्रमुख भाषा हिंदी है।",
                }
            ],
            is_thinking_model=True,
        )
        self.assertGreater(len(cases), 0)
        self.assertIn("भारत", cases[0].expected_keywords)
        self.assertIn("हिंदी", cases[0].expected_keywords)
        self.assertLess(
            compute_parrot_ratio("द्विघात समीकरण हल करो", "समीकरण के मूल दो और तीन निकलते हैं।"),
            0.75,
        )
        self.assertGreater(
            compute_repetition_ratio("भारत प्रमुख भाषा हिंदी " * 6),
            0.45,
        )

    # ------------------------------------------------------------------
    # Defect #5: --json-summary emits 100% pure JSON to stdout (zero banner)
    # ------------------------------------------------------------------
    def test_defect5_json_summary_stdout_is_pure_json(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "tiny_dense"
            _create_tiny_dense_model(model_dir)
            ft_path = root / "ft.jsonl"
            _write_finetune_jsonl(ft_path)
            env_path = root / ".env"
            env_path.write_text(
                f"HF_TOKEN=hf_test_dummy\n"
                f"BASE_MODEL_ID={model_dir}\n"
                f"HF_PRETRAIN_REPO=\n"
                f"HF_FINETUNE_REPO={ft_path}\n"
                f"HF_OUTPUT_REPO=dummy/json-out\n"
                f"ARTIFACTS_DIR={root / 'artifacts'}\n"
                f"TEMP_STORAGE_DIR={root / 'scratch'}\n",
                encoding="utf-8",
            )

            # 1) --scan-only --json-summary
            proc_scan = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "main.py"),
                    "--env-file",
                    str(env_path),
                    "--scan-only",
                    "--json-summary",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc_scan.returncode,
                0,
                msg=f"scan-only failed:\nSTDOUT:\n{proc_scan.stdout}\nSTDERR:\n{proc_scan.stderr}",
            )
            self.assertNotIn("UNIVERSAL MODEL PROFILE REPORT", proc_scan.stdout)
            parsed_scan = json.loads(proc_scan.stdout)
            self.assertIsInstance(parsed_scan, dict)
            self.assertIn("profile_artifact_path", parsed_scan)
            self.assertIn("manifest", parsed_scan)

            # 2) --dry-run --no-interactive --synthetic-dev --json-summary
            proc_dry = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "main.py"),
                    "--env-file",
                    str(env_path),
                    "--dry-run",
                    "--no-interactive",
                    "--synthetic-dev",
                    "--json-summary",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc_dry.returncode,
                0,
                msg=f"dry-run failed:\nSTDOUT:\n{proc_dry.stdout}\nSTDERR:\n{proc_dry.stderr}",
            )
            self.assertNotIn("UNIVERSAL MODEL PROFILE REPORT", proc_dry.stdout)
            parsed_dry = json.loads(proc_dry.stdout)
            self.assertIsInstance(parsed_dry, dict)
            self.assertIn("compile_report", parsed_dry)
            self.assertIn("verification_report", parsed_dry)


    # ------------------------------------------------------------------
    # Live Kaggle Hotfix #1: HF/TRL {% generation %}...{% endgeneration %} tag
    # ------------------------------------------------------------------
    def test_hotfix1_smollm3_jinja2_generation_tag_and_span_lock(self) -> None:
        smollm3_template = (
            "{%- if messages[0]['role'] == 'system' -%}"
            "{%- set system_message = messages[0]['content'] -%}"
            "{%- set loop_messages = messages[1:] -%}"
            "{%- else -%}"
            "{%- set system_message = 'Today Date: ' + strftime_now('%d %b %Y') + '.' -%}"
            "{%- set loop_messages = messages -%}"
            "{%- endif -%}"
            "{{- '<|im_start|>system\n' + system_message + '<|im_end|>\n' -}}"
            "{%- for message in loop_messages -%}"
            "{%- if message['role'] == 'user' -%}"
            "{{- '<|im_start|>user\n' + message['content'] + '<|im_end|>\n' -}}"
            "{%- elif message['role'] == 'assistant' -%}"
            "{{- '<|im_start|>assistant\n' -}}"
            "{%- generation -%}"
            "{%- if enable_thinking and '<think>' not in message['content'] -%}"
            "{{- '<think>\n\n</think>\n' + message['content'] + '<|im_end|>\n' -}}"
            "{%- else -%}"
            "{{- message['content'] + '<|im_end|>\n' -}}"
            "{%- endif -%}"
            "{%- endgeneration -%}"
            "{%- else -%}"
            "{{ raise_exception('Unsupported role: ' + message['role']) }}"
            "{%- endif -%}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}"
            "{{- '<|im_start|>assistant\n' -}}"
            "{%- if enable_thinking -%}"
            "{% generation %}{{- '<think>\n' -}}{% endgeneration %}"
            "{%- endif -%}"
            "{%- endif -%}"
        )

        for is_thinking in (False, True):
            for sys_text in ("", "Always reply with Paris."):
                prof = _make_template_profile(
                    "chatml",
                    is_thinking=is_thinking,
                    jinja_tpl=smollm3_template,
                )
                eng = ChatTemplateEngine(prof, prefer_jinja2=True)
                res = eng.format_training_sample(
                    system=sys_text,
                    user="Reply with exact word: Paris",
                    max_thinking="The prompt asks for Paris, so output Paris.",
                    assistant="Paris",
                )
                self.assertEqual(res.renderer_backend, "jinja2")
                a0, a1 = res.assistant_span
                c0, c1 = res.context_span
                self.assertEqual(res.full_text[a0:a1], "Paris")
                first_paris = res.full_text.find("Paris")
                self.assertGreater(
                    a0,
                    first_paris,
                    msg=f"assistant_span locked onto prompt turn (thinking={is_thinking}, sys={sys_text!r})",
                )
                self.assertEqual(c0, 0)
                self.assertLessEqual(c1, a0)

                if is_thinking:
                    self.assertTrue(res.thinking_applied)
                    self.assertIsNotNone(res.thinking_span)
                    t0, t1 = res.thinking_span  # type: ignore[misc]
                    self.assertLessEqual(c1, t0)
                    self.assertLess(t0, t1)
                    self.assertLessEqual(t1, a0)
                    self.assertTrue(res.full_text[t0:t1].startswith("<think>"))
                    self.assertTrue(res.full_text[t0:t1].endswith("</think>"))
                else:
                    self.assertTrue(res.thinking_dropped)
                    self.assertIsNone(res.thinking_span)
                    self.assertNotIn("<think>", res.full_text)
                    self.assertGreaterEqual(a0, len(res.prompt_text))


if __name__ == "__main__":
    unittest.main()
