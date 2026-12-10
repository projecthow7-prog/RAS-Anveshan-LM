"""Production Reload & Generation Guarantee Tests (Dense Qwen2 + MoE Qwen2MoE/Mixtral).

Verifies the full real-activation production pipeline end-to-end:
  1. Real tiny Hugging Face Transformers models (1 Dense + 1 MoE)
  2. Real HFForwardBridge live scanner probe -> ModelProfile
  3. Real forward hidden states + real TargetValueSolver (K, V*) compilation
  4. Real base vs compiled perplexity measurement via VerificationGate
  5. Sharded safetensors export -> real `AutoModelForCausalLM.from_pretrained()` reload
  6. Real `model.generate()` producing valid finite tokens + measurable loss improvement
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from compiler.target_value_solver import TargetValueSolveConfig
from compiler.verification_gate import VerificationThresholds
from compiler.weight_compiler import WeightUpdateConfig
from main import run_avishkar_pipeline
from runtime.hf_forward_bridge import HFForwardBridge


def _build_tiny_moe_model(model_dir: Path) -> str:
    """Create a real tiny MoE CausalLM (Qwen2Moe preferred, Mixtral fallback)."""
    torch.manual_seed(2027)
    try:
        from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

        cfg = Qwen2MoeConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            max_position_embeddings=128,
        )
        Qwen2MoeForCausalLM(cfg).save_pretrained(str(model_dir), safe_serialization=True)
        return "qwen2_moe"
    except Exception:
        from transformers import MixtralConfig, MixtralForCausalLM

        cfg = MixtralConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=128,
        )
        MixtralForCausalLM(cfg).save_pretrained(str(model_dir), safe_serialization=True)
        return "mixtral"


class TestRealHFReloadAndGeneration(unittest.TestCase):
    """End-to-end real transformers compilation, reload, and generation tests."""

    def _assert_reloaded_model_valid_and_improved(
        self,
        export_dir: Path,
        base_ppl: float,
        compiled_ppl: float,
    ) -> None:
        # 1. Real AutoModelForCausalLM.from_pretrained() reload without shape/key errors
        reloaded = AutoModelForCausalLM.from_pretrained(
            str(export_dir),
            low_cpu_mem_usage=True,
            device_map=None,
        )
        reloaded.eval()

        # 2. All reloaded parameters must be strictly finite (zero NaN/Inf)
        for name, param in reloaded.named_parameters():
            self.assertTrue(
                bool(torch.isfinite(param).all().item()),
                msg=f"Reloaded parameter '{name}' contains NaN/Inf.",
            )

        # 3. Real model.generate() produces valid non-empty tokens & finite logits
        input_ids = torch.tensor([[5, 11, 22, 33, 44]], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            fwd = reloaded(input_ids=input_ids, use_cache=False)
            self.assertTrue(bool(torch.isfinite(fwd.logits).all().item()))
            gen_ids = reloaded.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=8,
                do_sample=False,
                use_cache=False,
                pad_token_id=0,
            )
        new_tokens = gen_ids[0, input_ids.shape[1] :].tolist()
        self.assertEqual(len(new_tokens), 8)
        vocab_size = int(reloaded.config.vocab_size)
        self.assertTrue(all(0 <= int(t) < vocab_size for t in new_tokens))

        # 4. Measurable perplexity improvement on compiled target sequence
        self.assertLess(
            compiled_ppl,
            base_ppl,
            msg=f"Expected compiled_ppl ({compiled_ppl:.4f}) < base_ppl ({base_ppl:.4f})",
        )

    def test_real_dense_qwen2_compile_export_reload_and_generate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "tiny_dense_qwen2"
            export_dir = root / "exported_dense_qwen2"

            torch.manual_seed(42)
            q_cfg = Qwen2Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
            )
            Qwen2ForCausalLM(q_cfg).save_pretrained(str(model_dir), safe_serialization=True)

            ft_file = root / "ft_dense.jsonl"
            ft_file.write_text(
                json.dumps(
                    {
                        "id": "idn-dense-01",
                        "mode": "Direct",
                        "system": "Be exact.",
                        "user": "Why does ice float on water?",
                        "Max_Thinking": "",
                        "assistant": "Ice floats because its crystalline lattice has lower density than liquid water.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            env_file = root / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "HF_TOKEN=hf_real_dense_test_token",
                        f"BASE_MODEL_ID={model_dir}",
                        "HF_PRETRAIN_REPO=",
                        f"HF_FINETUNE_REPO={ft_file}",
                        "HF_OUTPUT_REPO=avishkar/real-dense-qwen2",
                        f"ARTIFACTS_DIR={root / 'artifacts'}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Random-init tiny model emits arbitrary tokens, so relax lexical keyword floor
            # while keeping strict finite-weight, locality, and perplexity checks active.
            tiny_thresholds = VerificationThresholds(
                min_direct_score=0.0,
                min_paraphrased_score=0.0,
                min_multihop_score=0.0,
                min_locality_score=0.50,
                max_parrot_ratio=1.0,
                max_repetition_ratio=1.0,
                max_weight_drift_ratio=0.15,
            )

            res = run_avishkar_pipeline(
                env_file=env_file,
                environ={},
                dry_run=True,
                interactive=False,
                auto_approve_upload=True,
                synthetic_dev=False,
                export_dir=export_dir,
                shard_size_bytes_override=32000,  # Force multi-shard safetensors export
                verification_thresholds=tiny_thresholds,
                update_config=WeightUpdateConfig(mode="add", step_scale=0.5, max_relative_delta=0.10),
                target_solve_config=TargetValueSolveConfig(steps=6, lr=0.4),
                display_profile=False,
            )

            self.assertEqual(res.model_profile.conversation.probe_mode, "live_probe_verified")
            self.assertIsNotNone(res.compile_report)
            assert res.compile_report is not None
            self.assertTrue(res.compile_report.used_real_activations)
            self.assertEqual(res.compile_report.stage2.activation_mode, "real_hf_forward")
            self.assertGreater(len(res.compile_report.all_modified_tensors), 0)

            self.assertIsNotNone(res.verification_report)
            assert res.verification_report is not None
            self.assertTrue(res.verification_report.upload_allowed)
            self.assertIsNotNone(res.export_manifest)
            assert res.export_manifest is not None
            self.assertGreaterEqual(res.export_manifest.shard_count, 2)
            self.assertTrue((export_dir / "model.safetensors.index.json").is_file())

            loc = res.verification_report.locality_audit
            print(
                f"DENSE_RELOAD_OK: shards={res.export_manifest.shard_count} | "
                f"base_ppl={loc.base_perplexity:.2f} -> compiled_ppl={loc.compiled_perplexity:.2f}"
            )
            self._assert_reloaded_model_valid_and_improved(
                export_dir=export_dir,
                base_ppl=loc.base_perplexity,
                compiled_ppl=loc.compiled_perplexity,
            )

    def test_real_moe_compile_export_reload_and_generate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "tiny_moe"
            export_dir = root / "exported_moe"
            moe_family = _build_tiny_moe_model(model_dir)

            ft_file = root / "ft_moe.jsonl"
            ft_file.write_text(
                json.dumps(
                    {
                        "id": "idn-moe-01",
                        "mode": "Direct",
                        "system": "Be concise.",
                        "user": "How do superconductors levitate magnets?",
                        "Max_Thinking": "",
                        "assistant": "Superconductors expel magnetic flux via the Meissner effect.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            env_file = root / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "HF_TOKEN=hf_real_moe_test_token",
                        f"BASE_MODEL_ID={model_dir}",
                        "HF_PRETRAIN_REPO=",
                        f"HF_FINETUNE_REPO={ft_file}",
                        "HF_OUTPUT_REPO=avishkar/real-moe-v3",
                        f"ARTIFACTS_DIR={root / 'artifacts'}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            tiny_thresholds = VerificationThresholds(
                min_direct_score=0.0,
                min_paraphrased_score=0.0,
                min_multihop_score=0.0,
                min_locality_score=0.50,
                max_parrot_ratio=1.0,
                max_repetition_ratio=1.0,
                max_weight_drift_ratio=0.15,
            )

            res = run_avishkar_pipeline(
                env_file=env_file,
                environ={},
                dry_run=True,
                interactive=False,
                auto_approve_upload=True,
                synthetic_dev=False,
                export_dir=export_dir,
                shard_size_bytes_override=48000,  # Force multi-shard safetensors export
                verification_thresholds=tiny_thresholds,
                update_config=WeightUpdateConfig(mode="add", step_scale=0.5, max_relative_delta=0.10),
                target_solve_config=TargetValueSolveConfig(steps=6, lr=0.4),
                display_profile=False,
            )

            self.assertEqual(res.model_profile.conversation.probe_mode, "live_probe_verified")
            self.assertTrue(res.model_profile.topology.moe.is_moe)
            self.assertIsNotNone(res.compile_report)
            assert res.compile_report is not None
            self.assertTrue(res.compile_report.used_real_activations)
            self.assertGreater(len(res.compile_report.all_modified_tensors), 0)

            self.assertIsNotNone(res.verification_report)
            assert res.verification_report is not None
            self.assertTrue(res.verification_report.upload_allowed)
            self.assertTrue(res.verification_report.locality_audit.untouched_moe_experts_preserved)
            self.assertIsNotNone(res.export_manifest)
            assert res.export_manifest is not None
            self.assertGreaterEqual(res.export_manifest.shard_count, 2)

            loc = res.verification_report.locality_audit
            print(
                f"MOE_RELOAD_OK ({moe_family}): shards={res.export_manifest.shard_count} | "
                f"base_ppl={loc.base_perplexity:.2f} -> compiled_ppl={loc.compiled_perplexity:.2f}"
            )
            self._assert_reloaded_model_valid_and_improved(
                export_dir=export_dir,
                base_ppl=loc.base_perplexity,
                compiled_ppl=loc.compiled_perplexity,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
