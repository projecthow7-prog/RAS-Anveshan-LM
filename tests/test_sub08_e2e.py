"""Subsystem 8 Integration Test + Full 8-Subsystem End-to-End Verification."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from compiler.verification_gate import VerificationCase
from config.env_loader import load_config
from io_hf.model_fetcher import build_model_manifest
from io_hf.model_uploader import (
    ModelUploadError,
    UploadGateBlockedError,
    export_verified_model,
    upload_verified_export,
)
from main import run_avishkar_pipeline
from runtime.layer_streamer import SafeTensorMmapStore


class _FlakyResumableHFClient:
    """Simulates a real HF Hub client with a one-time failure mid-upload."""

    def __init__(self, fail_on_call_number: int | None = None, token_echo: str = "") -> None:
        self.created_repos: list[dict[str, object]] = []
        self.uploaded_paths: list[str] = []
        self._fail_on = fail_on_call_number
        self._call_count = 0
        self._token_echo = token_echo

    def whoami(self, token: str) -> dict[str, object]:
        return {
            "name": "avishkar_ci",
            "type": "user",
            "auth": {"accessToken": {"role": "write"}},
        }

    def create_repo(self, **kwargs: object) -> None:
        self.created_repos.append(dict(kwargs))

    def upload_file(self, **kwargs: object) -> None:
        self._call_count += 1
        rel = str(kwargs["path_in_repo"])
        if self._fail_on is not None and self._call_count == self._fail_on:
            raise RuntimeError(
                f"503 Upstream timeout while uploading {rel} with token {self._token_echo}"
            )
        self.uploaded_paths.append(rel)


def _create_thinking_moe_fixture(root: Path) -> tuple[Path, Path, Path]:
    model_dir = root / "e2e_thinking_moe"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "num_hidden_layers": 4,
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
                "eos_token": "<|im_end|>",
                "chat_template": (
                    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
                ),
                "added_tokens_decoder": {
                    "10": {"content": "<think>"},
                    "11": {"content": "</think>"},
                },
            }
        ),
        encoding="utf-8",
    )

    torch.manual_seed(2026)
    gate = torch.full((6, 16), -4.0, dtype=torch.float32)
    gate[1, :] = 4.0
    gate[4, :] = 3.5

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 16),
        "lm_head.weight": torch.randn(128, 16),
    }
    for li in range(4):
        tensors[f"model.layers.{li}.self_attn.q_proj.weight"] = torch.randn(16, 16)
        tensors[f"model.layers.{li}.mlp.gate.weight"] = gate.clone()
        tensors[f"model.layers.{li}.mlp.shared_experts.down_proj.weight"] = torch.randn(16, 16)
        for eid in range(6):
            tensors[f"model.layers.{li}.mlp.experts.{eid}.down_proj.weight"] = torch.randn(16, 16)
    save_file(tensors, str(model_dir / "model.safetensors"))

    pre_file = root / "pretrain.jsonl"
    pre_file.write_text(
        json.dumps({"id": "pre-1", "text": "Photovoltaic cells convert photons into electric current via p-n junctions."})
        + "\n",
        encoding="utf-8",
    )

    ft_file = root / "finetune.jsonl"
    ft_file.write_text(
        json.dumps(
            {
                "id": "idn-000801",
                "mode": "Max_Thinking",
                "system": "Be exact and structured.",
                "user": "How do solar panels generate electricity?",
                "Max_Thinking": "Incoming photons excite silicon electrons across the p-n junction bandgap creating electric potential.",
                "assistant": "Solar panels use the photovoltaic effect where photons excite electrons across a silicon p-n junction.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return model_dir, pre_file, ft_file


def _create_nonthinking_dense_fixture(root: Path) -> tuple[Path, Path]:
    model_dir = root / "e2e_nonthink_dense"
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
    torch.manual_seed(3030)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 16),
        "lm_head.weight": torch.randn(128, 16),
    }
    for li in range(4):
        tensors[f"model.layers.{li}.self_attn.q_proj.weight"] = torch.randn(16, 16)
        tensors[f"model.layers.{li}.mlp.down_proj.weight"] = torch.randn(16, 16)
    save_file(tensors, str(model_dir / "model.safetensors"))

    ft_file = root / "finetune_nt.jsonl"
    ft_file.write_text(
        json.dumps(
            {
                "id": "idn-000802",
                "mode": "Max_Thinking",
                "system": "Answer directly.",
                "user": "Verify synthetic streamed layers.",
                "Max_Thinking": "PRIVATE_CHAIN_NEVER_EMIT_ON_NONTHINK",
                "assistant": "Synthetic dev verification across streamed layers.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return model_dir, ft_file


class TestSubsystem08EndToEnd(unittest.TestCase):
    """Full 8-subsystem integration, resumable upload, and CLI dry-run tests."""

    def test_full_thinking_moe_e2e_sharded_export_bit_preservation_and_resumable_upload(self) -> None:
        raw_secret = "hf_e2e_resumable_secret_445566"

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir, pre_file, ft_file = _create_thinking_moe_fixture(root)
            export_dir = root / "verified_export"
            env_file = root / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        f"HF_TOKEN={raw_secret}",
                        f"BASE_MODEL_ID={model_dir}",
                        f"HF_PRETRAIN_REPO={pre_file}",
                        f"HF_FINETUNE_REPO={ft_file}",
                        "HF_OUTPUT_REPO=avishkar/e2e-thinking-moe-v3",
                        "HF_OUTPUT_PRIVATE=true",
                        f"ARTIFACTS_DIR={root / 'artifacts'}",
                        f"CACHE_DIR={root / 'cache'}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Run full 8-subsystem pipeline in explicit synthetic_dev mode for dummy fixture
            result = run_avishkar_pipeline(
                env_file=env_file,
                environ={},
                dry_run=True,
                interactive=False,
                auto_approve_upload=True,
                synthetic_dev=True,
                export_dir=export_dir,
                shard_size_bytes_override=16000,
                allow_network_auth=False,
                custom_responder=lambda _c: (
                    "<think>Incoming photons excite silicon electrons across the p-n junction bandgap.</think>\n"
                    "Solar panels use the photovoltaic effect where photons excite electrons across a silicon junction."
                ),
                display_profile=False,
            )

            self.assertTrue(result.profile_artifact_path.is_file())
            self.assertIsNotNone(result.compile_report)
            assert result.compile_report is not None
            self.assertTrue(result.compile_report.stage1.executed)
            self.assertTrue(result.compile_report.stage2.executed)
            self.assertEqual(result.compile_report.final_resident_bytes, 0)

            self.assertIsNotNone(result.verification_report)
            assert result.verification_report is not None
            self.assertTrue(
                result.verification_report.upload_allowed,
                msg=f"Gate failures: {result.verification_report.failure_reasons}",
            )

            self.assertIsNotNone(result.export_manifest)
            assert result.export_manifest is not None
            self.assertGreaterEqual(result.export_manifest.shard_count, 2)
            self.assertIsNotNone(result.export_manifest.index_file)
            self.assertTrue((export_dir / "README.md").is_file())
            self.assertTrue((export_dir / "config.json").is_file())
            self.assertTrue((export_dir / "tokenizer_config.json").is_file())
            self.assertTrue((export_dir / "artifacts" / "model_profile.json").is_file())
            self.assertTrue((export_dir / "verification_report.json").is_file())

            readme_content = (export_dir / "README.md").read_text(encoding="utf-8")
            self.assertNotIn(raw_secret, readme_content)
            self.assertIn("Anti-Parrot Multi-Hop Verification Gate", readme_content)

            # Bit-level reload audit: verify modified tensors changed & untouched MoE experts stayed bit-identical
            base_manifest = build_model_manifest(model_dir)
            exported_manifest = build_model_manifest(export_dir)
            self.assertEqual(exported_manifest.tensor_count, base_manifest.tensor_count)

            modified_set = set(result.compile_report.all_modified_tensors)
            self.assertGreater(len(modified_set), 0)

            with SafeTensorMmapStore(base_manifest) as base_store, SafeTensorMmapStore(
                exported_manifest
            ) as exp_store:
                unchanged_checked = 0
                changed_checked = 0
                for name in base_store.list_tensors():
                    b_t, _ = base_store.read_tensor(name)
                    e_t, _ = exp_store.read_tensor(name)
                    is_equal = bool(torch.equal(b_t, e_t))
                    if name in modified_set:
                        self.assertFalse(is_equal, msg=f"Modified tensor '{name}' was not persisted in export.")
                        changed_checked += 1
                    else:
                        self.assertTrue(is_equal, msg=f"Untouched tensor '{name}' drifted in export.")
                        unchanged_checked += 1
                self.assertGreater(changed_checked, 0)
                self.assertGreater(unchanged_checked, 0)

            # Resumable upload test: fail on 3rd file, confirm token sanitization + checkpoint resume
            cfg = load_config(env_file=env_file, environ={})
            flaky_api = _FlakyResumableHFClient(fail_on_call_number=3, token_echo=raw_secret)
            with self.assertRaises(ModelUploadError) as ctx:
                upload_verified_export(
                    config=cfg,
                    export_manifest=result.export_manifest,
                    verification_report=result.verification_report,
                    api_client=flaky_api,
                )
            self.assertNotIn(raw_secret, str(ctx.exception))
            self.assertEqual(len(flaky_api.uploaded_paths), 2)
            self.assertTrue((export_dir / ".avishkar_upload_state.json").is_file())

            # Resume upload -> first 2 files MUST be skipped cleanly, remaining uploaded
            resumed_res = upload_verified_export(
                config=cfg,
                export_manifest=result.export_manifest,
                verification_report=result.verification_report,
                api_client=flaky_api,
            )
            self.assertTrue(resumed_res.resumed)
            self.assertEqual(resumed_res.files_skipped_resumed, 2)
            self.assertEqual(
                resumed_res.files_uploaded + resumed_res.files_skipped_resumed,
                resumed_res.total_files,
            )
            self.assertEqual(len(flaky_api.uploaded_paths), resumed_res.total_files)

    def test_failed_verification_gate_strictly_blocks_export_and_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir, ft_file = _create_nonthinking_dense_fixture(root)
            export_dir = root / "should_not_exist"
            env_file = root / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "HF_TOKEN=hf_block_test_123456",
                        f"BASE_MODEL_ID={model_dir}",
                        "HF_PRETRAIN_REPO=",
                        f"HF_FINETUNE_REPO={ft_file}",
                        "HF_OUTPUT_REPO=avishkar/blocked-repo",
                        f"ARTIFACTS_DIR={root / 'artifacts'}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Parroting responder MUST fail gate -> no export, no upload even with auto_approve_upload=True
            res = run_avishkar_pipeline(
                env_file=env_file,
                environ={},
                dry_run=True,
                interactive=False,
                auto_approve_upload=True,
                synthetic_dev=True,
                export_dir=export_dir,
                custom_responder=lambda case: case.prompt,
                display_profile=False,
            )

            self.assertIsNotNone(res.verification_report)
            assert res.verification_report is not None
            self.assertFalse(res.verification_report.passed)
            self.assertFalse(res.verification_report.upload_allowed)
            self.assertIsNone(res.export_manifest)
            self.assertIsNone(res.upload_result)
            self.assertFalse(export_dir.exists())

            # Direct call to export_verified_model with failing report raises UploadGateBlockedError
            manifest = build_model_manifest(model_dir)
            with SafeTensorMmapStore(manifest) as store:
                with self.assertRaises(UploadGateBlockedError):
                    export_verified_model(store, res.model_profile, res.verification_report, export_dir)

    def test_cli_entrypoint_end_to_end_dry_run_nonthinking_dense(self) -> None:
        secret_hf = "hf_cli_subprocess_secret_889900"

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir, ft_file = _create_nonthinking_dense_fixture(root)
            export_dir = root / "cli_dry_export"
            env_file = root / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        f"HF_TOKEN={secret_hf}",
                        f"BASE_MODEL_ID={model_dir}",
                        "HF_PRETRAIN_REPO=",
                        f"HF_FINETUNE_REPO={ft_file}",
                        "HF_OUTPUT_REPO=avishkar/cli-dryrun-v3",
                        "HF_OUTPUT_PRIVATE=true",
                        f"ARTIFACTS_DIR={root / 'artifacts'}",
                        f"CACHE_DIR={root / 'cache'}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    "main.py",
                    "--env-file",
                    str(env_file),
                    "--dry-run",
                    "--no-interactive",
                    "--auto-approve-upload",
                    "--synthetic-dev",
                    "--export-dir",
                    str(export_dir),
                    "--json-summary",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
            self.assertNotIn(secret_hf, proc.stdout)
            self.assertNotIn(secret_hf, proc.stderr)

            # Extract JSON summary payload from stdout (appears after screen profile report)
            json_start = proc.stdout.find("{")
            self.assertGreaterEqual(json_start, 0, msg=f"No JSON found in stdout:\n{proc.stdout}")
            summary = json.loads(proc.stdout[json_start:])

            self.assertFalse(summary["is_thinking_model"])
            self.assertEqual(summary["topology_kind"], "dense")
            self.assertTrue(summary["compile_report"]["stage1"]["skipped"])
            self.assertTrue(summary["compile_report"]["stage2"]["executed"])
            self.assertEqual(summary["compile_report"]["stage2"]["thinking_records_dropped"], 1)
            self.assertEqual(summary["compile_report"]["stage2"]["thinking_records_kept"], 0)
            self.assertTrue(summary["verification_report"]["passed"])
            self.assertTrue(summary["verification_report"]["upload_allowed"])
            self.assertTrue(summary["upload_result"]["dry_run"])
            self.assertEqual(summary["upload_result"]["repo_id"], "avishkar/cli-dryrun-v3")
            self.assertTrue((export_dir / "README.md").is_file())
            self.assertTrue((export_dir / "artifacts" / "model_profile.json").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
