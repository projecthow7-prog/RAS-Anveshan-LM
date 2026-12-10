"""Subsystem 2 Integration Test: HF Auth + Model Fetcher + Dataset Streamer."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import struct
import tempfile
import unittest

from config.env_loader import load_config
from io_hf.dataset_streamer import (
    DatasetStreamError,
    DatasetStreamStats,
    stream_finetune_dataset,
    stream_pretrain_dataset,
)
from io_hf.hf_auth import validate_repo_id, verify_hf_auth
from io_hf.model_fetcher import (
    ModelFetchError,
    fetch_model,
    read_safetensors_header,
)


def _write_safetensors_shard(path: Path, tensors: dict[str, list[int]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    offset = 0
    for name, shape in tensors.items():
        numel = 1
        for dim in shape:
            numel *= dim
        raw = b"\x00" * (numel * 2)
        header[name] = {
            "dtype": "F16",
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(payload)


class _HealthyMockHFApi:
    def __init__(self, expected_token: str) -> None:
        self._expected_token = expected_token

    def whoami(self, token: str) -> dict[str, object]:
        if token != self._expected_token:
            raise RuntimeError(f"401 Unauthorized for token {token}")
        return {
            "name": "avishkar_builder",
            "type": "user",
            "auth": {
                "accessToken": {
                    "role": "read",
                    "fineGrained": {
                        "global": [],
                        "scoped": [{"permissions": ["repo.write"]}],
                    },
                }
            },
        }


class _FailingLeakMockHFApi:
    def whoami(self, token: str) -> dict[str, object]:
        raise RuntimeError(f"Rejected credential Bearer {token} on upstream")


class TestSubsystem02Integration(unittest.TestCase):
    """End-to-end integration tests across all Subsystem 2 modules."""

    def test_end_to_end_auth_sharded_fetch_and_two_stage_streams(self) -> None:
        raw_token = "hf_live_sub02_secret_99887766"

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pre_dir = root / "pretrain_corpus"
            pre_dir.mkdir()
            with gzip.open(pre_dir / "part1.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": "p-01", "text": "Sparse MoE routing overview."}) + "\n")
                fh.write(json.dumps({"id": "p-02", "text": ""}) + "\n")
            (pre_dir / "part2.txt").write_text("Layer streaming prevents OOM.\n", encoding="utf-8")

            ft_path = root / "finetune_exact.jsonl"
            ft_records = [
                {
                    "id": "idn-000001",
                    "mode": "Max_Thinking",
                    "system": "Be concise and rigorous.",
                    "user": "Compare dense and MoE forward cost.",
                    "Max_Thinking": "MoE activates only Top-K experts per token, reducing FLOPs.",
                    "assistant": "MoE lowers per-token FLOPs by routing each token to Top-K experts.",
                },
                {
                    "id": "idn-000002",
                    "mode": "Standard",
                    "system": "",
                    "user": "What is mmap?",
                    "Max_Thinking": "",
                    "assistant": "Memory-mapped file I/O maps disk pages directly into virtual memory.",
                },
            ]
            ft_path.write_text(
                "\n".join(json.dumps(r) for r in ft_records) + "\n",
                encoding="utf-8",
            )

            env_file = root / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        f"HF_TOKEN={raw_token}",
                        "BASE_MODEL_ID=org/hybrid-moe-7b",
                        f"HF_PRETRAIN_REPO={pre_dir}",
                        f"HF_FINETUNE_REPO={ft_path}",
                        "HF_OUTPUT_REPO=org/hybrid-moe-7b-compiled",
                        f"CACHE_DIR={root / 'cache'}",
                        f"ARTIFACTS_DIR={root / 'artifacts'}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            cfg = load_config(env_file=env_file, environ={})
            auth_status = verify_hf_auth(
                cfg,
                allow_network=True,
                api_client=_HealthyMockHFApi(raw_token),
            )
            self.assertTrue(auth_status.authenticated)
            self.assertEqual(auth_status.username, "avishkar_builder")
            self.assertTrue(auth_status.can_write_hint)

            captured_dl: dict[str, object] = {}

            def mock_sharded_download(**kwargs: object) -> str:
                captured_dl.update(kwargs)
                dest = Path(str(kwargs["local_dir"]))
                (dest / "config.json").write_text(
                    json.dumps({"model_type": "mixtral", "num_local_experts": 8}),
                    encoding="utf-8",
                )
                (dest / "tokenizer_config.json").write_text(
                    json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
                    encoding="utf-8",
                )
                _write_safetensors_shard(
                    dest / "model-00001-of-00002.safetensors",
                    {"model.embed_tokens.weight": [16, 8]},
                )
                _write_safetensors_shard(
                    dest / "model-00002-of-00002.safetensors",
                    {
                        "model.layers.0.block_sparse_moe.gate.weight": [8, 8],
                        "lm_head.weight": [16, 8],
                    },
                )
                index_payload = {
                    "metadata": {"total_size": 1024},
                    "weight_map": {
                        "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                        "model.layers.0.block_sparse_moe.gate.weight": "model-00002-of-00002.safetensors",
                        "lm_head.weight": "model-00002-of-00002.safetensors",
                    },
                }
                (dest / "model.safetensors.index.json").write_text(
                    json.dumps(index_payload),
                    encoding="utf-8",
                )
                return str(dest)

            manifest = fetch_model(
                cfg,
                downloader=mock_sharded_download,
                file_lister=lambda _: [
                    "config.json",
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                    "model.safetensors.index.json",
                    "pytorch_model.bin",
                ],
            )
            self.assertIn("*.bin", captured_dl["ignore_patterns"])
            self.assertTrue(manifest.uses_safetensors)
            self.assertEqual(manifest.shard_count, 2)
            self.assertEqual(manifest.tensor_count, 3)
            self.assertEqual(
                manifest.tensor_to_shard["model.layers.0.block_sparse_moe.gate.weight"],
                "model-00002-of-00002.safetensors",
            )

            pre_stats = DatasetStreamStats(stage="pretrain", source="")
            pre_items = list(stream_pretrain_dataset(cfg, stats=pre_stats))
            self.assertEqual(len(pre_items), 2)
            self.assertFalse(pre_stats.auto_skipped)
            self.assertEqual(pre_stats.records_skipped, 1)

            ft_stats = DatasetStreamStats(stage="finetune", source="")
            ft_items = list(stream_finetune_dataset(cfg, stats=ft_stats))
            self.assertEqual(len(ft_items), 2)
            self.assertEqual(ft_items[0].to_schema_dict(), ft_records[0])
            self.assertEqual(ft_items[1].to_schema_dict(), ft_records[1])

            summary_payload = {
                "auth": auth_status.to_dict(),
                "manifest": manifest.to_dict(),
                "pretrain_stream": pre_stats.to_dict(),
                "finetune_stream": ft_stats.to_dict(),
            }
            serialized = json.dumps(summary_payload, indent=2)
            self.assertNotIn(raw_token, serialized)

    def test_metadata_only_fetch_and_stage1_auto_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = load_config(
                env_file=".env.example",
                environ={
                    "BASE_MODEL_ID": "org/thinking-model-3b",
                    "HF_PRETRAIN_REPO": "",
                    "CACHE_DIR": str(root / "cache"),
                },
            )
            dl_args: dict[str, object] = {}

            def mock_meta_dl(**kwargs: object) -> str:
                dl_args.update(kwargs)
                dest = Path(str(kwargs["local_dir"]))
                (dest / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
                (dest / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"model.layers.0.mlp.gate_proj.weight": "s1.safetensors"}}),
                    encoding="utf-8",
                )
                return str(dest)

            manifest = fetch_model(cfg, metadata_only=True, downloader=mock_meta_dl)
            self.assertTrue(manifest.metadata_only)
            self.assertIn("config.json", dl_args["allow_patterns"])
            self.assertEqual(manifest.weight_files, ())
            self.assertEqual(manifest.tensor_count, 1)
            self.assertEqual(manifest.shard_count, 1)

            skip_stats = DatasetStreamStats(stage="pretrain", source="")
            rows = list(stream_pretrain_dataset(cfg, stats=skip_stats))
            self.assertEqual(rows, [])
            self.assertTrue(skip_stats.auto_skipped)

    def test_error_sanitization_and_corrupt_guards(self) -> None:
        secret = "hf_sensitive_token_leak_check_777"
        cfg = load_config(env_file=".env.example", environ={"HF_TOKEN": secret})
        failed = verify_hf_auth(cfg, allow_network=True, api_client=_FailingLeakMockHFApi())
        self.assertFalse(failed.authenticated)
        self.assertIsNotNone(failed.error)
        self.assertNotIn(secret, failed.error or "")

        with self.assertRaises(ValueError):
            validate_repo_id("org/bad/repo/path")

        with self.assertRaises(DatasetStreamError):
            list(stream_finetune_dataset(cfg))

        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt = Path(tmpdir) / "broken.safetensors"
            corrupt.write_bytes(b"\xff\x00\x00")
            with self.assertRaises(ModelFetchError):
                read_safetensors_header(corrupt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
