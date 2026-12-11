"""Regression tests for Avishkar-Core v3 upgrades:

1. Smart Temp/Scratch Storage Resolver (Notebook non-tmpfs auto-scan, VPS manual
   validation, HF_HOME/HF_HUB_CACHE & model download routing).
2. Stage 0: Two-Tier Protected Language Pruning (Tokenizer/Head 0.01 dampening
   without vocab_size change + Internal Layer orthogonal null-space 99% pruning
   + per-layer Protected Probe PPL auto-rollback + strict Stage 0 -> 1 -> 2 order).
3. Thinking Mode `max_new_tokens` bug fix (96 for Non-Thinking, >= 512 + gentle
   `repetition_penalty` for Thinking models).
"""

from __future__ import annotations

from collections import namedtuple
from dataclasses import replace as dc_replace
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from compiler.language_pruner import (
    LanguagePruningConfig,
    ProtectedLanguagePruner,
    classify_tokenizer_vocab,
    compute_orthogonal_pruning_update,
)
from compiler.stage_pipeline import PipelineConfig, TwoStageCompilerPipeline
from config.env_loader import ConfigValidationError, load_config
from core.device_probe import probe_device
from core.env_detector import detect_environment
from core.storage_resolver import (
    StorageResolverError,
    parse_proc_mounts,
    resolve_temp_storage,
)
from io_hf.model_fetcher import build_model_manifest, fetch_model
from main import (
    _build_real_hf_responder,
    resolve_generation_params,
    run_avishkar_pipeline,
)
from runtime.hf_forward_bridge import HFForwardBridge
from runtime.layer_streamer import LayerStreamer
from runtime.memory_pool import DoubleBufferPool
from scanner.model_scanner import scan_model

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


class _MultiScriptMockTokenizer:
    """Multi-script tokenizer with Hindi, English, Hinglish, Code, Special, Byte, and CJK/Arabic/Cyrillic."""

    def __init__(self) -> None:
        self.id_to_tok: dict[int, str] = {
            0: "<|endoftext|>",
            1: "<|im_start|>",
            2: "<|im_end|>",
            3: "<think>",
            4: "</think>",
            5: "<0xE0>",
            6: "\ufffd",
            7: "hello",
            8: "world",
            9: "def",
            10: "return",
            11: "==",
            12: "भारत",
            13: "हिंदी",
            14: "नमस्ते",
            15: "bhai",
            16: "karo",
            17: "α",
            18: "₹",
            19: "x²",
            # Non-target scripts (must be dampened to 0.01)
            20: "人工智能",
            21: "自然言語",
            22: "인공지능",
            23: "привет",
            24: "مرحبا",
            25: "สวัสดี",
            26: "東京",
            27: "Москва",
            28: "العربية",
            29: "한국어",
        }
        for i in range(30, 64):
            self.id_to_tok[i] = f"tok{i}"
        self.tok_to_id = {v: k for k, v in self.id_to_tok.items()}
        self.all_special_ids = [0, 1, 2]
        self.eos_token_id = 0
        self.eos_token = "<|endoftext|>"

    def get_vocab(self) -> dict[str, int]:
        return dict(self.tok_to_id)

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self.id_to_tok.get(int(i), "") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        out: list[int] = [1] if add_special_tokens else []
        is_other = any(ord(c) >= 0x0400 and not (0x0900 <= ord(c) <= 0x097F) for c in text)
        out.extend([20, 21, 22, 23, 24, 25, 26, 27] if is_other else [7, 8, 9, 10, 12, 13, 15, 16])
        return out[:14]


class _SpyBridge:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def apply_overlay_weights(self, store) -> int:
        return 0

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        do_sample: bool = False,
        strip_eos: bool = True,
        repetition_penalty: float | None = None,
    ) -> tuple[str, tuple[int, ...]]:
        self.calls.append(
            {
                "max_new_tokens": max_new_tokens,
                "repetition_penalty": repetition_penalty,
                "do_sample": do_sample,
            }
        )
        return "<think>step</think>ok", (1, 2)


class _DummyStreamer:
    store = None


class TestV3Upgrades(unittest.TestCase):
    def test_storage_resolver_notebook_rejects_tmpfs_and_vps_manual_wiring(self) -> None:
        old_env = {k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE")}
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(os.path.realpath(td))
                d_ktemp = root / "kaggle_temp"
                d_tmp = root / "tmp_ram"
                d_content = root / "content"
                d_kwork = root / "kaggle_working"
                for d in (d_ktemp, d_tmp, d_content, d_kwork):
                    d.mkdir()

                mounts_text = (
                    f"/dev/sda1 / ext4 rw 0 0\n"
                    f"tmpfs {d_tmp} tmpfs rw 0 0\n"
                    f"/dev/nvme0n1 {d_ktemp} ext4 rw 0 0\n"
                    f"/dev/nvme0n2 {d_content} ext4 rw 0 0\n"
                    f"/dev/nvme0n3 {d_kwork} xfs rw 0 0\n"
                )
                self.assertTrue(parse_proc_mounts(proc_mounts_text=mounts_text)[str(d_tmp)].is_ram_disk)

                fake_usage = {
                    d_tmp: DiskUsage(500 * 1024**3, 0, 500 * 1024**3),
                    d_ktemp: DiskUsage(120 * 1024**3, 20 * 1024**3, 100 * 1024**3),
                    d_content: DiskUsage(200 * 1024**3, 40 * 1024**3, 160 * 1024**3),
                    d_kwork: DiskUsage(50 * 1024**3, 10 * 1024**3, 40 * 1024**3),
                }
                nb_prof = detect_environment(
                    environ={"KAGGLE_KERNEL_RUN_TYPE": "Interactive"},
                    loaded_modules=(),
                    is_tty=False,
                    dockerenv_exists=True,
                )
                resolved = resolve_temp_storage(
                    temp_storage_dir="auto",
                    env_profile=nb_prof,
                    proc_mounts_text=mounts_text,
                    notebook_candidates=[d_ktemp, d_tmp, d_content, d_kwork],
                    disk_usage_fn=lambda p: fake_usage[p],
                    create_dirs=True,
                )
                self.assertEqual(resolved.mode, "notebook_auto")
                self.assertEqual(resolved.base_dir, d_content)
                self.assertFalse(resolved.is_ram_disk)

                # Verify model_fetcher routes download + HF_HUB_CACHE to resolved storage
                cfg = load_config(".env.example", environ={"BASE_MODEL_ID": "org/v3-test-model"})
                captured: dict[str, object] = {}

                def _fake_dl(**kwargs):
                    captured.update(kwargs)
                    ld = Path(kwargs["local_dir"])
                    ld.mkdir(parents=True, exist_ok=True)
                    (ld / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
                    return str(ld)

                manifest = fetch_model(
                    cfg,
                    downloader=_fake_dl,
                    file_lister=lambda _r: ["config.json"],
                    storage=resolved,
                )
                self.assertEqual(
                    manifest.local_dir,
                    (resolved.model_download_dir / "org__v3-test-model").resolve(),
                )
                self.assertEqual(captured.get("cache_dir"), str(resolved.hf_hub_cache.resolve()))
                self.assertEqual(os.environ.get("HF_HOME"), str(resolved.hf_home))

                # VPS invalid manual path raises StorageResolverError
                bad_file = root / "not_a_dir"
                bad_file.write_text("x", encoding="utf-8")
                with self.assertRaises(StorageResolverError):
                    resolve_temp_storage(
                        temp_storage_dir=str(bad_file),
                        proc_mounts_text=mounts_text,
                    )

                # Invalid env values rejected cleanly
                with self.assertRaises(ConfigValidationError):
                    load_config(".env.example", environ={"OTHER_LANGUAGE_RETENTION": "1.5"})
        finally:
            for key, prev in old_env.items():
                if prev is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prev

    def test_stage0_language_pruning_vocab_nullspace_rollback_and_pipeline_order(self) -> None:
        torch.manual_seed(11)
        # 1. Exact null-space math check
        w = torch.randn(24, 32, dtype=torch.float32)
        x_prot = torch.zeros(12, 32, dtype=torch.float32)
        x_prot[:, :8] = torch.randn(12, 8)
        x_other_orth = torch.zeros(12, 32, dtype=torch.float32)
        x_other_orth[:, 16:24] = torch.randn(12, 8)
        x_other = x_other_orth.clone()
        x_other[:, :8] = torch.randn(12, 8)

        w_new, r_p, r_o, leak = compute_orthogonal_pruning_update(
            weight=w,
            protected_activations=x_prot,
            other_activations=x_other,
            retention=0.01,
        )
        self.assertEqual(r_p, 8)
        self.assertEqual(r_o, 8)
        self.assertLess(leak, 1e-5)
        self.assertLess(float(torch.max(torch.abs((w_new - w) @ x_prot.T)).item()), 1e-5)
        orth_rel = float(torch.linalg.norm((w_new @ x_other_orth.T) - 0.01 * (w @ x_other_orth.T)).item()) / float(
            torch.linalg.norm(w @ x_other_orth.T).item()
        )
        self.assertLess(orth_rel, 1e-5)

        # 2. Full Stage 0 -> Stage 1 -> Stage 2 pipeline order + per-layer PPL auto-rollback
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "qwen_s0_e2e"
            cfg = Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                tie_word_embeddings=False,
            )
            Qwen2ForCausalLM(cfg).save_pretrained(str(model_dir), safe_serialization=True)

            ft_path = root / "ft.jsonl"
            ft_path.write_text(
                json.dumps(
                    {
                        "id": "s0-01",
                        "mode": "non_thinking",
                        "system": "Be concise.",
                        "user": "भारत क्या है?",
                        "Max_Thinking": "",
                        "assistant": "भारत एक देश है।",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            env_map = {
                "BASE_MODEL_ID": str(model_dir),
                "HF_PRETRAIN_REPO": "",
                "HF_FINETUNE_REPO": str(ft_path),
                "COMPUTE_BACKEND": "cpu",
                "ENABLE_LANGUAGE_PRUNING": "true",
                "OTHER_LANGUAGE_RETENTION": "0.01",
            }
            av_cfg = load_config(".env.example", environ=env_map)
            dev_prof = probe_device(config=av_cfg, environ=env_map)
            manifest = build_model_manifest(model_dir, source="qwen-s0-e2e", is_local_source=True)

            with HFForwardBridge(model_dir, device_profile=dev_prof, execution_tier="cpu_resident") as bridge:
                bridge.tokenizer = _MultiScriptMockTokenizer()
                cls = classify_tokenizer_vocab(
                    bridge.tokenizer,
                    vocab_size=64,
                    protected_languages=("hi", "en", "hinglish", "code"),
                )
                self.assertEqual(len(cls.prunable_ids), 10)

                profile = scan_model(manifest, hf_bridge=bridge)
                pool = DoubleBufferPool(dev_prof, enforce_budget=True)
                with LayerStreamer(manifest, profile, pool) as streamer:
                    orig_embed, _ = streamer.store.read_tensor("model.embed_tokens.weight")
                    orig_l1_down, _ = streamer.store.read_tensor("model.layers.1.mlp.down_proj.weight")

                    pipeline = TwoStageCompilerPipeline(
                        config=av_cfg,
                        profile=profile,
                        streamer=streamer,
                        pipeline_config=PipelineConfig(
                            language_pruning_config=LanguagePruningConfig(
                                enabled=True,
                                protected_languages=("hi", "en", "hinglish", "code"),
                                other_language_retention=0.01,
                                max_ppl_ratio=1.05,
                            ),
                        ),
                        hf_bridge=bridge,
                    )

                    order_log: list[str] = []
                    orig_s0 = pipeline.run_stage0_language_pruning
                    orig_s1 = pipeline.run_stage1_precompile
                    orig_s2 = pipeline.run_stage2_finecompile

                    def _wrap_s0(*a, **kw):
                        order_log.append("stage0")
                        return orig_s0(*a, **kw)

                    def _wrap_s1(*a, **kw):
                        order_log.append("stage1")
                        return orig_s1(*a, **kw)

                    def _wrap_s2(*a, **kw):
                        order_log.append("stage2")
                        return orig_s2(*a, **kw)

                    pipeline.run_stage0_language_pruning = _wrap_s0  # type: ignore[method-assign]
                    pipeline.run_stage1_precompile = _wrap_s1  # type: ignore[method-assign]
                    pipeline.run_stage2_finecompile = _wrap_s2  # type: ignore[method-assign]

                    # Force layer 1 PPL spike during Stage 0 to verify per-layer auto-rollback
                    report = pipeline.run(
                        stage0_perplexity_override_fn=lambda tag: 150.0 if tag == 1 else 10.0
                    )
                    self.assertEqual(order_log, ["stage0", "stage1", "stage2"])
                    self.assertIsNotNone(report.stage0)
                    assert report.stage0 is not None
                    self.assertTrue(report.stage0.executed)
                    self.assertIn(0, report.stage0.layers_pruned)
                    self.assertIn(1, report.stage0.layers_rolled_back)
                    self.assertTrue(report.stage1.skipped)
                    self.assertTrue(report.stage2.executed)

                    new_embed, _ = streamer.store.read_tensor("model.embed_tokens.weight")
                    self.assertEqual(tuple(new_embed.shape), (64, 32))
                    self.assertTrue(torch.allclose(new_embed[:20], orig_embed[:20], atol=1e-6))
                    self.assertTrue(torch.allclose(new_embed[20:30], orig_embed[20:30] * 0.01, atol=1e-6))

    def test_thinking_mode_max_new_tokens_and_main_temp_storage_wiring(self) -> None:
        old_env = {k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE")}
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(os.path.realpath(td))
                model_dir = root / "scan_model"
                model_dir.mkdir()
                (model_dir / "config.json").write_text(
                    json.dumps(
                        {
                            "architectures": ["Qwen2ForCausalLM"],
                            "model_type": "qwen2",
                            "num_hidden_layers": 2,
                            "hidden_size": 32,
                            "vocab_size": 64,
                        }
                    ),
                    encoding="utf-8",
                )
                manual_scratch = root / "custom_scratch"
                env_map = {
                    "BASE_MODEL_ID": str(model_dir),
                    "TEMP_STORAGE_DIR": str(manual_scratch),
                    "ARTIFACTS_DIR": str(root / "artifacts"),
                    "COMPUTE_BACKEND": "cpu",
                }
                result = run_avishkar_pipeline(
                    env_file=".env.example",
                    environ=env_map,
                    scan_only=True,
                    interactive=False,
                    display_profile=False,
                )
                self.assertIsNotNone(result.temp_storage)
                assert result.temp_storage is not None
                self.assertEqual(result.temp_storage.root_dir, manual_scratch)
                self.assertEqual(os.environ.get("HF_HUB_CACHE"), str(manual_scratch / "hf_home" / "hub"))

                av_cfg = load_config(".env.example", environ={})
                nt_profile = dc_replace(
                    result.model_profile,
                    thinking=dc_replace(result.model_profile.thinking, is_thinking_model=False),
                )
                th_profile = dc_replace(
                    result.model_profile,
                    thinking=dc_replace(
                        result.model_profile.thinking,
                        is_thinking_model=True,
                        open_tag="<think>",
                        close_tag="</think>",
                    ),
                )
                self.assertEqual(resolve_generation_params(nt_profile, av_cfg), (96, None))
                th_max, th_pen = resolve_generation_params(th_profile, av_cfg)
                self.assertGreaterEqual(th_max, 512)
                self.assertAlmostEqual(th_pen or 0.0, 1.08)

                spy = _SpyBridge()
                responder = _build_real_hf_responder(
                    spy,  # type: ignore[arg-type]
                    _DummyStreamer(),  # type: ignore[arg-type]
                    th_profile,
                    max_new_tokens=th_max,
                    repetition_penalty=th_pen,
                )
                responder("Explain step by step.")
                self.assertEqual(spy.calls[0]["max_new_tokens"], th_max)
                self.assertAlmostEqual(float(spy.calls[0]["repetition_penalty"]), 1.08)
        finally:
            for key, prev in old_env.items():
                if prev is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prev


if __name__ == "__main__":
    unittest.main()
