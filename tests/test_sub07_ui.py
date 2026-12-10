"""Subsystem 7 Integration Test: CLITerminal + TelegramTerminal + InterfaceRouter."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from compiler.stage_pipeline import PipelineConfig, TwoStageCompilerPipeline
from compiler.verification_gate import AntiParrotVerificationGate, VerificationCase
from config.env_loader import load_config
from core.device_probe import probe_device
from core.env_detector import detect_environment
from io_hf.model_fetcher import build_model_manifest
from runtime.layer_streamer import LayerStreamer
from runtime.memory_pool import DoubleBufferPool
from scanner.model_scanner import scan_model
from ui.cli_terminal import CLITerminal, TerminalHooks
from ui.interface_router import InterfaceRouter, InterfaceRouterError
from ui.telegram_terminal import TelegramIncomingMessage, TelegramTerminal


def _create_mini_model_and_dataset(root: Path) -> tuple[Path, Path]:
    model_dir = root / "ui_test_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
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
                ),
                "added_tokens_decoder": {
                    "10": {"content": "<think>"},
                    "11": {"content": "</think>"},
                },
            }
        ),
        encoding="utf-8",
    )
    torch.manual_seed(77)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 16),
        "lm_head.weight": torch.randn(128, 16),
    }
    for li in range(4):
        tensors[f"model.layers.{li}.self_attn.q_proj.weight"] = torch.randn(16, 16)
        tensors[f"model.layers.{li}.mlp.down_proj.weight"] = torch.randn(16, 16)
    save_file(tensors, str(model_dir / "model.safetensors"))

    ft_file = root / "finetune.jsonl"
    ft_file.write_text(
        json.dumps(
            {
                "id": "idn-000701",
                "mode": "Max_Thinking",
                "system": "Be exact.",
                "user": "Why do stars twinkle?",
                "Max_Thinking": "Atmospheric turbulence refracts incoming starlight randomly.",
                "assistant": "Stars twinkle because Earth's turbulent atmosphere refracts their light.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return model_dir, ft_file


class TestSubsystem07Integration(unittest.TestCase):
    """Verify dual interface routing, security lock, and end-to-end terminal commands."""

    def test_local_cli_end_to_end_compile_verify_upload_and_rollback(self) -> None:
        raw_hf = "hf_secret_cli_999111222"
        raw_tg = "888777:SECRET_TG_TOKEN_ABC"

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir, ft_file = _create_mini_model_and_dataset(Path(tmpdir))
            cfg = load_config(
                env_file=".env.example",
                environ={
                    "HF_TOKEN": raw_hf,
                    "BASE_MODEL_ID": str(model_dir),
                    "HF_FINETUNE_REPO": str(ft_file),
                    "HF_OUTPUT_REPO": "org/star-compiled-v3",
                    "TELEGRAM_BOT_TOKEN": raw_tg,
                    "TELEGRAM_ADMIN_ID": "445566",
                },
            )
            dev = probe_device(config=cfg)
            env = detect_environment(
                config=cfg,
                environ={},
                loaded_modules=(),
                is_tty=True,
                dockerenv_exists=False,
            )
            manifest = build_model_manifest(model_dir, source="org/star-base")
            profile = scan_model(manifest)
            pool = DoubleBufferPool(dev, slot_capacity_bytes=8 * 1024 * 1024, enforce_budget=True)

            upload_called = {"count": 0}
            cases = [
                VerificationCase(
                    case_id="star-direct",
                    category="direct",
                    prompt="Why do stars twinkle?",
                    expected_keywords=("turbulent", "atmosphere", "refracts"),
                ),
                VerificationCase(
                    case_id="star-mh",
                    category="multihop",
                    prompt="Connect atmospheric layers to apparent stellar scintillation.",
                    expected_keywords=("atmosphere", "refracts"),
                    reasoning_hops=("turbulence", "starlight"),
                ),
            ]

            with LayerStreamer(manifest, profile, pool) as streamer:
                pipe = TwoStageCompilerPipeline(cfg, profile, streamer, PipelineConfig())
                compile_report = pipe.run()
                gate = AntiParrotVerificationGate(profile)

                def responder(prompt_or_case: object) -> str:
                    _ = prompt_or_case
                    return (
                        "<think>Atmospheric turbulence continuously refracts incoming starlight.</think>\n"
                        "Earth's turbulent atmosphere refracts starlight, causing stars to twinkle."
                    )

                hooks = TerminalHooks(
                    config=cfg,
                    device_profile=dev,
                    env_profile=env,
                    model_profile=profile,
                    compile_report=compile_report,
                    test_prompt_fn=responder,
                    verify_fn=lambda: gate.evaluate(streamer, cases, responder),
                    rollback_fn=pipe.rollback_all,
                    upload_fn=lambda: (
                        upload_called.__setitem__("count", upload_called["count"] + 1)
                        or {"repo_id": cfg.hf_output_repo, "url": "https://huggingface.co/org/star-compiled-v3"}
                    ),
                )

                cli_in = io.StringIO(
                    "help\n"
                    "status\n"
                    "profile\n"
                    "approve_upload\n"
                    "test Why do stars twinkle?\n"
                    "verify\n"
                    "approve_upload\n"
                    "progress\n"
                    "rollback\n"
                    "exit\n"
                )
                cli_out = io.StringIO()
                router = InterfaceRouter(
                    hooks=hooks,
                    cli_input=cli_in,
                    cli_output=cli_out,
                    prefer_rich=False,
                )
                self.assertIsInstance(router.build_terminal(), CLITerminal)
                router.push_progress("compile", 2, 2, "Two-stage compilation finished")

                launch_res = router.launch(max_cli_turns=15)
                transcript = cli_out.getvalue()

                self.assertTrue(launch_res["launched"])
                self.assertEqual(launch_res["interface"], "cli")
                self.assertEqual(launch_res["turns_executed"], 10)
                self.assertEqual(upload_called["count"], 1)
                self.assertIn("UPLOAD BLOCKED", transcript)
                self.assertIn("AVISHKAR-CORE v3 — UNIVERSAL MODEL PROFILE REPORT", transcript)
                self.assertIn("VerifyGate=PASS", transcript)
                self.assertIn("Upload COMPLETE -> repo=org/star-compiled-v3", transcript)
                self.assertIn("Rollback complete:", transcript)
                # Ensure zero raw credential leakage anywhere in terminal output
                self.assertNotIn(raw_hf, transcript)
                self.assertNotIn(raw_tg, transcript)
                self.assertEqual(streamer.store.dirty_tensor_names, ())
                self.assertEqual(pool.stats.current_resident_bytes, 0)

    def test_colab_telegram_admin_lock_and_live_control_flow(self) -> None:
        raw_tg = "555444:COLAB_BOT_SECRET_XYZ"

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir, ft_file = _create_mini_model_and_dataset(Path(tmpdir))
            cfg = load_config(
                env_file=".env.example",
                environ={
                    "BASE_MODEL_ID": str(model_dir),
                    "HF_FINETUNE_REPO": str(ft_file),
                    "HF_OUTPUT_REPO": "org/colab-out",
                    "TELEGRAM_BOT_TOKEN": raw_tg,
                    "TELEGRAM_ADMIN_ID": "900100",
                    "FORCE_INTERFACE": "cli",  # Must still be forced to Telegram on Colab
                },
            )
            dev = probe_device(config=cfg)
            env_colab = detect_environment(
                config=cfg,
                environ={"COLAB_GPU": "1", "COLAB_RELEASE_TAG": "2026.12"},
                loaded_modules=("google.colab",),
                is_tty=True,
                dockerenv_exists=True,
            )
            manifest = build_model_manifest(model_dir, source="org/colab-base")
            profile = scan_model(manifest)
            pool = DoubleBufferPool(dev, slot_capacity_bytes=8 * 1024 * 1024, enforce_budget=True)

            cases = [
                VerificationCase(
                    case_id="c1",
                    category="direct",
                    prompt="Why do stars twinkle?",
                    expected_keywords=("atmosphere", "refracts"),
                )
            ]

            with LayerStreamer(manifest, profile, pool) as streamer:
                pipe = TwoStageCompilerPipeline(cfg, profile, streamer, PipelineConfig())
                compile_report = pipe.run()
                gate = AntiParrotVerificationGate(profile)
                uploaded_flag = {"done": False}

                hooks = TerminalHooks(
                    config=cfg,
                    device_profile=dev,
                    env_profile=env_colab,
                    model_profile=profile,
                    compile_report=compile_report,
                    test_prompt_fn=lambda q: f"<think>Turbulence refracts light.</think>\nAtmosphere refracts light for: {q}",
                    verify_fn=lambda: gate.evaluate(
                        streamer,
                        cases,
                        lambda _: "<think>Turbulence refracts light.</think>\nEarth's atmosphere refracts starlight.",
                    ),
                    rollback_fn=pipe.rollback_all,
                    upload_fn=lambda: (
                        uploaded_flag.__setitem__("done", True)
                        or {"repo_id": cfg.hf_output_repo, "url": "https://huggingface.co/org/colab-out"}
                    ),
                )

                outbound: list[tuple[int, str]] = []
                router = InterfaceRouter(
                    hooks=hooks,
                    telegram_sender=lambda cid, txt: outbound.append((cid, txt)),
                )
                plan = router.plan()
                self.assertEqual(plan.selected_interface, "telegram")
                self.assertTrue(plan.interface_ready)

                terminal = router.build_terminal()
                self.assertIsInstance(terminal, TelegramTerminal)
                assert isinstance(terminal, TelegramTerminal)

                router.push_progress("stage2", 1, 1, "Fine-compile ready for admin review")

                # Unauthorized user attempts to trigger rollback & upload via raw Bot API updates
                r_bad1 = terminal.handle_raw_update(
                    {
                        "update_id": 10,
                        "message": {
                            "from": {"id": 111222, "username": "intruder"},
                            "chat": {"id": 111222},
                            "text": "/rollback",
                        },
                    }
                )
                assert r_bad1 is not None and r_bad1.authorized is False
                self.assertGreater(len(streamer.store.dirty_tensor_names), 0)

                r_bad2 = terminal.handle_message(
                    TelegramIncomingMessage(update_id=11, user_id=111222, chat_id=111222, text="/approve_upload")
                )
                self.assertFalse(r_bad2.authorized)
                self.assertFalse(uploaded_flag["done"])

                # Authorized admin inspects profile, verifies, approves upload, then exits
                r_prof = terminal.handle_message(
                    TelegramIncomingMessage(update_id=12, user_id=900100, chat_id=900100, text="/profile")
                )
                self.assertTrue(r_prof.authorized)
                self.assertIn("Avishkar-Core v3 | Model Profile", r_prof.reply_text)

                r_ver = terminal.handle_message(
                    TelegramIncomingMessage(update_id=13, user_id=900100, chat_id=900100, text="/verify")
                )
                self.assertTrue(r_ver.authorized)
                self.assertIn("VerifyGate=PASS", r_ver.reply_text)

                r_up = terminal.handle_message(
                    TelegramIncomingMessage(update_id=14, user_id=900100, chat_id=900100, text="/approve_upload")
                )
                self.assertTrue(r_up.authorized)
                self.assertTrue(uploaded_flag["done"])
                self.assertIn("Upload COMPLETE", r_up.reply_text)

                r_stop = terminal.handle_message(
                    TelegramIncomingMessage(update_id=15, user_id=900100, chat_id=900100, text="/exit")
                )
                self.assertTrue(r_stop.should_stop)

                self.assertEqual(terminal.stats.unauthorized_attempts, 2)
                self.assertEqual(terminal.stats.authorized_commands, 4)
                all_sent_text = "\n".join(txt for _, txt in outbound)
                self.assertNotIn(raw_tg, all_sent_text)

    def test_headless_kaggle_without_telegram_credentials_blocks_cleanly(self) -> None:
        cfg = load_config(env_file=".env.example", environ={})
        dev = probe_device(config=cfg)
        env_kaggle = detect_environment(
            config=cfg,
            environ={"KAGGLE_KERNEL_RUN_TYPE": "Interactive"},
            loaded_modules=(),
            is_tty=False,
            dockerenv_exists=True,
        )
        hooks = TerminalHooks(config=cfg, device_profile=dev, env_profile=env_kaggle)
        router = InterfaceRouter(hooks=hooks)
        plan = router.plan()
        self.assertEqual(plan.selected_interface, "telegram")
        self.assertFalse(plan.interface_ready)
        with self.assertRaises(InterfaceRouterError):
            router.build_terminal()


if __name__ == "__main__":
    unittest.main(verbosity=2)
