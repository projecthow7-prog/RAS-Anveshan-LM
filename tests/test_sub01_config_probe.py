"""Subsystem 1 Integration Test: Config Loader + Device Probe + Environment Detector."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from config.env_loader import ConfigValidationError, load_config
from core.device_probe import (
    BackendUnavailableError,
    RawHardwareSnapshot,
    probe_device,
    resolve_device_profile,
)
from core.env_detector import detect_environment


class TestSubsystem01Integration(unittest.TestCase):
    """Verify end-to-end interaction across all Subsystem 1 modules."""

    def test_live_bootstrap_pipeline_and_artifact_serialization(self) -> None:
        secret_hf = "hf_integration_secret_123456789"
        secret_tg = "999888777:AAH_SECRET_TELEGRAM_TOKEN"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            env_file = tmp_path / ".env"
            artifacts_dir = tmp_path / "artifacts"
            env_file.write_text(
                "\n".join(
                    [
                        f"HF_TOKEN={secret_hf}",
                        "BASE_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct",
                        "HF_PRETRAIN_REPO=",
                        "HF_FINETUNE_REPO=org/finetune-sample",
                        "HF_OUTPUT_REPO=org/avishkar-out",
                        "HF_OUTPUT_PRIVATE=true",
                        f"TELEGRAM_BOT_TOKEN={secret_tg}",
                        "TELEGRAM_ADMIN_ID=55443322",
                        "MAX_VRAM_GB=4.0",
                        "MAX_RAM_GB=2.5",
                        "SHARD_SIZE_GB=2.0",
                        "FORCE_INTERFACE=auto",
                        "COMPUTE_BACKEND=auto",
                        "NATIVE_ACCEL=auto",
                        "ENABLE_TRITON=auto",
                        f"ARTIFACTS_DIR={artifacts_dir}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            cfg = load_config(env_file=env_file, environ={})
            dev = probe_device(config=cfg)
            env = detect_environment(config=cfg)

            self.assertEqual(cfg.base_model_id, "Qwen/Qwen2.5-0.5B-Instruct")
            self.assertFalse(cfg.has_pretrain_stage)
            self.assertTrue(cfg.has_finetune_stage)
            self.assertTrue(cfg.has_telegram_config)
            self.assertLessEqual(dev.effective_ram_gb, 2.5)
            self.assertGreaterEqual(dev.double_buffer_slot_gb, 0.25)

            cfg.validate_for_stage("fetch")
            cfg.validate_for_stage("compile")
            cfg.validate_for_stage("upload")
            cfg.validate_for_stage("telegram")

            payload = {
                "config": cfg.to_safe_dict(),
                "device": dev.to_dict(),
                "environment": env.to_dict(),
            }
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            out_file = artifacts_dir / "sub01_probe_snapshot.json"
            raw_json = json.dumps(payload, indent=2)
            out_file.write_text(raw_json, encoding="utf-8")

            # Verify zero plaintext secret leakage in serialized output
            self.assertNotIn(secret_hf, raw_json)
            self.assertNotIn(secret_tg, raw_json)
            self.assertIn("***", payload["config"]["hf_token"])
            self.assertIn("***", payload["config"]["telegram_bot_token"])

            reloaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(reloaded["device"]["backend"], dev.backend)
            self.assertEqual(reloaded["environment"]["selected_interface"], env.selected_interface)

    def test_colab_cuda_triton_and_vram_cap_policy(self) -> None:
        cfg = load_config(
            env_file=".env.example",
            environ={
                "TELEGRAM_BOT_TOKEN": "123456:COLAB_BOT_TOKEN",
                "TELEGRAM_ADMIN_ID": "101010",
                "MAX_VRAM_GB": "12.0",
                "MAX_RAM_GB": "16.0",
                "FORCE_INTERFACE": "auto",
                "COMPUTE_BACKEND": "auto",
                "ENABLE_TRITON": "auto",
            },
        )
        snap = RawHardwareSnapshot(
            os_name="linux",
            os_release="6.1",
            arch="x86_64",
            python_version="3.11.10",
            cpu_cores=8,
            total_ram_gb=51.0,
            available_ram_gb=40.0,
            is_termux=False,
            torch_installed=True,
            torch_version="2.5.1",
            cuda_available=True,
            is_rocm=False,
            mps_available=False,
            triton_installed=True,
            triton_version="3.1.0",
            safetensors_installed=True,
            tokenizers_installed=True,
            rust_native_ext_installed=False,
            gpu_name="Tesla T4",
            gpu_count=1,
            total_vram_gb=15.0,
            free_vram_gb=14.5,
            bf16_supported=False,
        )

        dev = resolve_device_profile(snap, config=cfg)
        env = detect_environment(
            config=cfg,
            environ={"COLAB_GPU": "1"},
            loaded_modules=("google.colab",),
            is_tty=True,
            dockerenv_exists=True,
        )

        self.assertEqual(dev.backend, "cuda")
        self.assertTrue(dev.triton_enabled)
        self.assertEqual(dev.recommended_dtype, "float16")
        self.assertEqual(dev.effective_vram_gb, 12.0)
        self.assertEqual(dev.effective_ram_gb, 16.0)
        # 80% of 12GB split into 2 double-buffer slots = 4.8GB per slot
        self.assertAlmostEqual(dev.double_buffer_slot_gb, 4.8, places=2)
        self.assertEqual(env.host_type, "colab")
        self.assertEqual(env.selected_interface, "telegram")
        self.assertTrue(env.interface_ready)

    def test_termux_safe_control_mode_and_force_cli(self) -> None:
        cfg = load_config(
            env_file=".env.example",
            environ={
                "FORCE_INTERFACE": "cli",
                "COMPUTE_BACKEND": "cuda",
                "NATIVE_ACCEL": "rust",
            },
        )
        snap = RawHardwareSnapshot(
            os_name="linux",
            os_release="5.15-android",
            arch="aarch64",
            python_version="3.12.4",
            cpu_cores=8,
            total_ram_gb=8.0,
            available_ram_gb=3.5,
            is_termux=True,
            torch_installed=False,
            torch_version=None,
            cuda_available=False,
            is_rocm=False,
            mps_available=False,
            triton_installed=False,
            triton_version=None,
            safetensors_installed=False,
            tokenizers_installed=False,
            rust_native_ext_installed=False,
            gpu_name=None,
            gpu_count=0,
            total_vram_gb=0.0,
            free_vram_gb=0.0,
            bf16_supported=False,
        )

        # Non-strict mode degrades gracefully to control + python fallback with warnings
        dev = resolve_device_profile(snap, config=cfg, strict=False)
        env = detect_environment(
            config=cfg,
            environ={
                "TERMUX_VERSION": "0.118.1",
                "PREFIX": "/data/data/com.termux/files/usr",
            },
            loaded_modules=(),
            is_tty=True,
            dockerenv_exists=False,
        )

        self.assertEqual(dev.backend, "control")
        self.assertFalse(dev.can_compile_weights)
        self.assertEqual(dev.native_io_engine, "python")
        self.assertGreaterEqual(len(dev.warnings), 2)
        self.assertEqual(env.host_type, "termux")
        self.assertEqual(env.selected_interface, "cli")
        self.assertTrue(env.interface_ready)

        # Strict mode refuses unavailable CUDA backend
        with self.assertRaises(BackendUnavailableError):
            resolve_device_profile(snap, config=cfg, strict=True)

    def test_missing_stage_requirements_blocked_cleanly(self) -> None:
        cfg = load_config(env_file=".env.example", environ={})
        with self.assertRaises(ConfigValidationError):
            cfg.validate_for_stage("compile")
        with self.assertRaises(ConfigValidationError):
            cfg.validate_for_stage("upload")
        with self.assertRaises(ConfigValidationError):
            cfg.validate_for_stage("telegram")


if __name__ == "__main__":
    unittest.main(verbosity=2)
