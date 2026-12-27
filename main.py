"""Avishkar-Core v3.2 — Master Orchestrator Entrypoint.

Connects all 8 Subsystems cleanly for Billion-to-Trillion models & Unlimited Datasets:
  1. Config (.env) + Hardware-Aware Device & Environment Probe + Smart Non-TMPFS Scratch Storage Resolver
  2. HF Auth + Model Fetcher (Temp-Routed) + Constant-RAM Dataset Streamer (Zero Hard Data Limits)
  3. Micro-Plugin Adapter Registry + Universal Model Scanner -> artifacts/model_profile.json
  4. Exact-Schema Dataset & Identity-Clean ChatTemplate Compiler (Thinking/Non-Thinking Switch, Zero Truncation)
  5. Zero-Leak Layer-by-Layer Streamer + Tiered VRAM/Multi-GPU/Meta-NVMe HFForwardBridge (Auto-Dtype + SDPA)
  6. Stage 0 Protected Language Pruner + Suffix-Autograd/Grad-Checkpointed & Router-Aligned MEMIT Compiler
     + Stage-Chained Trust-Region + Atomic Macro-Batch Checkpointing/Resume + O(k) Reservoir Eval Gate
  7. Dual Control Interface (Local CLI vs Admin-Locked Telegram Bot Terminal)
  8. Verification-Gated Identity-Clean Sharded Safetensors Exporter & Resumable HF Auto-Uploader
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Callable, Mapping, Sequence, TextIO

from compiler.language_pruner import LanguagePruningConfig
from compiler.stage_pipeline import (
    PipelineConfig,
    TwoStageCompilationReport,
    TwoStageCompilerPipeline,
)
from compiler.target_value_solver import TargetValueSolveConfig
from compiler.template_engine import (
    DEFAULT_NEUTRAL_SYSTEM_PROMPT,
    ChatTemplateEngine,
    sanitize_chat_template_vendor_identity,
)
from compiler.verification_gate import (
    AntiParrotVerificationGate,
    VerificationCase,
    VerificationReport,
    VerificationThresholds,
    build_default_verification_cases,
)
from compiler.weight_compiler import WeightUpdateConfig
from config.env_loader import AvishkarConfig, VALID_MODEL_DTYPES, load_config
from core.device_probe import DeviceProfile, probe_device
from core.env_detector import EnvironmentProfile, detect_environment
from core.storage_resolver import ResolvedStorage, resolve_temp_storage
from io_hf.dataset_streamer import stream_finetune_dataset
from io_hf.hf_auth import HFAuthStatus, verify_hf_auth
from io_hf.model_fetcher import ModelManifest, fetch_model
from io_hf.model_uploader import (
    ExportManifest,
    UploadResult,
    export_verified_model,
    upload_verified_export,
)
from runtime.checkpoint_manager import CheckpointManager, resolve_checkpoint_dir
from runtime.hf_forward_bridge import HFForwardBridge, VALID_EXECUTION_TIERS
from runtime.layer_streamer import LayerStreamer
from runtime.memory_pool import DoubleBufferPool
from scanner.model_scanner import ModelProfile, scan_model
from scanner.profile_reporter import save_and_report_profile
from ui.cli_terminal import TerminalHooks
from ui.interface_router import InterfaceRouter

NON_THINKING_MAX_NEW_TOKENS = 96
MIN_THINKING_MAX_NEW_TOKENS = 512


def sanitize_vendor_identity_text(text: str) -> str:
    """Scrub hardcoded base-model vendor identity defaults from rendered prompts."""
    return sanitize_chat_template_vendor_identity(text) or text


def resolve_generation_params(
    profile: ModelProfile,
    config: AvishkarConfig,
    non_thinking_max_new_tokens: int = NON_THINKING_MAX_NEW_TOKENS,
    thinking_max_new_tokens_override: int | None = None,
    thinking_repetition_penalty_override: float | None = None,
) -> tuple[int, float | None]:
    """Select safe generation budget: 96 for Non-Thinking, >=512 + penalty for Thinking models."""
    if profile.thinking.is_thinking_model:
        raw_budget = (
            int(thinking_max_new_tokens_override)
            if thinking_max_new_tokens_override is not None
            else int(getattr(config, "thinking_max_new_tokens", MIN_THINKING_MAX_NEW_TOKENS))
        )
        max_new = max(MIN_THINKING_MAX_NEW_TOKENS, raw_budget)
        raw_penalty = (
            float(thinking_repetition_penalty_override)
            if thinking_repetition_penalty_override is not None
            else float(getattr(config, "thinking_repetition_penalty", 1.08))
        )
        rep_penalty = raw_penalty if raw_penalty > 1.0 else None
        return max_new, rep_penalty

    return max(1, int(non_thinking_max_new_tokens)), None


@dataclass
class OrchestratorRunResult:
    """Complete auditable result of one end-to-end Avishkar-Core v3.2 run."""

    config_safe: dict[str, Any]
    device_profile: DeviceProfile
    env_profile: EnvironmentProfile
    auth_status: HFAuthStatus
    manifest: ModelManifest
    model_profile: ModelProfile
    profile_artifact_path: Path
    execution_tier: str = "none"
    temp_storage: ResolvedStorage | None = None
    checkpoint_dir: Path | None = None
    compile_report: TwoStageCompilationReport | None = None
    verification_report: VerificationReport | None = None
    export_manifest: ExportManifest | None = None
    upload_result: UploadResult | None = None
    interface_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config_safe,
            "device": self.device_profile.to_dict(),
            "environment": self.env_profile.to_dict(),
            "temp_storage": self.temp_storage.to_dict() if self.temp_storage else None,
            "checkpoint_dir": str(self.checkpoint_dir) if self.checkpoint_dir else None,
            "auth": self.auth_status.to_dict(),
            "manifest": self.manifest.to_dict(),
            "profile_artifact_path": str(self.profile_artifact_path),
            "execution_tier": self.execution_tier,
            "is_thinking_model": self.model_profile.thinking.is_thinking_model,
            "topology_kind": self.model_profile.topology.topology_kind,
            "compile_report": self.compile_report.to_dict() if self.compile_report else None,
            "verification_report": (
                self.verification_report.to_dict() if self.verification_report else None
            ),
            "export_manifest": self.export_manifest.to_dict() if self.export_manifest else None,
            "upload_result": self.upload_result.to_dict() if self.upload_result else None,
            "interface_result": self.interface_result,
        }


def _evenly_spaced_subset(items: Sequence[Any], max_count: int) -> list[Any]:
    if len(items) <= max_count:
        return list(items)
    if max_count <= 1:
        return [items[0]]
    step = (len(items) - 1) / float(max_count - 1)
    indices = sorted({int(round(i * step)) for i in range(max_count)})
    return [items[idx] for idx in indices]


def _reservoir_sample_finetune_records(
    config: AvishkarConfig,
    max_finetune_records: int | None = None,
    reservoir_size: int = 16,
    seed: int = 42,
) -> tuple[list[Any], int]:
    """O(k) RAM deterministic Algorithm-R reservoir sampling over arbitrary-length streams."""
    rng = random.Random(seed)
    reservoir: list[Any] = []
    seen = 0
    if not config.has_finetune_stage:
        return reservoir, 0

    for rec in stream_finetune_dataset(config, max_records=max_finetune_records):
        seen += 1
        if len(reservoir) < reservoir_size:
            reservoir.append(rec)
        else:
            j = rng.randrange(seen)
            if j < reservoir_size:
                reservoir[j] = rec
    return reservoir, seen


def _collect_eval_records_and_cases(
    config: AvishkarConfig,
    is_thinking_model: bool = True,
    max_finetune_records: int | None = None,
    max_probe_samples: int = 4,
    max_ppl_samples: int = 16,
) -> tuple[list[VerificationCase], list[Any]]:
    """Sample O(k) records via Reservoir Sampling across an arbitrary-length Stage 2 stream."""
    k_cap = max(max_ppl_samples, max_probe_samples)
    reservoir, _ = _reservoir_sample_finetune_records(
        config=config,
        max_finetune_records=max_finetune_records,
        reservoir_size=k_cap,
    )

    ppl_records = _evenly_spaced_subset(reservoir, max_ppl_samples)
    probe_records = _evenly_spaced_subset(reservoir, max_probe_samples)
    raw_rows = [r.to_schema_dict() for r in probe_records]

    cases = build_default_verification_cases(
        raw_rows,
        max_cases_per_category=max_probe_samples,
        is_thinking_model=is_thinking_model,
    )
    if not cases:
        cases = [
            VerificationCase(
                case_id="sanity-direct-01",
                category="direct",
                prompt="Summarize the model compilation status.",
                expected_keywords=("compiled", "weights", "verified"),
            )
        ]
    return cases, ppl_records


def _build_real_hf_responder(
    bridge: HFForwardBridge,
    streamer: LayerStreamer,
    profile: ModelProfile,
    max_new_tokens: int = NON_THINKING_MAX_NEW_TOKENS,
    repetition_penalty: float | None = None,
) -> Callable[[str | VerificationCase], str]:
    """Real responder that applies compiled overlay weights and runs `model.generate()`."""
    template_engine = ChatTemplateEngine(profile)

    def _respond(prompt_or_case: str | VerificationCase) -> str:
        prompt_text = (
            prompt_or_case.prompt
            if isinstance(prompt_or_case, VerificationCase)
            else str(prompt_or_case)
        )
        raw_system = (
            prompt_or_case.system if isinstance(prompt_or_case, VerificationCase) else ""
        )
        effective_system = (
            raw_system.strip()
            if raw_system and raw_system.strip()
            else DEFAULT_NEUTRAL_SYSTEM_PROMPT
        )
        formatted = template_engine.format_inference_prompt(
            user=prompt_text,
            system=effective_system,
        )
        formatted = sanitize_vendor_identity_text(formatted)
        bridge.apply_overlay_weights(streamer.store)
        generated_text, _ = bridge.generate_text(
            prompt=formatted,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            strip_eos=True,
            repetition_penalty=repetition_penalty,
        )
        return generated_text

    return _respond


def _build_synthetic_dev_responder(
    streamer: LayerStreamer,
    profile: ModelProfile,
) -> Callable[[str | VerificationCase], str]:
    """Explicit `--synthetic-dev` responder (no HF model forward pass)."""
    template_engine = ChatTemplateEngine(profile)

    def _respond(prompt_or_case: str | VerificationCase) -> str:
        prompt_text = (
            prompt_or_case.prompt
            if isinstance(prompt_or_case, VerificationCase)
            else str(prompt_or_case)
        )
        system_text = (
            prompt_or_case.system if isinstance(prompt_or_case, VerificationCase) else ""
        )
        formatted = template_engine.format_inference_prompt(user=prompt_text, system=system_text)
        streamed_layers = sum(1 for _ in streamer.iter_layers())
        body = (
            f"Synthetic dev verification across {streamed_layers} streamed layers "
            f"(prompt_chars={len(formatted)})."
        )
        if profile.thinking.is_thinking_model and profile.thinking.open_tag and profile.thinking.close_tag:
            return f"{profile.thinking.open_tag}\nSynthetic dev trace.\n{profile.thinking.close_tag}\n{body}"
        return body

    return _respond


def _measure_mean_dataset_perplexity(
    bridge: HFForwardBridge,
    eval_items: Sequence[tuple[list[int], list[int] | None]],
) -> float:
    losses: list[float] = []
    for tok_ids, tgt_idx in eval_items:
        loss_val, _ = bridge.compute_sequence_loss_and_perplexity(
            tok_ids,
            target_token_indices=tgt_idx,
        )
        if math.isfinite(loss_val):
            losses.append(loss_val)
    if not losses:
        return 10.0
    mean_loss = sum(losses) / len(losses)
    return math.exp(min(20.0, mean_loss))


def run_avishkar_pipeline(
    env_file: str | Path = ".env",
    environ: Mapping[str, str] | None = None,
    scan_only: bool = False,
    dry_run: bool = False,
    interactive: bool = True,
    auto_approve_upload: bool = False,
    synthetic_dev: bool = False,
    execution_tier: str = "auto",
    model_dtype: str | None = None,
    export_dir: str | Path | None = None,
    shard_size_bytes_override: int | None = None,
    compile_mode: str = "add",
    step_scale: float = 0.65,
    max_pretrain_records: int | None = None,
    max_finetune_records: int | None = None,
    allow_network_auth: bool = False,
    hf_api_client: Any = None,
    custom_responder: Callable[[VerificationCase], str] | None = None,
    verification_thresholds: VerificationThresholds | None = None,
    update_config: WeightUpdateConfig | None = None,
    target_solve_config: TargetValueSolveConfig | None = None,
    language_pruning_config: LanguagePruningConfig | None = None,
    thinking_max_new_tokens: int | None = None,
    thinking_repetition_penalty: float | None = None,
    resolved_storage: ResolvedStorage | None = None,
    resume: bool | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_every_batches: int | None = None,
    cli_input: TextIO | None = None,
    cli_output: TextIO | None = None,
    telegram_sender: Callable[[int, str], None] | None = None,
    is_tty_override: bool | None = None,
    display_profile: bool = True,
) -> OrchestratorRunResult:
    """Execute the full Avishkar-Core v3.2 workflow across all 8 Subsystems."""
    # --- Subsystem 1: Master .env + Device, Environment & Smart Temp Storage Probe ---
    config = load_config(env_file=env_file, environ=environ)
    if config.hf_token and config.hf_token.strip():
        os.environ["HF_TOKEN"] = config.hf_token
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", config.hf_token)
    device_profile = probe_device(config=config, environ=environ)
    env_profile = detect_environment(
        config=config,
        environ=environ,
        is_tty=is_tty_override,
    )
    temp_storage = (
        resolved_storage
        if resolved_storage is not None
        else resolve_temp_storage(
            temp_storage_dir=config.temp_storage_dir,
            env_profile=env_profile,
            cache_dir=config.cache_dir,
            environ=environ,
            create_dirs=True,
        )
    )
    temp_storage.apply_hf_env(overwrite=True)
    print(f"[StorageResolver] {temp_storage.summary_line()}", file=sys.stderr, flush=True)
    for warn in temp_storage.warnings:
        print(f"[StorageResolver][WARN] {warn}", file=sys.stderr, flush=True)

    # --- Subsystem 2: Safe HF Auth & Model Manifest Fetch (Temp-Routed) ---
    auth_status = verify_hf_auth(
        config,
        allow_network=allow_network_auth,
        api_client=hf_api_client,
    )
    manifest = fetch_model(
        config,
        metadata_only=scan_only,
        storage=temp_storage,
    )

    effective_model_dtype = model_dtype if model_dtype is not None else config.model_dtype
    use_real_bridge = (
        (not synthetic_dev)
        and (not manifest.metadata_only)
        and device_profile.can_compile_weights
    )
    bridge_ctx = (
        HFForwardBridge(
            manifest.local_dir,
            device_profile=device_profile,
            execution_tier=execution_tier,
            model_dtype=effective_model_dtype,
        )
        if use_real_bridge
        else nullcontext(None)
    )

    with bridge_ctx as hf_bridge:
        # --- Subsystem 3: Universal Model Scanner (with Real Live Probe in Production) ---
        model_profile = scan_model(manifest, hf_bridge=hf_bridge)
        profile_path, _ = save_and_report_profile(
            model_profile,
            artifacts_dir=config.artifacts_dir,
            display=display_profile,
            stream=cli_output,
            prefer_rich=False,
        )

        ckpt_setting = (
            str(checkpoint_dir)
            if checkpoint_dir is not None
            else str(getattr(config, "checkpoint_dir", "auto"))
        )
        resolved_ckpt_dir = resolve_checkpoint_dir(
            checkpoint_dir_setting=ckpt_setting,
            temp_storage=temp_storage,
            fallback_root=config.cache_dir,
        )

        run_result = OrchestratorRunResult(
            config_safe=config.to_safe_dict(),
            device_profile=device_profile,
            env_profile=env_profile,
            auth_status=auth_status,
            manifest=manifest,
            model_profile=model_profile,
            profile_artifact_path=profile_path,
            execution_tier=hf_bridge.execution_tier if hf_bridge is not None else "synthetic_dev",
            temp_storage=temp_storage,
            checkpoint_dir=resolved_ckpt_dir,
        )

        if scan_only or not device_profile.can_compile_weights:
            return run_result

        # --- Subsystem 5 & 6: Zero-Leak Double-Buffered Streaming + Stage 0/1/2 Compiler ---
        memory_pool = DoubleBufferPool(device_profile, enforce_budget=True)
        resolved_export_dir = (
            Path(export_dir)
            if export_dir is not None
            else (temp_storage.staging_dir / "compiled_export")
        )

        if update_config is not None:
            effective_update_cfg = update_config
            s1_delta_override: float | None = None
            s2_delta_override: float | None = None
        else:
            effective_update_cfg = (
                WeightUpdateConfig(
                    mode=compile_mode,
                    step_scale=float(step_scale),
                    max_relative_delta=config.stage2_max_relative_delta,
                )
                if use_real_bridge
                else WeightUpdateConfig(mode=compile_mode)
            )
            s1_delta_override = config.stage1_max_relative_delta
            s2_delta_override = config.stage2_max_relative_delta

        effective_solve_cfg = (
            target_solve_config
            if target_solve_config is not None
            else TargetValueSolveConfig(
                steps=12,
                batch_size=4,
                target_loss=0.35,
                grad_checkpoint_seq_len=config.grad_checkpoint_seq_len,
            )
        )

        effective_prune_cfg = (
            language_pruning_config
            if language_pruning_config is not None
            else LanguagePruningConfig(
                enabled=config.enable_language_pruning,
                protected_languages=config.protected_languages,
                other_language_retention=config.other_language_retention,
                max_ppl_ratio=config.language_prune_max_ppl_ratio,
            )
        )

        effective_resume = bool(config.auto_resume if resume is None else resume)
        effective_ckpt_every = (
            config.checkpoint_every_batches
            if checkpoint_every_batches is None
            else max(0, int(checkpoint_every_batches))
        )
        checkpoint_manager: CheckpointManager | None = (
            CheckpointManager(
                checkpoint_dir=resolved_ckpt_dir,
                model_id=model_profile.model_source or config.base_model_id,
            )
            if (use_real_bridge or effective_resume or checkpoint_dir is not None)
            else None
        )

        with LayerStreamer(manifest, model_profile, memory_pool) as streamer:
            pipeline = TwoStageCompilerPipeline(
                config=config,
                profile=model_profile,
                streamer=streamer,
                pipeline_config=PipelineConfig(
                    max_pretrain_records=max_pretrain_records,
                    max_finetune_records=max_finetune_records,
                    synthetic_dev=synthetic_dev,
                    update_config=effective_update_cfg,
                    target_solve_config=effective_solve_cfg,
                    language_pruning_config=effective_prune_cfg,
                    stage1_max_relative_delta=s1_delta_override,
                    stage2_max_relative_delta=s2_delta_override,
                    anchor_stage2_on_stage1=config.anchor_stage2_on_stage1,
                    checkpoint_every_batches=effective_ckpt_every,
                    resume_from_checkpoint=effective_resume,
                ),
                hf_bridge=hf_bridge,
                checkpoint_manager=checkpoint_manager,
            )

            cases, ppl_records = _collect_eval_records_and_cases(
                config,
                is_thinking_model=model_profile.thinking.is_thinking_model,
                max_finetune_records=max_finetune_records,
            )

            # Measure real base perplexity across O(k) reservoir samples from the ENTIRE stream
            eval_items: list[tuple[list[int], list[int] | None]] = []
            base_ppl: float | None = None
            if hf_bridge is not None and ppl_records:
                for rec in ppl_records:
                    compiled_rec = pipeline.dataset_compiler.compile_finetune_record(rec)
                    eval_items.append(
                        (
                            list(compiled_rec.token_ids),
                            list(compiled_rec.assistant_token_indices) or None,
                        )
                    )
                base_ppl = _measure_mean_dataset_perplexity(hf_bridge, eval_items)

            compile_report = pipeline.run()
            run_result.compile_report = compile_report

            # --- Verification Gate (Anti-Parrot Multi-Hop + Multi-Sample Real PPL + Micro-Polish) ---
            if hf_bridge is not None:
                gen_max_tokens, gen_rep_penalty = resolve_generation_params(
                    profile=model_profile,
                    config=config,
                    thinking_max_new_tokens_override=thinking_max_new_tokens,
                    thinking_repetition_penalty_override=thinking_repetition_penalty,
                )
                live_responder = _build_real_hf_responder(
                    hf_bridge,
                    streamer,
                    model_profile,
                    max_new_tokens=gen_max_tokens,
                    repetition_penalty=gen_rep_penalty,
                )
            else:
                live_responder = _build_synthetic_dev_responder(streamer, model_profile)

            eval_responder = custom_responder if custom_responder is not None else live_responder

            perplexity_fn: Callable[[LayerStreamer], tuple[float, float]] | None = None
            if hf_bridge is not None and eval_items and base_ppl is not None:
                def _real_perplexity_fn(active_streamer: LayerStreamer) -> tuple[float, float]:
                    hf_bridge.apply_overlay_weights(active_streamer.store)
                    compiled_ppl = _measure_mean_dataset_perplexity(hf_bridge, eval_items)
                    return base_ppl, compiled_ppl

                perplexity_fn = _real_perplexity_fn

            untouched_map = (
                {
                    li: tr.untouched_experts
                    for li, tr in pipeline._last_moe_trace.layer_traces.items()
                    if tr.untouched_experts
                }
                if pipeline._last_moe_trace is not None
                else None
            )

            gate = AntiParrotVerificationGate(
                model_profile,
                thresholds=(
                    verification_thresholds
                    if verification_thresholds is not None
                    else VerificationThresholds.from_config(config)
                ),
            )
            chained_ref_weights = (
                compile_report.final_reference_weights
                or compile_report.stage0_reference_weights
                or None
            )
            verification_report = gate.verify_and_polish(
                pipeline=pipeline,
                cases=cases,
                responder=eval_responder,
                expected_untouched_experts=untouched_map,
                perplexity_fn=perplexity_fn,
                auto_rollback_on_fail=False,
                reference_weights=chained_ref_weights,
            )
            run_result.verification_report = verification_report

            def _perform_export_and_upload() -> dict[str, Any]:
                active_ver = hooks.verification_report
                assert active_ver is not None
                exp_manifest = export_verified_model(
                    store=streamer.store,
                    profile=model_profile,
                    verification_report=active_ver,
                    export_dir=resolved_export_dir,
                    shard_size_gb=config.shard_size_gb,
                    shard_size_bytes_override=shard_size_bytes_override,
                    compile_report=compile_report,
                    output_repo=config.hf_output_repo,
                )
                run_result.export_manifest = exp_manifest
                up_res = upload_verified_export(
                    config=config,
                    export_manifest=exp_manifest,
                    verification_report=active_ver,
                    dry_run=dry_run,
                    api_client=hf_api_client,
                )
                run_result.upload_result = up_res
                return up_res.to_dict()

            hooks = TerminalHooks(
                config=config,
                device_profile=device_profile,
                env_profile=env_profile,
                model_profile=model_profile,
                compile_report=compile_report,
                verification_report=verification_report,
                test_prompt_fn=lambda prompt: live_responder(prompt),
                verify_fn=lambda: gate.evaluate(
                    streamer=streamer,
                    cases=cases,
                    responder=eval_responder,
                    expected_untouched_experts=untouched_map,
                    perplexity_fn=perplexity_fn,
                    reference_weights=(
                        pipeline.final_reference_weights
                        or pipeline.stage0_reference_weights
                        or None
                    ),
                ),
                rollback_fn=pipeline.rollback_all,
                upload_fn=_perform_export_and_upload,
            )
            if compile_report.stage0 is not None:
                hooks.record_progress("stage0", 1, 1, compile_report.stage0.summary_line())
            hooks.record_progress("compile", 2, 2, compile_report.stage2.summary_line())
            hooks.record_progress("verify", 1, 1, verification_report.summary_line())

            # --- Subsystem 7: Dual Interface Routing (Local CLI vs Admin-Locked Telegram) ---
            if interactive:
                router = InterfaceRouter(
                    hooks=hooks,
                    cli_input=cli_input,
                    cli_output=cli_output,
                    prefer_rich=False,
                    telegram_sender=telegram_sender,
                )
                run_result.interface_result = router.launch(dry_run=dry_run and cli_input is None)

            # --- Subsystem 8: Auto Export & Verified HF Upload ---
            if (
                auto_approve_upload
                and run_result.upload_result is None
                and verification_report.upload_allowed
            ):
                _perform_export_and_upload()

    return run_result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="avishkar-core-v3",
        description="Avishkar-Core v3.2 — Universal Hybrid Weight Compiler & HF Auto-Publisher",
    )
    parser.add_argument("--env-file", default=".env", help="Path to master .env control file")
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Run device/env probe + Universal Model Scanner -> artifacts/model_profile.json and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compile, verify, and export locally without pushing to Hugging Face Hub",
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Skip launching interactive CLI/Telegram terminal after verification",
    )
    parser.add_argument(
        "--auto-approve-upload",
        action="store_true",
        help="Automatically export and upload if Anti-Parrot Verification Gate passes",
    )
    parser.add_argument(
        "--synthetic-dev",
        action="store_true",
        help="Explicit dev mode using synthetic (K, V) pairs instead of real HF forward passes",
    )
    parser.add_argument(
        "--execution-tier",
        choices=VALID_EXECUTION_TIERS,
        default="auto",
        help="Hardware execution tier (auto selects GPU-resident, multi-GPU, CPU-offload, or 1T meta_nvme_stream)",
    )
    parser.add_argument(
        "--model-dtype",
        choices=sorted(VALID_MODEL_DTYPES),
        default=None,
        help="Override MODEL_DTYPE from .env (auto | bf16 | fp16 | fp32)",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Target directory for sharded safetensors export bundle (default: resolved temp staging dir)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume compilation from the latest atomic macro-batch checkpoint",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory for atomic macro-batch checkpoints (default: CHECKPOINT_DIR from .env)",
    )
    parser.add_argument(
        "--checkpoint-every-batches",
        type=int,
        default=None,
        help="Save checkpoint every N macro-batches (0 = stage boundaries only; default from .env)",
    )
    parser.add_argument(
        "--mode",
        choices=("add", "replace"),
        default="add",
        help="Weight update mode for null-space compiler",
    )
    parser.add_argument("--max-pretrain", type=int, default=None, help="Optional cap on Stage 1 records (default: ALL)")
    parser.add_argument("--max-finetune", type=int, default=None, help="Optional cap on Stage 2 records (default: ALL)")
    parser.add_argument("--solve-steps", type=int, default=12, help="Residual optimization steps per mini-batch")
    parser.add_argument("--batch-size", type=int, default=4, help="Mini-batch size for multi-sample MEMIT solver")
    parser.add_argument("--macro-batch-size", type=int, default=128, help="Streaming macro-batch size (constant RAM)")
    parser.add_argument("--target-loss", type=float, default=0.35, help="Early-stop target CE loss (prevents over-compression)")
    parser.add_argument("--step-scale", type=float, default=0.65, help="Scaling multiplier for closed-form ΔW")
    parser.add_argument(
        "--max-relative-delta",
        type=float,
        default=None,
        help="Optional uniform per-tensor Frobenius norm cap overriding STAGE1/STAGE2_MAX_RELATIVE_DELTA",
    )
    parser.add_argument(
        "--disable-language-pruning",
        action="store_true",
        help="Disable Stage 0 Protected Language Pruning regardless of .env",
    )
    parser.add_argument(
        "--other-language-retention",
        type=float,
        default=None,
        help="Override OTHER_LANGUAGE_RETENTION for Stage 0 (default from .env: 0.01)",
    )
    parser.add_argument(
        "--language-prune-max-ppl-ratio",
        type=float,
        default=None,
        help="Override LANGUAGE_PRUNE_MAX_PPL_RATIO rollback threshold (default from .env: 1.05)",
    )
    parser.add_argument(
        "--thinking-max-new-tokens",
        type=int,
        default=None,
        help="Override minimum token budget for Thinking models (enforced >= 512)",
    )
    parser.add_argument(
        "--thinking-repetition-penalty",
        type=float,
        default=None,
        help="Override repetition penalty for Thinking models (default from .env: 1.08)",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print final sanitized JSON orchestration summary to stdout",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    base_cfg = load_config(env_file=args.env_file)

    if args.synthetic_dev:
        update_cfg: WeightUpdateConfig | None = WeightUpdateConfig(mode=args.mode)
    elif args.max_relative_delta is not None:
        update_cfg = WeightUpdateConfig(
            mode=args.mode,
            step_scale=args.step_scale,
            max_relative_delta=args.max_relative_delta,
        )
    else:
        update_cfg = None

    solve_cfg = TargetValueSolveConfig(
        steps=args.solve_steps,
        batch_size=args.batch_size,
        macro_batch_size=args.macro_batch_size,
        target_loss=args.target_loss,
        grad_checkpoint_seq_len=base_cfg.grad_checkpoint_seq_len,
    )
    prune_cfg = LanguagePruningConfig(
        enabled=(False if args.disable_language_pruning else base_cfg.enable_language_pruning),
        protected_languages=base_cfg.protected_languages,
        other_language_retention=(
            args.other_language_retention
            if args.other_language_retention is not None
            else base_cfg.other_language_retention
        ),
        max_ppl_ratio=(
            args.language_prune_max_ppl_ratio
            if args.language_prune_max_ppl_ratio is not None
            else base_cfg.language_prune_max_ppl_ratio
        ),
    )
    result = run_avishkar_pipeline(
        env_file=args.env_file,
        scan_only=args.scan_only,
        dry_run=args.dry_run,
        interactive=not args.no_interactive,
        auto_approve_upload=args.auto_approve_upload,
        synthetic_dev=args.synthetic_dev,
        execution_tier=args.execution_tier,
        model_dtype=args.model_dtype,
        export_dir=args.export_dir,
        compile_mode=args.mode,
        step_scale=args.step_scale,
        max_pretrain_records=args.max_pretrain,
        max_finetune_records=args.max_finetune,
        update_config=update_cfg,
        target_solve_config=solve_cfg,
        language_pruning_config=prune_cfg,
        thinking_max_new_tokens=args.thinking_max_new_tokens,
        thinking_repetition_penalty=args.thinking_repetition_penalty,
        resume=(True if args.resume else None),
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every_batches=args.checkpoint_every_batches,
        cli_output=(sys.stderr if args.json_summary else None),
        display_profile=(not args.json_summary),
    )
    if args.json_summary:
        print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
