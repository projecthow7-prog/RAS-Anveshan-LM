# Avishkar-Core v3.2 — Project Wiring & File Dependency Memory

Purpose: Strict file-to-file relationship memory for Avishkar-Core v3.2 (Verified Baseline: 39/39 tests PASS). Use this file to trace exact impact whenever modifying or upgrading any module.

## 1. Master Orchestration Graph (main.py → All Subsystems)
main.py is the top-level entrypoint (run_avishkar_pipeline(), main(), _build_real_hf_responder()). It connects every subsystem in this exact order:
- main.py → config/env_loader.py (load_config, AvishkarConfig, VALID_MODEL_DTYPES; syncs HF_TOKEN into os.environ)
- main.py → core/device_probe.py (probe_device, DeviceProfile with cuda_compute_capability & hardware-aware recommended_dtype)
- main.py → core/env_detector.py (detect_environment, EnvironmentProfile)
- main.py → core/storage_resolver.py (resolve_temp_storage, receives env_profile + config.temp_storage_dir, returns ResolvedStorage)
- main.py → io_hf/hf_auth.py (verify_hf_auth)
- main.py → io_hf/model_fetcher.py (fetch_model, receives storage=ResolvedStorage, returns ModelManifest)
- main.py → runtime/hf_forward_bridge.py (HFForwardBridge, initialized with manifest.local_dir, DeviceProfile, execution_tier, and model_dtype; enables SDPA with safe fallback)
- main.py → scanner/model_scanner.py (scan_model, receives ModelManifest + hf_bridge live probe, returns ModelProfile)
- main.py → scanner/profile_reporter.py (save_and_report_profile, writes artifacts/model_profile.json; routed to stderr or suppressed when --json-summary is active)
- main.py → runtime/checkpoint_manager.py (resolve_checkpoint_dir, CheckpointManager for atomic save/resume via --resume / --checkpoint-dir / AUTO_RESUME)
- main.py → runtime/layer_streamer.py (SafeTensorMmapStore, LayerStreamer) & runtime/memory_pool.py (DoubleBufferPool)
- main.py → compiler/stage_pipeline.py (TwoStageCompilerPipeline, runs optional checkpoint restore → Stage 0 → Stage 1 → Stage 2 with chained Trust-Regions & atomic checkpoints; exposes stage0_reference_weights, stage1_reference_weights, final_reference_weights)
- main.py → compiler/verification_gate.py (AntiParrotVerificationGate with VerificationThresholds.from_config(config), receives final_reference_weights + O(k) reservoir eval records + real HF responder)
- main.py → ui/interface_router.py (routes to ui/cli_terminal.py or ui/telegram_terminal.py; passes mode-aware max_new_tokens: config.thinking_max_new_tokens >= 512 + thinking_repetition_penalty for Thinking, 96 for Non-Thinking)
- main.py → io_hf/model_uploader.py (exports sharded checkpoint into temp_storage.staging_dir / "compiled_export" and uploads to HF_OUTPUT_REPO only if Verification Gate passed and approved)

## 2. File-by-File Connection Matrix (Who Connects to Whom)

### Subsystem 1 — Configuration, Probing & Storage
- .env.example
  - Consumed by: config/env_loader.py (template for .env).
  - Defines v3.1 keys (HF_TOKEN, BASE_MODEL_ID, HF_PRETRAIN_REPO, HF_FINETUNE_REPO, HF_OUTPUT_REPO, HF_OUTPUT_PRIVATE, TELEGRAM_BOT_TOKEN, TELEGRAM_ADMIN_ID, MAX_VRAM_GB, MAX_RAM_GB, SHARD_SIZE_GB, FORCE_INTERFACE, TEMP_STORAGE_DIR, ENABLE_LANGUAGE_PRUNING, PROTECTED_LANGUAGES, OTHER_LANGUAGE_RETENTION, LANGUAGE_PRUNE_MAX_PPL_RATIO, THINKING_MAX_NEW_TOKENS, THINKING_REPETITION_PENALTY) AND v3.2 keys (MODEL_DTYPE, GRAD_CHECKPOINT_SEQ_LEN, STAGE1_MAX_RELATIVE_DELTA, STAGE2_MAX_RELATIVE_DELTA, ANCHOR_STAGE2_ON_STAGE1, MAX_WEIGHT_DRIFT_RATIO, CHECKPOINT_EVERY_BATCHES, AUTO_RESUME, CHECKPOINT_DIR).
- config/env_loader.py
  - Exports: AvishkarConfig, ConfigValidationError, VALID_MODEL_DTYPES, load_config, mask_secret, parse_dotenv_file.
  - Imported by: main.py, core/device_probe.py, core/env_detector.py, io_hf/hf_auth.py, io_hf/model_fetcher.py, io_hf/dataset_streamer.py, io_hf/model_uploader.py, compiler/stage_pipeline.py, ui/interface_router.py, ui/telegram_terminal.py, ui/cli_terminal.py.
- core/device_probe.py
  - Imports: config/env_loader.py.
  - Exports: DeviceProfile, RawHardwareSnapshot, BackendUnavailableError, BYTES_PER_GB, probe_device, resolve_device_profile, collect_raw_hardware_snapshot.
  - Key v3.2 Contract: Captures minimum (major, minor) cuda_compute_capability across visible GPUs; resolves recommended_dtype (sm_80+ → bfloat16, sm_70..75 → float16, sm_<70/CPU → float32, MPS → float16) and honors MODEL_DTYPE overrides.
  - Imported by: main.py, runtime/memory_pool.py, runtime/hf_forward_bridge.py, ui/cli_terminal.py.
- core/env_detector.py
  - Imports: config/env_loader.py.
  - Exports: EnvironmentProfile, detect_environment.
  - Imported by: main.py, core/storage_resolver.py, ui/interface_router.py, ui/cli_terminal.py.
- core/storage_resolver.py
  - Imports: core/env_detector.py (EnvironmentProfile).
  - Exports: MountEntry, StorageCandidate, ResolvedStorage, StorageResolverError, parse_proc_mounts, match_mount_for_path, resolve_temp_storage.
  - Imported by: main.py, io_hf/model_fetcher.py, runtime/checkpoint_manager.py.
  - Key Contract: Produces ResolvedStorage(root_dir, hf_home, hf_hub_cache, model_download_dir, staging_dir) after filtering out tmpfs/ramfs.

### Subsystem 2 — Hugging Face I/O & Streaming
- io_hf/hf_auth.py
  - Imports: config/env_loader.py (AvishkarConfig, mask_secret).
  - Exports: HFAuthError, HFAuthStatus, build_auth_headers, create_hf_api, is_local_model_path, validate_repo_id, verify_hf_auth.
  - Imported by: main.py, io_hf/model_fetcher.py, io_hf/dataset_streamer.py, io_hf/model_uploader.py.
- io_hf/model_fetcher.py
  - Imports: config/env_loader.py, core/storage_resolver.py (ResolvedStorage, resolve_temp_storage), io_hf/hf_auth.py.
  - Exports: ModelFetchError, ModelManifest, build_model_manifest, fetch_model, read_safetensors_header, resolve_model_download_paths.
  - Imported by: main.py, scanner/model_scanner.py, runtime/layer_streamer.py, io_hf/model_uploader.py.
- io_hf/dataset_streamer.py
  - Imports: config/env_loader.py, io_hf/hf_auth.py.
  - Exports: DatasetStreamError, DatasetStreamStats, FinetuneRecord, PretrainRecord, normalize_pretrain_record, validate_finetune_record, stream_finetune_dataset, stream_pretrain_dataset.
  - Imported by: main.py, compiler/dataset_compiler.py, compiler/stage_pipeline.py.

### Subsystem 3 — Adapter Plugins & Universal Model Scanner
- adapters/base_adapter.py
  - Exports: AdapterError, AdapterNotFoundError, AdapterRegistry, BaseModelAdapter, LayerSpec, LayerZones, MoESpec, ModelTopology, build_default_registry, compute_default_layer_zones.
  - Imported by: adapters/generic_hf.py, scanner/model_scanner.py, runtime/layer_streamer.py, runtime/moe_router_tracer.py.
- adapters/generic_hf.py
  - Imports: adapters/base_adapter.py.
  - Exports: GenericHFAdapter.
- scanner/model_scanner.py
  - Imports: adapters/base_adapter.py, io_hf/model_fetcher.py (ModelManifest).
  - Optional Runtime Link: Calls hf_bridge.run_live_probe() from runtime/hf_forward_bridge.py when enable_live_probe=True.
  - Exports: ChatTemplateProfile, ConversationBehaviorProfile, ThinkingProfile, ModelProfile, ModelScanError, KNOWN_THINKING_TAG_PAIRS, scan_model.
  - Imported by: main.py, scanner/profile_reporter.py, runtime/hf_forward_bridge.py, compiler/template_engine.py, compiler/dataset_compiler.py, compiler/language_pruner.py, compiler/stage_pipeline.py, compiler/verification_gate.py, compiler/weight_compiler.py, io_hf/model_uploader.py, runtime/layer_streamer.py, runtime/moe_router_tracer.py, ui/cli_terminal.py.
- scanner/profile_reporter.py
  - Imports: scanner/model_scanner.py (ModelProfile).
  - Exports: display_model_profile, profile_summary_to_buffer, render_profile_telegram, render_profile_text, save_and_report_profile.
  - Imported by: main.py, ui/cli_terminal.py, ui/telegram_terminal.py.

### Subsystem 4 — Dataset & ChatTemplate Compiler
- compiler/template_engine.py
  - Imports: scanner/model_scanner.py.
  - Exports: ChatTemplateEngine, DEFAULT_NEUTRAL_SYSTEM_PROMPT, sanitize_chat_template_vendor_identity (scrubs vendor defaults; supports SmolLM3 Jinja2 {% generation %} tags; locks assistant_span strictly at/after assistant turn boundary).
  - Imported by: compiler/dataset_compiler.py, io_hf/model_uploader.py, main.py.
- compiler/dataset_compiler.py
  - Imports: io_hf/dataset_streamer.py, scanner/model_scanner.py, compiler/template_engine.py.
  - Imported by: compiler/stage_pipeline.py.

### Subsystem 5 — Zero-Leak Runtime, MoE Tracer, HF Forward Bridge & Atomic Checkpoint Manager
- runtime/memory_pool.py
  - Imports: core/device_probe.py (DeviceProfile).
  - Exports: DoubleBufferPool, flush_accelerator_cache.
  - Imported by: runtime/layer_streamer.py, runtime/hf_forward_bridge.py, main.py.
- runtime/layer_streamer.py
  - Imports: io_hf/model_fetcher.py, scanner/model_scanner.py, runtime/memory_pool.py.
  - Exports: SafeTensorMmapStore (base mmap reads + mutable compiled overlay + dirty_tensor_names + rollback), LayerStreamer.
  - Imported by: runtime/hf_forward_bridge.py, runtime/checkpoint_manager.py, runtime/moe_router_tracer.py, compiler/language_pruner.py, compiler/weight_compiler.py, compiler/stage_pipeline.py, compiler/verification_gate.py, io_hf/model_uploader.py, main.py.
- runtime/moe_router_tracer.py
  - Imports: scanner/model_scanner.py, runtime/layer_streamer.py.
  - Exports: MoERouterTracer, MoERoutingTrace.
  - Imported by: compiler/stage_pipeline.py.
- runtime/hf_forward_bridge.py
  - Imports: core/device_probe.py, runtime/layer_streamer.py, runtime/memory_pool.py, scanner/model_scanner.py.
  - Exports: HFForwardBridge, HFBridgeError, VALID_EXECUTION_TIERS, resolve_torch_dtype, find_decoder_layers, _find_router_submodule.
  - Key v3.2 Contract: Honors model_dtype / DeviceProfile.recommended_dtype across Tier 1, Tier 2a, Tier 2b, and Tier 3 (meta_nvme_stream); prefers attn_implementation="sdpa" with automatic architecture fallback.
  - Imported by: main.py, compiler/language_pruner.py, compiler/target_value_solver.py.
- runtime/checkpoint_manager.py (NEW in v3.2)
  - Imports: core/storage_resolver.py (ResolvedStorage), runtime/layer_streamer.py (SafeTensorMmapStore).
  - Exports: CheckpointManager, CheckpointState, LoadedCheckpoint, CheckpointError, resolve_checkpoint_dir.
  - Key Contract: Atomic tmp + fsync + os.replace persistence of overlay_weights.safetensors, running_diag_c0.safetensors, reference_weights.safetensors, and checkpoint_state.json (committed last) with model_id verification.
  - Imported by: compiler/stage_pipeline.py, main.py.

### Subsystem 6 — 3-Stage Compiler & Verification Gate
- compiler/language_pruner.py (Stage 0)
  - Imports: runtime/layer_streamer.py, runtime/hf_forward_bridge.py, scanner/model_scanner.py.
  - Writes to: SafeTensorMmapStore overlay (vocab/head dampening to 0.01 + protected orthogonal null-space internal pruning + per-layer PPL rollback).
  - Imported by: compiler/stage_pipeline.py, main.py.
- compiler/target_value_solver.py (Real MEMIT / Residual Solver + OOM Shield)
  - Imports: runtime/hf_forward_bridge.py.
  - Key v3.2 Contract: Zero token truncation; forces use_cache=False; wraps suffix decoder layers with torch.utils.checkpoint.checkpoint(..., use_reentrant=False) when seq_len >= grad_checkpoint_seq_len; keeps delta_h/delta_v, Adam state, dynamic loss scaling, gradient clipping, and CPU normal equations (K^T K) strictly in float32 under float16 model weights; catches CUDA OOM and retries bsz=1 + forced checkpointing → CPU offload fallback; projects Frobenius Trust-Region against reference_weights.
  - Imported by: compiler/stage_pipeline.py, main.py.
- compiler/weight_compiler.py
  - Imports: runtime/layer_streamer.py, scanner/model_scanner.py.
  - Provides: Closed-form SVD null-space weight update (compute_nullspace_weight_update) and local single-layer micro-polish.
  - Imported by: compiler/stage_pipeline.py, compiler/verification_gate.py, main.py.
- compiler/stage_pipeline.py
  - Imports: compiler/language_pruner.py, compiler/dataset_compiler.py, compiler/target_value_solver.py, compiler/weight_compiler.py, config/env_loader.py, io_hf/dataset_streamer.py, runtime/checkpoint_manager.py, runtime/layer_streamer.py, runtime/moe_router_tracer.py, scanner/model_scanner.py.
  - Exports: PipelineConfig, StageReport, TwoStageCompilationReport, TwoStageCompilerPipeline.
  - Key v3.2 Contract: Zero token truncation in _build_finetune_training_items; Stage-1 (stage1_max_relative_delta) → Stage-2 (stage2_max_relative_delta) chained reference snapshots (stage0_reference_weights, stage1_reference_weights, post_stage1_reference_weights, final_reference_weights); atomic checkpoint save/resume with exact islice stream fast-forwarding.
  - Imported by: main.py, compiler/verification_gate.py.
- compiler/verification_gate.py
  - Imports: compiler/stage_pipeline.py, compiler/weight_compiler.py, runtime/layer_streamer.py, scanner/model_scanner.py.
  - Exports: VerificationThresholds (0.12 default + .from_config(config) → 0.18), audit_weight_locality, AntiParrotVerificationGate, VerificationCase, VerificationReport, build_default_verification_cases, _extract_unicode_words.
  - Key v3.2 Contract: Audits Stage-2 locality drift against chained reference_weights / stage0_reference_weights / stage1_reference_weights while strictly blocking NaN/Inf, shape/dtype mismatch, excessive Stage-2 drift, and untouched MoE expert mutations.
  - Imported by: main.py, io_hf/model_uploader.py, ui/cli_terminal.py.

### Subsystem 7 — Dual Interactive Terminal UI
- ui/cli_terminal.py
  - Imports: config/env_loader.py, core/device_probe.py, core/env_detector.py, scanner/model_scanner.py, scanner/profile_reporter.py, compiler/stage_pipeline.py, compiler/verification_gate.py.
  - Called by: ui/interface_router.py on Local/VPS interactive TTY.
- ui/telegram_terminal.py
  - Imports: config/env_loader.py, scanner/profile_reporter.py, ui/cli_terminal.py.
  - Security Contract: Strictly enforces TELEGRAM_ADMIN_ID, logs denied unauthorized users, sends completion + verification report notifications.
  - Called by: ui/interface_router.py on Colab/Kaggle/Headless Cloud.
- ui/interface_router.py
  - Imports: config/env_loader.py, core/env_detector.py, ui/cli_terminal.py, ui/telegram_terminal.py.
  - Exports: InterfaceRouter, InterfaceRouterError.
  - Imported by: main.py.

### Subsystem 8 — Sharded Exporter & HF Auto-Uploader
- io_hf/model_uploader.py
  - Imports: config/env_loader.py, io_hf/hf_auth.py, io_hf/model_fetcher.py, runtime/layer_streamer.py, scanner/model_scanner.py, compiler/stage_pipeline.py, compiler/verification_gate.py, compiler/template_engine.py.
  - Outputs: Sharded .safetensors + model.safetensors.index.json + config.json + sanitized tokenizer_config.json/chat_template.jinja/chat_template.json + model_profile.json + README.md into temp_storage.staging_dir / "compiled_export", followed by resumable HF push.
  - Imported by: main.py.

## 3. Shared Data Artifacts & State Handoffs

| Artifact / In-Memory State | Producer | Consumers |
|---|---|---|
| AvishkarConfig | config/env_loader.py | main.py, core/*, io_hf/*, compiler/stage_pipeline.py, compiler/verification_gate.py, ui/* |
| DeviceProfile (incl. cuda_compute_capability, recommended_dtype) | core/device_probe.py | main.py, runtime/memory_pool.py, runtime/hf_forward_bridge.py, ui/cli_terminal.py |
| EnvironmentProfile | core/env_detector.py | core/storage_resolver.py, ui/interface_router.py, main.py |
| ResolvedStorage | core/storage_resolver.py | io_hf/model_fetcher.py, runtime/checkpoint_manager.py, main.py → io_hf/model_uploader.py |
| ModelManifest | io_hf/model_fetcher.py | scanner/model_scanner.py, runtime/layer_streamer.py, runtime/hf_forward_bridge.py, io_hf/model_uploader.py |
| artifacts/model_profile.json (ModelProfile) | scanner/model_scanner.py + scanner/profile_reporter.py | compiler/*, runtime/*, io_hf/model_uploader.py, main.py |
| SafeTensorMmapStore Overlay (dirty_tensor_names) | compiler/language_pruner.py, compiler/stage_pipeline.py, compiler/weight_compiler.py, runtime/checkpoint_manager.py | runtime/hf_forward_bridge.py, runtime/checkpoint_manager.py, compiler/verification_gate.py, io_hf/model_uploader.py |
| stage0_reference_weights → stage1_reference_weights → final_reference_weights | compiler/stage_pipeline.py (chained post-Stage-0 & post-Stage-1 snapshots; persisted in reference_weights.safetensors) | compiler/target_value_solver.py (Trust-Region anchor), compiler/verification_gate.py (Stage-2 locality audit anchor), runtime/checkpoint_manager.py, main.py |
| Atomic Checkpoint Bundle (checkpoint_state.json + 3 .safetensors) | runtime/checkpoint_manager.py | compiler/stage_pipeline.py (resume hydration & stream fast-forward), main.py |

## 4. Test Suite Coverage Map (39/39 Verified Tests)

| Test File | Tests | Covered Project Files |
|---|---|---|
| tests/test_sub01_config_probe.py | 4 | .env.example, config/env_loader.py, core/device_probe.py, core/env_detector.py |
| tests/test_sub02_hf_fetch.py | 3 | io_hf/hf_auth.py, io_hf/model_fetcher.py, io_hf/dataset_streamer.py |
| tests/test_sub03_scanner.py | 3 | adapters/base_adapter.py, adapters/generic_hf.py, scanner/model_scanner.py, scanner/profile_reporter.py |
| tests/test_sub04_dataset_compiler.py | 2 | compiler/template_engine.py, compiler/dataset_compiler.py |
| tests/test_sub05_streamer.py | 3 | runtime/memory_pool.py, runtime/layer_streamer.py, runtime/moe_router_tracer.py |
| tests/test_sub06_compiler.py | 3 | compiler/weight_compiler.py, compiler/stage_pipeline.py, compiler/verification_gate.py |
| tests/test_sub07_ui.py | 3 | ui/cli_terminal.py, ui/telegram_terminal.py, ui/interface_router.py |
| tests/test_sub08_e2e.py | 3 | io_hf/model_uploader.py, main.py |
| tests/test_real_hf_reload.py | 2 | runtime/hf_forward_bridge.py, compiler/target_value_solver.py, compiler/stage_pipeline.py, io_hf/model_uploader.py, main.py (Dense Qwen2 + MoE Qwen2MoE reload) |
| tests/test_v3_upgrades.py | 3 | core/storage_resolver.py, compiler/language_pruner.py, config/env_loader.py, io_hf/model_fetcher.py, main.py |
| tests/test_v31_defect_fixes.py | 6 | compiler/template_engine.py, compiler/target_value_solver.py, compiler/stage_pipeline.py, compiler/verification_gate.py, main.py (all 5 QA defects + SmolLM3 {% generation %} hotfix) |
| tests/test_v32_production_hardening.py | 4 | .env.example, config/env_loader.py, core/device_probe.py, runtime/hf_forward_bridge.py, compiler/target_value_solver.py, runtime/checkpoint_manager.py, compiler/stage_pipeline.py, compiler/verification_gate.py, main.py (all 4 v3.2 upgrades) |
