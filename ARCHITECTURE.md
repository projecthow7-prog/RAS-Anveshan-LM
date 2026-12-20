# Avishkar-Core v3.1 — System Architecture

## 1. System Overview
**Avishkar-Core v3.1** is an all-device, plugin-driven, **Universal Hybrid Weight Compiler, Stage-0 Language Purifier, and Hugging Face Auto-Publisher** for open-source **Dense** and **Sparse-MoE** Large Language Models (0.5B to 1T+ architectural design).

Instead of full-model backpropagation training, Avishkar-Core v3.1 inspects a pretrained open-source model, compiles new domain knowledge and instruction/reasoning behavior directly into targeted weights using real forward activations, verifies safety and multilingual reasoning, and exports/publishes a standard `AutoModelForCausalLM.from_pretrained()`-compatible sharded checkpoint.

---

## 2. Core Technology Stack
- **Control Plane, Scanner, Compiler Orchestration, HF I/O & UI:** Python 3.11+ (`torch`, `transformers`, `huggingface_hub`, `python-dotenv`, `rich`, `python-telegram-bot`).
- **Memory-Safe Native Storage & Tokenization:** Rust-backed `safetensors` (`mmap` zero-copy reads) and `tokenizers`.
- **Universal Compute Backend Abstraction:** Auto-selects the optimal available runtime per host without crashing:
  1. Linux NVIDIA CUDA (optional Triton GPU kernels + PyTorch CUDA)
  2. Windows CUDA / AMD ROCm (PyTorch Native GPU)
  3. Apple Silicon (PyTorch MPS)
  4. CPU-Only / Low-RAM VPS (Chunked PyTorch CPU)
  5. Termux / Headless Control Mode (Safe diagnostics & remote control)

---

## 3. Eight-Subsystem Modular Architecture

| Subsystem | Responsibility |
| :--- | :--- |
| **1. Config, Device/Env Probe & Smart Storage** | Loads master `.env` settings, detects hardware/accelerator and host type (Local/VPS vs. Colab/Kaggle/Codespaces), and resolves a non-`tmpfs` (disk-backed) scratch directory for `HF_HOME`, downloads, and staging. |
| **2. HF Auth, Fetcher & Unlimited Streamer** | Authenticates safely with masked tokens, fetches open-source model weights into resolved temp storage, and streams unlimited Pre-train (`.txt`/JSONL) and Fine-tune (exact-schema JSONL) datasets in original order with constant RAM. |
| **3. Micro-Plugin Registry & Universal Model Scanner** | Scans model config, tokenizer, `chat_template`, architecture topology (Dense vs. MoE), and live generation probe (Thinking vs. Non-Thinking), saving `artifacts/model_profile.json` and rendering CLI/Telegram reports. |
| **4. Exact-Schema Dataset & ChatTemplate Compiler** | Enforces schema `{"id", "mode", "system", "user", "Max_Thinking", "assistant"}`. Keeps `Max_Thinking` ON for Thinking models and strictly drops it for Non-Thinking models. Scrubs hardcoded vendor prompts and locks `assistant_span` strictly after the assistant turn boundary. |
| **5. 3-Tier Adaptive Runtime & Zero-Leak Streamer** | Manages fixed double-buffered VRAM slots, `safetensors` `mmap` overlays, MoE router tracing, and 3-tier execution (`gpu_resident`, `multi_gpu_sharded`, `cpu_layer_offload`, `meta_nvme_stream` 0-RAM idle streaming). |
| **6. 3-Stage Compiler & Unicode Verification Gate** | Executes **Stage 0 (Protected Language Purifier)** -> **Stage 1 (Pre-Compile / Auto-Skip)** -> **Stage 2 (Multi-Sample MEMIT Fine-Compile)** with Suffix-Only Autograd, Token-Chunked `lm_head` backward, Post-Stage-0 Trust-Region anchoring, and Unicode Devanagari-aware Anti-Parrot Verification. |
| **7. Dual Interactive Terminal UI** | Automatically launches Direct CLI on Local/VPS and an `TELEGRAM_ADMIN_ID`-locked Telegram Bot Chat Terminal on Colab/Kaggle/Headless Cloud with mode-aware generation budgets (`>=512` tokens for Thinking, `96` for Non-Thinking). |
| **8. Sanitized Sharded Exporter & HF Auto-Uploader** | Exports verified base + overlay tensors as sharded `.safetensors` + `model.safetensors.index.json` + sanitized `tokenizer_config.json`/`chat_template` + `model_profile.json` + `README.md` inside temp staging, then uploads via resumable HF upload. |

---

## 4. End-to-End Execution Pipeline

```text
.env Config
   │
   ▼
[Subsystem 1] Device Probe + Env Detector + Smart Temp Storage Resolver (non-tmpfs)
   │                                           │
   ▼                                           ▼
[Subsystem 7] Interface Router            HF_HOME / Download / Staging Paths
  (Local/VPS -> CLI | Cloud -> Telegram)
   │
   ▼
[Subsystem 2] HF Auth + Model Fetcher (into temp storage) + Dataset Streamer
   │
   ▼
[Subsystem 3] Universal Model Scanner + Adapter Plugin -> artifacts/model_profile.json
  (Dense vs. MoE | Thinking vs. Non-Thinking | chat_template | layer_zones)
   │
   ▼
[Subsystem 5] 3-Tier Adaptive HFForwardBridge + SafeTensorMmapStore Overlay
   │
   ▼
[Subsystem 6 — Stage 0] Protected Language Purifier (if ENABLE_LANGUAGE_PRUNING=true)
  • Protects: Hindi (Devanagari), English, Hinglish, Coding/Math (100% kept, vocab_size unchanged)
  • Dampens/Prunes non-target languages to OTHER_LANGUAGE_RETENTION (0.01) in orthogonal null-space
  • Per-layer PPL auto-rollback guard
  • Snapshots modified tensors -> stage0_reference_weights (detached CPU clones)
   │
   ▼
[Subsystem 6 — Stage 1] Pre-Compile (Streamed from HF_PRETRAIN_REPO; Auto-Skip if empty)
   │
   ▼
[Subsystem 4 & 6 — Stage 2] Fine-Compile (Exact JSON Schema + Thinking/Non-Thinking Switch)
  • Constant-RAM Streaming Macro-Batches + running_diag_c0
  • Suffix-Only Autograd + 256-Token Chunked lm_head Backward
  • Output-Projection Focus (down_proj, o_proj, w2, fc2)
  • Router-Aligned Multi-Sample MoE Accumulator (untouched experts 100% bit-preserved)
  • Cumulative Frobenius Trust-Region anchored on stage0_reference_weights (never undoes Stage 0)
   │
   ▼
[Subsystem 6 — Verification Gate]
  • Locality drift audited against stage0_reference_weights (blocks NaN/Inf/shape/excess Stage 1-2 drift)
  • Unicode NFC (L/N/M) Devanagari-safe Anti-Parrot Multi-Hop + O(k) Reservoir Perplexity Gate
  • Gate failure strictly blocks Export & Upload
   │
   ▼
[Subsystem 7] Live Interactive Testing (Overlay + Real model.generate(), mode-aware token cap)
   │
   ▼
[Subsystem 8] Temp-Staged Sharded .safetensors Export (sanitized tokenizer) -> HF_OUTPUT_REPO Upload

5. Three-Tier Adaptive Execution Engine
HFForwardBridge selects the execution tier automatically (or via --execution-tier):
 * Tier 1 (gpu_resident): Model fits within available single-GPU VRAM budget.
 * Tier 2a (multi_gpu_sharded): Sharded across multiple GPUs via device_map="auto" (BF16/FP16).
 * Tier 2b (cpu_layer_offload): Weights reside in CPU RAM; active decoder layer streams to accelerator via pre/post hooks and evicts immediately.
 * Tier 3 (meta_nvme_stream): Zero-RAM meta skeleton; loads only 1 active module/layer from NVMe safetensors mmap (or compiled overlay) per step and evicts back to meta (0 non-meta params at idle, exact 0.00e+00 loss parity).
6. Architectural Invariants (Must Never Be Violated in Future Upgrades)
 * Zero Artificial Dataset Caps: max_pretrain_records and max_finetune_records default to None; original stream order is preserved.
 * Stage 0 Protection Guarantee: vocab_size is never altered; Hindi, Hinglish, English, and Coding/Math remain protected; Stage 1/2 Trust-Region and Verification Gate anchor on stage0_reference_weights so Stage 0 pruning is never undone or falsely blocked.
 * MoE Bit-Exact Preservation: Experts with zero routed tokens remain 100% bit-identical (torch.equal) through export.
 * Non-Thinking Isolation: When is_thinking_model == False, the Max_Thinking field is completely dropped regardless of record "mode".
 * Non-tmpfs Disk Safety: Automated scratch selection must always reject tmpfs/ramfs via /proc/mounts to prevent RAM-disk OOM kills.
 * Clean Machine stdout: With --json-summary, all progress banners/diagnostics route to stderr so stdout is pure parseable JSON.
 * Secret Safety: .env, HF_TOKEN, and TELEGRAM_BOT_TOKEN are never tracked in Git or leaked in logs/exceptions.
7. Future Upgrade & Extension Points
 * New Future Model Family (e.g., Hybrid SSM / Novel MoE): Add ONE plugin file inside adapters/ subclassing BaseModelAdapter; core scanner and compiler consume model_profile.json without core edits.
 * New Compilation Stage: Insert cleanly inside TwoStageCompilerPipeline (compiler/stage_pipeline.py) while updating reference-weight snapshots if intentional base mutations occur.
 * New Compute Accelerator: Extend core/device_probe.py backend resolution and runtime/hf_forward_bridge.py device routing.
 * New Verification Metric: Add a check inside AntiParrotVerificationGate (compiler/verification_gate.py) without altering the export blocking contract.
   EOF
cat <<'EOF' > MEMORY.md
Avishkar-Core v3.1 — Project Wiring & File Dependency Memory
Purpose: Strict file-to-file relationship memory for Avishkar-Core v3.1 (Verified Baseline: 34/34 tests PASS). Use this file to trace exact impact whenever modifying or upgrading any module.
1. Master Orchestration Graph (main.py -> All Subsystems)
main.py is the top-level entrypoint (run_avishkar_pipeline(), main(), _build_real_hf_responder()). It connects every subsystem in this exact order:
 * main.py -> config/env_loader.py (load_config, AvishkarConfig)
 * main.py -> core/device_probe.py (probe_device, DeviceProfile)
 * main.py -> core/env_detector.py (detect_environment, EnvironmentProfile)
 * main.py -> core/storage_resolver.py (resolve_temp_storage, receives env_profile + config.temp_storage_dir, returns ResolvedStorage)
 * main.py -> io_hf/hf_auth.py (verify_hf_auth)
 * main.py -> io_hf/model_fetcher.py (fetch_model, receives storage=ResolvedStorage, returns ModelManifest)
 * main.py -> runtime/hf_forward_bridge.py (HFForwardBridge, initialized with ModelManifest, DeviceProfile, execution_tier)
 * main.py -> scanner/model_scanner.py (scan_model, receives ModelManifest + hf_bridge live probe, returns ModelProfile)
 * main.py -> scanner/profile_reporter.py (save_and_report_profile, writes artifacts/model_profile.json; routed to stderr or suppressed when --json-summary is active)
 * main.py -> runtime/layer_streamer.py (SafeTensorMmapStore, LayerStreamer) & runtime/memory_pool.py (DoubleBufferPool)
 * main.py -> compiler/stage_pipeline.py (TwoStageCompilerPipeline, runs Stage 0 -> Stage 1 -> Stage 2; returns pipeline result including stage0_reference_weights)
 * main.py -> compiler/verification_gate.py (verify_and_polish / AntiParrotVerificationGate.evaluate, receives stage0_reference_weights as reference_weights + O(k) reservoir eval records + real HF responder)
 * main.py -> ui/interface_router.py (routes to ui/cli_terminal.py or ui/telegram_terminal.py; passes mode-aware max_new_tokens: config.thinking_max_new_tokens >= 512 + thinking_repetition_penalty for Thinking, 96 for Non-Thinking)
 * main.py -> io_hf/model_uploader.py (exports sharded checkpoint into temp_storage.staging_dir / "compiled_export" and uploads to HF_OUTPUT_REPO only if Verification Gate passed and approved)
2. File-by-File Connection Matrix (Who Connects to Whom)
Subsystem 1 — Configuration, Probing & Storage
 * .env.example
   * Consumed by: config/env_loader.py (template for .env).
   * Defines: HF_TOKEN, BASE_MODEL_ID, HF_PRETRAIN_REPO, HF_FINETUNE_REPO, HF_OUTPUT_REPO, HF_OUTPUT_PRIVATE, TELEGRAM_BOT_TOKEN, TELEGRAM_ADMIN_ID, MAX_VRAM_GB, MAX_RAM_GB, SHARD_SIZE_GB, FORCE_INTERFACE, TEMP_STORAGE_DIR, ENABLE_LANGUAGE_PRUNING, PROTECTED_LANGUAGES, OTHER_LANGUAGE_RETENTION, LANGUAGE_PRUNE_MAX_PPL_RATIO, THINKING_MAX_NEW_TOKENS, THINKING_REPETITION_PENALTY.
 * config/env_loader.py
   * Exports: AvishkarConfig, ConfigValidationError, load_config, mask_secret, parse_dotenv_file.
   * Imported by: main.py, io_hf/hf_auth.py, io_hf/model_fetcher.py, io_hf/dataset_streamer.py, io_hf/model_uploader.py, ui/interface_router.py, ui/telegram_terminal.py.
 * core/device_probe.py
   * Exports: DeviceProfile, RawHardwareSnapshot, BackendUnavailableError, probe_device, resolve_device_profile, collect_raw_hardware_snapshot.
   * Imported by: main.py, runtime/memory_pool.py, runtime/hf_forward_bridge.py.
 * core/env_detector.py
   * Exports: EnvironmentProfile, detect_environment.
   * Imported by: main.py, core/storage_resolver.py, ui/interface_router.py.
 * core/storage_resolver.py
   * Imports: core/env_detector.py (EnvironmentProfile).
   * Exports: MountEntry, StorageCandidate, ResolvedStorage, StorageResolverError, parse_proc_mounts, match_mount_for_path, resolve_temp_storage.
   * Imported by: main.py, io_hf/model_fetcher.py.
   * Key Contract: Produces ResolvedStorage(root_dir, hf_home, hf_hub_cache, model_download_dir, staging_dir) after filtering out tmpfs/ramfs.
Subsystem 2 — Hugging Face I/O & Streaming
 * io_hf/hf_auth.py
   * Imports: config/env_loader.py (AvishkarConfig, mask_secret).
   * Exports: HFAuthError, HFAuthStatus, build_auth_headers, create_hf_api, is_local_model_path, validate_repo_id, verify_hf_auth.
   * Imported by: main.py, io_hf/model_fetcher.py, io_hf/dataset_streamer.py, io_hf/model_uploader.py.
 * io_hf/model_fetcher.py
   * Imports: config/env_loader.py, core/storage_resolver.py (ResolvedStorage, resolve_temp_storage), io_hf/hf_auth.py.
   * Exports: ModelFetchError, ModelManifest, build_model_manifest, fetch_model, read_safetensors_header, resolve_model_download_paths.
   * Imported by: main.py, scanner/model_scanner.py, runtime/layer_streamer.py, runtime/hf_forward_bridge.py, io_hf/model_uploader.py.
 * io_hf/dataset_streamer.py
   * Imports: config/env_loader.py, io_hf/hf_auth.py.
   * Exports: DatasetStreamError, DatasetStreamStats, FinetuneRecord, PretrainRecord, normalize_pretrain_record, validate_finetune_record, stream_finetune_dataset, stream_pretrain_dataset.
   * Imported by: main.py, compiler/dataset_compiler.py, compiler/stage_pipeline.py.
Subsystem 3 — Adapter Plugins & Universal Model Scanner
 * adapters/base_adapter.py
   * Exports: AdapterError, AdapterNotFoundError, AdapterRegistry, BaseModelAdapter, LayerSpec, LayerZones, MoESpec, ModelTopology, build_default_registry, compute_default_layer_zones.
   * Imported by: adapters/generic_hf.py, scanner/model_scanner.py, runtime/layer_streamer.py, runtime/moe_router_tracer.py.
 * adapters/generic_hf.py
   * Imports: adapters/base_adapter.py (BaseModelAdapter, ModelTopology, MoESpec, LayerSpec).
   * Exports: GenericHFAdapter.
   * Loaded by: adapters/base_adapter.py (build_default_registry) and scanner/model_scanner.py.
 * scanner/model_scanner.py
   * Imports: adapters/base_adapter.py, io_hf/model_fetcher.py (ModelManifest).
   * Optional Runtime Link: Calls hf_bridge.run_live_probe() from runtime/hf_forward_bridge.py when enable_live_probe=True.
   * Exports: ChatTemplateProfile, ConversationBehaviorProfile, ThinkingProfile, ModelProfile, ModelScanError, scan_model.
   * Imported by: main.py, scanner/profile_reporter.py, compiler/template_engine.py, compiler/dataset_compiler.py, compiler/stage_pipeline.py, compiler/verification_gate.py.
 * scanner/profile_reporter.py
   * Imports: scanner/model_scanner.py (ModelProfile).
   * Exports: display_model_profile, profile_summary_to_buffer, render_profile_telegram, render_profile_text, save_and_report_profile.
   * Imported by: main.py, ui/cli_terminal.py, ui/telegram_terminal.py.
Subsystem 4 — Dataset & ChatTemplate Compiler
 * compiler/template_engine.py
   * Imports: scanner/model_scanner.py (ModelProfile, ChatTemplateProfile, ThinkingProfile).
   * Exports: format_training_sample, sanitize_chat_template_vendor_identity (scrubs vendor defaults; locks assistant_span strictly at/after assistant turn boundary).
   * Imported by: compiler/dataset_compiler.py, io_hf/model_uploader.py, runtime/hf_forward_bridge.py, main.py.
 * compiler/dataset_compiler.py
   * Imports: io_hf/dataset_streamer.py (FinetuneRecord, PretrainRecord), scanner/model_scanner.py (ModelProfile), compiler/template_engine.py.
   * Imported by: compiler/stage_pipeline.py, main.py.
Subsystem 5 — Zero-Leak Runtime, MoE Tracer & HF Forward Bridge
 * runtime/memory_pool.py
   * Imports: core/device_probe.py (DeviceProfile).
   * Exports: DoubleBufferPool (fixed VRAM slot budgeting & clean eviction).
   * Imported by: runtime/layer_streamer.py, main.py.
 * runtime/layer_streamer.py
   * Imports: io_hf/model_fetcher.py (ModelManifest), adapters/base_adapter.py (ModelTopology), runtime/memory_pool.py.
   * Exports: SafeTensorMmapStore (base mmap reads + mutable compiled overlay + dirty_tensor_names + rollback), LayerStreamer.
   * Imported by: runtime/hf_forward_bridge.py, runtime/moe_router_tracer.py, compiler/language_pruner.py, compiler/weight_compiler.py, compiler/stage_pipeline.py, compiler/verification_gate.py, io_hf/model_uploader.py, main.py.
 * runtime/moe_router_tracer.py
   * Imports: adapters/base_adapter.py (ModelTopology), runtime/layer_streamer.py.
   * Exports: MoERouterTracer (identifies active top-k experts per batch so unrouted experts stay untouched).
   * Imported by: compiler/stage_pipeline.py, main.py.
 * runtime/hf_forward_bridge.py
   * Imports: core/device_probe.py, io_hf/model_fetcher.py, runtime/layer_streamer.py (SafeTensorMmapStore), compiler/template_engine.py (vendor prompt sanitization).
   * Exports: HFForwardBridge (3-tier engine: gpu_resident, multi_gpu_sharded, cpu_layer_offload, meta_nvme_stream; live probe; real hidden_states_by_layer & router_logits; overlay apply/sync/restore; real loss/PPL & KV-cached model.generate()).
   * Imported by: main.py, compiler/language_pruner.py, compiler/target_value_solver.py, compiler/stage_pipeline.py.
Subsystem 6 — 3-Stage Compiler & Verification Gate
 * compiler/language_pruner.py (Stage 0)
   * Imports: runtime/layer_streamer.py (SafeTensorMmapStore), runtime/hf_forward_bridge.py (HFForwardBridge), scanner/model_scanner.py (ModelProfile).
   * Writes to: SafeTensorMmapStore overlay (vocab/head dampening to 0.01 + protected orthogonal null-space internal pruning + per-layer PPL rollback).
   * Imported by: compiler/stage_pipeline.py, main.py.
 * compiler/target_value_solver.py (Real MEMIT / Residual Solver)
   * Imports: runtime/hf_forward_bridge.py, runtime/layer_streamer.py.
   * Key Contract: Runs Suffix-Only Autograd + 256-token chunked lm_head backward + Router-Aligned MoE Accumulator; projects Frobenius Trust-Region against reference_weights (stage0_reference_weights when Stage 0 ran, else unmodified base weights).
   * Imported by: compiler/stage_pipeline.py.
 * compiler/weight_compiler.py
   * Imports: runtime/layer_streamer.py.
   * Provides: Closed-form SVD null-space weight update (compute_nullspace_weight_update) and local single-layer micro-polish.
   * Imported by: compiler/stage_pipeline.py, compiler/verification_gate.py.
 * compiler/stage_pipeline.py
   * Imports: compiler/language_pruner.py, compiler/dataset_compiler.py, compiler/target_value_solver.py, compiler/weight_compiler.py, io_hf/dataset_streamer.py, runtime/layer_streamer.py, runtime/moe_router_tracer.py, runtime/hf_forward_bridge.py, scanner/model_scanner.py.
   * Exports: TwoStageCompilerPipeline (orchestrates Stage 0 -> snapshots stage0_reference_weights -> Stage 1 Pre-Compile / Auto-Skip -> Stage 2 Streaming Macro-Batch Fine-Compile with running_diag_c0, exposing stage0_reference_weights on result).
   * Imported by: main.py.
 * compiler/verification_gate.py
   * Imports: runtime/layer_streamer.py, scanner/model_scanner.py, compiler/weight_compiler.py.
   * Exports: audit_weight_locality(..., reference_weights=...), AntiParrotVerificationGate.evaluate(..., reference_weights=...), verify_and_polish(..., reference_weights=...), _extract_unicode_words() (stdlib unicodedata NFC L/N/M Devanagari-safe tokenizer).
   * Imported by: main.py.
Subsystem 7 — Dual Interactive Terminal UI
 * ui/cli_terminal.py
   * Imports: scanner/profile_reporter.py.
   * Called by: ui/interface_router.py on Local/VPS interactive TTY.
 * ui/telegram_terminal.py
   * Imports: config/env_loader.py, scanner/profile_reporter.py.
   * Security Contract: Strictly enforces TELEGRAM_ADMIN_ID, logs denied unauthorized users, sends completion + verification report notifications.
   * Called by: ui/interface_router.py on Colab/Kaggle/Headless Cloud.
 * ui/interface_router.py
   * Imports: config/env_loader.py, core/env_detector.py, ui/cli_terminal.py, ui/telegram_terminal.py.
   * Exports: InterfaceRouterError, interface selector/launcher.
   * Imported by: main.py.
Subsystem 8 — Sharded Exporter & HF Auto-Uploader
 * io_hf/model_uploader.py
   * Imports: config/env_loader.py, io_hf/hf_auth.py, io_hf/model_fetcher.py, runtime/layer_streamer.py (SafeTensorMmapStore), compiler/template_engine.py (sanitize_chat_template_vendor_identity).
   * Outputs: Sharded .safetensors + model.safetensors.index.json + config.json + sanitized tokenizer_config.json/chat_template.jinja/chat_template.json + model_profile.json + README.md into temp_storage.staging_dir / "compiled_export", followed by resumable HF push.
   * Imported by: main.py.
3. Shared Data Artifacts & State Handoffs
| Artifact / In-Memory State | Producer | Consumers |
|---|---|---|
| AvishkarConfig | config/env_loader.py | main.py, io_hf/*, ui/* |
| EnvironmentProfile | core/env_detector.py | core/storage_resolver.py, ui/interface_router.py, main.py |
| ResolvedStorage | core/storage_resolver.py | io_hf/model_fetcher.py, main.py -> io_hf/model_uploader.py (staging_dir) |
| ModelManifest | io_hf/model_fetcher.py | scanner/model_scanner.py, runtime/layer_streamer.py, runtime/hf_forward_bridge.py, io_hf/model_uploader.py |
| artifacts/model_profile.json (ModelProfile) | scanner/model_scanner.py + scanner/profile_reporter.py | compiler/template_engine.py, compiler/dataset_compiler.py, compiler/language_pruner.py, compiler/stage_pipeline.py, compiler/verification_gate.py, io_hf/model_uploader.py, main.py |
| SafeTensorMmapStore Overlay (dirty_tensor_names) | compiler/language_pruner.py, compiler/stage_pipeline.py, compiler/weight_compiler.py | runtime/hf_forward_bridge.py, compiler/verification_gate.py, io_hf/model_uploader.py |
| stage0_reference_weights | compiler/stage_pipeline.py (post-Stage-0 snapshot) | compiler/target_value_solver.py (Trust-Region anchor), compiler/verification_gate.py (locality audit anchor), main.py |
4. Test Suite Coverage Map (34/34 Verified Tests)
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
| tests/test_v31_defect_fixes.py | 5 | compiler/template_engine.py, compiler/target_value_solver.py, compiler/stage_pipeline.py, compiler/verification_gate.py, main.py (all 5 QA defects) |
| EOF |  |  |
echo "--- [1/3] File Size & Non-Empty Check ---"
ls -lh ARCHITECTURE.md MEMORY.md
echo ""
echo "--- [2/3] Live Disk Path & Real Python AST Import Verification ---"
PYTHONPATH=. python3 - <<'PYEOF'
import ast
import re
from pathlib import Path
root = Path(".")
mem_text = Path("MEMORY.md").read_text(encoding="utf-8")
1) Verify every backticked .py / .example file referenced in MEMORY.md actually exists
referenced = sorted(set(re.findall(r"([a-zA-Z0-9_./-]+\.(?:py|example))", mem_text)))
missing = [p for p in referenced if not (root / p).exists()]
print(f"Referenced project files in MEMORY.md: {len(referenced)}")
print(f"Missing files on disk: {missing if missing else 'NONE'}")
if missing:
raise SystemExit(f"ERROR: MEMORY.md references missing files: {missing}")
2) Extract ground-truth internal Python import graph via AST
pkg_prefixes = ("config", "core", "io_hf", "adapters", "scanner", "compiler", "runtime", "ui")
py_files = sorted(
p for p in root.rglob("*.py")
if ".venv" not in p.parts and ".agent_logs" not in p.parts and "tests" not in p.parts and "pycache" not in p.parts
)
print(f"\nGround-Truth Internal Import Graph ({len(py_files)} source modules):")
for p in py_files:
tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
imports = set()
for node in ast.walk(tree):
if isinstance(node, ast.Import):
for alias in node.names:
if alias.name.split(".")[0] in pkg_prefixes:
imports.add(alias.name)
elif isinstance(node, ast.ImportFrom) and node.module:
if node.module.split(".")[0] in pkg_prefixes:
imports.add(node.module)
rel = p.as_posix()
print(f"  {rel} -> {sorted(imports)}")
PYEOF
echo ""
echo "--- [3/3] Quick Markdown Health Check ---"
grep -c '^##' ARCHITECTURE.md | xargs -I{} echo "ARCHITECTURE.md sections: {}"
grep -c '^##' MEMORY.md | xargs -I{} echo "MEMORY.md sections: {}"
echo "DOCS_GENERATION_OK"
