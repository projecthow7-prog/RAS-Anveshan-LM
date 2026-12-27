# Avishkar-Core v3.2 — System Architecture

## 1. System Overview
**Avishkar-Core v3.2** is an all-device, plugin-driven, **Universal Hybrid Weight Compiler, Stage-0 Language Purifier, Crash-Safe Resumable Engine, and Hugging Face Auto-Publisher** for open-source **Dense** and **Sparse-MoE** Large Language Models (0.5B to 1T+ architectural design), engineered for full parity across **Local/VPS (CPU / T4 / V100 / L4 / RTX / A100 / H100)** and **Kaggle/Colab Notebooks**.

Instead of full-model backpropagation training, Avishkar-Core v3.2 inspects a pretrained open-source model, compiles unlimited datasets without truncating a single token directly into targeted weights using real forward activations, enforces stage-chained trust-region locality and multilingual anti-parrot verification, and exports/publishes a standard `AutoModelForCausalLM.from_pretrained()`-compatible sharded checkpoint.

---

## 2. Core Technology Stack
- **Control Plane, Scanner, Compiler Orchestration, HF I/O & UI:** Python 3.11+ (`torch`, `transformers`, `huggingface_hub`, `python-dotenv`, `rich`, `python-telegram-bot`).
- **Memory-Safe Native Storage & Tokenization:** Rust-backed `safetensors` (`mmap` zero-copy reads & atomic checkpoints) and `tokenizers`.
- **Universal Compute Backend & Hardware-Aware Precision:** Auto-selects the optimal accelerator and native Tensor Core precision per host without crashing:
  1. Linux NVIDIA CUDA (`sm_80+` A100/L4/RTX30-40/H100 → native `bfloat16`; `sm_70..75` T4/V100 → native `float16`; `sm_<70` P100 → `float32`; optional Triton kernels + SDPA attention)
  2. Windows CUDA / AMD ROCm (PyTorch Native GPU)
  3. Apple Silicon (PyTorch MPS)
  4. CPU-Only / Low-RAM VPS (Chunked PyTorch CPU `float32`)
  5. Termux / Headless Control Mode (Safe diagnostics & remote control)

---

## 3. Eight-Subsystem Modular Architecture

| Subsystem | Responsibility |
| :--- | :--- |
| **1. Config, Hardware-Aware Device/Env Probe & Smart Storage** | Loads master `.env` settings (including v3.2 precision, OOM-shield, trust-region, and checkpoint keys), detects CUDA compute capability `(major, minor)`, resolves hardware-aware `MODEL_DTYPE`, detects host type (Local/VPS vs. Colab/Kaggle/Codespaces), and selects a non-`tmpfs` disk-backed scratch root for `HF_HOME`, downloads, staging, and checkpoints. |
| **2. HF Auth, Fetcher & Unlimited Streamer** | Authenticates safely with masked tokens (syncing `HF_TOKEN`), fetches open-source model weights into resolved temp storage, and streams unlimited Pre-train (`.txt`/JSONL) and Fine-tune (exact-schema JSONL) datasets in deterministic order with constant RAM (`max_pretrain_records=None`, `max_finetune_records=None`). |
| **3. Micro-Plugin Registry & Universal Model Scanner** | Scans model config, tokenizer, `chat_template` (including SmolLM3 Jinja2 `{% generation %}` blocks), architecture topology (Dense vs. MoE), and live generation probe (Thinking vs. Non-Thinking), saving `artifacts/model_profile.json` and rendering CLI/Telegram reports. |
| **4. Exact-Schema Dataset & ChatTemplate Compiler** | Enforces schema `{"id", "mode", "system", "user", "Max_Thinking", "assistant"}`. Keeps `Max_Thinking` ON for Thinking models and strictly drops it for Non-Thinking models. Scrubs hardcoded vendor prompts, locks `assistant_span` strictly after the assistant turn boundary, and preserves 100% of tokens with zero truncation. |
| **5. 3-Tier Adaptive Runtime, SDPA Bridge & Atomic Checkpointer** | Manages fixed double-buffered VRAM slots, `safetensors` `mmap` overlays, MoE router tracing, 3-tier execution (`gpu_resident`, `multi_gpu_sharded`, `cpu_layer_offload`, `meta_nvme_stream`) honoring `MODEL_DTYPE` + `attn_implementation="sdpa"` (with safe fallback), and crash-safe atomic checkpointing (`runtime/checkpoint_manager.py`). |
| **6. 3-Stage Compiler, OOM Shield & Verification Gate** | Executes **Stage 0 (Protected Language Purifier)** → **Stage 1 (Pre-Compile / Auto-Skip)** → **Stage 2 (Multi-Sample MEMIT Fine-Compile)** with Suffix-Only Autograd, automatic suffix gradient checkpointing (`GRAD_CHECKPOINT_SEQ_LEN`), FP32-mastered optimization under FP16 weights, CUDA OOM retry guard, Stage-1→Stage-2 chained Trust-Region anchors, resumable macro-batches, and Unicode Devanagari-aware Anti-Parrot Verification. |
| **7. Dual Interactive Terminal UI** | Automatically launches Direct CLI on Local/VPS and a `TELEGRAM_ADMIN_ID`-locked Telegram Bot Chat Terminal on Colab/Kaggle/Headless Cloud with mode-aware generation budgets (`>=512` tokens + repetition penalty for Thinking, `96` for Non-Thinking). |
| **8. Sanitized Sharded Exporter & HF Auto-Uploader** | Exports verified base + overlay tensors as sharded `.safetensors` + `model.safetensors.index.json` + sanitized `tokenizer_config.json`/`chat_template` + `model_profile.json` + `README.md` inside temp staging, then uploads via resumable HF upload. |

---

## 4. End-to-End Execution Pipeline

```text
.env Config (+ CLI overrides: --model-dtype, --resume, --checkpoint-dir)
   │
   ▼
[Subsystem 1] Device Probe (CUDA sm_XX Auto-Dtype) + Env Detector + Non-tmpfs Storage Resolver
   │                                           │
   ▼                                           ▼
[Subsystem 7] Interface Router            HF_HOME / Download / Staging / Checkpoints Paths
  (Local/VPS -> CLI | Cloud -> Telegram)
   │
   ▼
[Subsystem 2] HF Auth + Model Fetcher (into temp storage) + Unlimited Dataset Streamer
   │
   ▼
[Subsystem 3] Universal Model Scanner + Adapter Plugin -> artifacts/model_profile.json
  (Dense vs. MoE | Thinking vs. Non-Thinking | chat_template | layer_zones)
   │
   ▼
[Subsystem 5] 3-Tier HFForwardBridge (MODEL_DTYPE + SDPA) + SafeTensorMmapStore + CheckpointManager
  • If --resume / AUTO_RESUME=true: atomically restores overlay, running_diag_c0,
    stage0/stage1 anchors, skips finished stages, and fast-forwards stream cursors
   │
   ▼
[Subsystem 6 — Stage 0] Protected Language Purifier (if ENABLE_LANGUAGE_PRUNING=true)
  • Protects: Hindi (Devanagari), English, Hinglish, Coding/Math (100% kept, vocab_size unchanged)
  • Dampens/Prunes non-target languages to OTHER_LANGUAGE_RETENTION (0.01) in orthogonal null-space
  • Per-layer PPL auto-rollback guard
  • Snapshots modified tensors -> stage0_reference_weights -> atomic checkpoint saved
   │
   ▼
[Subsystem 6 — Stage 1] Pre-Compile (Streamed from HF_PRETRAIN_REPO; Auto-Skip if empty)
  • Anchored on stage0_reference_weights with STAGE1_MAX_RELATIVE_DELTA (0.15)
  • Atomic checkpoint every CHECKPOINT_EVERY_BATCHES + on Stage 1 completion
  • If ANCHOR_STAGE2_ON_STAGE1=true: snapshots Stage-1-modified tensors -> stage1_reference_weights
    (merged onto stage0_reference_weights as post_stage1_reference_weights / final_reference_weights)
   │
   ▼
[Subsystem 4 & 6 — Stage 2] Fine-Compile (Exact JSON Schema, Zero Token Truncation)
  • Constant-RAM Streaming Macro-Batches + running_diag_c0 + atomic macro-batch checkpoints
  • Suffix-Only Autograd (`use_cache=False`) + 256-Token Chunked lm_head Backward
  • Zero-Truncation OOM Shield: auto gradient checkpointing (seq_len >= GRAD_CHECKPOINT_SEQ_LEN),
    FP32-mastered optimization & CPU float32 normal equations under FP16 weights, CUDA OOM retry guard
  • Output-Projection Focus (down_proj, o_proj, w2, fc2) + Router-Aligned MoE Accumulator
  • Fresh STAGE2_MAX_RELATIVE_DELTA (0.08) Trust-Region anchored on post_stage1_reference_weights
   │
   ▼
[Subsystem 6 — Verification Gate]
  • Locality drift audited against chained final_reference_weights using MAX_WEIGHT_DRIFT_RATIO (0.18)
  • Strictly blocks NaN/Inf, shape/dtype corruption, excess Stage 2 drift, and untouched MoE mutations
  • Unicode NFC (L/N/M) Devanagari-safe Anti-Parrot Multi-Hop + O(k) Reservoir Perplexity Gate
  • Gate failure strictly blocks Export & Upload
   │
   ▼
[Subsystem 7] Live Interactive Testing (Overlay + Real model.generate(), mode-aware token cap)
   │
   ▼
[Subsystem 8] Temp-Staged Sharded .safetensors Export (sanitized tokenizer) -> HF_OUTPUT_REPO Upload
```

## 5. Three-Tier Adaptive Execution Engine & Precision Routing
HFForwardBridge selects the execution tier automatically (or via --execution-tier), applies hardware-aware precision (resolve_torch_dtype), and prefers attn_implementation="sdpa" with automatic architecture fallback:
- Precision Routing (MODEL_DTYPE=auto):
  - CUDA major >= 8 (A100, L4, RTX 30/40, H100) → bfloat16
  - CUDA major == 7 (T4 sm_75, V100 sm_70) → float16 (avoids ~2.4× slower BF16 software emulation)
  - CUDA major < 7 (P100 sm_60) or CPU → float32; MPS → float16
- Tier 1 (gpu_resident): Model fits within available single-GPU VRAM budget (16-bit footprint accounted for).
- Tier 2a (multi_gpu_sharded): Sharded across multiple GPUs via device_map="auto".
- Tier 2b (cpu_layer_offload / cpu_resident): Weights reside in CPU RAM; active decoder layer streams to accelerator via pre/post hooks and evicts immediately.
- Tier 3 (meta_nvme_stream): Zero-RAM meta skeleton; loads only 1 active module/layer from NVMe safetensors mmap (or compiled overlay) per step in resolved compute dtype and evicts back to meta.

## 6. Crash-Safe Atomic Checkpointing & Resume Architecture
runtime/checkpoint_manager.py persists four files inside checkpoint_dir (temp_storage.root_dir / "checkpoints" when CHECKPOINT_DIR=auto, or an explicit persistent path on VPS):
- overlay_weights.safetensors — current dirty compiled overlay tensors.
- running_diag_c0.safetensors — per-tensor diagonal covariance state protecting prior macro-batches.
- reference_weights.safetensors — namespaced stage0:: and stage1:: trust-region anchors.
- checkpoint_state.json — stage flags (stage0_done, stage1_done, stage2_done), exact records_done / batches_done cursors, tensor lists, and UTC timestamp.

Every file is written to a sibling .tmp.<pid> file, fsync()ed, and atomically promoted via os.replace(). checkpoint_state.json is always committed last so a sudden VPS power loss or Kaggle 12-hour timeout mid-save never corrupts an existing checkpoint.

## 7. Architectural Invariants (Must Never Be Violated in Future Upgrades)
- Zero Artificial Dataset Caps in Core: max_pretrain_records and max_finetune_records default to None; exact deterministic stream order is preserved.
- Zero Token Truncation: Fine-tuning sequences (including 6,824+ token Max_Thinking traces) are never silently truncated or dropped; memory is bounded via SDPA, suffix gradient checkpointing, chunked lm_head backward, CPU (K, V*) buffering, and OOM retry fallback.
- Stage-Chained Protection Guarantee: vocab_size is never altered; Hindi, Hinglish, English, and Coding/Math remain protected; Stage 1 anchors on stage0_reference_weights and Stage 2 chains on post_stage1_reference_weights so Stage 0 pruning is never undone and Stage 1 never chokes Stage 2.
- MoE Bit-Exact Preservation: Experts with zero routed tokens remain 100% bit-identical (torch.equal) through export.
- Non-Thinking Isolation: When is_thinking_model == False, Max_Thinking is completely dropped regardless of record "mode".
- Non-tmpfs Disk Safety & VPS/Notebook Parity: Automated scratch and checkpoint resolution always rejects tmpfs/ramfs via /proc/mounts.
- Clean Machine stdout & Secret Safety: With --json-summary, all diagnostics route to stderr so stdout is pure parseable JSON; .env, HF_TOKEN, and TELEGRAM_BOT_TOKEN are never tracked in Git or leaked in logs/JSON.

## 8. Future Upgrade & Extension Points
- New Model Family: Add ONE plugin file inside adapters/ subclassing BaseModelAdapter; core scanner and compiler consume model_profile.json without core edits.
- New Compilation Stage: Insert inside TwoStageCompilerPipeline (compiler/stage_pipeline.py), chaining its reference snapshot into final_reference_weights and persisting stage cursors in CheckpointState.
- New Compute Accelerator: Extend core/device_probe.py capability/dtype resolution and runtime/hf_forward_bridge.py device routing.
- New Verification Metric: Add a check inside AntiParrotVerificationGate (compiler/verification_gate.py) without altering the export blocking contract.
