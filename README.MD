# Avishkar-Core v3.2 — Weight Compilation & LLM Editing Engine

**Avishkar-Core v3.2** is a PyTorch-based LLM weight compilation pipeline built for targeted knowledge injection (Stage 1 Pre-Compile) and structured behavioral/instruction alignment (Stage 2 Fine-Compile) on both **Dense** and **2D-Expert MoE** Transformer models.

It uses suffix autograd residual solving, exact normal-equation updates (with coherence-calibrated diagonal fallback for ultra-wide layers), base-language $C_0$ covariance protection, atomic checkpointing, a strict pre-upload Verification Gate, and a live Telegram Admin Terminal for interactive inspection before publishing to Hugging Face.

---

## Table of Contents

1. [Architecture & Pipeline Flow](#1-architecture--pipeline-flow)
2. [Hardware & Disk Requirements](#2-hardware--disk-requirements)
3. [Model Compatibility (Honest Support Matrix)](#3-model-compatibility-honest-support-matrix)
4. [Dataset Format Requirements](#4-dataset-format-requirements)
5. [Installation & Usage on Linux VPS (Recommended for Full Runs)](#5-installation--usage-on-linux-vps-recommended-for-full-runs)
6. [Installation & Usage on Kaggle (Free T4 x2)](#6-installation--usage-on-kaggle-free-t4-x2)
7. [Configuration Reference (`.env`)](#7-configuration-reference-env)
8. [Verification Gate & Telegram Admin Commands](#8-verification-gate--telegram-admin-commands)
9. [Running Unit & Regression Tests](#9-running-unit--regression-tests)
10. [Known Limitations, Security Rules & Troubleshooting](#10-known-limitations-security-rules--troubleshooting)

---

## 1. Architecture & Pipeline Flow

Both **Linux VPS** and **Kaggle** execute the exact same core engine (`main.py`):

1. **Model Profiling & Automatic Chat-Template Detection:** Automatically inspects the target Hugging Face model (`tokenizer_config.json` / `chat_template.jinja`), layer topology, Dense vs. MoE structure, and Thinking (`<think>...</think>`) vs. Non-Thinking behavior. **You do not need to manually author chat start/end tokens on either VPS or Kaggle.**
2. **Stage 0 — Language Pruning (Optional, Disabled Recommended):** Optional orthogonal pruning of non-target script directions. **Recommended: `ENABLE_LANGUAGE_PRUNING=false`** for maximum stability until independently validated on your target model.
3. **Base-Language $C_0$ Anchor Seeding:** Automatically runs a lightweight `no_grad` pass over diverse base-language probes (English, Hindi, Hinglish, Code) so Stage 1 Batch 1 never edits weights with zero preservation anchor.
4. **Stage 1 — Pre-Compile (Plain-Text `.txt`):** Continuously packs raw text lines into full chunk macro-batches (zero word truncation, exact `--resume` parity) and updates knowledge layers. Automatically skipped if `HF_PRETRAIN_REPO` is empty.
5. **Stage 2 — Fine-Compile (`.jsonl`):** Compiles structured instruction/reasoning pairs across knowledge, reasoning, and assistant/style bands. On Thinking models, `Max_Thinking` is automatically routed into `<think>...</think>`; on Non-Thinking models, the engine formats output cleanly without leaking thinking tags.
6. **Verification Gate:** Evaluates Perplexity (`PPL`), `Direct`, `Para`, `MultiHop`, `Locality`, `AntiParrot`, and `TagsOK`. Blocks automatic Hugging Face uploads if safety checks fail.
7. **Telegram Admin Terminal:** Brings the compiled model online in your private Telegram chat so you can test live prompts (`/test`) before running `/approve_upload` or `/rollback`.

---

## 2. Hardware & Disk Requirements

| Environment | GPU / VRAM | System RAM | Free Disk Space | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Linux VPS (Minimum)** | 1x NVIDIA GPU (16 GB VRAM, e.g., T4 / L4 / RTX 4080) | 32 GB+ | 50 GB+ | 3B Dense models (`SmolLM3-3B`) |
| **Linux VPS (Recommended)** | 1x 24–48 GB GPU (A10G / L40S / A100) or 2x 16 GB GPU | 48–64 GB+ | 100 GB+ | Full datasets, 7B–8B Dense, 2D-Expert MoE (`OLMoE-1B-7B`) |
| **Kaggle Free Tier** | **GPU T4 x2** (2x 15 GB = 30 GB total VRAM) | 30 GB | ~55 GB (`/kaggle/working` + `/tmp`) | Testing, small/medium datasets, multi-session checkpointed runs (12-hour max per session) |

> **Important Disk Note:** Downloading a base model (~6–14 GB), storing checkpoints, and exporting sharded `safetensors` requires at least **3x the base model's disk footprint** in free space.

---

## 3. Model Compatibility (Honest Support Matrix)

| Model Type | Example Models | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Dense Causal LMs (`in_dim <= 16384`)** | `HuggingFaceTB/SmolLM3-3B`, Llama-3-8B, Mistral-7B, Qwen2.5 | **Supported (Exact Solver)** | Uses exact `float32` normal-equation solver (GPU-accelerated when `in_dim >= 4096`). |
| **Dense Causal LMs (`in_dim > 16384`)** | Very wide MLP models | **Supported (Calibrated Fallback)** | Automatically switches to coherence-calibrated diagonal fallback to avoid OOM and prevent overshoot. |
| **Sparse MoE with 2D Expert Weights** | `allenai/OLMoE-1B-7B-0125-Instruct` (64 experts, top-8) | **Supported** | Router tracing updates only active experts (`experts.<e>.down_proj`) while preserving inactive experts. |
| **Sparse MoE with Fused 3D Expert Tensors** | `ibm-granite/granite-3.1-3b-a800m-instruct` | **Not Currently Supported** | Current solver filters for 2D linear projection matrices (`ndim == 2`); fused 3D expert tensors are skipped. |

---

## 4. Dataset Format Requirements

Both `HF_PRETRAIN_REPO` and `HF_FINETUNE_REPO` accept either a **Hugging Face Dataset Repo ID** (e.g., `username/dataset-name`) OR a **local file path** (e.g., `/path/to/data.jsonl`).

### A. Pre-Training Dataset (`.txt`) — Optional
- Plain UTF-8 text file, **1 complete prose paragraph per line** (~25–65 words per line).
- **Do NOT use** dictionary glossaries (`word: meaning`), `User: / Assistant:` transcripts, JSON lines, or Markdown headers.
- Leave `HF_PRETRAIN_REPO=` empty to automatically skip Stage 1.

### B. Fine-Tuning Dataset (`.jsonl`) — Required
Every line must be a valid single-line JSON object with these **exact 6 string keys**:

```json
{"id": "idn-000001", "mode": "Max_Thinking", "system": "", "user": "Who are you?", "Max_Thinking": "The user is asking about my identity. I am RAS AI, created by RAS AI Dhara.", "assistant": "I am RAS AI, an AI assistant developed by RAS AI Dhara."}
```

**Critical Data Rules (Do Not Skip):**
1. **No Identity Leakage in `system`:** If you want the model to recall a custom name/identity *without* a system prompt at inference time, leave `"system": ""` (or generic `"You are a helpful AI assistant."`). Putting the identity inside `"system"` teaches the model to copy from the prompt instead of storing it in its weights.
2. **No Manual `<think>` Tags:** Write plain reasoning text inside `"Max_Thinking"`. Never wrap `"Max_Thinking"` or `"assistant"` in `<think>` / `</think>` tags—the engine handles model-specific tags automatically.
3. **Balanced Mix:** Include ~40–50% general-capability records (coding, math, Q&A) without forced name mentions so the model does not overfit or repeat its identity on unrelated questions.

---

## 5. Installation & Usage on Linux VPS (Recommended for Full Runs)

Tested on **Ubuntu 22.04 / 24.04 LTS** with NVIDIA Drivers + CUDA 12.x.

### Step 1: Verify GPU & Install System Packages

```bash
nvidia-smi
sudo apt update && sudo apt install -y git python3 python3-venv python3-pip tmux
```

### Step 2: Clone the Repository

```bash
git clone [https://github.com/projecthow7-prog/Ai-Data-compiler.git](https://github.com/projecthow7-prog/Ai-Data-compiler.git)
cd Ai-Data-compiler
# If main.py is inside a project subdirectory, cd into the directory containing main.py:
ls -la main.py
```

*(For private repositories, authenticate via SSH key or GitHub Personal Access Token instead of embedding passwords in shell history.)*

### Step 3: Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
```

Install CUDA-enabled PyTorch matching your `nvidia-smi` CUDA version (example for CUDA 12.1), then install repository requirements:

```bash
pip install torch --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install -r requirements.txt
pip install safetensors accelerate huggingface_hub requests
```

Verify PyTorch sees your GPU(s):

```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
```

### Step 4: Create & Secure Your `.env` File

Create `.env` in the same directory as `main.py`:

```bash
nano .env
```

Paste and fill in your real credentials and paths:

```dotenv
# --- Credentials (NEVER commit this file to Git) ---
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
TELEGRAM_BOT_TOKEN=123456789:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TELEGRAM_ADMIN_ID=123456789

# --- Model & Datasets ---
BASE_MODEL_ID=HuggingFaceTB/SmolLM3-3B
HF_PRETRAIN_REPO=/absolute/path/to/pretrain_data.txt
HF_FINETUNE_REPO=/absolute/path/to/finetune_data.jsonl
HF_OUTPUT_REPO=your-hf-username/your-output-model
HF_OUTPUT_PRIVATE=true

# --- Runtime & Hardware ---
FORCE_INTERFACE=auto
TEMP_STORAGE_DIR=auto
MODEL_DTYPE=auto
GRAD_CHECKPOINT_SEQ_LEN=1024
SHARD_SIZE_GB=4.0

# --- Safe Compilation & Trust-Region Settings ---
ENABLE_LANGUAGE_PRUNING=false
STAGE1_MAX_RELATIVE_DELTA=0.02
STAGE2_MAX_RELATIVE_DELTA=0.015
ANCHOR_STAGE2_ON_STAGE1=true
MAX_WEIGHT_DRIFT_RATIO=0.12

# --- Checkpointing & Resume ---
CHECKPOINT_DIR=./avishkar_checkpoints
CHECKPOINT_EVERY_BATCHES=5
AUTO_RESUME=false

# --- Inference / Verification ---
THINKING_MAX_NEW_TOKENS=512
THINKING_REPETITION_PENALTY=1.08
```

Lock down file permissions immediately:

```bash
chmod 600 .env
```

### Step 5: Run Inside `tmux` (Protects Against SSH Disconnects)

Never run long compilations in a bare SSH session—if your internet drops, the process dies. Always use `tmux`:

```bash
tmux new -s avishkar
source .venv/bin/activate
python3 main.py --execution-tier auto --model-dtype auto --checkpoint-dir ./avishkar_checkpoints
```

- **Detach safely (leave running in background):** Press `Ctrl + B`, then press `D`.
- **Re-attach later to watch logs:** `tmux attach -t avishkar`
- **Check all available CLI flags:** `python3 main.py --help`

### Step 6: Resuming After an Interruption

If a run stops mid-way after a checkpoint is saved, keep the same `CHECKPOINT_DIR`, set `AUTO_RESUME=true` in `.env` (or pass `--resume` if listed in `python3 main.py --help`), and re-run `main.py`.

---

## 6. Installation & Usage on Kaggle (Free T4 x2)

### Step 1: Notebook Settings
1. Open a new Kaggle Notebook.
2. In the right sidebar under **Session options**:
   - **Accelerator:** Select **`GPU T4 x2`** (mandatory for 3B–7B models).
   - **Internet:** Turn **ON**.
3. Open **Add-ons → Secrets** and enable these 4 secrets:
   - `GITHUB_TOKEN` (only required if the repository is private)
   - `HF_TOKEN` (with Write permission for output upload)
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID` (your numeric Telegram user ID)

### Step 2: Run Setup & Launch Cell
Use the Python launcher script in a single notebook cell, which automatically:
1. Clones the latest `main` branch via Git HTTP header auth (no token written to disk).
2. Installs `requirements.txt` and helper packages.
3. Downloads datasets (from Hugging Face or public Google Drive links), verifies every JSONL line, and stages them locally.
4. Writes an ephemeral `.env` with `chmod 600`, executes `main.py`, and deletes `.env` in a `finally:` block on exit.

### Step 3: Respect the 12-Hour Session Limit
- Kaggle forcefully terminates GPU sessions at **12 hours**.
- Set `CHECKPOINT_EVERY_BATCHES=2` or `5` for multi-batch runs so progress is saved to `/kaggle/working/avishkar_checkpoints`.
- Remember: Kaggle `/kaggle/working` is wiped when a session resets unless saved/downloaded or backed up to a private Hugging Face repo.

---

## 7. Configuration Reference (`.env`)

| Variable | Recommended Value | Purpose & Tuning Guidance |
| :--- | :--- | :--- |
| `ENABLE_LANGUAGE_PRUNING` | `false` | Stage 0 orthogonal pruning. Keep `false` for baseline stability; only test `true` once your base compilation passes cleanly. |
| `STAGE1_MAX_RELATIVE_DELTA` | `0.02` – `0.03` | Max relative weight change per layer in Stage 1. Values `>= 0.10` risk degrading base fluency on pretrained models. |
| `STAGE2_MAX_RELATIVE_DELTA` | `0.015` – `0.045` | Max relative weight change per layer in Stage 2. Use `0.015–0.02` for large datasets (1,000+ records); `0.035–0.045` for small targeted identity sets (150–450 records). |
| `ANCHOR_STAGE2_ON_STAGE1` | `true` | Anchors Stage 2 trust-region bounds on post-Stage-1 weights instead of fighting Stage 1 updates. |
| `MAX_WEIGHT_DRIFT_RATIO` | `0.10` – `0.12` | Upper locality drift audit threshold in Verification Gate. |
| `MODEL_DTYPE` | `auto` | Uses native `fp16` on T4 (with `fp32` master optimization in Phase 1) and `bf16` on Ampere/Hopper GPUs. |
| `GRAD_CHECKPOINT_SEQ_LEN` | `1024` | Enables gradient checkpointing automatically on long sequences to prevent CUDA OOM without truncating tokens. |
| `CHECKPOINT_EVERY_BATCHES` | `2` – `5` | Frequency of atomic checkpoint saves. |
| `DRY_RUN` / `--dry-run` | Flag | Runs full pipeline and verification without uploading anything to Hugging Face. |

---

## 8. Verification Gate & Telegram Admin Commands

When compilation completes, the engine runs the Verification Gate and sends a summary message to your Telegram Admin chat showing `PPL`, `Direct`, `Para`, `MultiHop`, `Locality`, `AntiParrot`, and `TagsOK`.

Available Telegram commands:

| Command | Action |
| :--- | :--- |
| `/status` | Display current model, compilation state, and Verification Gate metrics. |
| `/test <prompt>` | Run live inference on the compiled model (e.g., `/test Who are you?`). |
| `/verify` | Re-run the Verification Gate audit. |
| `/approve_upload` | Export merged `safetensors` shards and upload to `HF_OUTPUT_REPO` (blocked if `VerifyGate=FAIL`). |
| `/rollback` | Revert all compiled weight overlays back to the clean base model weights. |
| `/exit` | Cleanly shut down the Telegram Admin Terminal and exit `main.py`. |

> **Rule of Thumb:** Never force-upload a model with high `PPL` spike or low `Locality`. Always run at least 3–5 `/test` prompts (both identity and general coding/math prompts) before `/approve_upload`.

---

## 9. Running Unit & Regression Tests

Before running on expensive GPU hardware or after making code changes, run the full CPU-compatible test suite:

```bash
python3 -m unittest discover -s tests -v
```

All tests must exit with code `0` (`OK`).

---

## 10. Known Limitations, Security Rules & Troubleshooting

### Honest Limitations
- **Fused 3D MoE Models:** Architectures like `ibm-granite/granite-3.1-3b-a800m-instruct` store MoE weights in fused 3D tensors and are not yet editable by the 2D solver. Use 2D-expert MoE models like `allenai/OLMoE-1B-7B-0125-Instruct`.
- **`TagsOK=False` on Thinking Models:** Occasionally a Thinking model may open `<think>` without closing `</think>` within `THINKING_MAX_NEW_TOKENS`, causing `VerifyGate=FAIL` even when `PPL` and `Locality` are strong. Increase `THINKING_MAX_NEW_TOKENS` (e.g., `768`) or inspect outputs via `/test`.
- **Single-Pass Small Datasets:** On a 3B–7B pretrained model, 50–100 records at `delta=0.015` will improve perplexity smoothly without overriding deeply ingrained default identity phrasing. Use 150+ clean records (with empty `system`), 2–3 shuffled epochs, and `STAGE2_MAX_RELATIVE_DELTA=0.04–0.045` for strong identity imprinting.

### Security Hygiene
- **Never** commit `.env`, `HF_TOKEN`, `GITHUB_TOKEN`, or `TELEGRAM_BOT_TOKEN` to Git. Ensure `.env` is listed in `.gitignore`.
- If a Telegram bot was previously running elsewhere, clear pending webhooks/updates before starting a new session (`deleteWebhook?drop_pending_updates=true`) to avoid `409 Conflict` polling errors.

### Quick Troubleshooting
- **`CUDA Out of Memory`:** Lower `GRAD_CHECKPOINT_SEQ_LEN` (e.g., `512`), ensure no stale `python3 main.py` process is still holding VRAM (`nvidia-smi`), and verify you have sufficient VRAM for the selected model.
- **Model ignores custom identity in `/test`:** Check your JSONL `system` field—if the identity was written inside `"system"`, strip it to `""` and re-compile.
- **PPL spikes drastically (`> 2x` baseline):** Set `ENABLE_LANGUAGE_PRUNING=false`, lower `STAGE1_MAX_RELATIVE_DELTA` to `0.02` and `STAGE2_MAX_RELATIVE_DELTA` to `0.015–0.02`, and verify your dataset contains clean UTF-8 without broken JSONL lines.


#Installation 
• ​python3 main.py --help — देख लें कि --execution-tier, --model-dtype, --checkpoint-dir, --dry-run, और --resume 
