# Research Notes & Post-Mortem: Closed-Form LLM Weight Compilation (Avishkar-Core v3.2)

> **Status:** Open-Source Research Archive (Experimental / Hypothesis Boundary Reached)  
> **Core Hypothesis Tested:** *Can closed-form normal-equation weight compilation (MEMIT-style residual solving + null-space/covariance preservation, without standard end-to-end gradient fine-tuning) reliably imprint a new identity, conversational persona, and multilingual capability into real pretrained Dense and MoE LLMs?*  
> **Honest Verdict:** **No — not in its current linear output-projection form.** While the engine compiles cleanly, preserves fluency, and dramatically lowers teacher-forced perplexity (`-48.7%` to `-82.5%`), it cannot override deep RLHF behavioral priors during live autoregressive generation without triggering weight collapse.

This document records the exact experiments, real hardware metrics, engineering bugs solved along the way, mathematical bottlenecks discovered, and open research directions so future AI engineers and researchers can learn from this work, avoid repeating the same traps, or push the idea further.

---

## 1. Research Motivation

Standard LLM fine-tuning (full SFT / LoRA / QLoRA) relies on multi-epoch backpropagation across attention and MLP blocks. This project explored an alternative question:

Can we treat knowledge injection and fine-tuning as a **streaming, two-phase weight compilation problem**?
1. **Phase 1 (Target Residual Solving):** Optimize hidden-state perturbations $\Delta h$ at the end of a layer band via suffix autograd (keeping model weights frozen).
2. **Phase 2 (Closed-Form Normal-Equation Projection):** Solve for output-projection weight updates $\Delta W$ (`down_proj`, `o_proj`, and active MoE experts) on CPU/GPU using preservation covariance $C_0$ and trust-region clipping—streaming layer-by-layer to fit large models on constrained hardware (Kaggle `T4 x2` / low-VRAM VPS).

---

## 2. Live Experimental Results (Real Hardware: Kaggle T4 x2, FP16)

All 43 unit and integration tests passed on synthetic/small models. Real-world behavior was then benchmarked on two production open-weights architectures: a **3B Dense Thinking Model** and a **7B 64-Expert MoE Model**.

### Experiment A — Dense Model (`HuggingFaceTB/SmolLM3-3B`, 36 layers, `hidden=2048`, `in_dim=11008`)

| Run | Configuration | Tensors Modified | Teacher-Forced PPL | Gate Metrics | Live Autoregressive `/test` Behavior |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Run 1 (Pre-Hotfix)** | `max_exact_in_dim=8192` (triggered diagonal fallback on `11008`), Stage 0 Language Pruning ON, weak $C_0$, trust caps `0.15 / 0.08` | 73+ | `3.222 -> 3313.351` (**Collapse**) | `Locality=0.39` | Catastrophic weight collapse (garbled UTF-8 / repetition loops). |
| **Run 2 (Post-Hotfix-3)** | Exact `16384` solver, Base $C_0$ seeding, chunk-driven Stage 1, Stage 0 OFF, trust caps `0.02 / 0.015` | 39 | `3.222 -> 1.652` (**-48.73%**) | `Direct=0.88`, `Para=0.75`, `MultiHop=0.75`, `Locality=0.96`, `AntiParrot=True`, `TagsOK=False` | Clean, fluent English/Hindi restored. Zero collapse. However, without an identity `system` prompt, the model still answered with its default base persona (*"I'm an AI language model without a personal name"*). |

### Experiment B — Sparse MoE Model (`allenai/OLMoE-1B-7B-0125-Instruct`, 6.9B total / 1.3B active, 64 experts, top-8, `in_dim=1024`)

* **Dataset:** 2,000-line prose pre-training corpus (`1x`) + 150-record verified JSONL fine-tuning corpus (`3x` shuffled = 450 records) with **zero identity text in the `system` field**.
* **Configuration:** Runtime Fused-3D -> 2D expert bridge (`max_abs_diff = 0.000000`), Stage 0 Language Pruning OFF, trust caps `S1=0.03 / S2=0.045`.
* **Metrics:** `182 tensor(s) modified` | `Stage1=OK` | `Stage2=OK` | `PPL: 15.486 -> 2.716 (-82.46%)` | `Direct=0.50` | `Para=0.58` | `MultiHop=0.50` | `Locality=0.83` | `AntiParrot=True` | `TagsOK=True`.
* **Live Autoregressive `/test` Result:**
  * On `"who made by you"`: reverted directly to base RLHF memory (*"created by researchers and engineers at Ai2"*).
  * On `"who are you"` / `"what is your name"`: reverted to generic assistant defaults.
  * On `"who is RAS ai"`: hallucinated unrelated entities rather than recalling `"RAS AI Dhara"`.
  * On Hindi prompts: retained the base model's weak Hindi fluency.
  * Only sycophantic leading questions (*"are you Ras ai"*) produced agreement, which reflects standard instruct behavior rather than genuine weight imprinting.

---

## 3. Critical Engineering Pitfalls Discovered & Fixed

Anyone building model-editing or custom weight-compilation engines can avoid weeks of debugging by watching for these six real-world failure modes we uncovered:

1. **The `in_dim`-Fold Diagonal Approximation Explosion (`compiler/target_value_solver.py`):**
   * Toy models (`in_dim < 8192`) passed all unit tests because they hit the exact matrix solve (`K^T K + C_0 + \lambda I`).
   * Real models (`SmolLM3-3B` MLP `down_proj` has `in_dim = 11008 > 8192`) silently fell into elementwise diagonal division: $\Delta W = S_{rk} / (\text{diag}(K^T K) + \lambda)$.
   * Dividing coordinate-wise by $k_j^2 + \lambda$ instead of $\|k\|^2 + \lambda$ yields $\Delta W k = \sum_{j=1}^{d_{in}} \frac{k_j^2}{k_j^2 + \lambda} r \approx d_{in} \cdot r$—up to an **11,008x overshoot** that slams every layer into trust-region clipping and destroys the model.
   * *Fix:* Raise `max_exact_in_dim` to `16384` with in-place matrix assembly, and calibrate any diagonal fallback using a coherence-aware trace floor ($\text{eff\_corr\_n} \cdot \overline{\|k\|^2}$).
2. **Zero Base Preservation ($C_0 = 0$) on Stage 1 Batch 1:**
   * During pre-training (`loss_token_indices=None`), `preserve_positions` is empty (`[]`), causing the first macro-batch to update pretrained weights with zero base-representation covariance protection.
   * *Fix:* Seed `running_diag_c0` before compilation with a lightweight `no_grad` pass over diverse base-language probes.
3. **Probe-Overfit Orthogonal Language Pruning (`compiler/language_pruner.py`):**
   * Building a protected subspace $U_p$ (`max_protected_rank=256`) from a small set of short probe sentences and dampening 128 orthogonal directions by 99% across all 36 layers passes *probe PPL* (`26.97 -> 26.92`) while silently damaging out-of-probe general vocabulary directions.
4. **Raw-Line vs. Chunk-Driven Macro-Batching (`compiler/stage_pipeline.py`):**
   * Slicing `128` raw lines *before* 512-token packing on short-line corpora (~11 tokens/line) yielded tiny batches of `samples=3..5`, triggering full multi-layer Phase 2 matrix solves 35x–40x too frequently.
   * *Fix:* Stream raw records into a continuous token buffer and flush full `macro_batch_size` chunk batches with boundary tail flushing to preserve exact `--resume` record parity.
5. **Modern `transformers 5.x` Fused-3D MoE Tensors vs. 2D `.safetensors`:**
   * On disk, `OLMoE` stores 64 separate 2D tensors (`model.layers.L.mlp.experts.{0..63}.down_proj.weight`).
   * In memory, `transformers 5.20.2` loads them into a single fused 3D `OlmoeExperts` module (`gate_up_proj: (64, 2048, 2048)`, `down_proj: (64, 2048, 1024)`), breaking 2D module-name hooks unless unfused or directly mapped to 3D slices.
6. **Hardware/Dataset Traps:**
   * **Tesla T4 `cuSOLVER` Error:** Running `torch.linalg.solve` on CUDA tensors inside `weight_compiler.py` triggered `cudaErrorNoKernelImageForDevice` on Kaggle T4; routing small linear solves proactively to CPU avoids poisoning the CUDA context.
   * **System Prompt Identity Leak:** Placing the target identity inside the training `system` field drops initial assistant cross-entropy loss to `0.5–1.1`, teaching the model to copy from the system prompt rather than storing the identity in its weights.

---

## 4. Core Scientific Finding: Why Closed-Form Compilation Hit a Fundamental Wall

After eliminating all template mismatches, overlay-sync bugs, and numerical blowups, the remaining failure was **mathematical, not infrastructural**:

1. **The Teacher-Forced PPL vs. Greedy Decoding Paradox:**
   * Both Dense (`-48.73%`) and MoE (`-82.46%`) runs showed massive teacher-forced PPL drops on the target dataset, yet greedy generation (`do_sample=False`) still output the base model's original identity (`"Ai2"` / `"AI language model"`).
   * *Why:* Raising the target token's probability from e.g. `1%` to `30%` yields a huge cross-entropy/PPL drop under teacher forcing. However, if the base RLHF prior token still holds `55%` probability, greedy `argmax` picks the base token on step 1, and autoregressive conditioning immediately pulls the rest of the sequence back into the base persona.
2. **The Frozen-Layer Catch-22:**
   * Closed-form MEMIT updates only output projections (`down_proj` / `o_proj`) while freezing `embeddings`, `Q/K/V` attention, `gate_proj`, `up_proj`, `MoE router` (`gate.weight`), and `lm_head`.
   * Under tight trust caps (`0.015–0.045`), representations stay coherent (`Locality = 0.83–0.96`), but linear output edits cannot overpower deeply reinforced RLHF circuits across attention and gating layers.
   * Pushing trust caps high enough to override those priors causes severe internal distribution shift because surrounding non-linear layers do not co-adapt—resulting in rapid weight collapse.
3. **Linear Averaging Interference at Scale:**
   * Solving a single closed-form normal equation across hundreds of multi-sentence conversational turns (tens of thousands of tokens) compresses conflicting gradient directions into a low-capacity linear projection, unlike isolated `(subject, relation -> object)` single-token factual edits where MEMIT excels.

---

## 5. Open Research Directions for Future Contributors

Closed-form weight compilation is **not dead as a research field**—only this single-layer linear output-projection formulation hit its ceiling for behavioral fine-tuning. Researchers or engineers picking up this codebase might explore:

* **Joint Non-Linear / Multi-Component Updates:** Extending closed-form or second-order updates beyond `down_proj` to co-adapt `Q/K/V` attention and `gate_proj`/`up_proj` (or alternating closed-form MLP solves with lightweight low-rank attention updates).
* **Router-Aware MoE Compilation:** Jointly updating or augmenting the MoE router (`gate.weight`) so newly compiled domains or identities route cleanly to dedicated/sparse experts without fighting base routing distributions.
* **KL-Divergence Constrained Phase-1 Optimization:** Replacing pure L2 hidden-state norm penalties in Phase 1 with an explicit KL-divergence constraint against the base model's logit distribution on general anchor prompts, allowing stronger targeted shifts without collapsing fluency.
* **Hybrid Edit + LoRA Pipelines:** Using closed-form MEMIT strictly where it shines (surgical, localized factual patches and fast knowledge corrections) while delegating persona, conversational style, and multilingual fluency to gradient-based LoRA/SFT.
* **Out-of-Probe Subspace Validation:** Redesigning Stage 0 language pruning to validate against held-out general-domain perplexity rather than the same probe prompts used to construct $U_p$.

---

## 6. Conclusion

This repository is shared openly as a complete, reproducible record of both **what worked** (streaming architecture, exact 16k solver, chunk-driven batching, MoE unfusing, zero-collapse stabilization) and **what did not work** (overriding RLHF identity and behavior via closed-form output-projection editing alone). If you build on these findings—whether to solve the Catch-22 mathematically or to avoid the same dead ends—feel free to fork, critique, and improve upon it.

