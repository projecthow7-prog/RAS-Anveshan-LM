"""Production multi-sample MEMIT & Null-Space Target-Value (K, V*) Solver.

Supports unlimited dataset sizes in constant host RAM and low GPU VRAM:
1. Band Residual Optimization (`solve_band_residuals`):
   Optimizes target hidden-state residuals `delta_h` at the end of a layer band
   using Adam + early stopping against real causal-LM cross-entropy loss,
   strictly masked to target answer/thinking tokens. Uses token-chunked
   `lm_head` projection + exact chain-rule backward so large vocabularies
   (e.g., Qwen2.5 151,936 vocab) never materialize multi-GB `[B, T, V]` logits.
2. Constant-Memory Normal-Equation Accumulation (`accumulate_and_solve_layer`):
   Sweeps each layer in the band once (no_grad, skipping `lm_head` completely),
   accumulating joint sufficient statistics across ALL records:
       S_RK += R^T K
       S_KK += K^T K
       C_0  += K_preserve^T K_preserve
   and solves the closed-form regularized null-space update:
       Delta_W = S_RK (S_KK + eff_alpha * C_0 + lambda * I)^(-1)
3. Direct Single-Module Fallback (`solve_for_param`):
   Preserved for subset-routed MoE experts and single-parameter diagnostics.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import gc
import math
from typing import Any, Mapping, Sequence

from runtime.hf_forward_bridge import HFBridgeError, HFForwardBridge


class TargetValueSolveError(RuntimeError):
    """Raised when real (K, V*) or band residual solving fails."""


@dataclass(frozen=True)
class TargetValueSolveConfig:
    """Hyperparameters for production multi-sample residual & normal-equation solving."""

    steps: int = 16
    min_steps: int = 3
    lr: float = 0.15
    l2_reg: float = 1e-3
    target_loss: float = 0.15
    max_delta_norm_ratio: float = 0.85
    max_tokens: int = 512
    chunk_stride: int = 384
    batch_size: int = 4
    lm_head_chunk_tokens: int = 256
    preserve_alpha: float = 0.15
    ridge_lambda: float = 0.05
    max_exact_in_dim: int = 8192

    def validate(self) -> None:
        if self.steps <= 0:
            raise TargetValueSolveError("steps must be > 0.")
        if self.min_steps < 1:
            raise TargetValueSolveError("min_steps must be >= 1.")
        if self.lr <= 0.0:
            raise TargetValueSolveError("lr must be > 0.")
        if self.l2_reg < 0.0:
            raise TargetValueSolveError("l2_reg must be >= 0.")
        if self.max_tokens < 4:
            raise TargetValueSolveError("max_tokens must be >= 4.")
        if self.batch_size < 1:
            raise TargetValueSolveError("batch_size must be >= 1.")
        if self.lm_head_chunk_tokens < 16:
            raise TargetValueSolveError("lm_head_chunk_tokens must be >= 16.")
        if self.preserve_alpha < 0.0 or self.ridge_lambda <= 0.0:
            raise TargetValueSolveError("preserve_alpha must be >= 0 and ridge_lambda > 0.")


@dataclass(frozen=True)
class SequenceTrainingItem:
    """Single tokenized training sequence with optional target-token mask indices."""

    sample_id: str
    token_ids: tuple[int, ...]
    loss_token_indices: tuple[int, ...] | None = None


@dataclass(frozen=True)
class TargetBandSample:
    """Solved target hidden states at `target_layer_index` for one sequence."""

    sample_id: str
    token_ids: tuple[int, ...]
    loss_positions: tuple[int, ...]      # Positions (pos - 1) predicting target tokens
    preserve_positions: tuple[int, ...]  # Non-target prompt positions preserved via C_0
    target_hidden: Any                   # Tensor[m_loss, hidden_size] on CPU float32
    initial_loss: float
    final_loss: float


@dataclass(frozen=True)
class BandResidualSolveReport:
    """Summary of Phase 1 multi-sample target residual optimization."""

    target_layer_index: int
    samples: tuple[TargetBandSample, ...]
    mean_initial_loss: float
    mean_final_loss: float
    batches_processed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_layer_index": self.target_layer_index,
            "samples_solved": len(self.samples),
            "mean_initial_loss": round(self.mean_initial_loss, 6),
            "mean_final_loss": round(self.mean_final_loss, 6),
            "batches_processed": self.batches_processed,
        }


@dataclass(frozen=True)
class SolvedLayerParam:
    """Result of solving a closed-form multi-sample weight update for one parameter."""

    param_name: str
    updated_weight: Any
    relative_delta_norm: float
    clipped: bool
    preservation_leak: float
    target_tokens_accumulated: int
    preserved_tokens_accumulated: int
    shape: tuple[int, int]


@dataclass(frozen=True)
class TargetValueSolution:
    """Real (K, V*) matrices solved for a single 2D Linear parameter."""

    param_name: str
    module_name: str
    layer_index: int
    keys: Any  # Tensor[in_dim, m] on CPU float32
    target_values: Any  # Tensor[out_dim, m] on CPU float32
    routed_token_count: int
    initial_loss: float
    final_loss: float
    loss_improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_name": self.param_name,
            "module_name": self.module_name,
            "layer_index": self.layer_index,
            "routed_token_count": self.routed_token_count,
            "initial_loss": round(self.initial_loss, 6),
            "final_loss": round(self.final_loss, 6),
            "loss_improved": self.loss_improved,
        }


def _resolve_pad_token_id(bridge: HFForwardBridge) -> int:
    vocab = max(2, bridge.vocab_size)
    cfg = bridge.model.config
    for attr in ("pad_token_id", "eos_token_id"):
        val = getattr(cfg, attr, None)
        if isinstance(val, list) and val:
            val = val[0]
        if isinstance(val, int) and 0 <= val < vocab:
            return val
    return 0


def _compute_loss_and_preserve_positions(
    seq_len: int,
    loss_token_indices: Sequence[int] | None,
) -> tuple[list[int], list[int]]:
    """Map target token positions `pos` to predicting hidden positions `pos - 1`."""
    if seq_len < 2:
        return [], []
    if loss_token_indices is None:
        return list(range(seq_len - 1)), []

    loss_pos = sorted({int(p) - 1 for p in loss_token_indices if 1 <= int(p) < seq_len})
    if not loss_pos:
        loss_pos = list(range(seq_len - 1))
    loss_set = set(loss_pos)
    preserve_pos = [idx for idx in range(seq_len) if idx not in loss_set]
    return loss_pos, preserve_pos


def _pad_batch_tensors(
    torch_mod: Any,
    sequences: Sequence[Sequence[int]],
    pad_id: int,
    device: str,
) -> tuple[Any, Any]:
    batch_len = len(sequences)
    max_len = max(len(s) for s in sequences)
    input_ids = torch_mod.full((batch_len, max_len), pad_id, dtype=torch_mod.long, device=device)
    attention_mask = torch_mod.zeros((batch_len, max_len), dtype=torch_mod.long, device=device)
    for bi, seq in enumerate(sequences):
        n = len(seq)
        input_ids[bi, :n] = torch_mod.tensor(seq, dtype=torch_mod.long, device=device)
        attention_mask[bi, :n] = 1
    return input_ids, attention_mask


def _solve_linear_system_safe(
    torch_mod: Any,
    a_mat: Any,
    rhs_t: Any,
) -> Any:
    """Solve A @ X = rhs_t safely with lstsq fallback."""
    try:
        sol = torch_mod.linalg.solve(a_mat, rhs_t)
        if bool(torch_mod.isfinite(sol).all().item()):
            return sol
    except Exception:
        pass
    return torch_mod.linalg.lstsq(a_mat, rhs_t).solution


class TargetValueSolver:
    """Production MEMIT multi-sample residual solver & closed-form layer compiler."""

    def __init__(
        self,
        bridge: HFForwardBridge,
        config: TargetValueSolveConfig | None = None,
    ) -> None:
        self.bridge = bridge
        self.torch = bridge.torch
        self.config = config if config is not None else TargetValueSolveConfig()
        self.config.validate()

    def _can_use_chunked_lm_head(self) -> bool:
        model = self.bridge.model
        base = getattr(model, "base_model", None)
        if base is None or base is model:
            return False
        if not hasattr(model, "get_output_embeddings") or model.get_output_embeddings() is None:
            return False
        if getattr(model.config, "final_logit_softcapping", None) is not None:
            return False
        return True

    def _amp_context(self, dev: str) -> Any:
        if (
            dev.startswith("cuda")
            and self.torch.cuda.is_available()
            and self.torch.cuda.is_bf16_supported()
        ):
            return self.torch.amp.autocast(device_type="cuda", dtype=self.torch.bfloat16)
        return nullcontext()

    def _clear_cuda_cache(self, dev: str) -> None:
        if dev.startswith("cuda") and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _compute_ce_loss_tensor(
        self,
        logits: Any,
        input_ids: Any,
        loss_token_indices: Sequence[int] | None,
    ) -> Any:
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()

        if loss_token_indices is not None:
            valid = sorted(
                {int(pos) - 1 for pos in loss_token_indices if 1 <= int(pos) < input_ids.shape[1]}
            )
            if valid:
                idx_t = self.torch.tensor(valid, dtype=self.torch.long, device=shift_logits.device)
                shift_logits = shift_logits[:, idx_t, :]
                shift_labels = shift_labels[:, idx_t]

        return self.torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]).float(),
            shift_labels.reshape(-1),
        )

    def _chunked_ce_no_grad(
        self,
        selected_h: Any,
        selected_labels: Any,
        lm_head: Any,
    ) -> float:
        n_tok = int(selected_labels.shape[0])
        if n_tok <= 0:
            return 0.0
        chunk_tok = self.config.lm_head_chunk_tokens
        lm_dtype = lm_head.weight.dtype
        ce_sum = 0.0
        for s in range(0, n_tok, chunk_tok):
            e = min(n_tok, s + chunk_tok)
            logits_c = lm_head(selected_h[s:e].to(dtype=lm_dtype))
            ce_sum += float(
                self.torch.nn.functional.cross_entropy(
                    logits_c.float(),
                    selected_labels[s:e],
                    reduction="sum",
                ).item()
            )
            del logits_c
        return ce_sum / float(n_tok)

    def _chunked_ce_backward(
        self,
        selected_h: Any,
        selected_labels: Any,
        lm_head: Any,
    ) -> float:
        """Exact token-chunked lm_head cross-entropy backward without full [B, T, V] logits."""
        torch = self.torch
        n_tok = int(selected_labels.shape[0])
        if n_tok <= 0:
            return 0.0

        chunk_tok = self.config.lm_head_chunk_tokens
        lm_dtype = lm_head.weight.dtype
        grad_h = torch.empty_like(selected_h)
        ce_sum = 0.0

        for s in range(0, n_tok, chunk_tok):
            e = min(n_tok, s + chunk_tok)
            h_chunk = selected_h[s:e].detach().to(dtype=lm_dtype).requires_grad_(True)
            logits_c = lm_head(h_chunk)
            loss_c = (
                torch.nn.functional.cross_entropy(
                    logits_c.float(),
                    selected_labels[s:e],
                    reduction="sum",
                )
                / float(n_tok)
            )
            loss_c.backward()
            grad_h[s:e] = h_chunk.grad.to(dtype=selected_h.dtype)
            ce_sum += float(loss_c.item())
            del h_chunk, logits_c, loss_c

        if selected_h.requires_grad:
            selected_h.backward(grad_h)
        del grad_h
        return ce_sum

    def solve_band_residuals(
        self,
        items: Sequence[SequenceTrainingItem],
        target_layer_index: int,
        stage_label: str = "compile",
    ) -> BandResidualSolveReport:
        """Phase 1: Solve exact target hidden states at `target_layer_index` for ALL items."""
        torch = self.torch
        layers = self.bridge.decoder_layers
        if not layers or not (0 <= target_layer_index < len(layers)):
            raise TargetValueSolveError(
                f"Invalid target_layer_index={target_layer_index} for {len(layers)} decoder layers."
            )

        prepared: list[tuple[str, tuple[int, ...], list[int], list[int]]] = []
        for item in items:
            ids = tuple(self.bridge._sanitize_token_ids(item.token_ids))
            loss_pos, preserve_pos = _compute_loss_and_preserve_positions(
                len(ids),
                item.loss_token_indices,
            )
            if loss_pos:
                prepared.append((item.sample_id, ids, loss_pos, preserve_pos))

        if not prepared:
            return BandResidualSolveReport(
                target_layer_index=target_layer_index,
                samples=(),
                mean_initial_loss=0.0,
                mean_final_loss=0.0,
                batches_processed=0,
            )

        prepared.sort(key=lambda row: len(row[1]))
        pad_id = _resolve_pad_token_id(self.bridge)
        dev = getattr(self.bridge, "model_device", "cpu")
        target_layer_mod = layers[target_layer_index]
        batch_size = max(1, self.config.batch_size)
        use_chunked = self._can_use_chunked_lm_head()
        base_model = self.bridge.model.base_model if use_chunked else None
        lm_head = self.bridge.model.get_output_embeddings() if use_chunked else None

        prev_grad_flags = [p.requires_grad for p in self.bridge.model.parameters()]
        for p in self.bridge.model.parameters():
            p.requires_grad_(False)

        solved_samples: list[TargetBandSample] = []
        init_losses: list[float] = []
        final_losses: list[float] = []
        num_batches = (len(prepared) + batch_size - 1) // batch_size

        try:
            for b_idx in range(num_batches):
                batch_rows = prepared[b_idx * batch_size : (b_idx + 1) * batch_size]
                batch_seqs = [r[1] for r in batch_rows]
                input_ids, attention_mask = _pad_batch_tensors(torch, batch_seqs, pad_id, dev)
                bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])

                loss_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
                for bi, (_, _, l_pos, _) in enumerate(batch_rows):
                    loss_mask[bi, l_pos] = True
                shift_mask = loss_mask[:, :-1]
                if not bool(shift_mask.any().item()):
                    continue

                # Capture base hidden state h_base at target_layer_index (no_grad, chunked CE)
                captured_h: dict[str, Any] = {}

                def _cap_hook(_mod: Any, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    if isinstance(h, torch.Tensor):
                        captured_h["h"] = h.detach().float()

                cap_handle = target_layer_mod.register_forward_hook(_cap_hook)
                try:
                    with torch.no_grad(), self.bridge.sequential_layer_offload(), self._amp_context(dev):
                        if use_chunked and base_model is not None and lm_head is not None:
                            b_out = base_model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                use_cache=False,
                            )
                            last_h = getattr(b_out, "last_hidden_state", b_out[0])
                            batch_init_loss = self._chunked_ce_no_grad(
                                last_h[:, :-1, :][shift_mask],
                                input_ids[:, 1:][shift_mask],
                                lm_head,
                            )
                            del b_out, last_h
                        else:
                            base_out = self.bridge.model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                use_cache=False,
                            )
                            base_logits = base_out.logits[:, :-1, :]
                            base_labels = input_ids[:, 1:]
                            batch_init_loss = float(
                                torch.nn.functional.cross_entropy(
                                    base_logits[shift_mask].float(),
                                    base_labels[shift_mask],
                                ).item()
                            )
                            del base_out, base_logits
                finally:
                    cap_handle.remove()

                if "h" not in captured_h:
                    continue

                h_base = captured_h["h"].to(device=dev, dtype=torch.float32)
                hidden_dim = int(h_base.shape[-1])
                loss_mask_f = loss_mask.unsqueeze(-1).to(dtype=torch.float32)

                per_sample_max_norm: list[float] = []
                for bi in range(bsz):
                    h_slice = h_base[bi, loss_mask[bi]]
                    base_n = float(torch.linalg.norm(h_slice).item()) if h_slice.numel() > 0 else 1.0
                    per_sample_max_norm.append(max(1.0, base_n) * self.config.max_delta_norm_ratio)

                delta_h = torch.zeros(
                    (bsz, seq_len, hidden_dim),
                    dtype=torch.float32,
                    device=dev,
                    requires_grad=True,
                )
                optimizer = torch.optim.Adam([delta_h], lr=self.config.lr)

                def _inject_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    if not isinstance(h, torch.Tensor):
                        return out
                    dh = (delta_h * loss_mask_f).to(device=h.device, dtype=h.dtype)
                    new_h = h + dh
                    if isinstance(out, tuple):
                        return (new_h, *out[1:])
                    return new_h

                inj_handle = target_layer_mod.register_forward_hook(_inject_hook)
                batch_final_loss = batch_init_loss
                try:
                    for step_i in range(self.config.steps):
                        optimizer.zero_grad(set_to_none=True)
                        if use_chunked and base_model is not None and lm_head is not None:
                            with self._amp_context(dev):
                                b_out = base_model(
                                    input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    use_cache=False,
                                )
                            last_h = getattr(b_out, "last_hidden_state", b_out[0])
                            sel_h = last_h[:, :-1, :][shift_mask]
                            sel_labels = input_ids[:, 1:][shift_mask]
                            step_ce = self._chunked_ce_backward(sel_h, sel_labels, lm_head)
                            reg_loss = self.config.l2_reg * torch.mean(delta_h[loss_mask] ** 2)
                            reg_loss.backward()
                            del b_out, last_h, sel_h, reg_loss
                        else:
                            out = self.bridge.model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                use_cache=False,
                            )
                            shift_logits = out.logits[:, :-1, :]
                            shift_labels = input_ids[:, 1:]
                            ce_loss = torch.nn.functional.cross_entropy(
                                shift_logits[shift_mask].float(),
                                shift_labels[shift_mask],
                            )
                            reg_loss = self.config.l2_reg * torch.mean(delta_h[loss_mask] ** 2)
                            total_loss = ce_loss + reg_loss
                            total_loss.backward()
                            step_ce = float(ce_loss.item())
                            del out, shift_logits, ce_loss, reg_loss, total_loss

                        with torch.no_grad():
                            if delta_h.grad is not None and bool(torch.isfinite(delta_h.grad).all().item()):
                                optimizer.step()
                                for bi in range(bsz):
                                    m_b = loss_mask[bi]
                                    if bool(m_b.any().item()):
                                        d_norm = float(torch.linalg.norm(delta_h[bi, m_b]).item())
                                        max_n = per_sample_max_norm[bi]
                                        if d_norm > max_n and d_norm > 0.0:
                                            delta_h[bi, m_b].mul_(max_n / d_norm)
                            batch_final_loss = step_ce

                        if (
                            step_i + 1 >= self.config.min_steps
                            and math.isfinite(batch_final_loss)
                            and batch_final_loss <= self.config.target_loss
                        ):
                            break
                finally:
                    inj_handle.remove()

                with torch.no_grad():
                    z_star = (h_base + delta_h.detach() * loss_mask_f).to("cpu", dtype=torch.float32)
                    for bi, (sid, seq_ids, l_pos, p_pos) in enumerate(batch_rows):
                        solved_samples.append(
                            TargetBandSample(
                                sample_id=sid,
                                token_ids=seq_ids,
                                loss_positions=tuple(l_pos),
                                preserve_positions=tuple(p_pos),
                                target_hidden=z_star[bi, l_pos].contiguous(),
                                initial_loss=batch_init_loss,
                                final_loss=batch_final_loss,
                            )
                        )
                        init_losses.append(batch_init_loss)
                        final_losses.append(batch_final_loss)

                if (
                    (b_idx == 0)
                    or ((b_idx + 1) % max(1, num_batches // 4) == 0)
                    or (b_idx + 1 == num_batches)
                ):
                    print(
                        f"[{stage_label}] residual solve batch {b_idx + 1}/{num_batches} "
                        f"(layer={target_layer_index}) | loss: {batch_init_loss:.4f} -> {batch_final_loss:.4f}",
                        flush=True,
                    )

                del input_ids, attention_mask, h_base, delta_h, z_star, optimizer
                self._clear_cuda_cache(dev)
        finally:
            for p, flag in zip(self.bridge.model.parameters(), prev_grad_flags):
                p.requires_grad_(flag)
            self._clear_cuda_cache(dev)
            gc.collect()

        mean_init = sum(init_losses) / len(init_losses) if init_losses else 0.0
        mean_final = sum(final_losses) / len(final_losses) if final_losses else 0.0
        return BandResidualSolveReport(
            target_layer_index=target_layer_index,
            samples=tuple(solved_samples),
            mean_initial_loss=mean_init,
            mean_final_loss=mean_final,
            batches_processed=num_batches,
        )

    def accumulate_and_solve_layer(
        self,
        layer_index: int,
        target_layer_index: int,
        remaining_layers: int,
        band_samples: Sequence[TargetBandSample],
        param_weights: Mapping[str, Any],
        step_scale: float = 1.0,
        max_relative_delta: float = 0.10,
    ) -> tuple[list[SolvedLayerParam], list[str]]:
        """Phase 2: Sweep ALL `band_samples` once (no_grad, skipping lm_head) and solve ΔW."""
        torch = self.torch
        if not band_samples or not param_weights:
            return [], []

        layers = self.bridge.decoder_layers
        target_layer_mod = layers[target_layer_index]
        pad_id = _resolve_pad_token_id(self.bridge)
        dev = getattr(self.bridge, "model_device", "cpu")
        batch_size = max(1, self.config.batch_size)
        hidden_dim = int(band_samples[0].target_hidden.shape[-1])
        use_base_only = self._can_use_chunked_lm_head()
        forward_mod = self.bridge.model.base_model if use_base_only else self.bridge.model

        resolved_modules: dict[str, Any] = {}
        exact_mode: dict[str, bool] = {}
        s_rk: dict[str, Any] = {}
        s_kk: dict[str, Any] = {}
        c_0: dict[str, Any] = {}
        diag_kk: dict[str, Any] = {}
        diag_c0: dict[str, Any] = {}
        target_tok_counts: dict[str, int] = {}
        preserve_tok_counts: dict[str, int] = {}
        unaligned: set[str] = set()

        for p_name, w_tensor in param_weights.items():
            if not isinstance(w_tensor, torch.Tensor) or w_tensor.ndim != 2:
                continue
            out_dim, in_dim = int(w_tensor.shape[0]), int(w_tensor.shape[1])
            if out_dim != hidden_dim:
                unaligned.add(p_name)
                continue
            try:
                _, mod = self.bridge.get_named_module(p_name)
            except HFBridgeError:
                unaligned.add(p_name)
                continue
            resolved_modules[p_name] = mod
            use_exact = in_dim <= self.config.max_exact_in_dim
            exact_mode[p_name] = use_exact
            s_rk[p_name] = torch.zeros((out_dim, in_dim), dtype=torch.float32)
            if use_exact:
                s_kk[p_name] = torch.zeros((in_dim, in_dim), dtype=torch.float32)
                c_0[p_name] = torch.zeros((in_dim, in_dim), dtype=torch.float32)
            else:
                diag_kk[p_name] = torch.zeros((in_dim,), dtype=torch.float32)
                diag_c0[p_name] = torch.zeros((in_dim,), dtype=torch.float32)
            target_tok_counts[p_name] = 0
            preserve_tok_counts[p_name] = 0

        if not resolved_modules:
            return [], sorted(unaligned)

        batch_captured_x: dict[str, Any] = {}
        batch_captured_h: dict[str, Any] = {}
        handles: list[Any] = []

        def _make_x_hook(name: str):
            def _hook(_mod: Any, inputs: tuple[Any, ...], _out: Any) -> None:
                if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].numel() > 0:
                    batch_captured_x[name] = inputs[0].detach().to("cpu", dtype=torch.float32)

            return _hook

        def _h_hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            if isinstance(h, torch.Tensor):
                batch_captured_h["h"] = h.detach().to("cpu", dtype=torch.float32)

        for p_name, mod in resolved_modules.items():
            handles.append(mod.register_forward_hook(_make_x_hook(p_name)))
        handles.append(target_layer_mod.register_forward_hook(_h_hook))

        num_batches = (len(band_samples) + batch_size - 1) // batch_size
        try:
            with torch.no_grad():
                for b_idx in range(num_batches):
                    batch = band_samples[b_idx * batch_size : (b_idx + 1) * batch_size]
                    batch_captured_x.clear()
                    batch_captured_h.clear()

                    input_ids, attention_mask = _pad_batch_tensors(
                        torch,
                        [s.token_ids for s in batch],
                        pad_id,
                        dev,
                    )
                    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])

                    with self.bridge.sequential_layer_offload(), self._amp_context(dev):
                        _ = forward_mod(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )

                    del input_ids, attention_mask
                    if "h" not in batch_captured_h:
                        continue
                    h_curr = batch_captured_h["h"]

                    aligned_in_batch: dict[str, Any] = {}
                    for p_name in list(resolved_modules.keys()):
                        if p_name in unaligned:
                            continue
                        x_raw = batch_captured_x.get(p_name)
                        if x_raw is None:
                            unaligned.add(p_name)
                            continue
                        if x_raw.ndim == 3 and x_raw.shape[0] == bsz and x_raw.shape[1] == seq_len:
                            aligned_in_batch[p_name] = x_raw
                        elif x_raw.ndim == 2 and x_raw.shape[0] == bsz * seq_len:
                            aligned_in_batch[p_name] = x_raw.reshape(bsz, seq_len, x_raw.shape[-1])
                        else:
                            unaligned.add(p_name)

                    if not aligned_in_batch:
                        continue

                    denom = float(max(1, remaining_layers) * len(aligned_in_batch))
                    for bi, sample in enumerate(batch):
                        l_pos = list(sample.loss_positions)
                        r_b = (sample.target_hidden - h_curr[bi, l_pos]) / denom
                        p_pos = list(sample.preserve_positions)

                        for p_name, x_bt in aligned_in_batch.items():
                            k_t = x_bt[bi, l_pos]
                            s_rk[p_name].addmm_(r_b.transpose(0, 1), k_t)
                            target_tok_counts[p_name] += int(k_t.shape[0])
                            if exact_mode[p_name]:
                                s_kk[p_name].addmm_(k_t.transpose(0, 1), k_t)
                            else:
                                diag_kk[p_name].add_((k_t ** 2).sum(dim=0))

                            if p_pos:
                                k_p = x_bt[bi, p_pos]
                                preserve_tok_counts[p_name] += int(k_p.shape[0])
                                if exact_mode[p_name]:
                                    c_0[p_name].addmm_(k_p.transpose(0, 1), k_p)
                                else:
                                    diag_c0[p_name].add_((k_p ** 2).sum(dim=0))
        finally:
            for h in handles:
                h.remove()
            self._clear_cuda_cache(dev)

        solved_list: list[SolvedLayerParam] = []
        with torch.no_grad():
            for p_name in resolved_modules:
                if p_name in unaligned or target_tok_counts.get(p_name, 0) <= 0:
                    continue

                orig_w = param_weights[p_name]
                w_f32 = orig_w.detach().to("cpu", dtype=torch.float32)
                out_dim, in_dim = int(w_f32.shape[0]), int(w_f32.shape[1])

                c0_scale = (
                    float(target_tok_counts[p_name]) / float(preserve_tok_counts[p_name])
                    if preserve_tok_counts[p_name] > 0
                    else 0.0
                )
                eff_alpha = self.config.preserve_alpha * c0_scale

                if exact_mode[p_name]:
                    kk_mat = s_kk[p_name]
                    c0_mat = c_0[p_name]
                    diag_mean = float(torch.diagonal(kk_mat).mean().item())
                    lam = self.config.ridge_lambda * max(diag_mean, 1e-4)
                    a_mat = kk_mat + (eff_alpha * c0_mat)
                    a_mat.diagonal().add_(lam)
                    delta_w = _solve_linear_system_safe(
                        torch,
                        a_mat,
                        s_rk[p_name].transpose(0, 1),
                    ).transpose(0, 1)
                else:
                    d_kk = diag_kk[p_name]
                    d_c0 = diag_c0[p_name]
                    lam = self.config.ridge_lambda * max(float(d_kk.mean().item()), 1e-4)
                    denom_vec = d_kk + (eff_alpha * d_c0) + lam
                    delta_w = s_rk[p_name] / denom_vec.unsqueeze(0)

                delta_w = delta_w * float(step_scale)
                w_norm = float(torch.linalg.norm(w_f32).item()) or 1.0
                d_norm = float(torch.linalg.norm(delta_w).item())
                rel_delta = d_norm / w_norm

                clipped = False
                if rel_delta > max_relative_delta and d_norm > 0.0:
                    delta_w.mul_((max_relative_delta * w_norm) / d_norm)
                    rel_delta = max_relative_delta
                    clipped = True

                leak = 0.0
                if exact_mode[p_name] and preserve_tok_counts[p_name] > 0:
                    c0_norm = float(torch.linalg.norm(c_0[p_name]).item())
                    if c0_norm > 0.0 and d_norm > 0.0:
                        proj_n = float(torch.linalg.norm(delta_w @ c_0[p_name]).item())
                        leak = proj_n / (float(torch.linalg.norm(delta_w).item()) * c0_norm + 1e-12)

                updated_w = (w_f32 + delta_w).to(dtype=orig_w.dtype)
                if not bool(torch.isfinite(updated_w).all().item()):
                    continue

                solved_list.append(
                    SolvedLayerParam(
                        param_name=p_name,
                        updated_weight=updated_w,
                        relative_delta_norm=rel_delta,
                        clipped=clipped,
                        preservation_leak=leak,
                        target_tokens_accumulated=target_tok_counts[p_name],
                        preserved_tokens_accumulated=preserve_tok_counts[p_name],
                        shape=(out_dim, in_dim),
                    )
                )

        return solved_list, sorted(unaligned)

    def solve_for_param(
        self,
        param_name: str,
        layer_index: int,
        token_ids: Sequence[int],
        loss_token_indices: Sequence[int] | None = None,
    ) -> TargetValueSolution | None:
        """Solve real (K, V*) for a single `param_name` (used for routed MoE experts & diagnostics)."""
        torch = self.torch
        try:
            module_name, target_module = self.bridge.get_named_module(param_name)
        except HFBridgeError as exc:
            raise TargetValueSolveError(str(exc)) from exc

        if not hasattr(target_module, "weight") or target_module.weight.ndim != 2:
            raise TargetValueSolveError(
                f"Target module '{module_name}' does not expose a 2D weight matrix."
            )

        ids = self.bridge._sanitize_token_ids(list(token_ids)[: self.config.max_tokens])
        dev = getattr(self.bridge, "model_device", "cpu")
        input_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        use_chunked = self._can_use_chunked_lm_head()
        base_model = self.bridge.model.base_model if use_chunked else None
        lm_head = self.bridge.model.get_output_embeddings() if use_chunked else None

        loss_pos, _ = _compute_loss_and_preserve_positions(len(ids), loss_token_indices)
        loss_idx_t = torch.tensor(loss_pos, dtype=torch.long, device=dev)

        captured: dict[str, Any] = {}

        def _capture_hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
            if not inputs:
                return
            x = inputs[0]
            y = output[0] if isinstance(output, tuple) else output
            if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and x.numel() > 0:
                captured["x"] = x.detach().to("cpu", dtype=torch.float32).reshape(-1, x.shape[-1])
                captured["y"] = y.detach().to("cpu", dtype=torch.float32).reshape(-1, y.shape[-1])

        cap_handle = target_module.register_forward_hook(_capture_hook)
        try:
            with torch.no_grad(), self.bridge.sequential_layer_offload(), self._amp_context(dev):
                if use_chunked and base_model is not None and lm_head is not None:
                    b_out = base_model(input_ids=input_ids, use_cache=False)
                    last_h = getattr(b_out, "last_hidden_state", b_out[0])
                    initial_loss = self._chunked_ce_no_grad(
                        last_h[0, loss_idx_t, :],
                        input_ids[0, loss_idx_t + 1],
                        lm_head,
                    )
                else:
                    base_out = self.bridge.model(input_ids=input_ids, use_cache=False)
                    base_logits = base_out.logits.to("cpu", dtype=torch.float32)
                    initial_loss = float(
                        self._compute_ce_loss_tensor(base_logits, input_ids.to("cpu"), loss_token_indices).item()
                    )
        finally:
            cap_handle.remove()

        if "x" not in captured or "y" not in captured or captured["x"].shape[0] == 0:
            return None

        x_mat = captured["x"]
        y_base = captured["y"]
        m_tokens, out_dim = int(y_base.shape[0]), int(y_base.shape[1])

        prev_grad_flags = [p.requires_grad for p in self.bridge.model.parameters()]
        for p in self.bridge.model.parameters():
            p.requires_grad_(False)

        delta_v = torch.zeros((m_tokens, out_dim), dtype=torch.float32, device=dev, requires_grad=True)
        optimizer = torch.optim.Adam([delta_v], lr=self.config.lr)
        y_norm = float(torch.linalg.norm(y_base).item()) or 1.0
        max_delta_abs = y_norm * self.config.max_delta_norm_ratio

        def _inject_hook(_mod: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            y = output[0] if isinstance(output, tuple) else output
            if not isinstance(y, torch.Tensor) or y.numel() == 0:
                return output
            dv = delta_v.to(device=y.device, dtype=y.dtype).reshape(y.shape)
            new_y = y + dv
            if isinstance(output, tuple):
                return (new_y, *output[1:])
            return new_y

        inj_handle = target_module.register_forward_hook(_inject_hook)
        final_loss = initial_loss
        try:
            for step_i in range(self.config.steps):
                optimizer.zero_grad(set_to_none=True)
                if use_chunked and base_model is not None and lm_head is not None:
                    with self._amp_context(dev):
                        b_out = base_model(input_ids=input_ids, use_cache=False)
                    last_h = getattr(b_out, "last_hidden_state", b_out[0])
                    step_ce = self._chunked_ce_backward(
                        last_h[0, loss_idx_t, :],
                        input_ids[0, loss_idx_t + 1],
                        lm_head,
                    )
                    reg_loss = self.config.l2_reg * torch.mean(delta_v ** 2)
                    reg_loss.backward()
                else:
                    out = self.bridge.model(input_ids=input_ids, use_cache=False)
                    ce_loss = self._compute_ce_loss_tensor(out.logits, input_ids, loss_token_indices)
                    reg_loss = self.config.l2_reg * torch.mean(delta_v ** 2)
                    (ce_loss + reg_loss).backward()
                    step_ce = float(ce_loss.item())

                with torch.no_grad():
                    if delta_v.grad is not None and bool(torch.isfinite(delta_v.grad).all().item()):
                        optimizer.step()
                        d_norm = float(torch.linalg.norm(delta_v).item())
                        if d_norm > max_delta_abs and d_norm > 0.0:
                            delta_v.mul_(max_delta_abs / d_norm)
                    final_loss = step_ce

                if (
                    step_i + 1 >= self.config.min_steps
                    and math.isfinite(final_loss)
                    and final_loss <= self.config.target_loss
                ):
                    break
        finally:
            inj_handle.remove()
            for p, flag in zip(self.bridge.model.parameters(), prev_grad_flags):
                p.requires_grad_(flag)
            self._clear_cuda_cache(dev)

        with torch.no_grad():
            bias = getattr(target_module, "bias", None)
            if bias is not None and isinstance(bias, torch.Tensor):
                y_linear = y_base - bias.detach().to("cpu", dtype=torch.float32).reshape(1, -1)
            else:
                y_linear = y_base
            v_star = (y_linear + delta_v.detach().to("cpu", dtype=torch.float32)).transpose(0, 1).contiguous()
            k_mat = x_mat.transpose(0, 1).contiguous()

        improved = bool(math.isfinite(final_loss) and final_loss < initial_loss)
        return TargetValueSolution(
            param_name=param_name,
            module_name=module_name,
            layer_index=layer_index,
            keys=k_mat,
            target_values=v_star,
            routed_token_count=m_tokens,
            initial_loss=initial_loss,
            final_loss=final_loss,
            loss_improved=improved,
        )
