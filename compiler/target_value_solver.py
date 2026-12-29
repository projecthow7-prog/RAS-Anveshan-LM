"""Production multi-sample MEMIT & Null-Space Target-Value (K, V*) Solver (v3.2).

Engineered for unlimited dataset lengths, zero token truncation, and both Dense
and Sparse-MoE models across FP32, BF16, and FP16 weights:
1. Suffix-Only Band Residual Optimization (`solve_band_residuals`):
   Runs prefix layers `0..target_layer_index` ONCE under `no_grad`, verifies
   exact suffix equivalence (`max_abs_diff < 1e-2` for FP16 / `1e-3` for FP32/BF16),
   forces `use_cache=False`, and automatically wraps suffix decoder layers with
   `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` whenever
   `seq_len >= grad_checkpoint_seq_len` (0 = always on). Keeps `delta_h`/`delta_v`,
   Adam state, dynamic loss scaling/clipping, normal equations (`K^T K`), and
   linear solves strictly in `float32` even when model weights are `float16`.
   Includes an automatic CUDA OOM retry guard (bsz=1 + forced checkpointing ->
   CPU offload fallback) so long sequences never crash or truncate tokens.
2. Router-Aligned Multi-Sample Layer & MoE Expert Accumulator
   (`accumulate_and_solve_layer`):
   Sweeps ALL records in the macro-batch once (`no_grad`, skipping `lm_head`),
   accumulating constant-memory `float32` normal equations on CPU RAM:
       S_RK += R^T K,   S_KK += K^T K,   C_0 += K_preserve^T K_preserve
   jointly for Dense projections AND for every router-selected MoE expert
   (aligned via exact router top-k token indices & gating weights). Supports
   `running_diag_c0` across streaming macro-batches so earlier batches remain
   protected in O(1) host RAM.
3. Direct Single-Module Fallback (`solve_for_param`):
   Preserved for non-standard expert modules and single-parameter diagnostics,
   with zero token truncation and FP32-mastered `delta_v` optimization.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import gc
import inspect
import math
import re
import sys
from typing import Any, Iterator, Mapping, Sequence

from runtime.hf_forward_bridge import HFBridgeError, HFForwardBridge, _find_router_submodule

_EXPERT_PARAM_RE = re.compile(r"^(.*?\.(?:experts|local_experts)\.(\d+))\.([^.]+)\.weight$")
_FP16_SAFE_LIMIT = 58000.0
_C0_SEED_PROJ_SUFFIXES: tuple[str, ...] = (
    "down_proj.weight",
    ".w2.weight",
    "fc2.weight",
    "c_proj.weight",
    "o_proj.weight",
    "out_proj.weight",
)
_DEFAULT_BASE_C0_PROBES: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog in a sunlit forest.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
    "भारत एक विशाल और विविधताओं से भरा देश है जहाँ कई भाषाएँ बोली जाती हैं।",
    "विज्ञान और तकनीक ने आधुनिक जीवन को सरल और अधिक उपयोगी बना दिया है।",
    "Yaar aaj ka weather kaafi accha hai, chalo evening mein chai peete hain.",
    "Machine learning models ko train karne ke liye clean data aur sahi hyperparameters chahiye.",
    "def fibonacci(n: int) -> int:\n    return n if n <= 1 else fibonacci(n - 1) + fibonacci(n - 2)",
    "import torch\nx = torch.randn(4, 8)\ny = torch.nn.functional.softmax(x, dim=-1)",
)


class TargetValueSolveError(RuntimeError):
    """Raised when real (K, V*) or band residual solving fails."""


@dataclass(frozen=True)
class TargetValueSolveConfig:
    """Hyperparameters for production multi-sample residual & normal-equation solving."""

    steps: int = 16
    min_steps: int = 3
    lr: float = 0.06
    l2_reg: float = 0.05
    target_loss: float = 0.45
    max_delta_norm_ratio: float = 0.25
    max_tokens: int = 512
    chunk_stride: int = 384
    batch_size: int = 4
    macro_batch_size: int = 128
    lm_head_chunk_tokens: int = 256
    preserve_alpha: float = 2.0
    prev_macro_preserve_alpha: float = 1.0
    ridge_lambda: float = 0.50
    max_exact_in_dim: int = 16384
    enable_suffix_autograd: bool = True
    grad_checkpoint_seq_len: int = 1024
    max_grad_norm: float = 10.0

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
        if self.macro_batch_size < 1:
            raise TargetValueSolveError("macro_batch_size must be >= 1.")
        if self.lm_head_chunk_tokens < 16:
            raise TargetValueSolveError("lm_head_chunk_tokens must be >= 16.")
        if self.grad_checkpoint_seq_len < 0:
            raise TargetValueSolveError("grad_checkpoint_seq_len must be >= 0.")
        if self.max_grad_norm <= 0.0:
            raise TargetValueSolveError("max_grad_norm must be > 0.")
        if (
            self.preserve_alpha < 0.0
            or self.prev_macro_preserve_alpha < 0.0
            or self.ridge_lambda <= 0.0
        ):
            raise TargetValueSolveError(
                "preserve_alpha/prev_macro_preserve_alpha must be >= 0 and ridge_lambda > 0."
            )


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
    used_suffix_autograd: bool = False
    used_grad_checkpointing: bool = False
    oom_retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_layer_index": self.target_layer_index,
            "samples_solved": len(self.samples),
            "mean_initial_loss": round(self.mean_initial_loss, 6),
            "mean_final_loss": round(self.mean_final_loss, 6),
            "batches_processed": self.batches_processed,
            "used_suffix_autograd": self.used_suffix_autograd,
            "used_grad_checkpointing": self.used_grad_checkpointing,
            "oom_retries": self.oom_retries,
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
    is_moe_expert: bool = False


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


def _is_cuda_oom_error(exc: BaseException, torch_mod: Any) -> bool:
    oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "cudnn" in msg or "oom" in msg):
            return True
    return False


def _module_device(
    module: Any,
    fallback_device: Any = "cpu",
    torch_mod: Any | None = None,
) -> Any:
    """Resolve the active non-meta torch.device for `module`, falling back safely."""
    if module is not None:
        if hasattr(module, "parameters") and callable(module.parameters):
            try:
                for param in module.parameters():
                    if (
                        param is not None
                        and getattr(param, "device", None) is not None
                        and param.device.type != "meta"
                    ):
                        return param.device
            except Exception:
                pass
        if hasattr(module, "buffers") and callable(module.buffers):
            try:
                for buf in module.buffers():
                    if (
                        buf is not None
                        and getattr(buf, "device", None) is not None
                        and buf.device.type != "meta"
                    ):
                        return buf.device
            except Exception:
                pass
        weight = getattr(module, "weight", None)
        if (
            weight is not None
            and getattr(weight, "device", None) is not None
            and weight.device.type != "meta"
        ):
            return weight.device
    if torch_mod is not None and isinstance(fallback_device, str):
        return torch_mod.device(fallback_device)
    return fallback_device


def _extract_last_hidden_state(output: Any) -> Any:
    """Lazily extract `last_hidden_state` from HF/custom outputs without eager indexing."""
    last_h = getattr(output, "last_hidden_state", None)
    if last_h is not None:
        return last_h
    return output[0]


def _tensor_device(tensor: Any, fallback_device: Any = "cpu") -> Any:
    """Return the active device of `tensor`, falling back safely."""
    dev = getattr(tensor, "device", None)
    return dev if dev is not None else fallback_device


def _move_to_device(obj: Any, target_device: Any, torch_mod: Any) -> Any:
    """Recursively move tensors in tuples/lists/dicts to `target_device` (differentiable)."""
    if target_device is None:
        return obj
    if isinstance(obj, torch_mod.Tensor):
        if obj.device == target_device or str(obj.device) == str(target_device):
            return obj
        return obj.to(device=target_device)
    if isinstance(obj, tuple):
        return tuple(_move_to_device(x, target_device, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_move_to_device(x, target_device, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_to_device(v, target_device, torch_mod) for k, v in obj.items()}
    return obj


def _cast_preserving_finite(tensor: Any, target_dtype: Any, torch_mod: Any) -> Any:
    """Cast float32 tensor cleanly to target_dtype while guarding against FP16 overflow."""
    if target_dtype == torch_mod.float16:
        clamped = tensor.clamp(min=-_FP16_SAFE_LIMIT, max=_FP16_SAFE_LIMIT)
        return clamped.to(dtype=target_dtype)
    return tensor.to(dtype=target_dtype)


def _layer_accepts_kwarg(layer_mod: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(layer_mod.forward)
        if kwarg_name in sig.parameters:
            return True
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
    except Exception:
        return False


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
    device: Any,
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


def _detach_structure(obj: Any, torch_mod: Any) -> Any:
    if isinstance(obj, torch_mod.Tensor):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_structure(x, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_detach_structure(x, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_structure(v, torch_mod) for k, v in obj.items()}
    return obj


def _find_final_norm(base_model: Any) -> Any | None:
    if base_model is None:
        return None
    for attr in ("norm", "final_layernorm", "ln_f", "final_layer_norm"):
        mod = getattr(base_model, attr, None)
        if mod is not None and callable(mod):
            return mod
    return None


def _find_moe_container(layer_module: Any) -> Any | None:
    for container_name in ("mlp", "block_sparse_moe", "moe", "feed_forward"):
        container = getattr(layer_module, container_name, None)
        if container is None:
            continue
        if _find_router_submodule(layer_module) is not None and (
            hasattr(container, "experts") or hasattr(container, "local_experts")
        ):
            return container
    return None


def _parse_expert_param(param_name: str) -> tuple[str, int] | None:
    """Return `(parent_expert_module_name, expert_idx)` if `param_name` belongs to an MoE expert."""
    m = _EXPERT_PARAM_RE.match(param_name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def _solve_linear_system_safe(
    torch_mod: Any,
    a_mat: Any,
    rhs_t: Any,
) -> Any:
    """Solve A @ X = rhs_t strictly in float32 with lstsq/SVD fallback."""
    a_f32 = a_mat.to(dtype=torch_mod.float32)
    rhs_f32 = rhs_t.to(dtype=torch_mod.float32)
    try:
        sol = torch_mod.linalg.solve(a_f32, rhs_f32)
        if bool(torch_mod.isfinite(sol).all().item()):
            return sol
    except Exception:
        pass
    try:
        sol = torch_mod.linalg.lstsq(a_f32, rhs_f32).solution
        if bool(torch_mod.isfinite(sol).all().item()):
            return sol
    except Exception:
        pass
    # Final SVD pseudoinverse fallback in float32
    pinv_a = torch_mod.linalg.pinv(a_f32)
    return pinv_a @ rhs_f32


class TargetValueSolver:
    """Production MEMIT multi-sample residual solver & closed-form Dense/MoE layer compiler."""

    def __init__(
        self,
        bridge: HFForwardBridge,
        config: TargetValueSolveConfig | None = None,
    ) -> None:
        self.bridge = bridge
        self.torch = bridge.torch
        self.config = config if config is not None else TargetValueSolveConfig()
        self.config.validate()

    def _model_param_dtype(self) -> Any:
        explicit = getattr(self.bridge, "model_dtype", None)
        if explicit is not None:
            return explicit
        try:
            for p in self.bridge.model.parameters():
                if p.device.type != "meta":
                    return p.dtype
        except Exception:
            pass
        return self.torch.float32

    def _should_use_grad_checkpoint(self, seq_len: int, force_grad_checkpoint: bool = False) -> bool:
        if force_grad_checkpoint:
            return True
        threshold = int(self.config.grad_checkpoint_seq_len)
        if threshold == 0:
            return True
        return int(seq_len) >= threshold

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

    def _resolve_input_device(self) -> Any:
        """Resolve the live input-embedding device, honoring CPU offload & sharding."""
        model = getattr(self.bridge, "model", None)
        if model is not None and hasattr(model, "get_input_embeddings"):
            try:
                emb = model.get_input_embeddings()
                if emb is not None:
                    emb_dev = _module_device(emb, None, self.torch)
                    if emb_dev is not None:
                        return emb_dev
            except Exception:
                pass
        return getattr(self.bridge, "model_device", "cpu")

    def _amp_context(self, dev: Any) -> Any:
        dev_str = str(dev)
        if not (dev_str.startswith("cuda") and self.torch.cuda.is_available()):
            return nullcontext()
        p_dtype = self._model_param_dtype()
        if p_dtype == self.torch.float16:
            return self.torch.amp.autocast(device_type="cuda", dtype=self.torch.float16)
        if p_dtype == self.torch.bfloat16 and self.torch.cuda.is_bf16_supported():
            return self.torch.amp.autocast(device_type="cuda", dtype=self.torch.bfloat16)
        return nullcontext()

    def _clear_cuda_cache(self, dev: Any) -> None:
        if str(dev).startswith("cuda") and self.torch.cuda.is_available():
            if getattr(self.bridge, "execution_tier", "") == "multi_gpu_sharded":
                for gpu_idx in range(int(self.torch.cuda.device_count())):
                    with self.torch.cuda.device(gpu_idx):
                        self.torch.cuda.empty_cache()
            else:
                self.torch.cuda.empty_cache()

    @contextmanager
    def _force_no_use_cache(self) -> Iterator[None]:
        cfg = getattr(self.bridge.model, "config", None)
        had_attr = cfg is not None and hasattr(cfg, "use_cache")
        prev_val = getattr(cfg, "use_cache", None) if had_attr else None
        if had_attr:
            try:
                cfg.use_cache = False
            except Exception:
                pass
        try:
            yield
        finally:
            if had_attr:
                try:
                    cfg.use_cache = prev_val
                except Exception:
                    pass

    @contextmanager
    def _temporary_cpu_offload(self) -> Iterator[bool]:
        """Temporarily move model from CUDA to CPU for extreme-sequence OOM fallback."""
        orig_dev = getattr(self.bridge, "model_device", "cpu")
        tier = getattr(self.bridge, "execution_tier", "cpu_resident")
        if orig_dev == "cpu" or tier in {"multi_gpu_sharded", "meta_nvme_stream"}:
            yield False
            return
        try:
            self.bridge.model.to("cpu")
            self._clear_cuda_cache(orig_dev)
            gc.collect()
            yield True
        finally:
            try:
                self.bridge.model.to(orig_dev)
            except Exception:
                pass
            self._clear_cuda_cache(orig_dev)

    def _compute_ce_loss_tensor(
        self,
        logits: Any,
        input_ids: Any,
        loss_token_indices: Sequence[int] | None,
    ) -> Any:
        shift_logits = logits[:, :-1, :].contiguous()
        logits_dev = _tensor_device(shift_logits, shift_logits.device)
        shift_labels = _move_to_device(input_ids[:, 1:], logits_dev, self.torch).contiguous()

        if loss_token_indices is not None:
            valid = sorted(
                {int(pos) - 1 for pos in loss_token_indices if 1 <= int(pos) < input_ids.shape[1]}
            )
            if valid:
                idx_t = self.torch.tensor(valid, dtype=self.torch.long, device=shift_logits.device)
                idx_t = _move_to_device(idx_t, logits_dev, self.torch)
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
        torch = self.torch
        n_tok = int(selected_labels.shape[0])
        if n_tok <= 0:
            return 0.0
        chunk_tok = self.config.lm_head_chunk_tokens
        lm_weight = getattr(lm_head, "weight", None)
        lm_dtype = lm_weight.dtype if isinstance(lm_weight, torch.Tensor) else selected_h.dtype
        head_dev = _module_device(lm_head, _tensor_device(selected_h, selected_h.device), torch)
        ce_sum = 0.0
        for s in range(0, n_tok, chunk_tok):
            e = min(n_tok, s + chunk_tok)
            h_in = _move_to_device(
                _cast_preserving_finite(selected_h[s:e], lm_dtype, torch),
                head_dev,
                torch,
            )
            labels_c = _move_to_device(selected_labels[s:e], head_dev, torch)
            logits_c = lm_head(h_in)
            logits_dev = _tensor_device(logits_c, head_dev)
            if logits_dev != _tensor_device(labels_c, head_dev):
                labels_c = _move_to_device(labels_c, logits_dev, torch)
            ce_sum += float(
                torch.nn.functional.cross_entropy(
                    logits_c.float(),
                    labels_c,
                    reduction="sum",
                ).item()
            )
            del h_in, labels_c, logits_c
        return ce_sum / float(n_tok)

    def _chunked_ce_backward(
        self,
        selected_h: Any,
        selected_labels: Any,
        lm_head: Any,
        loss_scale: float = 1.0,
    ) -> float:
        """Exact token-chunked lm_head cross-entropy backward without full [B, T, V] logits."""
        torch = self.torch
        n_tok = int(selected_labels.shape[0])
        if n_tok <= 0:
            return 0.0

        chunk_tok = self.config.lm_head_chunk_tokens
        lm_weight = getattr(lm_head, "weight", None)
        lm_dtype = lm_weight.dtype if isinstance(lm_weight, torch.Tensor) else selected_h.dtype
        sel_dev = _tensor_device(selected_h, selected_h.device)
        head_dev = _module_device(lm_head, sel_dev, torch)
        grad_h_f32 = torch.empty(selected_h.shape, dtype=torch.float32, device=selected_h.device)
        ce_sum = 0.0

        for s in range(0, n_tok, chunk_tok):
            e = min(n_tok, s + chunk_tok)
            h_chunk = (
                _move_to_device(
                    _cast_preserving_finite(selected_h[s:e].detach(), lm_dtype, torch),
                    head_dev,
                    torch,
                )
                .requires_grad_(True)
            )
            labels_c = _move_to_device(selected_labels[s:e], head_dev, torch)
            logits_c = lm_head(h_chunk)
            logits_dev = _tensor_device(logits_c, head_dev)
            if logits_dev != _tensor_device(labels_c, head_dev):
                labels_c = _move_to_device(labels_c, logits_dev, torch)
            loss_c = (
                torch.nn.functional.cross_entropy(
                    logits_c.float(),
                    labels_c,
                    reduction="sum",
                )
                / float(n_tok)
            )
            scaled_loss_c = loss_c * float(loss_scale) if loss_scale != 1.0 else loss_c
            scaled_loss_c.backward()
            grad_chunk = _move_to_device(h_chunk.grad.detach(), sel_dev, torch)
            grad_h_f32[s:e] = grad_chunk.to(dtype=torch.float32)
            ce_sum += float(loss_c.item())
            del h_chunk, labels_c, logits_c, loss_c, scaled_loss_c, grad_chunk

        if selected_h.requires_grad:
            grad_to_prop = _cast_preserving_finite(grad_h_f32, selected_h.dtype, torch)
            selected_h.backward(grad_to_prop)
            del grad_to_prop
        del grad_h_f32
        return ce_sum

    def _build_verified_suffix_runner(
        self,
        target_layer_index: int,
        h_base_native: Any,
        last_h_ref: Any,
        final_norm: Any,
        captured_next_inputs: dict[str, Any],
        dev: Any,
        use_grad_checkpoint: bool = False,
    ) -> Any | None:
        """Build & numerically verify a cross-device-safe suffix runner `h -> last_hidden_state`."""
        torch = self.torch
        layers = self.bridge.decoder_layers
        if not self.config.enable_suffix_autograd or final_norm is None:
            return None

        tol = 1e-2 if h_base_native.dtype == torch.float16 else 1e-3

        # Final decoder layer: ONLY final_norm runs after target_layer_index!
        if target_layer_index == len(layers) - 1:
            def _final_norm_only(h_in: Any) -> Any:
                norm_dev = _module_device(final_norm, _tensor_device(h_in, dev), torch)
                h_aligned = _move_to_device(h_in, norm_dev, torch)
                return final_norm(h_aligned)

            try:
                with torch.no_grad(), self._amp_context(dev):
                    probe_h = _final_norm_only(h_base_native)
                ref_aligned = _move_to_device(last_h_ref, _tensor_device(probe_h, dev), torch)
                diff = float((probe_h.float() - ref_aligned.float()).abs().max().item())
                if math.isfinite(diff) and diff < tol:
                    return _final_norm_only
            except Exception:
                return None
            return None

        # Intermediate decoder layer: run only layers[target_layer_index + 1:] + final_norm
        if "args" not in captured_next_inputs or "kwargs" not in captured_next_inputs:
            return None

        raw_args = captured_next_inputs["args"]
        raw_kwargs = captured_next_inputs["kwargs"]
        hidden_in_kwargs = (len(raw_args) == 0) and ("hidden_states" in raw_kwargs)
        if not hidden_in_kwargs and len(raw_args) == 0:
            return None

        rest_args = _detach_structure(raw_args[1:], torch) if not hidden_in_kwargs else ()
        suf_kwargs = _detach_structure(dict(raw_kwargs), torch)
        suf_kwargs.pop("hidden_states", None)
        suf_kwargs.pop("past_key_values", None)
        suf_kwargs.pop("past_key_value", None)
        suf_kwargs.pop("use_cache", None)

        suffix_layers = layers[target_layer_index + 1 :]
        accepts_use_cache = [_layer_accepts_kwarg(ly, "use_cache") for ly in suffix_layers]
        ckpt_fn = torch.utils.checkpoint.checkpoint
        args_by_dev: dict[Any, Any] = {}
        kwargs_by_dev: dict[Any, dict[str, Any]] = {}

        def _get_aligned_aux(layer_dev: Any) -> tuple[Any, dict[str, Any]]:
            if layer_dev not in args_by_dev:
                args_by_dev[layer_dev] = _move_to_device(rest_args, layer_dev, torch)
                kwargs_by_dev[layer_dev] = _move_to_device(suf_kwargs, layer_dev, torch)
            return args_by_dev[layer_dev], dict(kwargs_by_dev[layer_dev])

        def _invoke_layer(suf_layer: Any, pass_use_cache: bool, h_tensor: Any) -> Any:
            layer_dev = _module_device(suf_layer, _tensor_device(h_tensor, dev), torch)
            h_aligned = _move_to_device(h_tensor, layer_dev, torch)
            args_aligned, kw = _get_aligned_aux(layer_dev)
            if pass_use_cache:
                kw["use_cache"] = False
            if hidden_in_kwargs:
                kw["hidden_states"] = h_aligned
                out = suf_layer(**kw)
            else:
                out = suf_layer(h_aligned, *args_aligned, **kw)
            return out[0] if isinstance(out, tuple) else out

        def _suffix_forward(h_in: Any) -> Any:
            h_cur = h_in
            grad_active = torch.is_grad_enabled() and h_cur.requires_grad
            for suf_layer, pass_uc in zip(suffix_layers, accepts_use_cache):
                layer_dev = _module_device(suf_layer, _tensor_device(h_cur, dev), torch)
                h_cur = _move_to_device(h_cur, layer_dev, torch)
                if use_grad_checkpoint and grad_active:
                    h_cur = ckpt_fn(
                        lambda x, _ly=suf_layer, _uc=pass_uc: _invoke_layer(_ly, _uc, x),
                        h_cur,
                        use_reentrant=False,
                    )
                else:
                    h_cur = _invoke_layer(suf_layer, pass_uc, h_cur)
            norm_dev = _module_device(final_norm, _tensor_device(h_cur, dev), torch)
            h_cur = _move_to_device(h_cur, norm_dev, torch)
            return final_norm(h_cur)

        try:
            with torch.no_grad(), self._amp_context(dev):
                probe_h = _suffix_forward(h_base_native)
            ref_aligned = _move_to_device(last_h_ref, _tensor_device(probe_h, dev), torch)
            diff = float((probe_h.float() - ref_aligned.float()).abs().max().item())
            if math.isfinite(diff) and diff < tol:
                return _suffix_forward
        except Exception:
            return None
        return None

    def _solve_prepared_batch(
        self,
        batch_rows: Sequence[tuple[str, tuple[int, ...], list[int], list[int]]],
        target_layer_index: int,
        pad_id: int,
        force_grad_checkpoint: bool = False,
    ) -> tuple[list[TargetBandSample], float, float, bool, bool]:
        """Solve one prepared mini-batch on the active model device(s)."""
        torch = self.torch
        layers = self.bridge.decoder_layers
        target_layer_mod = layers[target_layer_index]
        dev = self._resolve_input_device()
        use_chunked = self._can_use_chunked_lm_head()
        base_model = self.bridge.model.base_model if use_chunked else None
        lm_head = self.bridge.model.get_output_embeddings() if use_chunked else None
        final_norm = _find_final_norm(base_model) if use_chunked else None

        batch_seqs = [r[1] for r in batch_rows]
        input_ids, attention_mask = _pad_batch_tensors(torch, batch_seqs, pad_id, dev)
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        use_ckpt = self._should_use_grad_checkpoint(
            seq_len=seq_len,
            force_grad_checkpoint=force_grad_checkpoint,
        )

        loss_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=input_ids.device)
        for bi, (_, _, l_pos, _) in enumerate(batch_rows):
            loss_mask[bi, l_pos] = True
        shift_mask = loss_mask[:, :-1]
        if not bool(shift_mask.any().item()):
            return [], 0.0, 0.0, False, False

        captured_h: dict[str, Any] = {}
        captured_next_inputs: dict[str, Any] = {}

        def _cap_hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            if isinstance(h, torch.Tensor):
                captured_h["h_native"] = h.detach()
                captured_h["h_f32"] = h.detach().to(dtype=torch.float32)

        def _next_pre_hook(_mod: Any, args: Any, kwargs: Any) -> None:
            captured_next_inputs["args"] = _detach_structure(args, torch)
            captured_next_inputs["kwargs"] = _detach_structure(kwargs, torch)

        cap_handles = [target_layer_mod.register_forward_hook(_cap_hook)]
        if (
            use_chunked
            and self.config.enable_suffix_autograd
            and target_layer_index + 1 < len(layers)
        ):
            cap_handles.append(
                layers[target_layer_index + 1].register_forward_pre_hook(
                    _next_pre_hook,
                    with_kwargs=True,
                )
            )

        last_h_ref: Any = None
        try:
            with torch.no_grad(), self.bridge.sequential_layer_offload(), self._amp_context(dev):
                if use_chunked and base_model is not None and lm_head is not None:
                    b_out = base_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    last_h_ref = _extract_last_hidden_state(b_out).detach()
                    ref_dev = _tensor_device(last_h_ref, dev)
                    shift_mask_ref = _move_to_device(shift_mask, ref_dev, torch)
                    shift_labels_ref = _move_to_device(input_ids[:, 1:], ref_dev, torch)
                    batch_init_loss = self._chunked_ce_no_grad(
                        last_h_ref[:, :-1, :][shift_mask_ref],
                        shift_labels_ref[shift_mask_ref],
                        lm_head,
                    )
                    del b_out, shift_mask_ref, shift_labels_ref
                else:
                    base_out = self.bridge.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    base_logits = base_out.logits[:, :-1, :]
                    logits_dev = _tensor_device(base_logits, dev)
                    shift_mask_logits = _move_to_device(shift_mask, logits_dev, torch)
                    base_labels = _move_to_device(input_ids[:, 1:], logits_dev, torch)
                    batch_init_loss = float(
                        torch.nn.functional.cross_entropy(
                            base_logits[shift_mask_logits].float(),
                            base_labels[shift_mask_logits],
                        ).item()
                    )
                    del base_out, base_logits, shift_mask_logits, base_labels
        finally:
            for ch in cap_handles:
                ch.remove()

        if "h_f32" not in captured_h:
            return [], 0.0, 0.0, False, False

        h_base_native = captured_h["h_native"]
        h_base = captured_h["h_f32"]
        target_real_dev = h_base_native.device
        target_dev = _tensor_device(h_base_native, target_real_dev)
        h_native_dtype = h_base_native.dtype
        hidden_dim = int(h_base.shape[-1])
        loss_mask_target = _move_to_device(loss_mask, target_dev, torch)
        loss_mask_f = loss_mask_target.unsqueeze(-1).to(dtype=torch.float32)

        suffix_runner = (
            self._build_verified_suffix_runner(
                target_layer_index=target_layer_index,
                h_base_native=h_base_native,
                last_h_ref=last_h_ref,
                final_norm=final_norm,
                captured_next_inputs=captured_next_inputs,
                dev=dev,
                use_grad_checkpoint=use_ckpt,
            )
            if (use_chunked and last_h_ref is not None and lm_head is not None)
            else None
        )
        suffix_used = suffix_runner is not None
        ckpt_actually_used = bool(
            suffix_used and use_ckpt and (target_layer_index + 1 < len(layers))
        )
        del last_h_ref, captured_next_inputs

        per_sample_max_norm: list[float] = []
        for bi in range(bsz):
            h_slice = h_base[bi, loss_mask_target[bi]]
            base_n = float(torch.linalg.norm(h_slice).item()) if h_slice.numel() > 0 else 1.0
            per_sample_max_norm.append(max(1.0, base_n) * self.config.max_delta_norm_ratio)

        # Master parameter & Adam state strictly in float32 on target_layer output device
        delta_h = torch.zeros(
            (bsz, seq_len, hidden_dim),
            dtype=torch.float32,
            device=target_real_dev,
            requires_grad=True,
        )
        optimizer = torch.optim.Adam([delta_h], lr=self.config.lr)
        sel_labels = input_ids[:, 1:][shift_mask]
        batch_final_loss = batch_init_loss

        is_fp16_model = (h_native_dtype == torch.float16) or (
            self._model_param_dtype() == torch.float16
        )
        loss_scale = 64.0 if is_fp16_model else 1.0
        clean_steps = 0

        def _apply_fp32_master_step(step_ce: float) -> bool:
            nonlocal loss_scale, clean_steps, batch_final_loss
            if not math.isfinite(step_ce):
                if is_fp16_model:
                    loss_scale = max(1.0, loss_scale * 0.5)
                    clean_steps = 0
                return False
            if delta_h.grad is None:
                return False
            grad_f32 = delta_h.grad.detach().to(dtype=torch.float32)
            if loss_scale != 1.0:
                grad_f32 = grad_f32 / float(loss_scale)
            if not bool(torch.isfinite(grad_f32).all().item()):
                if is_fp16_model:
                    loss_scale = max(1.0, loss_scale * 0.5)
                    clean_steps = 0
                return False

            # Add exact FP32 L2 regularization gradient without FP16 scale distortion
            if self.config.l2_reg > 0.0:
                n_active = max(1, int(loss_mask_target.sum().item()) * hidden_dim)
                reg_grad = (
                    (2.0 * self.config.l2_reg / float(n_active))
                    * (delta_h.detach() * loss_mask_f)
                )
                grad_f32 = grad_f32 + reg_grad

            g_norm = float(torch.linalg.norm(grad_f32).item())
            if g_norm > self.config.max_grad_norm and g_norm > 0.0:
                grad_f32 = grad_f32 * (self.config.max_grad_norm / g_norm)

            delta_h.grad = grad_f32
            optimizer.step()
            with torch.no_grad():
                for bi in range(bsz):
                    m_b = loss_mask_target[bi]
                    if bool(m_b.any().item()):
                        d_norm = float(torch.linalg.norm(delta_h[bi, m_b]).item())
                        max_n = per_sample_max_norm[bi]
                        if d_norm > max_n and d_norm > 0.0:
                            delta_h[bi, m_b].mul_(max_n / d_norm)
            batch_final_loss = step_ce
            if is_fp16_model:
                clean_steps += 1
                if clean_steps >= 4 and loss_scale < 1024.0:
                    loss_scale = min(1024.0, loss_scale * 2.0)
                    clean_steps = 0
            return True

        if suffix_runner is not None and lm_head is not None:
            for step_i in range(self.config.steps):
                optimizer.zero_grad(set_to_none=True)
                with self._amp_context(target_real_dev):
                    h_inj = _cast_preserving_finite(
                        h_base + delta_h * loss_mask_f,
                        h_native_dtype,
                        torch,
                    )
                    last_h = suffix_runner(h_inj)
                shift_mask_last = _move_to_device(shift_mask, _tensor_device(last_h, dev), torch)
                sel_h = last_h[:, :-1, :][shift_mask_last]
                step_ce = self._chunked_ce_backward(
                    sel_h,
                    sel_labels,
                    lm_head,
                    loss_scale=loss_scale,
                )
                del h_inj, last_h, shift_mask_last, sel_h

                _apply_fp32_master_step(step_ce)

                if (
                    step_i + 1 >= self.config.min_steps
                    and math.isfinite(batch_final_loss)
                    and batch_final_loss <= self.config.target_loss
                ):
                    break
        else:
            def _inject_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                if not isinstance(h, torch.Tensor):
                    return out
                h_f32 = h.to(dtype=torch.float32)
                dh = _move_to_device(
                    delta_h * loss_mask_f,
                    _tensor_device(h, h.device),
                    torch,
                ).to(dtype=torch.float32)
                new_h = _cast_preserving_finite(h_f32 + dh, h.dtype, torch)
                if isinstance(out, tuple):
                    return (new_h, *out[1:])
                return new_h

            inj_handle = target_layer_mod.register_forward_hook(_inject_hook)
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
                        last_h = _extract_last_hidden_state(b_out)
                        shift_mask_last = _move_to_device(
                            shift_mask,
                            _tensor_device(last_h, dev),
                            torch,
                        )
                        sel_h = last_h[:, :-1, :][shift_mask_last]
                        step_ce = self._chunked_ce_backward(
                            sel_h,
                            sel_labels,
                            lm_head,
                            loss_scale=loss_scale,
                        )
                        del b_out, last_h, shift_mask_last, sel_h
                    else:
                        with self._amp_context(dev):
                            out = self.bridge.model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                use_cache=False,
                            )
                        shift_logits = out.logits[:, :-1, :]
                        logits_dev = _tensor_device(shift_logits, dev)
                        shift_mask_logits = _move_to_device(shift_mask, logits_dev, torch)
                        sel_labels_logits = _move_to_device(sel_labels, logits_dev, torch)
                        ce_loss = torch.nn.functional.cross_entropy(
                            shift_logits[shift_mask_logits].float(),
                            sel_labels_logits,
                        )
                        scaled_ce = ce_loss * float(loss_scale) if loss_scale != 1.0 else ce_loss
                        scaled_ce.backward()
                        step_ce = float(ce_loss.item())
                        del out, shift_logits, shift_mask_logits, sel_labels_logits, ce_loss, scaled_ce

                    _apply_fp32_master_step(step_ce)

                    if (
                        step_i + 1 >= self.config.min_steps
                        and math.isfinite(batch_final_loss)
                        and batch_final_loss <= self.config.target_loss
                    ):
                        break
            finally:
                inj_handle.remove()

        samples_out: list[TargetBandSample] = []
        with torch.no_grad():
            z_star = (h_base + delta_h.detach() * loss_mask_f).to("cpu", dtype=torch.float32)
            for bi, (sid, seq_ids, l_pos, p_pos) in enumerate(batch_rows):
                samples_out.append(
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

        del input_ids, attention_mask, h_base, h_base_native, delta_h, z_star, optimizer
        if use_ckpt or str(dev).startswith("cuda") or str(target_real_dev).startswith("cuda"):
            self._clear_cuda_cache(dev)

        return samples_out, batch_init_loss, batch_final_loss, suffix_used, ckpt_actually_used

    def solve_band_residuals(
        self,
        items: Sequence[SequenceTrainingItem],
        target_layer_index: int,
        stage_label: str = "compile",
    ) -> BandResidualSolveReport:
        """Phase 1: Solve exact target hidden states at `target_layer_index` via suffix autograd."""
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
                used_suffix_autograd=False,
                used_grad_checkpointing=False,
                oom_retries=0,
            )

        prepared.sort(key=lambda row: len(row[1]))
        pad_id = _resolve_pad_token_id(self.bridge)
        dev = self._resolve_input_device()
        batch_size = max(1, self.config.batch_size)

        prev_grad_flags = [p.requires_grad for p in self.bridge.model.parameters()]
        for p in self.bridge.model.parameters():
            p.requires_grad_(False)

        solved_samples: list[TargetBandSample] = []
        init_losses: list[float] = []
        final_losses: list[float] = []
        num_batches = (len(prepared) + batch_size - 1) // batch_size
        any_suffix_used = False
        any_ckpt_used = False
        oom_retries = 0

        try:
            with self._force_no_use_cache():
                for b_idx in range(num_batches):
                    batch_rows = prepared[b_idx * batch_size : (b_idx + 1) * batch_size]
                    batch_samples: list[TargetBandSample] = []
                    batch_init_loss = 0.0
                    batch_final_loss = 0.0
                    suffix_used = False
                    ckpt_used = False

                    try:
                        (
                            batch_samples,
                            batch_init_loss,
                            batch_final_loss,
                            suffix_used,
                            ckpt_used,
                        ) = self._solve_prepared_batch(
                            batch_rows=batch_rows,
                            target_layer_index=target_layer_index,
                            pad_id=pad_id,
                            force_grad_checkpoint=False,
                        )
                    except Exception as exc:
                        if not _is_cuda_oom_error(exc, torch):
                            raise
                        oom_retries += 1
                        print(
                            f"[{stage_label}][OOM-SHIELD] CUDA OOM on batch {b_idx + 1}/{num_batches} "
                            f"(len={max(len(r[1]) for r in batch_rows)}); retrying bsz=1 with forced "
                            "gradient checkpointing (zero token truncation)...",
                            file=sys.stderr,
                            flush=True,
                        )
                        self._clear_cuda_cache(dev)
                        gc.collect()

                        sub_inits: list[float] = []
                        sub_finals: list[float] = []
                        for single_row in batch_rows:
                            try:
                                s_out, s_init, s_fin, s_suf, s_ck = self._solve_prepared_batch(
                                    batch_rows=[single_row],
                                    target_layer_index=target_layer_index,
                                    pad_id=pad_id,
                                    force_grad_checkpoint=True,
                                )
                            except Exception as single_exc:
                                if not _is_cuda_oom_error(single_exc, torch):
                                    raise
                                oom_retries += 1
                                print(
                                    f"[{stage_label}][OOM-SHIELD] Extreme sequence {single_row[0]} "
                                    f"({len(single_row[1])} tokens) hit GPU OOM even with checkpointing; "
                                    "retrying on CPU offload (zero token truncation)...",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                self._clear_cuda_cache(dev)
                                gc.collect()
                                with self._temporary_cpu_offload() as moved_to_cpu:
                                    if not moved_to_cpu:
                                        raise
                                    s_out, s_init, s_fin, s_suf, s_ck = self._solve_prepared_batch(
                                        batch_rows=[single_row],
                                        target_layer_index=target_layer_index,
                                        pad_id=pad_id,
                                        force_grad_checkpoint=True,
                                    )
                            batch_samples.extend(s_out)
                            if s_out:
                                sub_inits.append(s_init)
                                sub_finals.append(s_fin)
                            suffix_used = suffix_used or s_suf
                            ckpt_used = ckpt_used or s_ck
                            self._clear_cuda_cache(dev)

                        batch_init_loss = sum(sub_inits) / len(sub_inits) if sub_inits else 0.0
                        batch_final_loss = sum(sub_finals) / len(sub_finals) if sub_finals else 0.0

                    if not batch_samples:
                        continue

                    any_suffix_used = any_suffix_used or suffix_used
                    any_ckpt_used = any_ckpt_used or ckpt_used
                    for sample_obj in batch_samples:
                        solved_samples.append(sample_obj)
                        init_losses.append(sample_obj.initial_loss)
                        final_losses.append(sample_obj.final_loss)

                    if (
                        (b_idx == 0)
                        or ((b_idx + 1) % max(1, num_batches // 4) == 0)
                        or (b_idx + 1 == num_batches)
                    ):
                        mode_tag = "suffix+ckpt" if ckpt_used else ("suffix" if suffix_used else "full")
                        print(
                            f"[{stage_label}] residual solve batch {b_idx + 1}/{num_batches} "
                            f"(layer={target_layer_index}, {mode_tag}) | "
                            f"loss: {batch_init_loss:.4f} -> {batch_final_loss:.4f}",
                            file=sys.stderr,
                            flush=True,
                        )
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
            used_suffix_autograd=any_suffix_used,
            used_grad_checkpointing=any_ckpt_used,
            oom_retries=oom_retries,
        )

    def seed_base_preservation_c0(
        self,
        layer_indices: Sequence[int],
        running_diag_c0: dict[str, Any],
        probe_texts: Sequence[str] | None = None,
    ) -> int:
        """Seed `running_diag_c0` with lightweight base-language activation energy (`no_grad`).

        Records `(x ** 2).sum(dim=0)` on CPU `float32` for target output-projection modules
        (`down_proj`, `o_proj`, `w2`, `fc2`, `c_proj`, `out_proj`) across `layer_indices`,
        strictly skipping any key already present in `running_diag_c0` (resume-safe).
        """
        torch = self.torch
        layers = self.bridge.decoder_layers
        valid_layers = sorted({int(i) for i in layer_indices if 0 <= int(i) < len(layers)})
        if not valid_layers:
            return 0

        allowed_mod_ids: set[int] = set()
        for li in valid_layers:
            for sub in layers[li].modules():
                allowed_mod_ids.add(id(sub))

        target_mods: list[tuple[str, Any, int]] = []
        for mod_name, mod in self.bridge.model.named_modules():
            if id(mod) not in allowed_mod_ids:
                continue
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor) or w.ndim != 2:
                continue
            p_name = f"{mod_name}.weight"
            if not p_name.lower().endswith(_C0_SEED_PROJ_SUFFIXES):
                continue
            if p_name in running_diag_c0:
                continue
            target_mods.append((p_name, mod, int(w.shape[1])))

        if not target_mods:
            return 0

        texts = list(probe_texts) if probe_texts is not None else list(_DEFAULT_BASE_C0_PROBES)
        tokenizer = getattr(self.bridge, "tokenizer", None)
        vocab = max(2, int(getattr(self.bridge, "vocab_size", 64)))
        probe_seqs: list[list[int]] = []
        for text in texts:
            if not text or not str(text).strip():
                continue
            ids: list[int] = []
            if tokenizer is not None and callable(tokenizer):
                try:
                    enc = tokenizer(
                        str(text),
                        add_special_tokens=True,
                        truncation=True,
                        max_length=128,
                    )
                    raw_ids = (
                        enc.get("input_ids", [])
                        if isinstance(enc, Mapping)
                        else getattr(enc, "input_ids", [])
                    )
                    ids = [int(t) for t in raw_ids]
                except Exception:
                    ids = []
            if len(ids) < 2:
                raw_bytes = list(str(text).encode("utf-8"))[:128]
                ids = [1 + (b % max(1, vocab - 1)) for b in raw_bytes]
            ids = self.bridge._sanitize_token_ids(ids[:128])
            if len(ids) >= 2:
                probe_seqs.append(ids)

        if not probe_seqs:
            return 0

        acc: dict[str, Any] = {}
        handles: list[Any] = []

        def _make_seed_hook(name: str, expected_in_dim: int):
            def _hook(_mod: Any, inputs: tuple[Any, ...], _out: Any) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor) or inputs[0].numel() <= 0:
                    return
                x = inputs[0]
                if int(x.shape[-1]) != expected_in_dim:
                    return
                x_flat = x.detach().to("cpu", dtype=torch.float32).reshape(-1, expected_in_dim)
                sq = (x_flat ** 2).sum(dim=0)
                if bool(torch.isfinite(sq).all().item()):
                    if name in acc:
                        acc[name].add_(sq)
                    else:
                        acc[name] = sq

            return _hook

        for p_name, mod, in_dim in target_mods:
            handles.append(mod.register_forward_hook(_make_seed_hook(p_name, in_dim)))

        dev = self._resolve_input_device()
        use_base_only = self._can_use_chunked_lm_head()
        forward_mod = self.bridge.model.base_model if use_base_only else self.bridge.model

        try:
            with torch.no_grad(), self._force_no_use_cache():
                for seq in probe_seqs:
                    input_ids = torch.tensor([seq], dtype=torch.long, device=dev)
                    attention_mask = torch.ones_like(input_ids)
                    with self.bridge.sequential_layer_offload(), self._amp_context(dev):
                        _ = forward_mod(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )
                    del input_ids, attention_mask
        finally:
            for h in handles:
                h.remove()
            self._clear_cuda_cache(dev)

        seeded_count = 0
        for p_name, vec in acc.items():
            if p_name in running_diag_c0:
                continue
            if bool(torch.isfinite(vec).all().item()) and float(vec.sum().item()) > 0.0:
                running_diag_c0[p_name] = vec.clamp(min=1e-12).contiguous()
                seeded_count += 1
        return seeded_count

    def accumulate_and_solve_layer(
        self,
        layer_index: int,
        target_layer_index: int,
        remaining_layers: int,
        band_samples: Sequence[TargetBandSample],
        param_weights: Mapping[str, Any],
        step_scale: float = 1.0,
        max_relative_delta: float = 0.10,
        running_diag_c0: dict[str, Any] | None = None,
        base_weights: Mapping[str, Any] | None = None,
        reference_weights: Mapping[str, Any] | None = None,
    ) -> tuple[list[SolvedLayerParam], list[str]]:
        """Phase 2: Sweep ALL `band_samples` once (`no_grad`, skipping `lm_head`) and solve ΔW.

        Jointly accumulates exact multi-sample `float32` normal equations on CPU
        RAM for BOTH Dense projections (`o_proj`, `down_proj`, `shared_expert.down_proj`)
        AND router-aligned sparse MoE experts (`experts.<e>.down_proj`/`w2`) across
        ALL samples. Updates `running_diag_c0` in-place to protect prior
        streaming macro-batches in O(1) RAM.
        """
        torch = self.torch
        if not band_samples or not param_weights:
            return [], []

        layers = self.bridge.decoder_layers
        layer_mod = layers[layer_index]
        target_layer_mod = layers[target_layer_index]
        pad_id = _resolve_pad_token_id(self.bridge)
        dev = self._resolve_input_device()
        batch_size = max(1, self.config.batch_size)
        hidden_dim = int(band_samples[0].target_hidden.shape[-1])
        use_base_only = self._can_use_chunked_lm_head()
        forward_mod = self.bridge.model.base_model if use_base_only else self.bridge.model

        moe_container = _find_moe_container(layer_mod)
        router_mod = _find_router_submodule(layer_mod) if moe_container is not None else None
        moe_top_k = int(
            getattr(moe_container, "top_k", None)
            or getattr(self.bridge.model.config, "num_experts_per_tok", None)
            or getattr(self.bridge.model.config, "top_k", None)
            or 2
        )
        moe_norm_topk = bool(getattr(moe_container, "norm_topk_prob", False))
        all_named_modules = dict(self.bridge.model.named_modules())

        resolved_modules: dict[str, Any] = {}
        expert_meta: dict[str, tuple[int, Any | None]] = {}
        exact_mode: dict[str, bool] = {}
        s_rk: dict[str, Any] = {}
        s_kk: dict[str, Any] = {}
        c_0: dict[str, Any] = {}
        diag_kk: dict[str, Any] = {}
        diag_c0: dict[str, Any] = {}
        sum_k: dict[str, Any] = {}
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
            exp_parsed = _parse_expert_param(p_name)
            if exp_parsed is not None and moe_container is not None and router_mod is not None:
                parent_mod_name, exp_idx = exp_parsed
                expert_meta[p_name] = (exp_idx, all_named_modules.get(parent_mod_name))

            use_exact = in_dim <= self.config.max_exact_in_dim
            exact_mode[p_name] = use_exact
            # Normal equation buffers strictly live on CPU RAM in float32
            s_rk[p_name] = torch.zeros((out_dim, in_dim), dtype=torch.float32)
            if use_exact:
                s_kk[p_name] = torch.zeros((in_dim, in_dim), dtype=torch.float32)
                c_0[p_name] = torch.zeros((in_dim, in_dim), dtype=torch.float32)
            else:
                diag_kk[p_name] = torch.zeros((in_dim,), dtype=torch.float32)
                diag_c0[p_name] = torch.zeros((in_dim,), dtype=torch.float32)
                sum_k[p_name] = torch.zeros((in_dim,), dtype=torch.float32)
            target_tok_counts[p_name] = 0
            preserve_tok_counts[p_name] = 0

        if not resolved_modules:
            return [], sorted(unaligned)

        batch_captured_x: dict[str, Any] = {}
        batch_captured_exp_in: dict[str, Any] = {}
        batch_captured_h: dict[str, Any] = {}
        batch_captured_moe: dict[str, Any] = {}
        handles: list[Any] = []

        def _make_x_hook(name: str):
            def _hook(_mod: Any, inputs: tuple[Any, ...], _out: Any) -> None:
                if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].numel() > 0:
                    batch_captured_x[name] = inputs[0].detach().to("cpu", dtype=torch.float32)

            return _hook

        def _make_exp_in_hook(name: str):
            def _hook(_mod: Any, inputs: tuple[Any, ...], _out: Any) -> None:
                if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].numel() > 0:
                    batch_captured_exp_in[name] = inputs[0].detach().to("cpu", dtype=torch.float32)

            return _hook

        def _h_hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            if isinstance(h, torch.Tensor):
                batch_captured_h["h"] = h.detach().to("cpu", dtype=torch.float32)

        def _moe_in_hook(_mod: Any, inputs: tuple[Any, ...], _out: Any) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                batch_captured_moe["moe_in"] = (
                    inputs[0].detach().to("cpu", dtype=torch.float32).reshape(-1, inputs[0].shape[-1])
                )

        def _router_out_hook(_mod: Any, _inp: Any, out: Any) -> None:
            r = out[0] if isinstance(out, tuple) else out
            if isinstance(r, torch.Tensor):
                batch_captured_moe["router_logits"] = (
                    r.detach().to("cpu", dtype=torch.float32).reshape(-1, r.shape[-1])
                )

        for p_name, mod in resolved_modules.items():
            handles.append(mod.register_forward_hook(_make_x_hook(p_name)))
            if p_name in expert_meta and expert_meta[p_name][1] is not None:
                handles.append(expert_meta[p_name][1].register_forward_hook(_make_exp_in_hook(p_name)))

        handles.append(target_layer_mod.register_forward_hook(_h_hook))
        if expert_meta and moe_container is not None and router_mod is not None:
            handles.append(moe_container.register_forward_hook(_moe_in_hook))
            handles.append(router_mod.register_forward_hook(_router_out_hook))

        def _accumulate_one_forward(sub_batch: Sequence[TargetBandSample], active_dev: Any) -> None:
            batch_captured_x.clear()
            batch_captured_exp_in.clear()
            batch_captured_h.clear()
            batch_captured_moe.clear()

            input_ids, attention_mask = _pad_batch_tensors(
                torch,
                [s.token_ids for s in sub_batch],
                pad_id,
                active_dev,
            )
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])

            with self.bridge.sequential_layer_offload(), self._amp_context(active_dev):
                _ = forward_mod(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )

            del input_ids, attention_mask
            if "h" not in batch_captured_h:
                return
            h_curr = batch_captured_h["h"]

            aligned_dense: dict[str, Any] = {}
            routed_experts_in_batch: list[tuple[str, int, Any]] = []

            for p_name in list(resolved_modules.keys()):
                if p_name in unaligned:
                    continue
                x_raw = batch_captured_x.get(p_name)
                if p_name in expert_meta:
                    if x_raw is not None and x_raw.numel() > 0:
                        exp_idx = expert_meta[p_name][0]
                        routed_experts_in_batch.append(
                            (p_name, exp_idx, x_raw.reshape(-1, x_raw.shape[-1]))
                        )
                    continue

                if x_raw is None:
                    unaligned.add(p_name)
                    continue
                if x_raw.ndim == 3 and x_raw.shape[0] == bsz and x_raw.shape[1] == seq_len:
                    aligned_dense[p_name] = x_raw
                elif x_raw.ndim == 2 and x_raw.shape[0] == bsz * seq_len:
                    aligned_dense[p_name] = x_raw.reshape(bsz, seq_len, x_raw.shape[-1])
                else:
                    unaligned.add(p_name)

            has_experts_in_layer = len(expert_meta) > 0
            contributors_per_layer = max(
                1,
                len(aligned_dense) + (1 if has_experts_in_layer else 0),
            )
            denom = float(max(1, remaining_layers) * contributors_per_layer)

            if aligned_dense:
                for bi, sample in enumerate(sub_batch):
                    l_pos = list(sample.loss_positions)
                    r_b = (sample.target_hidden - h_curr[bi, l_pos]) / denom
                    p_pos = list(sample.preserve_positions)

                    for p_name, x_bt in aligned_dense.items():
                        k_t = x_bt[bi, l_pos]
                        s_rk[p_name].addmm_(r_b.transpose(0, 1), k_t)
                        target_tok_counts[p_name] += int(k_t.shape[0])
                        if exact_mode[p_name]:
                            s_kk[p_name].addmm_(k_t.transpose(0, 1), k_t)
                        else:
                            diag_kk[p_name].add_((k_t ** 2).sum(dim=0))
                            sum_k[p_name].add_(k_t.sum(dim=0))

                        if p_pos:
                            k_p = x_bt[bi, p_pos]
                            preserve_tok_counts[p_name] += int(k_p.shape[0])
                            if exact_mode[p_name]:
                                c_0[p_name].addmm_(k_p.transpose(0, 1), k_p)
                            else:
                                diag_c0[p_name].add_((k_p ** 2).sum(dim=0))

            if routed_experts_in_batch and "router_logits" in batch_captured_moe:
                router_logits = batch_captured_moe["router_logits"]
                moe_in_flat = batch_captured_moe.get("moe_in")
                flat_n = bsz * seq_len

                if int(router_logits.shape[0]) == flat_n:
                    k_eff = max(1, min(moe_top_k, int(router_logits.shape[-1])))
                    routing_probs = torch.softmax(router_logits, dim=-1)
                    top_k_vals, selected_experts = torch.topk(routing_probs, k=k_eff, dim=-1)
                    if moe_norm_topk:
                        top_k_vals = top_k_vals / top_k_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)

                    is_loss_flat = torch.zeros((flat_n,), dtype=torch.bool)
                    is_pres_flat = torch.zeros((flat_n,), dtype=torch.bool)
                    r_flat = torch.zeros((flat_n, hidden_dim), dtype=torch.float32)

                    for bi, sample in enumerate(sub_batch):
                        base_off = bi * seq_len
                        l_pos = list(sample.loss_positions)
                        r_b = (sample.target_hidden - h_curr[bi, l_pos]) / denom
                        for idx_i, ti in enumerate(l_pos):
                            fi = base_off + ti
                            is_loss_flat[fi] = True
                            r_flat[fi] = r_b[idx_i]
                        for ti in sample.preserve_positions:
                            is_pres_flat[base_off + ti] = True

                    for p_name, exp_idx, x_exp_mat in routed_experts_in_batch:
                        n_routed = int(x_exp_mat.shape[0])
                        slot_a, tok_a = torch.where((selected_experts == exp_idx).transpose(0, 1))
                        tok_b, slot_b = torch.where(selected_experts == exp_idx)

                        if int(tok_a.shape[0]) != n_routed:
                            unaligned.add(p_name)
                            continue

                        routed_tok, routed_slot = tok_a, slot_a
                        exp_in = batch_captured_exp_in.get(p_name)
                        if (
                            exp_in is not None
                            and moe_in_flat is not None
                            and int(exp_in.shape[0]) == n_routed
                            and int(exp_in.shape[-1]) == int(moe_in_flat.shape[-1])
                        ):
                            diff_a = float((exp_in - moe_in_flat[tok_a]).abs().max().item())
                            diff_b = float((exp_in - moe_in_flat[tok_b]).abs().max().item())
                            if diff_b < diff_a:
                                routed_tok, routed_slot = tok_b, slot_b

                        routed_w = top_k_vals[routed_tok, routed_slot].clamp(min=0.05)

                        loss_sel = is_loss_flat[routed_tok]
                        if bool(loss_sel.any().item()):
                            w_l = routed_w[loss_sel].unsqueeze(-1)
                            k_e = x_exp_mat[loss_sel] * w_l
                            r_e = r_flat[routed_tok[loss_sel]] * w_l
                            s_rk[p_name].addmm_(r_e.transpose(0, 1), k_e)
                            target_tok_counts[p_name] += int(k_e.shape[0])
                            if exact_mode[p_name]:
                                s_kk[p_name].addmm_(k_e.transpose(0, 1), k_e)
                            else:
                                diag_kk[p_name].add_((k_e ** 2).sum(dim=0))
                                sum_k[p_name].add_(k_e.sum(dim=0))

                        pres_sel = is_pres_flat[routed_tok]
                        if bool(pres_sel.any().item()):
                            w_p = routed_w[pres_sel].unsqueeze(-1)
                            k_pe = x_exp_mat[pres_sel] * w_p
                            preserve_tok_counts[p_name] += int(k_pe.shape[0])
                            if exact_mode[p_name]:
                                c_0[p_name].addmm_(k_pe.transpose(0, 1), k_pe)
                            else:
                                diag_c0[p_name].add_((k_pe ** 2).sum(dim=0))

        num_batches = (len(band_samples) + batch_size - 1) // batch_size
        try:
            with torch.no_grad():
                for b_idx in range(num_batches):
                    batch = band_samples[b_idx * batch_size : (b_idx + 1) * batch_size]
                    try:
                        _accumulate_one_forward(batch, dev)
                    except Exception as exc:
                        if not _is_cuda_oom_error(exc, torch):
                            raise
                        self._clear_cuda_cache(dev)
                        gc.collect()
                        for single_sample in batch:
                            try:
                                _accumulate_one_forward([single_sample], dev)
                            except Exception as single_exc:
                                if not _is_cuda_oom_error(single_exc, torch):
                                    raise
                                self._clear_cuda_cache(dev)
                                gc.collect()
                                with self._temporary_cpu_offload() as moved_to_cpu:
                                    if not moved_to_cpu:
                                        raise
                                    _accumulate_one_forward([single_sample], "cpu")
                            self._clear_cuda_cache(dev)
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

                prev_diag = (
                    running_diag_c0.get(p_name)
                    if running_diag_c0 is not None
                    else None
                )

                c0_leak_mat: Any = None
                c0_leak_diag: Any = None
                if exact_mode[p_name]:
                    kk_mat = s_kk.pop(p_name)
                    c0_mat = c_0.pop(p_name)
                    cur_diag = torch.diagonal(kk_mat).clone()
                    diag_mean = float(cur_diag.mean().item())
                    lam = self.config.ridge_lambda * max(diag_mean, 1e-4)
                    if preserve_tok_counts[p_name] > 0:
                        if eff_alpha > 0.0:
                            kk_mat.add_(c0_mat, alpha=eff_alpha)
                        if in_dim < 4096:
                            c0_leak_mat = c0_mat
                        else:
                            c0_leak_diag = torch.diagonal(c0_mat).clone()
                    del c0_mat
                    if prev_diag is not None and tuple(prev_diag.shape) == (in_dim,):
                        prev_f32 = prev_diag.detach().to("cpu", dtype=torch.float32)
                        prev_mean = float(prev_f32.mean().item())
                        if prev_mean > 0.0:
                            prev_scale = self.config.prev_macro_preserve_alpha * (
                                max(diag_mean, 1e-4) / prev_mean
                            )
                            kk_mat.diagonal().add_(prev_f32 * prev_scale)
                    kk_mat.diagonal().add_(lam)

                    rhs_t = s_rk.pop(p_name).transpose(0, 1)
                    delta_w = None
                    if in_dim >= 4096 and torch.cuda.is_available():
                        gpu_dev = None
                        a_gpu = None
                        rhs_gpu = None
                        sol_gpu = None
                        try:
                            best_free = -1
                            best_idx = 0
                            for g_idx in range(int(torch.cuda.device_count())):
                                try:
                                    free_b, _ = torch.cuda.mem_get_info(g_idx)
                                except Exception:
                                    free_b = 0
                                if free_b > best_free:
                                    best_free = free_b
                                    best_idx = g_idx
                            gpu_dev = torch.device(f"cuda:{best_idx}")
                            a_gpu = kk_mat.to(device=gpu_dev, dtype=torch.float32)
                            rhs_gpu = rhs_t.to(device=gpu_dev, dtype=torch.float32)
                            sol_gpu = _solve_linear_system_safe(torch, a_gpu, rhs_gpu)
                            delta_w_cand = sol_gpu.transpose(0, 1).to("cpu", dtype=torch.float32)
                            if bool(torch.isfinite(delta_w_cand).all().item()):
                                delta_w = delta_w_cand
                        except Exception:
                            delta_w = None
                        finally:
                            a_gpu = None
                            rhs_gpu = None
                            sol_gpu = None
                            self._clear_cuda_cache(gpu_dev if gpu_dev is not None else "cuda")
                    if delta_w is None:
                        delta_w = _solve_linear_system_safe(
                            torch,
                            kk_mat,
                            rhs_t,
                        ).transpose(0, 1)
                    del kk_mat, rhs_t
                else:
                    d_kk = diag_kk.pop(p_name)
                    d_c0 = diag_c0.pop(p_name)
                    k_sum_vec = sum_k.pop(p_name)
                    cur_diag = d_kk.clone()
                    diag_mean = float(d_kk.mean().item())
                    n_tok = max(1, target_tok_counts[p_name])
                    trace_kk = float(d_kk.sum().item())
                    mean_k_norm_sq = trace_kk / float(n_tok)
                    k_mean = k_sum_vec / float(n_tok)
                    coherence = min(
                        1.0,
                        max(
                            0.0,
                            float((k_mean ** 2).sum().item()) / max(mean_k_norm_sq, 1e-12),
                        ),
                    )
                    eff_corr_n = 1.0 + float(n_tok - 1) * coherence
                    trace_floor = eff_corr_n * mean_k_norm_sq
                    scale_ref = max(trace_floor, diag_mean, 1e-4)
                    lam_diag = self.config.ridge_lambda * scale_ref
                    c0_floor = (
                        float(d_c0.sum().item()) / float(max(1, preserve_tok_counts[p_name]))
                        if preserve_tok_counts[p_name] > 0
                        else 0.0
                    )
                    denom_vec = d_kk + trace_floor + (eff_alpha * (d_c0 + c0_floor)) + lam_diag
                    if prev_diag is not None and tuple(prev_diag.shape) == (in_dim,):
                        prev_f32 = prev_diag.detach().to("cpu", dtype=torch.float32)
                        prev_mean = float(prev_f32.mean().item())
                        if prev_mean > 0.0:
                            prev_scale = self.config.prev_macro_preserve_alpha * (
                                scale_ref / prev_mean
                            )
                            denom_vec = denom_vec + (prev_f32 * prev_scale)
                    delta_w = s_rk.pop(p_name) / denom_vec.unsqueeze(0)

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
                    if c0_leak_mat is not None:
                        c0_norm = float(torch.linalg.norm(c0_leak_mat).item())
                        if c0_norm > 0.0 and d_norm > 0.0:
                            proj_n = float(torch.linalg.norm(delta_w @ c0_leak_mat).item())
                            leak = proj_n / (float(torch.linalg.norm(delta_w).item()) * c0_norm + 1e-12)
                        del c0_leak_mat
                    elif c0_leak_diag is not None:
                        c0_d_norm = float(torch.linalg.norm(c0_leak_diag).item())
                        if c0_d_norm > 0.0 and d_norm > 0.0:
                            proj_n = float(
                                torch.linalg.norm(delta_w * c0_leak_diag.unsqueeze(0)).item()
                            )
                            leak = proj_n / (float(torch.linalg.norm(delta_w).item()) * c0_d_norm + 1e-12)

                candidate_w = w_f32 + delta_w

                anchor_raw: Any = None
                if reference_weights is not None and p_name in reference_weights:
                    anchor_raw = reference_weights[p_name]
                elif base_weights is not None and p_name in base_weights:
                    anchor_raw = base_weights[p_name]

                if isinstance(anchor_raw, torch.Tensor) and tuple(anchor_raw.shape) == tuple(candidate_w.shape):
                    anchor_f32 = anchor_raw.detach().to("cpu", dtype=torch.float32)
                    anchor_norm = float(torch.linalg.norm(anchor_f32).item()) or 1.0
                    cum_delta = candidate_w - anchor_f32
                    cum_norm = float(torch.linalg.norm(cum_delta).item())
                    cum_rel = cum_norm / anchor_norm
                    safe_cap = max_relative_delta * 0.995
                    if cum_rel > safe_cap and cum_norm > 0.0:
                        cum_delta.mul_((safe_cap * anchor_norm) / cum_norm)
                        candidate_w = anchor_f32 + cum_delta
                        rel_delta = safe_cap
                        clipped = True
                    else:
                        rel_delta = cum_rel

                updated_w = _cast_preserving_finite(candidate_w, orig_w.dtype, torch)
                if not bool(torch.isfinite(updated_w).all().item()):
                    continue

                if running_diag_c0 is not None:
                    if p_name in running_diag_c0:
                        running_diag_c0[p_name] = (
                            running_diag_c0[p_name].detach().to("cpu", dtype=torch.float32)
                            + cur_diag
                        )
                    else:
                        running_diag_c0[p_name] = cur_diag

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
                        is_moe_expert=(p_name in expert_meta),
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
        """Solve real (K, V*) for a single `param_name` with zero truncation and FP32 master state."""
        torch = self.torch
        try:
            module_name, target_module = self.bridge.get_named_module(param_name)
        except HFBridgeError as exc:
            raise TargetValueSolveError(str(exc)) from exc

        if not hasattr(target_module, "weight") or target_module.weight.ndim != 2:
            raise TargetValueSolveError(
                f"Target module '{module_name}' does not expose a 2D weight matrix."
            )

        # Zero truncation: keep every token intact
        ids = self.bridge._sanitize_token_ids(list(token_ids))
        dev = self._resolve_input_device()
        input_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        use_chunked = self._can_use_chunked_lm_head()
        base_model = self.bridge.model.base_model if use_chunked else None
        lm_head = self.bridge.model.get_output_embeddings() if use_chunked else None

        loss_pos, _ = _compute_loss_and_preserve_positions(len(ids), loss_token_indices)
        loss_idx_t = torch.tensor(loss_pos, dtype=torch.long, device=input_ids.device)

        captured: dict[str, Any] = {}

        def _capture_hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
            if not inputs:
                return
            x = inputs[0]
            y = output[0] if isinstance(output, tuple) else output
            if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and x.numel() > 0:
                captured["x"] = x.detach().to("cpu", dtype=torch.float32).reshape(-1, x.shape[-1])
                captured["y"] = y.detach().to("cpu", dtype=torch.float32).reshape(-1, y.shape[-1])
                captured["y_dtype"] = y.dtype
                captured["y_device"] = y.device

        cap_handle = target_module.register_forward_hook(_capture_hook)
        try:
            with torch.no_grad(), self.bridge.sequential_layer_offload(), self._amp_context(dev):
                if use_chunked and base_model is not None and lm_head is not None:
                    b_out = base_model(input_ids=input_ids, use_cache=False)
                    last_h = _extract_last_hidden_state(b_out)
                    loss_idx_h = _move_to_device(loss_idx_t, _tensor_device(last_h, dev), torch)
                    initial_loss = self._chunked_ce_no_grad(
                        last_h[0, loss_idx_h, :],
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
        y_dtype = captured.get("y_dtype", torch.float32)
        m_tokens, out_dim = int(y_base.shape[0]), int(y_base.shape[1])

        prev_grad_flags = [p.requires_grad for p in self.bridge.model.parameters()]
        for p in self.bridge.model.parameters():
            p.requires_grad_(False)

        # Keep delta_v & optimizer strictly in float32 on target_module output device
        y_dev = captured.get("y_device", _module_device(target_module, input_ids.device, torch))
        delta_v = torch.zeros((m_tokens, out_dim), dtype=torch.float32, device=y_dev, requires_grad=True)
        optimizer = torch.optim.Adam([delta_v], lr=self.config.lr)
        y_norm = float(torch.linalg.norm(y_base).item()) or 1.0
        max_delta_abs = y_norm * self.config.max_delta_norm_ratio
        is_fp16_model = (y_dtype == torch.float16) or (self._model_param_dtype() == torch.float16)
        loss_scale = 64.0 if is_fp16_model else 1.0
        clean_steps = 0

        def _inject_hook(_mod: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            y = output[0] if isinstance(output, tuple) else output
            if not isinstance(y, torch.Tensor) or y.numel() == 0:
                return output
            y_f32 = y.to(dtype=torch.float32)
            dv = _move_to_device(delta_v, _tensor_device(y, y.device), torch).to(
                dtype=torch.float32
            ).reshape(y.shape)
            new_y = _cast_preserving_finite(y_f32 + dv, y.dtype, torch)
            if isinstance(output, tuple):
                return (new_y, *output[1:])
            return new_y

        inj_handle = target_module.register_forward_hook(_inject_hook)
        final_loss = initial_loss
        try:
            with self._force_no_use_cache():
                for step_i in range(self.config.steps):
                    optimizer.zero_grad(set_to_none=True)
                    if use_chunked and base_model is not None and lm_head is not None:
                        with self._amp_context(dev):
                            b_out = base_model(input_ids=input_ids, use_cache=False)
                        last_h = _extract_last_hidden_state(b_out)
                        loss_idx_h = _move_to_device(
                            loss_idx_t,
                            _tensor_device(last_h, dev),
                            torch,
                        )
                        step_ce = self._chunked_ce_backward(
                            last_h[0, loss_idx_h, :],
                            input_ids[0, loss_idx_t + 1],
                            lm_head,
                            loss_scale=loss_scale,
                        )
                    else:
                        with self._amp_context(dev):
                            out = self.bridge.model(input_ids=input_ids, use_cache=False)
                        ce_loss = self._compute_ce_loss_tensor(out.logits, input_ids, loss_token_indices)
                        scaled_ce = ce_loss * float(loss_scale) if loss_scale != 1.0 else ce_loss
                        scaled_ce.backward()
                        step_ce = float(ce_loss.item())

                    if math.isfinite(step_ce) and delta_v.grad is not None:
                        grad_f32 = delta_v.grad.detach().to(dtype=torch.float32)
                        if loss_scale != 1.0:
                            grad_f32 = grad_f32 / float(loss_scale)
                        if bool(torch.isfinite(grad_f32).all().item()):
                            if self.config.l2_reg > 0.0:
                                reg_grad = (
                                    (2.0 * self.config.l2_reg / float(max(1, delta_v.numel())))
                                    * delta_v.detach()
                                )
                                grad_f32 = grad_f32 + reg_grad
                            g_norm = float(torch.linalg.norm(grad_f32).item())
                            if g_norm > self.config.max_grad_norm and g_norm > 0.0:
                                grad_f32 = grad_f32 * (self.config.max_grad_norm / g_norm)
                            delta_v.grad = grad_f32
                            optimizer.step()
                            with torch.no_grad():
                                d_norm = float(torch.linalg.norm(delta_v).item())
                                if d_norm > max_delta_abs and d_norm > 0.0:
                                    delta_v.mul_(max_delta_abs / d_norm)
                            final_loss = step_ce
                            if is_fp16_model:
                                clean_steps += 1
                                if clean_steps >= 4 and loss_scale < 1024.0:
                                    loss_scale = min(1024.0, loss_scale * 2.0)
                                    clean_steps = 0
                        elif is_fp16_model:
                            loss_scale = max(1.0, loss_scale * 0.5)
                            clean_steps = 0
                    elif is_fp16_model:
                        loss_scale = max(1.0, loss_scale * 0.5)
                        clean_steps = 0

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
