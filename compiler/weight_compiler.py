"""Null-space / circuit-aware weight compiler and single-layer micro-polisher.

Performs layer-by-layer weight updates inside the DoubleBufferPool without ever
materializing the full model in VRAM/RAM:
- Safe Add / Replace updates projected into the orthogonal complement
  (null-space) of each weight matrix's dominant preserved subspace.
- Strict Frobenius trust-region clipping & finite-value guards to prevent
  catastrophic forgetting or NaN corruption.
- MoE-aware selective updates touching ONLY active Top-K experts + shared
  expert / attention so untouched experts remain 100% bit-preserved.
- Local single-layer gradient micro-polish for repairing weak multi-hop
  reasoning detected by the Verification Gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from adapters.base_adapter import LayerSpec
from runtime.layer_streamer import LayerStreamer
from scanner.model_scanner import ModelProfile


class WeightCompileError(RuntimeError):
    """Raised when weight compilation cannot execute safely."""


@dataclass(frozen=True)
class WeightUpdateConfig:
    """Hyperparameters controlling null-space projection and trust-region bounds."""

    mode: str = "add"  # "add" | "replace"
    ridge_lambda: float = 1e-2
    step_scale: float = 0.25
    max_relative_delta: float = 0.05
    preserve_rank: int = 8
    replace_damping: float = 0.5
    micro_polish_steps: int = 6
    micro_polish_lr: float = 1e-2
    micro_polish_weight_decay: float = 1e-4

    def validate(self) -> None:
        if self.mode not in {"add", "replace"}:
            raise WeightCompileError(f"Unsupported compile mode: {self.mode!r}")
        if self.ridge_lambda <= 0.0:
            raise WeightCompileError("ridge_lambda must be > 0.")
        if self.step_scale <= 0.0:
            raise WeightCompileError("step_scale must be > 0.")
        if self.max_relative_delta <= 0.0 or self.max_relative_delta > 1.0:
            raise WeightCompileError("max_relative_delta must be in (0, 1].")
        if self.preserve_rank < 0:
            raise WeightCompileError("preserve_rank must be >= 0.")


@dataclass(frozen=True)
class TensorUpdateMetrics:
    """Per-tensor update diagnostics and preservation check."""

    tensor_name: str
    layer_index: int
    role: str  # "attention" | "mlp" | "expert" | "shared_expert"
    mode: str
    relative_delta_norm: float
    clipped: bool
    preservation_leak: float
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_name": self.tensor_name,
            "layer_index": self.layer_index,
            "role": self.role,
            "mode": self.mode,
            "relative_delta_norm": round(self.relative_delta_norm, 6),
            "clipped": self.clipped,
            "preservation_leak": round(self.preservation_leak, 6),
            "shape": list(self.shape),
        }


@dataclass
class LayerCompileResult:
    """Summary of all tensors modified during a single layer streaming pass."""

    layer_index: int
    stage: str
    segment: str
    active_experts: tuple[int, ...]
    skipped_experts: tuple[int, ...]
    updated_tensors: list[TensorUpdateMetrics] = field(default_factory=list)

    @property
    def modified_count(self) -> int:
        return len(self.updated_tensors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "stage": self.stage,
            "segment": self.segment,
            "active_experts": list(self.active_experts),
            "skipped_experts": list(self.skipped_experts),
            "modified_count": self.modified_count,
            "updated_tensors": [m.to_dict() for m in self.updated_tensors],
        }


@dataclass(frozen=True)
class MicroPolishResult:
    """Result of targeted local single-layer gradient micro-polish."""

    layer_index: int
    steps_run: int
    initial_loss: float
    final_loss: float
    improved: bool
    committed: bool
    updated_tensor_names: tuple[str, ...]
    active_experts: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "steps_run": self.steps_run,
            "initial_loss": round(self.initial_loss, 6),
            "final_loss": round(self.final_loss, 6),
            "improved": self.improved,
            "committed": self.committed,
            "updated_tensor_names": list(self.updated_tensor_names),
            "active_experts": list(self.active_experts),
        }


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError as exc:
        raise WeightCompileError(
            "PyTorch is required for weight compilation; current host is in control-only mode."
        ) from exc


def _as_normal_tensor(tensor_obj: Any, dtype: Any | None = None) -> Any:
    """Convert any tensor (including inference-mode tensors) into a normal autograd-safe tensor."""
    cloned = tensor_obj.detach().clone()
    if dtype is not None and cloned.dtype != dtype:
        return cloned.to(dtype=dtype)
    return cloned


def build_key_value_pairs(
    token_ids: Sequence[int],
    in_dim: int,
    out_dim: int,
    segment_salt: int = 1,
    device: str = "cpu",
    max_pairs: int = 32,
) -> tuple[Any, Any]:
    """Synthesize deterministic unit-norm (keys, target_values) for a token sequence.

    Uses torch.no_grad() rather than inference_mode() so returned tensors remain
    compatible with both closed-form updates and local autograd micro-polish.
    """
    torch = _require_torch()
    if in_dim <= 0 or out_dim <= 0:
        raise WeightCompileError(f"Invalid projection dimensions: in={in_dim}, out={out_dim}")

    ids = list(token_ids)
    if not ids:
        ids = [1, 2]
    elif len(ids) == 1:
        ids = [ids[0], ids[0] + 1]

    pair_count = min(max(1, len(ids) - 1), max_pairs)
    k_cols: list[Any] = []
    v_cols: list[Any] = []

    with torch.no_grad():
        for idx in range(pair_count):
            src_tok = int(ids[idx])
            dst_tok = int(ids[idx + 1])

            gen_k = torch.Generator(device="cpu")
            gen_k.manual_seed((src_tok * 1315423911 + segment_salt * 2654435761) & 0x7FFFFFFF)
            k_vec = torch.randn(in_dim, generator=gen_k, dtype=torch.float32)
            k_vec = k_vec / (torch.linalg.norm(k_vec) + 1e-8)

            gen_v = torch.Generator(device="cpu")
            gen_v.manual_seed((dst_tok * 2246822519 + segment_salt * 3266489917 + 17) & 0x7FFFFFFF)
            v_vec = torch.randn(out_dim, generator=gen_v, dtype=torch.float32)
            v_vec = v_vec / (torch.linalg.norm(v_vec) + 1e-8)

            k_cols.append(k_vec)
            v_cols.append(v_vec)

        keys = torch.stack(k_cols, dim=1).to(device=device)
        values = torch.stack(v_cols, dim=1).to(device=device)
    return keys, values


def _compute_preservation_basis(
    weight_f32: Any,
    preserve_rank: int,
    preserved_keys: Any = None,
) -> Any:
    """Compute an orthonormal basis U_0 (in_dim x r) spanning preserved input directions."""
    torch = _require_torch()
    out_dim, in_dim = int(weight_f32.shape[0]), int(weight_f32.shape[1])

    if preserved_keys is not None:
        pk = preserved_keys.to(device=weight_f32.device, dtype=torch.float32)
        if pk.ndim == 1:
            pk = pk.unsqueeze(1)
        if pk.shape[0] != in_dim and pk.shape[1] == in_dim:
            pk = pk.transpose(0, 1)
        if pk.shape[0] == in_dim and pk.shape[1] > 0:
            q_mat, _ = torch.linalg.qr(pk, mode="reduced")
            max_r = max(0, min(q_mat.shape[1], in_dim - 1))
            if max_r > 0:
                return q_mat[:, :max_r]
            return None

    if preserve_rank <= 0 or in_dim <= 2:
        return None

    rank = min(preserve_rank, min(out_dim, in_dim) // 2, in_dim - 1)
    if rank <= 0:
        return None

    if min(out_dim, in_dim) > 128 and hasattr(torch, "svd_lowrank"):
        _, _, v_mat = torch.svd_lowrank(weight_f32, q=rank, niter=2)
        return v_mat[:, :rank]

    _, _, vh = torch.linalg.svd(weight_f32, full_matrices=False)
    return vh[:rank, :].transpose(0, 1)


def compute_nullspace_weight_update(
    weight: Any,
    keys: Any,
    values: Any,
    config: WeightUpdateConfig,
    preserved_keys: Any = None,
) -> tuple[Any, float, bool, float]:
    """Compute a null-space projected, trust-region bounded weight update.

    Returns:
        (updated_weight, relative_delta_norm, was_clipped, preservation_leak)
    """
    torch = _require_torch()
    config.validate()

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise WeightCompileError("Null-space update requires a 2D torch.Tensor weight matrix.")

    orig_dtype = weight.dtype
    orig_device = weight.device

    with torch.inference_mode():
        w = weight.to(dtype=torch.float32)
        out_dim, in_dim = int(w.shape[0]), int(w.shape[1])

        k_mat = keys.to(device=orig_device, dtype=torch.float32)
        v_mat = values.to(device=orig_device, dtype=torch.float32)
        if k_mat.ndim == 1:
            k_mat = k_mat.unsqueeze(1)
        if v_mat.ndim == 1:
            v_mat = v_mat.unsqueeze(1)

        if k_mat.shape[0] != in_dim or v_mat.shape[0] != out_dim or k_mat.shape[1] != v_mat.shape[1]:
            raise WeightCompileError(
                f"Shape mismatch: W={tuple(w.shape)}, K={tuple(k_mat.shape)}, V={tuple(v_mat.shape)}"
            )

        basis = _compute_preservation_basis(
            w,
            preserve_rank=config.preserve_rank,
            preserved_keys=preserved_keys,
        )

        # Project keys into orthogonal complement (null-space) of preserved directions:
        # K_proj = (I - U_0 U_0^T) K
        if basis is not None:
            k_proj = k_mat - basis @ (basis.transpose(0, 1) @ k_mat)
        else:
            k_proj = k_mat

        k_proj_norm = float(torch.linalg.norm(k_proj).item())
        if k_proj_norm < 1e-8:
            return weight.clone(), 0.0, False, 0.0

        current_proj = w @ k_proj
        if config.mode == "replace":
            residual = (v_mat - current_proj) * config.replace_damping
        else:
            residual = v_mat - current_proj

        # Ridge solve in column space (n x n)
        n_cols = k_proj.shape[1]
        gram = k_proj.transpose(0, 1) @ k_proj
        reg_eye = torch.eye(n_cols, device=orig_device, dtype=torch.float32) * float(config.ridge_lambda)
        solved = torch.linalg.solve(gram + reg_eye, k_proj.transpose(0, 1))
        delta = (residual @ solved) * float(config.step_scale)

        # Re-project rows of delta onto null-space to suppress floating-point drift
        if basis is not None:
            delta = delta - (delta @ basis) @ basis.transpose(0, 1)

        w_norm = float(torch.linalg.norm(w).item())
        d_norm = float(torch.linalg.norm(delta).item())
        denom = w_norm if w_norm > 1e-8 else 1.0
        rel_norm = d_norm / denom

        clipped = False
        if rel_norm > config.max_relative_delta and d_norm > 0.0:
            scale = (config.max_relative_delta * denom) / d_norm
            delta = delta * scale
            rel_norm = config.max_relative_delta
            clipped = True

        preservation_leak = 0.0
        if basis is not None and float(torch.linalg.norm(delta).item()) > 1e-12:
            leak_mat = delta @ basis
            preservation_leak = float(
                (torch.linalg.norm(leak_mat) / (torch.linalg.norm(delta) + 1e-12)).item()
            )

        updated = w + delta
        if not bool(torch.isfinite(updated).all().item()):
            raise WeightCompileError("Non-finite values produced during null-space weight update.")

        out_tensor = updated.to(dtype=orig_dtype)

    # Materialize as a normal tensor outside inference_mode so downstream passes stay autograd-safe
    return _as_normal_tensor(out_tensor), rel_norm, clipped, preservation_leak


def _select_target_params_for_role(
    spec: LayerSpec,
    loaded_tensors: Mapping[str, Any],
    target_roles: Sequence[str],
    active_experts: Sequence[int] | None,
) -> list[tuple[str, str]]:
    """Return list of (param_name, role_tag) for 2D modifiable weight tensors."""
    roles = set(target_roles)
    selected: list[tuple[str, str]] = []

    def _is_2d_weight(name: str) -> bool:
        t = loaded_tensors.get(name)
        return t is not None and hasattr(t, "ndim") and int(t.ndim) == 2

    if "attention" in roles:
        for p in spec.attention_params:
            if _is_2d_weight(p):
                selected.append((p, "attention"))

    if "mlp" in roles:
        for p in spec.mlp_params:
            if _is_2d_weight(p):
                selected.append((p, "mlp"))

    if "shared_expert" in roles:
        for p in spec.shared_expert_params:
            if _is_2d_weight(p):
                selected.append((p, "shared_expert"))

    if "expert" in roles and spec.expert_params:
        allowed_eids = (
            sorted(spec.expert_params.keys())
            if active_experts is None
            else [eid for eid in sorted(spec.expert_params.keys()) if eid in set(active_experts)]
        )
        for eid in allowed_eids:
            for p in spec.expert_params[eid]:
                if _is_2d_weight(p):
                    selected.append((p, "expert"))

    return selected


class WeightCompiler:
    """Layer-by-layer null-space weight compiler and targeted local micro-polisher."""

    def __init__(
        self,
        profile: ModelProfile,
        config: WeightUpdateConfig | None = None,
    ) -> None:
        self.profile = profile
        self.config = config if config is not None else WeightUpdateConfig()
        self.config.validate()

    def compile_layer(
        self,
        streamer: LayerStreamer,
        layer_index: int,
        token_ids: Sequence[int],
        stage: str,
        segment: str,
        target_roles: Sequence[str],
        active_experts: Sequence[int] | None = None,
        preserved_keys_by_param: Mapping[str, Any] | None = None,
        slot_id: int | None = None,
    ) -> LayerCompileResult:
        """Stream a single layer, apply null-space updates, commit overlay, and evict."""
        _require_torch()
        segment_salt_map = {
            "pretrain": 11,
            "context": 23,
            "thinking": 37,
            "assistant": 53,
        }
        salt = segment_salt_map.get(segment, 7) + (layer_index * 97)

        roles_set = set(target_roles)
        result = LayerCompileResult(
            layer_index=layer_index,
            stage=stage,
            segment=segment,
            active_experts=(),
            skipped_experts=(),
        )

        with streamer.stream_layer(
            layer_index=layer_index,
            slot_id=slot_id,
            active_experts=active_experts,
            release_on_exit=True,
            include_attention=("attention" in roles_set),
            include_mlp=("mlp" in roles_set),
            include_router=False,
            include_shared_expert=("shared_expert" in roles_set),
            include_norms=False,
        ) as batch:
            result.active_experts = batch.active_expert_ids
            result.skipped_experts = batch.skipped_expert_ids

            targets = _select_target_params_for_role(
                spec=batch.layer_spec,
                loaded_tensors=batch.tensors,
                target_roles=target_roles,
                active_experts=batch.active_expert_ids if batch.layer_spec.is_moe_layer else None,
            )

            updates_to_commit: dict[str, Any] = {}
            for param_idx, (param_name, role_tag) in enumerate(targets):
                weight = batch.tensors[param_name]
                out_dim, in_dim = int(weight.shape[0]), int(weight.shape[1])
                keys, values = build_key_value_pairs(
                    token_ids=token_ids,
                    in_dim=in_dim,
                    out_dim=out_dim,
                    segment_salt=salt + param_idx * 13,
                    device=str(weight.device),
                )
                preserved = (
                    preserved_keys_by_param.get(param_name)
                    if preserved_keys_by_param is not None
                    else None
                )
                updated_w, rel_delta, clipped, leak = compute_nullspace_weight_update(
                    weight=weight,
                    keys=keys,
                    values=values,
                    config=self.config,
                    preserved_keys=preserved,
                )
                updates_to_commit[param_name] = updated_w
                result.updated_tensors.append(
                    TensorUpdateMetrics(
                        tensor_name=param_name,
                        layer_index=layer_index,
                        role=role_tag,
                        mode=self.config.mode,
                        relative_delta_norm=rel_delta,
                        clipped=clipped,
                        preservation_leak=leak,
                        shape=(out_dim, in_dim),
                    )
                )

            if updates_to_commit:
                streamer.commit_layer_updates(updates_to_commit)

        return result

    def micro_polish_layer(
        self,
        streamer: LayerStreamer,
        layer_index: int,
        token_ids: Sequence[int],
        active_experts: Sequence[int] | None = None,
        steps: int | None = None,
        lr: float | None = None,
        preserved_keys_by_param: Mapping[str, Any] | None = None,
    ) -> MicroPolishResult:
        """Run bounded single-layer local gradient micro-polish with null-space grad projection."""
        torch = _require_torch()
        num_steps = self.config.micro_polish_steps if steps is None else max(1, int(steps))
        step_lr = self.config.micro_polish_lr if lr is None else float(lr)

        target_roles = (
            ("expert", "shared_expert", "mlp")
            if self.profile.topology.moe.is_moe
            else ("mlp", "attention")
        )

        with streamer.stream_layer(
            layer_index=layer_index,
            slot_id=layer_index % 2,
            active_experts=active_experts,
            release_on_exit=True,
            include_attention=("attention" in target_roles),
            include_mlp=("mlp" in target_roles),
            include_router=False,
            include_shared_expert=("shared_expert" in target_roles),
            include_norms=False,
        ) as batch:
            targets = _select_target_params_for_role(
                spec=batch.layer_spec,
                loaded_tensors=batch.tensors,
                target_roles=target_roles,
                active_experts=batch.active_expert_ids if batch.layer_spec.is_moe_layer else None,
            )
            if not targets:
                return MicroPolishResult(
                    layer_index=layer_index,
                    steps_run=0,
                    initial_loss=0.0,
                    final_loss=0.0,
                    improved=False,
                    committed=False,
                    updated_tensor_names=(),
                    active_experts=batch.active_expert_ids,
                )

            work_items: list[dict[str, Any]] = []
            for p_idx, (param_name, _) in enumerate(targets):
                orig = batch.tensors[param_name]
                out_dim, in_dim = int(orig.shape[0]), int(orig.shape[1])
                w_init = _as_normal_tensor(orig, dtype=torch.float32)
                w_param = w_init.clone().requires_grad_(True)
                keys, values = build_key_value_pairs(
                    token_ids=token_ids,
                    in_dim=in_dim,
                    out_dim=out_dim,
                    segment_salt=701 + layer_index * 31 + p_idx * 17,
                    device=str(orig.device),
                )
                keys = _as_normal_tensor(keys, dtype=torch.float32)
                values = _as_normal_tensor(values, dtype=torch.float32)
                preserved = (
                    _as_normal_tensor(preserved_keys_by_param[param_name], dtype=torch.float32)
                    if (preserved_keys_by_param is not None and param_name in preserved_keys_by_param)
                    else None
                )
                with torch.no_grad():
                    basis = _compute_preservation_basis(
                        w_init,
                        preserve_rank=self.config.preserve_rank,
                        preserved_keys=preserved,
                    )
                    if basis is not None:
                        basis = _as_normal_tensor(basis, dtype=torch.float32)
                    w_norm = float(torch.linalg.norm(w_init).item()) or 1.0

                work_items.append(
                    {
                        "name": param_name,
                        "orig_dtype": orig.dtype,
                        "w_init": w_init,
                        "w_param": w_param,
                        "keys": keys,
                        "values": values,
                        "basis": basis,
                        "max_delta_abs": w_norm * self.config.max_relative_delta,
                    }
                )

            def _eval_loss() -> Any:
                total = torch.zeros((), device=work_items[0]["w_param"].device, dtype=torch.float32)
                for item in work_items:
                    pred = item["w_param"] @ item["keys"]
                    mse = torch.mean((pred - item["values"]) ** 2)
                    reg = self.config.micro_polish_weight_decay * torch.mean(
                        (item["w_param"] - item["w_init"]) ** 2
                    )
                    total = total + mse + reg
                return total / float(len(work_items))

            with torch.no_grad():
                initial_loss = float(_eval_loss().item())

            for step_i in range(num_steps):
                cosine_factor = 0.5 * (1.0 + math.cos(math.pi * step_i / max(1, num_steps)))
                eff_lr = step_lr * (0.2 + 0.8 * cosine_factor)

                loss = _eval_loss()
                loss.backward()

                with torch.no_grad():
                    for item in work_items:
                        grad = item["w_param"].grad
                        if grad is None:
                            continue
                        basis = item["basis"]
                        if basis is not None:
                            grad = grad - (grad @ basis) @ basis.transpose(0, 1)
                        item["w_param"].sub_(grad * eff_lr)
                        # Enforce Frobenius trust-region around w_init
                        diff = item["w_param"] - item["w_init"]
                        diff_norm = float(torch.linalg.norm(diff).item())
                        if diff_norm > item["max_delta_abs"] and diff_norm > 0.0:
                            item["w_param"].copy_(
                                item["w_init"] + diff * (item["max_delta_abs"] / diff_norm)
                            )
                        item["w_param"].grad = None

            with torch.no_grad():
                final_loss = float(_eval_loss().item())

            improved = bool(math.isfinite(final_loss) and final_loss < initial_loss)
            committed_names: list[str] = []
            if improved:
                to_commit = {
                    item["name"]: _as_normal_tensor(item["w_param"], dtype=item["orig_dtype"])
                    for item in work_items
                }
                streamer.commit_layer_updates(to_commit)
                committed_names = sorted(to_commit.keys())

            return MicroPolishResult(
                layer_index=layer_index,
                steps_run=num_steps,
                initial_loss=initial_loss,
                final_loss=final_loss,
                improved=improved,
                committed=improved,
                updated_tensor_names=tuple(committed_names),
                active_experts=batch.active_expert_ids,
            )
