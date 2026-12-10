"""Real target-value (K, V*) solver using causal-LM cross-entropy loss.

Replaces synthetic (K, V) pairs in production runs:
1. Hooks the exact target `nn.Linear` module (Dense MLP/Attention or MoE expert).
2. Captures its real input activation matrix `K` (in_dim x m) and current output
   `V_0` (out_dim x m) during a real forward pass.
3. Freezes all model parameters and optimizes ONLY a tiny output residual
   `delta_v` (m x out_dim) directly against the real causal-LM cross-entropy
   loss on the target tokens (`system` + `user` + `Max_Thinking` [if thinking] +
   `assistant`).
4. Returns `K` and `V* = V_0 + delta_v` ready for `compute_nullspace_weight_update`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from runtime.hf_forward_bridge import HFBridgeError, HFForwardBridge


class TargetValueSolveError(RuntimeError):
    """Raised when real (K, V*) solving fails for a target parameter."""


@dataclass(frozen=True)
class TargetValueSolveConfig:
    """Hyperparameters for real target-value delta_v optimization."""

    steps: int = 8
    lr: float = 0.25
    l2_reg: float = 1e-3
    max_delta_norm_ratio: float = 0.35
    max_tokens: int = 128

    def validate(self) -> None:
        if self.steps <= 0:
            raise TargetValueSolveError("steps must be > 0.")
        if self.lr <= 0.0:
            raise TargetValueSolveError("lr must be > 0.")
        if self.l2_reg < 0.0:
            raise TargetValueSolveError("l2_reg must be >= 0.")


@dataclass(frozen=True)
class TargetValueSolution:
    """Real (K, V*) matrices solved from causal-LM cross-entropy loss."""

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


class TargetValueSolver:
    """Solves real (K, V*) pairs for any 2D Linear parameter via frozen-weight delta_v optimization."""

    def __init__(
        self,
        bridge: HFForwardBridge,
        config: TargetValueSolveConfig | None = None,
    ) -> None:
        self.bridge = bridge
        self.torch = bridge.torch
        self.config = config if config is not None else TargetValueSolveConfig()
        self.config.validate()

    def _compute_ce_loss_tensor(
        self,
        logits: Any,
        input_ids: Any,
        loss_token_indices: Sequence[int] | None,
    ) -> Any:
        input_ids_aligned = input_ids.to(logits.device)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids_aligned[:, 1:].contiguous()

        if loss_token_indices is not None:
            valid = sorted(
                {int(pos) - 1 for pos in loss_token_indices if 1 <= int(pos) < input_ids.shape[1]}
            )
            if valid:
                idx_t = self.torch.tensor(valid, dtype=self.torch.long, device=shift_logits.device)
                shift_logits = shift_logits[:, idx_t, :]
                shift_labels = shift_labels[:, idx_t]

        return self.torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
        )

    def solve_for_param(
        self,
        param_name: str,
        layer_index: int,
        token_ids: Sequence[int],
        loss_token_indices: Sequence[int] | None = None,
    ) -> TargetValueSolution | None:
        """Solve real (K, V*) for `param_name`.

        Returns None when an MoE expert receives 0 routed tokens on this batch
        (so untouched experts remain cleanly skipped).
        """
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
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.bridge.model_device)

        # Pass 1: Capture real input K and base output V_0 without autograd
        captured: dict[str, Any] = {}

        def _capture_hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
            if not inputs:
                return
            x = inputs[0]
            y = output[0] if isinstance(output, tuple) else output
            if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and x.numel() > 0:
                captured["x"] = x.detach().to("cpu", dtype=torch.float32).reshape(-1, x.shape[-1])
                captured["y"] = y.detach().to("cpu", dtype=torch.float32).reshape(-1, y.shape[-1])
                captured["y_shape"] = tuple(y.shape)

        cap_handle = target_module.register_forward_hook(_capture_hook)
        try:
            with self.bridge.sequential_layer_offload(), torch.no_grad():
                base_out = self.bridge.model(input_ids=input_ids, use_cache=False)
                base_logits = base_out.logits.to("cpu", dtype=torch.float32)
                initial_loss = float(
                    self._compute_ce_loss_tensor(base_logits, input_ids, loss_token_indices).item()
                )
        finally:
            cap_handle.remove()

        if "x" not in captured or "y" not in captured or captured["x"].shape[0] == 0:
            # Typical for unrouted MoE experts on this batch -> skip cleanly
            return None

        x_mat = captured["x"]  # [m, in_dim]
        y_base = captured["y"]  # [m, out_dim]
        m_tokens, out_dim = int(y_base.shape[0]), int(y_base.shape[1])

        # Freeze all model parameters so autograd tracks ONLY delta_v ([m, out_dim])
        prev_grad_flags = [p.requires_grad for p in self.bridge.model.parameters()]
        for p in self.bridge.model.parameters():
            p.requires_grad_(False)

        delta_v = torch.zeros((m_tokens, out_dim), dtype=torch.float32, requires_grad=True)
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
                cosine_factor = 0.5 * (1.0 + math.cos(math.pi * step_i / max(1, self.config.steps)))
                eff_lr = self.config.lr * (0.25 + 0.75 * cosine_factor)

                with self.bridge.sequential_layer_offload():
                    out = self.bridge.model(input_ids=input_ids, use_cache=False)
                    logits = out.logits.to("cpu", dtype=torch.float32)
                    ce_loss = self._compute_ce_loss_tensor(logits, input_ids, loss_token_indices)
                    reg_loss = self.config.l2_reg * torch.mean(delta_v ** 2)
                    total_loss = ce_loss + reg_loss

                total_loss.backward()
                with torch.no_grad():
                    grad = delta_v.grad
                    if grad is not None and bool(torch.isfinite(grad).all().item()):
                        delta_v.sub_(grad * eff_lr)
                        d_norm = float(torch.linalg.norm(delta_v).item())
                        if d_norm > max_delta_abs and d_norm > 0.0:
                            delta_v.mul_(max_delta_abs / d_norm)
                    delta_v.grad = None
                    final_loss = float(ce_loss.item())
        finally:
            inj_handle.remove()
            for p, flag in zip(self.bridge.model.parameters(), prev_grad_flags):
                p.requires_grad_(flag)

        # Compute exact keys K [in_dim, m] and target values V* = (W @ K) + delta_v^T [out_dim, m]
        # Subtract bias if present so V* matches pure linear W @ K in compute_nullspace_weight_update
        with torch.no_grad():
            bias = getattr(target_module, "bias", None)
            if bias is not None and isinstance(bias, torch.Tensor):
                y_linear = y_base - bias.detach().to("cpu", dtype=torch.float32).reshape(1, -1)
            else:
                y_linear = y_base
            v_star = (y_linear + delta_v.detach()).transpose(0, 1).contiguous()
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
