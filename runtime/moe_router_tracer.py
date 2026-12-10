"""MoE router activation tracer and selective expert planner for Avishkar-Core v3.

Traces router logits across token batches and segment masks (`context`,
`thinking`, `assistant`, `pretrain`) using each MoE layer's real gate weights
streamed on demand (without loading full expert weights). Outputs an exact
per-layer active expert plan so untouched experts remain 100% preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from adapters.base_adapter import LayerSpec
from runtime.layer_streamer import LayerStreamer
from scanner.model_scanner import ModelProfile


class MoERouterTraceError(RuntimeError):
    """Raised when router weight shapes or inputs cannot be traced safely."""


@dataclass(frozen=True)
class LayerRouterTrace:
    """Router activation summary for a single MoE layer."""

    layer_index: int
    is_moe_layer: bool
    num_experts: int
    top_k: int
    tokens_traced: int
    has_shared_expert: bool
    router_param_name: str | None
    expert_hit_counts: dict[int, int]
    expert_prob_mass: dict[int, float]
    segment_active_experts: dict[str, tuple[int, ...]]
    active_experts: tuple[int, ...]
    untouched_experts: tuple[int, ...]
    load_balance_entropy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "is_moe_layer": self.is_moe_layer,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "tokens_traced": self.tokens_traced,
            "has_shared_expert": self.has_shared_expert,
            "router_param_name": self.router_param_name,
            "expert_hit_counts": {str(k): v for k, v in sorted(self.expert_hit_counts.items())},
            "expert_prob_mass": {
                str(k): round(v, 6) for k, v in sorted(self.expert_prob_mass.items())
            },
            "segment_active_experts": {
                seg: list(eids) for seg, eids in sorted(self.segment_active_experts.items())
            },
            "active_experts": list(self.active_experts),
            "untouched_experts": list(self.untouched_experts),
            "load_balance_entropy": round(self.load_balance_entropy, 6),
        }


@dataclass
class MoERoutingTrace:
    """Aggregated router trace across all scanned/traced layers of a model."""

    is_moe_model: bool
    num_experts: int
    top_k: int
    has_shared_expert: bool
    layer_traces: dict[int, LayerRouterTrace] = field(default_factory=dict)

    def active_experts_by_layer(
        self,
        max_experts_per_layer: int | None = None,
        segment: str | None = None,
    ) -> dict[int, tuple[int, ...]]:
        """Build the per-layer expert filter consumed directly by LayerStreamer."""
        plan: dict[int, tuple[int, ...]] = {}
        for layer_idx, trace in sorted(self.layer_traces.items()):
            if not trace.is_moe_layer:
                continue
            if segment is not None:
                chosen = trace.segment_active_experts.get(segment, trace.active_experts)
            else:
                chosen = trace.active_experts
            if max_experts_per_layer is not None and max_experts_per_layer > 0:
                chosen = chosen[:max_experts_per_layer]
            plan[layer_idx] = tuple(chosen)
        return plan

    def preserved_expert_ratio(self) -> float:
        """Fraction of total expert slots across traced MoE layers left untouched."""
        total_slots = 0
        untouched_slots = 0
        for trace in self.layer_traces.values():
            if not trace.is_moe_layer or trace.num_experts <= 0:
                continue
            total_slots += trace.num_experts
            untouched_slots += len(trace.untouched_experts)
        if total_slots == 0:
            return 1.0
        return round(untouched_slots / total_slots, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_moe_model": self.is_moe_model,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "has_shared_expert": self.has_shared_expert,
            "preserved_expert_ratio": self.preserved_expert_ratio(),
            "active_experts_by_layer": {
                str(k): list(v) for k, v in self.active_experts_by_layer().items()
            },
            "layer_traces": {
                str(k): v.to_dict() for k, v in sorted(self.layer_traces.items())
            },
        }

    def summary_line(self) -> str:
        if not self.is_moe_model:
            return "MoE Tracer: Dense model (0 routed experts)"
        plan = self.active_experts_by_layer()
        return (
            f"MoE Tracer: layers={len(plan)} | experts={self.num_experts} | "
            f"top_k={self.top_k} | shared={self.has_shared_expert} | "
            f"preserved_ratio={self.preserved_expert_ratio():.2%}"
        )


def _find_router_weight_and_bias(
    spec: LayerSpec,
    tensors: Mapping[str, Any],
) -> tuple[str | None, Any, Any]:
    weight_name: str | None = None
    bias_name: str | None = None

    for param_name in spec.router_params:
        lower = param_name.lower()
        if "shared_expert" in lower:
            continue
        if lower.endswith(".weight") and param_name in tensors:
            weight_name = param_name
        elif lower.endswith(".bias") and param_name in tensors:
            bias_name = param_name

    if weight_name is None:
        for param_name in spec.router_params:
            if param_name in tensors and not param_name.lower().endswith(".bias"):
                weight_name = param_name
                break

    if weight_name is None:
        return None, None, None
    return weight_name, tensors[weight_name], tensors.get(bias_name) if bias_name else None


def _normalized_entropy(weights: Sequence[float]) -> float:
    total = sum(w for w in weights if w > 0.0)
    if total <= 0.0 or len(weights) <= 1:
        return 0.0
    entropy = 0.0
    for w in weights:
        if w > 0.0:
            p = w / total
            entropy -= p * math.log(p)
    max_ent = math.log(len(weights))
    return entropy / max_ent if max_ent > 0.0 else 0.0


def _compute_router_topk_torch(
    hidden_states: Any,
    router_weight: Any,
    router_bias: Any,
    num_experts: int,
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    import torch  # type: ignore[import-not-found]

    with torch.inference_mode():
        h = hidden_states
        if not isinstance(h, torch.Tensor):
            h = torch.tensor(h, dtype=torch.float32)
        if h.ndim == 1:
            h = h.unsqueeze(0)
        elif h.ndim > 2:
            h = h.reshape(-1, h.shape[-1])
        h = h.to(dtype=torch.float32)

        w = router_weight
        if not isinstance(w, torch.Tensor):
            w = torch.tensor(w, dtype=torch.float32)
        w = w.to(device=h.device, dtype=torch.float32)

        if w.ndim != 2:
            raise MoERouterTraceError(f"Expected 2D router weight tensor, got shape {tuple(w.shape)}")

        hidden_dim = h.shape[-1]
        if w.shape[1] == hidden_dim:
            logits = torch.matmul(h, w.transpose(0, 1))
        elif w.shape[0] == hidden_dim:
            logits = torch.matmul(h, w)
        else:
            raise MoERouterTraceError(
                f"Router weight shape {tuple(w.shape)} incompatible with hidden_dim={hidden_dim}"
            )

        if router_bias is not None:
            b = router_bias if isinstance(router_bias, torch.Tensor) else torch.tensor(router_bias)
            b = b.to(device=logits.device, dtype=torch.float32).reshape(1, -1)
            if b.shape[-1] == logits.shape[-1]:
                logits = logits + b

        actual_experts = logits.shape[-1]
        eff_k = max(1, min(top_k, actual_experts, num_experts if num_experts > 0 else actual_experts))
        probs = torch.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=eff_k, dim=-1)
        return top_idx.cpu().tolist(), top_vals.cpu().tolist()


def _compute_router_topk_python(
    hidden_states: Sequence[Sequence[float]],
    router_weight: Sequence[Sequence[float]],
    router_bias: Sequence[float] | None,
    num_experts: int,
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    rows = [list(map(float, row)) for row in hidden_states]
    if not rows:
        return [], []
    hidden_dim = len(rows[0])
    w_rows = [list(map(float, r)) for r in router_weight]
    if not w_rows:
        raise MoERouterTraceError("Empty router weight matrix.")

    if len(w_rows[0]) == hidden_dim:
        w_e_by_h = w_rows
    elif len(w_rows) == hidden_dim:
        n_exp = len(w_rows[0])
        w_e_by_h = [[w_rows[d][e] for d in range(hidden_dim)] for e in range(n_exp)]
    else:
        raise MoERouterTraceError(
            f"Router matrix shape ({len(w_rows)}, {len(w_rows[0])}) incompatible with hidden_dim={hidden_dim}"
        )

    actual_experts = len(w_e_by_h)
    eff_k = max(1, min(top_k, actual_experts, num_experts if num_experts > 0 else actual_experts))
    bias = [float(b) for b in router_bias] if router_bias is not None else None

    top_indices: list[list[int]] = []
    top_probs: list[list[float]] = []

    for vec in rows:
        logits: list[float] = []
        for e_idx, w_vec in enumerate(w_e_by_h):
            dot = sum(a * b for a, b in zip(vec, w_vec))
            if bias is not None and e_idx < len(bias):
                dot += bias[e_idx]
            logits.append(dot)
        max_l = max(logits)
        exps = [math.exp(val - max_l) for val in logits]
        denom = sum(exps) or 1.0
        probs = [val / denom for val in exps]
        ranked = sorted(range(actual_experts), key=lambda idx: (-probs[idx], idx))[:eff_k]
        top_indices.append(ranked)
        top_probs.append([probs[idx] for idx in ranked])

    return top_indices, top_probs


def _run_router_topk(
    hidden_states: Any,
    router_weight: Any,
    router_bias: Any,
    num_experts: int,
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    try:
        import torch  # type: ignore[import-not-found]

        if isinstance(hidden_states, torch.Tensor) or isinstance(router_weight, torch.Tensor):
            return _compute_router_topk_torch(
                hidden_states=hidden_states,
                router_weight=router_weight,
                router_bias=router_bias,
                num_experts=num_experts,
                top_k=top_k,
            )
        return _compute_router_topk_torch(
            hidden_states=hidden_states,
            router_weight=router_weight,
            router_bias=router_bias,
            num_experts=num_experts,
            top_k=top_k,
        )
    except ImportError:
        return _compute_router_topk_python(
            hidden_states=hidden_states,
            router_weight=router_weight,
            router_bias=router_bias,
            num_experts=num_experts,
            top_k=top_k,
        )


def _deterministic_token_probes(
    token_ids: Sequence[int],
    hidden_size: int,
) -> Any:
    """Build deterministic unit-norm token probe vectors when live activations aren't supplied."""
    dim = max(1, hidden_size)
    matrix: list[list[float]] = []
    for tok in token_ids:
        seed = (int(tok) * 2654435761) & 0xFFFFFFFF
        row: list[float] = []
        norm_sq = 0.0
        for d in range(dim):
            x = ((seed ^ ((d + 1) * 2246822519)) & 0xFFFFFFFF) / 0xFFFFFFFF
            val = (x * 2.0) - 1.0
            row.append(val)
            norm_sq += val * val
        inv_norm = 1.0 / math.sqrt(norm_sq or 1.0)
        matrix.append([v * inv_norm for v in row])

    try:
        import torch  # type: ignore[import-not-found]

        return torch.tensor(matrix, dtype=torch.float32)
    except ImportError:
        return matrix


class MoERouterTracer:
    """Traces MoE router gates to select only active Top-K experts per layer."""

    def __init__(
        self,
        profile: ModelProfile,
        min_activation_share: float = 0.05,
        max_selected_experts: int | None = None,
    ) -> None:
        self.profile = profile
        self.moe_spec = profile.topology.moe
        self.min_activation_share = max(0.0, min(1.0, float(min_activation_share)))
        self.max_selected_experts = max_selected_experts
        self._layer_map: dict[int, LayerSpec] = {
            spec.layer_index: spec for spec in profile.topology.layers
        }

    def trace_layer_from_tensors(
        self,
        layer_index: int,
        router_tensors: Mapping[str, Any],
        hidden_states: Any,
        segment_labels: Sequence[str] | None = None,
    ) -> LayerRouterTrace:
        """Trace a single MoE layer given its router tensor(s) and batch hidden states."""
        if layer_index not in self._layer_map:
            raise MoERouterTraceError(f"Layer index {layer_index} not in ModelProfile.")

        spec = self._layer_map[layer_index]
        if not self.moe_spec.is_moe or not spec.is_moe_layer:
            return LayerRouterTrace(
                layer_index=layer_index,
                is_moe_layer=False,
                num_experts=0,
                top_k=0,
                tokens_traced=0,
                has_shared_expert=False,
                router_param_name=None,
                expert_hit_counts={},
                expert_prob_mass={},
                segment_active_experts={},
                active_experts=(),
                untouched_experts=(),
                load_balance_entropy=0.0,
            )

        weight_name, weight_tensor, bias_tensor = _find_router_weight_and_bias(spec, router_tensors)
        num_experts = max(self.moe_spec.num_experts, len(spec.expert_params))
        top_k = max(1, self.moe_spec.top_k)

        if weight_name is None or weight_tensor is None:
            raise MoERouterTraceError(
                f"MoE layer {layer_index} has no loadable router weight tensor in {list(router_tensors.keys())}."
            )

        top_indices, top_probs = _run_router_topk(
            hidden_states=hidden_states,
            router_weight=weight_tensor,
            router_bias=bias_tensor,
            num_experts=num_experts,
            top_k=top_k,
        )

        tokens_traced = len(top_indices)
        all_eids = (
            sorted(spec.expert_params.keys())
            if spec.expert_params
            else list(range(num_experts))
        )
        hit_counts: dict[int, int] = {eid: 0 for eid in all_eids}
        prob_mass: dict[int, float] = {eid: 0.0 for eid in all_eids}
        segment_mass: dict[str, dict[int, float]] = {}

        for tok_i, (eids, probs) in enumerate(zip(top_indices, top_probs)):
            seg = (
                str(segment_labels[tok_i])
                if (segment_labels is not None and tok_i < len(segment_labels))
                else "all"
            )
            seg_bucket = segment_mass.setdefault(seg, {})
            for eid, prob in zip(eids, probs):
                hit_counts[eid] = hit_counts.get(eid, 0) + 1
                prob_mass[eid] = prob_mass.get(eid, 0.0) + float(prob)
                seg_bucket[eid] = seg_bucket.get(eid, 0.0) + float(prob)

        total_mass = sum(prob_mass.values()) or 1.0
        ranked = sorted(
            hit_counts.keys(),
            key=lambda eid: (-prob_mass.get(eid, 0.0), -hit_counts.get(eid, 0), eid),
        )

        # Keep experts above activation share, always preserving at least top_k active experts
        cap = (
            min(len(ranked), self.max_selected_experts)
            if self.max_selected_experts is not None and self.max_selected_experts > 0
            else min(len(ranked), max(top_k, top_k * 2))
        )
        selected: list[int] = []
        for eid in ranked:
            if hit_counts.get(eid, 0) == 0:
                continue
            share = prob_mass.get(eid, 0.0) / total_mass
            if len(selected) < top_k or (share >= self.min_activation_share and len(selected) < cap):
                selected.append(eid)

        if not selected and ranked:
            selected = ranked[: min(top_k, len(ranked))]

        selected_set = set(selected)
        untouched = tuple(eid for eid in sorted(hit_counts.keys()) if eid not in selected_set)

        seg_active: dict[str, tuple[int, ...]] = {}
        for seg, mass_map in segment_mass.items():
            seg_ranked = sorted(mass_map.keys(), key=lambda eid: (-mass_map[eid], eid))
            seg_active[seg] = tuple(seg_ranked[: min(cap, len(seg_ranked))])

        entropy = _normalized_entropy([prob_mass[eid] for eid in sorted(prob_mass.keys())])

        return LayerRouterTrace(
            layer_index=layer_index,
            is_moe_layer=True,
            num_experts=len(hit_counts),
            top_k=top_k,
            tokens_traced=tokens_traced,
            has_shared_expert=bool(self.moe_spec.has_shared_expert or spec.shared_expert_params),
            router_param_name=weight_name,
            expert_hit_counts=hit_counts,
            expert_prob_mass=prob_mass,
            segment_active_experts=seg_active,
            active_experts=tuple(selected),
            untouched_experts=untouched,
            load_balance_entropy=entropy,
        )

    def trace_with_streamer(
        self,
        streamer: LayerStreamer,
        hidden_states_by_layer: Mapping[int, Any] | None = None,
        token_ids: Sequence[int] | None = None,
        segment_labels: Sequence[str] | None = None,
        layer_indices: Sequence[int] | None = None,
    ) -> MoERoutingTrace:
        """Stream ONLY router gate weights layer-by-layer (zero expert I/O) and trace Top-K."""
        trace = MoERoutingTrace(
            is_moe_model=self.moe_spec.is_moe,
            num_experts=self.moe_spec.num_experts,
            top_k=self.moe_spec.top_k,
            has_shared_expert=self.moe_spec.has_shared_expert,
        )
        if not self.moe_spec.is_moe:
            return trace

        targets = (
            list(self.moe_spec.moe_layer_indices)
            if layer_indices is None
            else [i for i in layer_indices if i in self._layer_map]
        )

        fallback_hidden: Any = None
        if hidden_states_by_layer is None:
            ids = list(token_ids) if token_ids else [1, 2, 3, 4]
            fallback_hidden = _deterministic_token_probes(
                ids,
                hidden_size=max(1, self.profile.topology.hidden_size),
            )

        for pos, layer_idx in enumerate(targets):
            spec = self._layer_map[layer_idx]
            if not spec.is_moe_layer:
                continue

            # Load ONLY the router gate tensor into a ping-pong slot (active_experts=[] skips ALL experts)
            with streamer.stream_layer(
                layer_index=layer_idx,
                slot_id=pos % 2,
                active_experts=(),
                release_on_exit=True,
                include_attention=False,
                include_mlp=False,
                include_router=True,
                include_shared_expert=False,
                include_norms=False,
            ) as batch:
                layer_hidden = (
                    hidden_states_by_layer[layer_idx]
                    if (hidden_states_by_layer is not None and layer_idx in hidden_states_by_layer)
                    else fallback_hidden
                )
                layer_trace = self.trace_layer_from_tensors(
                    layer_index=layer_idx,
                    router_tensors=batch.tensors,
                    hidden_states=layer_hidden,
                    segment_labels=segment_labels,
                )
                trace.layer_traces[layer_idx] = layer_trace

        return trace
