"""Micro-plugin adapter contract and dynamic registry for Avishkar-Core v3.

The core scanner and weight compiler never hardcode model-family layer names.
Instead, they resolve an adapter from `adapters/` via AdapterRegistry. Adding
support for any future architecture requires dropping a single small plugin
file inside `adapters/` with priority > 10.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import importlib
import importlib.util
import inspect
from pathlib import Path
from typing import Any, Mapping, Sequence


class AdapterError(RuntimeError):
    """Base error raised for adapter discovery or resolution failures."""


class AdapterNotFoundError(AdapterError):
    """Raised when no registered adapter can handle the target model."""


@dataclass(frozen=True)
class MoESpec:
    """Detected Mixture-of-Experts structural metadata."""

    is_moe: bool
    num_experts: int = 0
    top_k: int = 0
    has_shared_expert: bool = False
    num_shared_experts: int = 0
    router_param_pattern: str | None = None
    expert_param_pattern: str | None = None
    shared_expert_param_pattern: str | None = None
    moe_layer_indices: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_moe": self.is_moe,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "has_shared_expert": self.has_shared_expert,
            "num_shared_experts": self.num_shared_experts,
            "router_param_pattern": self.router_param_pattern,
            "expert_param_pattern": self.expert_param_pattern,
            "shared_expert_param_pattern": self.shared_expert_param_pattern,
            "moe_layer_indices": list(self.moe_layer_indices),
        }


@dataclass(frozen=True)
class LayerSpec:
    """Exact module/parameter mapping for one transformer/backbone layer."""

    layer_index: int
    prefix: str
    attention_params: tuple[str, ...] = ()
    mlp_params: tuple[str, ...] = ()
    router_params: tuple[str, ...] = ()
    expert_params: dict[int, tuple[str, ...]] = field(default_factory=dict)
    shared_expert_params: tuple[str, ...] = ()
    norm_params: tuple[str, ...] = ()
    other_params: tuple[str, ...] = ()
    is_moe_layer: bool = False

    def all_params(self) -> tuple[str, ...]:
        combined: list[str] = []
        combined.extend(self.attention_params)
        combined.extend(self.mlp_params)
        combined.extend(self.router_params)
        for expert_id in sorted(self.expert_params):
            combined.extend(self.expert_params[expert_id])
        combined.extend(self.shared_expert_params)
        combined.extend(self.norm_params)
        combined.extend(self.other_params)
        return tuple(combined)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "prefix": self.prefix,
            "is_moe_layer": self.is_moe_layer,
            "attention_param_count": len(self.attention_params),
            "mlp_param_count": len(self.mlp_params),
            "router_param_count": len(self.router_params),
            "expert_ids": sorted(self.expert_params.keys()),
            "shared_expert_param_count": len(self.shared_expert_params),
            "norm_param_count": len(self.norm_params),
            "attention_params": list(self.attention_params),
            "mlp_params": list(self.mlp_params),
            "router_params": list(self.router_params),
            "shared_expert_params": list(self.shared_expert_params),
            "norm_params": list(self.norm_params),
        }


@dataclass(frozen=True)
class LayerZones:
    """Functional layer bands targeted during Stage 1 and Stage 2 compilation."""

    knowledge_layers: tuple[int, ...]
    reasoning_thinking_layers: tuple[int, ...]
    conversation_style_layers: tuple[int, ...]
    strategy: str = "depth_heuristic_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "knowledge_layers": list(self.knowledge_layers),
            "reasoning_thinking_layers": list(self.reasoning_thinking_layers),
            "conversation_style_layers": list(self.conversation_style_layers),
            "strategy": self.strategy,
        }


@dataclass(frozen=True)
class ModelTopology:
    """Architecture-neutral model graph consumed by scanner, streamer, and compiler."""

    adapter_name: str
    architecture: str
    model_type: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    max_position_embeddings: int
    layer_prefix_template: str
    embed_params: tuple[str, ...]
    lm_head_params: tuple[str, ...]
    final_norm_params: tuple[str, ...]
    tie_word_embeddings: bool
    moe: MoESpec
    zones: LayerZones
    layers: tuple[LayerSpec, ...]

    @property
    def topology_kind(self) -> str:
        return "moe" if self.moe.is_moe else "dense"

    def layer_param_names(self, layer_index: int) -> tuple[str, ...]:
        for spec in self.layers:
            if spec.layer_index == layer_index:
                return spec.all_params()
        raise KeyError(f"Layer index {layer_index} not found in topology.")

    def to_dict(self, include_layer_details: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "adapter_name": self.adapter_name,
            "topology_kind": self.topology_kind,
            "architecture": self.architecture,
            "model_type": self.model_type,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "layer_prefix_template": self.layer_prefix_template,
            "tie_word_embeddings": self.tie_word_embeddings,
            "embed_params": list(self.embed_params),
            "lm_head_params": list(self.lm_head_params),
            "final_norm_params": list(self.final_norm_params),
            "moe": self.moe.to_dict(),
            "layer_zones": self.zones.to_dict(),
        }
        if include_layer_details:
            data["layers"] = [layer.to_dict() for layer in self.layers]
        return data


def compute_default_layer_zones(num_layers: int) -> LayerZones:
    """Partition model depth into knowledge, reasoning/thinking, and style zones."""
    if num_layers <= 0:
        return LayerZones((), (), (), strategy="empty_model")
    if num_layers == 1:
        return LayerZones((0,), (0,), (0,), strategy="single_layer_shared")
    if num_layers == 2:
        return LayerZones((0,), (0, 1), (1,), strategy="two_layer_overlap")
    if num_layers == 3:
        return LayerZones((0, 1), (1,), (2,), strategy="three_layer_split")

    all_idx = list(range(num_layers))
    know_start = max(1, int(num_layers * 0.15))
    know_end = max(know_start + 1, int(num_layers * 0.50))
    reason_start = max(know_start, int(num_layers * 0.40))
    reason_end = max(reason_start + 1, int(num_layers * 0.82))
    style_start = max(reason_start + 1, int(num_layers * 0.78))

    knowledge = tuple(all_idx[know_start:know_end]) or (0,)
    reasoning = tuple(all_idx[reason_start:reason_end]) or (num_layers // 2,)
    style = tuple(all_idx[style_start:]) or (num_layers - 1,)

    return LayerZones(
        knowledge_layers=knowledge,
        reasoning_thinking_layers=reasoning,
        conversation_style_layers=style,
        strategy="depth_band_v1",
    )


class BaseModelAdapter(ABC):
    """Abstract contract implemented by every architecture plugin in `adapters/`."""

    name: str = "base"
    priority: int = 50

    @abstractmethod
    def can_handle(
        self,
        config_dict: Mapping[str, Any],
        tensor_names: Sequence[str],
    ) -> bool:
        """Return True when this adapter supports the model's config/tensors."""

    @abstractmethod
    def inspect_topology(
        self,
        config_dict: Mapping[str, Any],
        tensor_names: Sequence[str],
    ) -> ModelTopology:
        """Build a normalized ModelTopology from config.json and tensor names."""


class AdapterRegistry:
    """Dynamic plugin loader and priority-ordered adapter resolver."""

    def __init__(self) -> None:
        self._adapters: dict[str, BaseModelAdapter] = {}

    def register(self, adapter: BaseModelAdapter) -> None:
        if not isinstance(adapter, BaseModelAdapter):
            raise AdapterError(f"Expected BaseModelAdapter instance, got {type(adapter).__name__}")
        if not adapter.name or adapter.name == "base":
            raise AdapterError("Adapter plugin must define a unique non-empty 'name'.")
        self._adapters[adapter.name] = adapter

    def registered_adapters(self) -> list[BaseModelAdapter]:
        return sorted(
            self._adapters.values(),
            key=lambda item: (-int(item.priority), item.name),
        )

    def list_adapters(self) -> list[dict[str, Any]]:
        return [
            {"name": a.name, "priority": a.priority, "class": a.__class__.__name__}
            for a in self.registered_adapters()
        ]

    def _register_from_module(self, module: Any) -> int:
        added = 0
        hook = getattr(module, "register_adapters", None)
        if callable(hook):
            before = len(self._adapters)
            hook(self)
            return max(0, len(self._adapters) - before)

        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, BaseModelAdapter)
                and obj is not BaseModelAdapter
                and obj.__module__ == module.__name__
            ):
                self.register(obj())
                added += 1
        return added

    def discover_plugins(self, adapters_dir: str | Path | None = None) -> int:
        """Auto-discover and register all `.py` adapter plugins in `adapters/`."""
        target_dir = (
            Path(adapters_dir).resolve()
            if adapters_dir is not None
            else Path(__file__).resolve().parent
        )
        if not target_dir.is_dir():
            return 0

        default_dir = Path(__file__).resolve().parent
        loaded_count = 0
        for py_file in sorted(target_dir.glob("*.py")):
            if py_file.name in {"__init__.py", "base_adapter.py"} or py_file.name.startswith("_"):
                continue

            if target_dir == default_dir:
                module_name = f"adapters.{py_file.stem}"
                module = importlib.import_module(module_name)
            else:
                module_name = f"avishkar_ext_adapter_{py_file.stem}"
                spec = importlib.util.spec_from_file_location(module_name, py_file)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

            loaded_count += self._register_from_module(module)
        return loaded_count

    def resolve(
        self,
        config_dict: Mapping[str, Any],
        tensor_names: Sequence[str],
    ) -> BaseModelAdapter:
        """Return the highest-priority registered adapter capable of handling the model."""
        for adapter in self.registered_adapters():
            if adapter.can_handle(config_dict, tensor_names):
                return adapter
        model_type = str(config_dict.get("model_type", "unknown"))
        raise AdapterNotFoundError(
            f"No adapter plugin matched model_type='{model_type}' "
            f"(registered: {[a.name for a in self.registered_adapters()]})."
        )


def build_default_registry(adapters_dir: str | Path | None = None) -> AdapterRegistry:
    """Create an AdapterRegistry populated with all discovered plugins."""
    registry = AdapterRegistry()
    registry.discover_plugins(adapters_dir=adapters_dir)
    return registry
