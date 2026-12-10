"""Zero-leak safetensors mmap store and layer-by-layer MoE-aware streamer.

Streams transformer layers on demand from disk-mapped safetensors shards into
the DoubleBufferPool (at most 2 layers resident at once) without ever loading
the full model into RAM or VRAM. On MoE layers, untouched experts are skipped
completely at the I/O layer so they remain 100% preserved and unallocated.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import mmap
from pathlib import Path
import struct
from typing import Any, Iterator, Mapping, Sequence

from adapters.base_adapter import LayerSpec
from io_hf.model_fetcher import MAX_SAFETENSORS_HEADER_BYTES, ModelManifest
from runtime.memory_pool import BufferSlot, DoubleBufferPool, estimate_tensor_bytes
from scanner.model_scanner import ModelProfile


class LayerStreamError(RuntimeError):
    """Raised when a tensor or layer shard cannot be mapped or loaded."""


@dataclass(frozen=True)
class RawTensorSlice:
    """Fallback tensor representation used when torch/safetensors are absent."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    raw_bytes: bytes

    @property
    def nbytes(self) -> int:
        return len(self.raw_bytes)


@dataclass(frozen=True)
class StreamedLayerBatch:
    """Handle yielded to compiler/inference loops for a single staged layer."""

    layer_index: int
    slot_id: int
    layer_spec: LayerSpec
    loaded_params: tuple[str, ...]
    skipped_expert_ids: tuple[int, ...]
    active_expert_ids: tuple[int, ...]
    resident_bytes: int
    tensors: dict[str, Any]


@dataclass
class StreamerStats:
    """I/O and residency telemetry for LayerStreamer."""

    io_backend: str = "uninitialized"
    layers_streamed: int = 0
    tensors_loaded: int = 0
    tensors_from_overlay: int = 0
    experts_skipped: int = 0
    bytes_streamed: int = 0
    open_shard_handles: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "io_backend": self.io_backend,
            "layers_streamed": self.layers_streamed,
            "tensors_loaded": self.tensors_loaded,
            "tensors_from_overlay": self.tensors_from_overlay,
            "experts_skipped": self.experts_skipped,
            "bytes_streamed": self.bytes_streamed,
            "open_shard_handles": self.open_shard_handles,
        }


class _PurePythonShardMmap:
    """Zero-dependency OS mmap reader for a single .safetensors file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = path.open("rb")
        file_size = path.stat().st_size
        if file_size < 8:
            self._fh.close()
            raise LayerStreamError(f"Corrupt safetensors file (size={file_size}): {path}")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        (header_len,) = struct.unpack("<Q", self._mm[0:8])
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or header_len > file_size - 8:
            self.close()
            raise LayerStreamError(f"Invalid safetensors header length ({header_len}) in {path}")
        self._data_offset = 8 + header_len
        self._header: dict[str, Any] = json.loads(self._mm[8 : 8 + header_len].decode("utf-8"))

    def keys(self) -> list[str]:
        return [k for k in self._header.keys() if k != "__metadata__"]

    def get_tensor(self, name: str) -> RawTensorSlice:
        entry = self._header.get(name)
        if not isinstance(entry, dict):
            raise KeyError(f"Tensor '{name}' not present in {self.path}")
        offsets = entry["data_offsets"]
        start = self._data_offset + int(offsets[0])
        end = self._data_offset + int(offsets[1])
        return RawTensorSlice(
            name=name,
            dtype=str(entry.get("dtype", "UNKNOWN")),
            shape=tuple(int(d) for d in entry.get("shape", ())),
            raw_bytes=bytes(self._mm[start:end]),
        )

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._fh.close()


class SafeTensorMmapStore:
    """Lazy mmap reader over sharded .safetensors files with non-destructive delta overlay."""

    def __init__(
        self,
        manifest: ModelManifest,
        prefer_rust_safetensors: bool = True,
    ) -> None:
        if not manifest.uses_safetensors:
            raise LayerStreamError(
                f"SafeTensorMmapStore requires safetensors weights; got legacy/meta manifest for {manifest.source}"
            )
        self.manifest = manifest
        self.local_dir = manifest.local_dir
        self._tensor_to_shard = dict(manifest.tensor_to_shard)
        self._shard_handles: dict[str, Any] = {}
        self._overlay_tensors: dict[str, Any] = {}
        self._dirty_names: set[str] = set()
        self.io_backend = self._detect_io_backend(prefer_rust_safetensors)

    @staticmethod
    def _detect_io_backend(prefer_rust: bool) -> str:
        if not prefer_rust:
            return "python_mmap"
        try:
            import safetensors  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]

            _ = (safetensors, torch)
            return "rust_safetensors_pt"
        except ImportError:
            return "python_mmap"

    def _open_shard(self, shard_name: str) -> Any:
        handle = self._shard_handles.get(shard_name)
        if handle is not None:
            return handle

        shard_path = self.local_dir / shard_name
        if not shard_path.is_file():
            raise LayerStreamError(f"Missing safetensors shard on disk: {shard_path}")

        if self.io_backend == "rust_safetensors_pt":
            from safetensors import safe_open  # type: ignore[import-not-found]

            handle = safe_open(str(shard_path), framework="pt", device="cpu")
        else:
            handle = _PurePythonShardMmap(shard_path)

        self._shard_handles[shard_name] = handle
        return handle

    def has_tensor(self, tensor_name: str) -> bool:
        return tensor_name in self._overlay_tensors or tensor_name in self._tensor_to_shard

    def list_tensors(self) -> list[str]:
        all_names = set(self._tensor_to_shard.keys()) | set(self._overlay_tensors.keys())
        return sorted(all_names)

    def read_tensor(self, tensor_name: str) -> tuple[Any, bool]:
        """Return (tensor, from_overlay) on CPU/host memory without loading sibling tensors."""
        if tensor_name in self._overlay_tensors:
            val = self._overlay_tensors[tensor_name]
            if hasattr(val, "clone"):
                return val.clone(), True
            return val, True

        shard_name = self._tensor_to_shard.get(tensor_name)
        if shard_name is None:
            raise LayerStreamError(f"Tensor '{tensor_name}' not found in manifest index.")

        handle = self._open_shard(shard_name)
        return handle.get_tensor(tensor_name), False

    def write_overlay(self, tensor_name: str, tensor_obj: Any) -> None:
        """Store an updated tensor on CPU overlay without mutating base shards on disk."""
        stored = tensor_obj
        if hasattr(tensor_obj, "detach") and hasattr(tensor_obj, "cpu"):
            stored = tensor_obj.detach().cpu().clone()
        self._overlay_tensors[tensor_name] = stored
        self._dirty_names.add(tensor_name)

    def clear_overlay(self, tensor_names: Sequence[str] | None = None) -> int:
        """Rollback updated tensors (all or specific subset) back to original base shards."""
        if tensor_names is None:
            count = len(self._overlay_tensors)
            self._overlay_tensors.clear()
            self._dirty_names.clear()
            return count

        removed = 0
        for name in tensor_names:
            if name in self._overlay_tensors:
                del self._overlay_tensors[name]
                self._dirty_names.discard(name)
                removed += 1
        return removed

    @property
    def dirty_tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._dirty_names))

    @property
    def open_shard_count(self) -> int:
        return len(self._shard_handles)

    def close(self) -> None:
        """Close all open mmap shard descriptors cleanly."""
        for handle in self._shard_handles.values():
            close_fn = getattr(handle, "close", None)
            if callable(close_fn):
                close_fn()
            else:
                exit_fn = getattr(handle, "__exit__", None)
                if callable(exit_fn):
                    exit_fn(None, None, None)
        self._shard_handles.clear()

    def __enter__(self) -> SafeTensorMmapStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class LayerStreamer:
    """Ping-pong layer-by-layer streamer backed by SafeTensorMmapStore + DoubleBufferPool."""

    def __init__(
        self,
        manifest: ModelManifest,
        profile: ModelProfile,
        memory_pool: DoubleBufferPool,
        store: SafeTensorMmapStore | None = None,
    ) -> None:
        self.manifest = manifest
        self.profile = profile
        self.memory_pool = memory_pool
        self._owns_store = store is None
        self.store = (
            store
            if store is not None
            else SafeTensorMmapStore(
                manifest,
                prefer_rust_safetensors=(memory_pool.device_profile.native_io_engine == "rust"),
            )
        )
        self.stats = StreamerStats(io_backend=self.store.io_backend)
        self._layer_by_index: dict[int, LayerSpec] = {
            spec.layer_index: spec for spec in profile.topology.layers
        }

    def select_layer_params(
        self,
        layer_index: int,
        active_experts: Sequence[int] | None = None,
        include_attention: bool = True,
        include_mlp: bool = True,
        include_router: bool = True,
        include_shared_expert: bool = True,
        include_norms: bool = True,
    ) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
        """Compute exact parameter subset for `layer_index`, skipping untouched MoE experts."""
        if layer_index not in self._layer_by_index:
            raise LayerStreamError(f"Layer index {layer_index} does not exist in ModelProfile.")

        spec = self._layer_by_index[layer_index]
        selected: list[str] = []

        if include_attention:
            selected.extend(spec.attention_params)
        if include_mlp:
            selected.extend(spec.mlp_params)
        if include_router:
            selected.extend(spec.router_params)
        if include_shared_expert:
            selected.extend(spec.shared_expert_params)
        if include_norms:
            selected.extend(spec.norm_params)
        selected.extend(spec.other_params)

        all_expert_ids = sorted(spec.expert_params.keys())
        if not all_expert_ids:
            active_ids: tuple[int, ...] = ()
            skipped_ids: tuple[int, ...] = ()
        elif active_experts is None:
            active_ids = tuple(all_expert_ids)
            skipped_ids = ()
            for eid in active_ids:
                selected.extend(spec.expert_params[eid])
        else:
            requested = set(int(e) for e in active_experts)
            active_ids = tuple(eid for eid in all_expert_ids if eid in requested)
            skipped_ids = tuple(eid for eid in all_expert_ids if eid not in requested)
            for eid in active_ids:
                selected.extend(spec.expert_params[eid])

        # Filter to params actually indexed in store (tolerates metadata-only or partial shards)
        available = tuple(name for name in selected if self.store.has_tensor(name))
        return available, active_ids, skipped_ids

    @contextmanager
    def stream_layer(
        self,
        layer_index: int,
        slot_id: int | None = None,
        active_experts: Sequence[int] | None = None,
        release_on_exit: bool = True,
        include_attention: bool = True,
        include_mlp: bool = True,
        include_router: bool = True,
        include_shared_expert: bool = True,
        include_norms: bool = True,
    ) -> Iterator[StreamedLayerBatch]:
        """Load one layer (or selective MoE subset) into a DoubleBufferPool slot."""
        chosen_slot = (layer_index % 2) if slot_id is None else slot_id
        spec = self._layer_by_index[layer_index]
        param_names, active_ids, skipped_ids = self.select_layer_params(
            layer_index=layer_index,
            active_experts=active_experts,
            include_attention=include_attention,
            include_mlp=include_mlp,
            include_router=include_router,
            include_shared_expert=include_shared_expert,
            include_norms=include_norms,
        )

        host_tensors: dict[str, Any] = {}
        overlay_hits = 0
        for name in param_names:
            tensor_obj, from_overlay = self.store.read_tensor(name)
            host_tensors[name] = tensor_obj
            if from_overlay:
                overlay_hits += 1

        tag = f"layer_{layer_index}"
        with self.memory_pool.use_slot(
            slot_id=chosen_slot,
            tag=tag,
            tensors=host_tensors,
            release_on_exit=release_on_exit,
        ) as slot:
            host_tensors.clear()
            self.stats.layers_streamed += 1
            self.stats.tensors_loaded += len(slot.tensors)
            self.stats.tensors_from_overlay += overlay_hits
            self.stats.experts_skipped += len(skipped_ids)
            self.stats.bytes_streamed += slot.resident_bytes
            self.stats.open_shard_handles = self.store.open_shard_count

            yield StreamedLayerBatch(
                layer_index=layer_index,
                slot_id=chosen_slot,
                layer_spec=spec,
                loaded_params=tuple(slot.tensors.keys()),
                skipped_expert_ids=skipped_ids,
                active_expert_ids=active_ids,
                resident_bytes=slot.resident_bytes,
                tensors=slot.tensors,
            )

    def iter_layers(
        self,
        layer_indices: Sequence[int] | None = None,
        active_experts_by_layer: Mapping[int, Sequence[int]] | None = None,
    ) -> Iterator[StreamedLayerBatch]:
        """Sequentially stream layers using ping-pong slots with zero-leak eviction."""
        indices = (
            list(range(self.profile.topology.num_layers))
            if layer_indices is None
            else list(layer_indices)
        )
        for pos, layer_idx in enumerate(indices):
            slot_id = pos % 2
            active_exp = (
                active_experts_by_layer.get(layer_idx)
                if active_experts_by_layer is not None
                else None
            )
            with self.stream_layer(
                layer_index=layer_idx,
                slot_id=slot_id,
                active_experts=active_exp,
                release_on_exit=True,
            ) as batch:
                yield batch

    def stream_auxiliary_tensors(
        self,
        tensor_names: Sequence[str],
        slot_id: int = 0,
        tag: str = "auxiliary",
    ) -> Iterator[BufferSlot]:
        """Helper context manager to stage embed_tokens / final_norm / lm_head safely."""
        @contextmanager
        def _ctx() -> Iterator[BufferSlot]:
            host_tensors: dict[str, Any] = {}
            for name in tensor_names:
                if self.store.has_tensor(name):
                    tensor_obj, from_overlay = self.store.read_tensor(name)
                    host_tensors[name] = tensor_obj
                    if from_overlay:
                        self.stats.tensors_from_overlay += 1
            with self.memory_pool.use_slot(
                slot_id=slot_id,
                tag=tag,
                tensors=host_tensors,
                release_on_exit=True,
            ) as slot:
                host_tensors.clear()
                self.stats.tensors_loaded += len(slot.tensors)
                self.stats.bytes_streamed += slot.resident_bytes
                yield slot

        return _ctx()

    def commit_layer_updates(self, updated_tensors: Mapping[str, Any]) -> int:
        """Persist modified layer weights into the non-destructive CPU overlay."""
        count = 0
        for name, tensor_obj in updated_tensors.items():
            self.store.write_overlay(name, tensor_obj)
            count += 1
        return count

    def close(self) -> None:
        self.memory_pool.release_all()
        if self._owns_store:
            self.store.close()
        self.stats.open_shard_handles = self.store.open_shard_count

    def __enter__(self) -> LayerStreamer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
