"""Zero-leak double-buffered RAM/VRAM memory pool for Avishkar-Core v3.

Manages exactly two reusable staging slots (slot 0 and slot 1) sized to the
DeviceProfile's double-buffer budget so at most two transformer layers reside
in active accelerator/compute memory at any point during compilation or live
layer-by-layer inference.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
from typing import Any, Iterator, Mapping

from core.device_probe import BYTES_PER_GB, DeviceProfile


class MemoryBudgetExceededError(MemoryError):
    """Raised when a single layer payload exceeds the configured slot budget."""


@dataclass
class BufferSlot:
    """One reusable staging slot inside the DoubleBufferPool."""

    slot_id: int
    capacity_bytes: int
    device: str
    tag: str | None = None
    tensors: dict[str, Any] = field(default_factory=dict)
    resident_bytes: int = 0
    in_use: bool = False
    load_count: int = 0
    eviction_count: int = 0

    def utilization_ratio(self) -> float:
        if self.capacity_bytes <= 0:
            return 0.0
        return round(self.resident_bytes / self.capacity_bytes, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "device": self.device,
            "tag": self.tag,
            "in_use": self.in_use,
            "tensor_count": len(self.tensors),
            "resident_bytes": self.resident_bytes,
            "capacity_bytes": self.capacity_bytes,
            "utilization_ratio": self.utilization_ratio(),
            "load_count": self.load_count,
            "eviction_count": self.eviction_count,
        }


@dataclass
class MemoryPoolStats:
    """Cumulative telemetry for leak detection and budget verification."""

    device: str
    slot_capacity_bytes: int
    total_loads: int = 0
    total_evictions: int = 0
    peak_resident_bytes: int = 0
    current_resident_bytes: int = 0
    cache_flushes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "slot_capacity_bytes": self.slot_capacity_bytes,
            "slot_capacity_gb": round(self.slot_capacity_bytes / BYTES_PER_GB, 4),
            "total_loads": self.total_loads,
            "total_evictions": self.total_evictions,
            "peak_resident_bytes": self.peak_resident_bytes,
            "current_resident_bytes": self.current_resident_bytes,
            "cache_flushes": self.cache_flushes,
        }


def estimate_tensor_bytes(tensor_obj: Any) -> int:
    """Compute exact byte footprint for a torch.Tensor, bytes/memoryview, or array."""
    if tensor_obj is None:
        return 0
    if hasattr(tensor_obj, "nelement") and hasattr(tensor_obj, "element_size"):
        return int(tensor_obj.nelement()) * int(tensor_obj.element_size())
    if hasattr(tensor_obj, "nbytes"):
        return int(tensor_obj.nbytes)
    if isinstance(tensor_obj, (bytes, bytearray, memoryview)):
        return len(tensor_obj)
    if isinstance(tensor_obj, dict) and "raw_bytes" in tensor_obj:
        raw = tensor_obj["raw_bytes"]
        return len(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else 0
    return 0


def resolve_torch_dtype(dtype_name: str | None) -> Any:
    """Convert string dtype name to torch.dtype lazily (returns None if torch missing)."""
    if not dtype_name:
        return None
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None

    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    return mapping.get(dtype_name.strip().lower())


def flush_accelerator_cache(backend: str, run_gc: bool = True) -> bool:
    """Explicitly release Python references and flush CUDA/ROCm/MPS caches."""
    if run_gc:
        gc.collect()
    if backend not in {"cuda", "rocm", "mps"}:
        return False
    try:
        import torch  # type: ignore[import-not-found]

        if backend in {"cuda", "rocm"} and hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return True
        if backend == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
            return True
    except Exception:
        return False
    return False


class DoubleBufferPool:
    """Strict 2-slot reusable staging pool enforcing zero-leak memory discipline."""

    def __init__(
        self,
        device_profile: DeviceProfile,
        slot_capacity_bytes: int | None = None,
        enforce_budget: bool = True,
        auto_cast_dtype: bool = False,
    ) -> None:
        self.device_profile = device_profile
        self.backend = device_profile.backend
        self.target_device = device_profile.torch_device or "cpu"
        self.enforce_budget = enforce_budget
        self.auto_cast_dtype = auto_cast_dtype
        self._target_dtype = (
            resolve_torch_dtype(device_profile.recommended_dtype) if auto_cast_dtype else None
        )

        if slot_capacity_bytes is not None:
            if slot_capacity_bytes <= 0:
                raise ValueError("slot_capacity_bytes must be > 0")
            cap_bytes = int(slot_capacity_bytes)
        else:
            cap_bytes = max(64 * 1024 * 1024, int(device_profile.double_buffer_slot_gb * BYTES_PER_GB))

        self.slot_capacity_bytes = cap_bytes
        self._slots: tuple[BufferSlot, BufferSlot] = (
            BufferSlot(slot_id=0, capacity_bytes=cap_bytes, device=self.target_device),
            BufferSlot(slot_id=1, capacity_bytes=cap_bytes, device=self.target_device),
        )
        self.stats = MemoryPoolStats(
            device=self.target_device,
            slot_capacity_bytes=cap_bytes,
        )

    @property
    def slots(self) -> tuple[BufferSlot, BufferSlot]:
        return self._slots

    def _move_tensor_to_device(self, tensor_obj: Any) -> Any:
        if not hasattr(tensor_obj, "to"):
            return tensor_obj
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError:
            return tensor_obj

        if not isinstance(tensor_obj, torch.Tensor):
            return tensor_obj

        with torch.inference_mode():
            target_dtype = (
                self._target_dtype
                if (self._target_dtype is not None and tensor_obj.is_floating_point())
                else tensor_obj.dtype
            )
            if str(tensor_obj.device) == self.target_device and tensor_obj.dtype == target_dtype:
                return tensor_obj
            non_blocking = self.backend in {"cuda", "rocm"}
            return tensor_obj.to(
                device=self.target_device,
                dtype=target_dtype,
                non_blocking=non_blocking,
            )

    def _refresh_current_bytes(self) -> None:
        current = self._slots[0].resident_bytes + self._slots[1].resident_bytes
        self.stats.current_resident_bytes = current
        if current > self.stats.peak_resident_bytes:
            self.stats.peak_resident_bytes = current

    def stage_into_slot(
        self,
        slot_id: int,
        tag: str,
        tensors: Mapping[str, Any],
    ) -> BufferSlot:
        """Evict any prior payload in `slot_id`, validate budget, and stage `tensors`."""
        if slot_id not in (0, 1):
            raise ValueError(f"DoubleBufferPool only supports slot_id 0 or 1, got {slot_id}")

        slot = self._slots[slot_id]
        if slot.tensors or slot.in_use:
            self.release_slot(slot_id, flush_cache=False)

        incoming_bytes = sum(estimate_tensor_bytes(t) for t in tensors.values())
        if self.enforce_budget and incoming_bytes > slot.capacity_bytes:
            raise MemoryBudgetExceededError(
                f"Payload '{tag}' ({incoming_bytes} bytes) exceeds slot {slot_id} "
                f"capacity ({slot.capacity_bytes} bytes)."
            )

        staged: dict[str, Any] = {}
        staged_bytes = 0
        for name, tensor_obj in tensors.items():
            moved = self._move_tensor_to_device(tensor_obj)
            staged[name] = moved
            staged_bytes += estimate_tensor_bytes(moved)

        if self.enforce_budget and staged_bytes > slot.capacity_bytes:
            staged.clear()
            flush_accelerator_cache(self.backend, run_gc=True)
            raise MemoryBudgetExceededError(
                f"Staged payload '{tag}' ({staged_bytes} bytes on {self.target_device}) "
                f"exceeds slot {slot_id} capacity ({slot.capacity_bytes} bytes)."
            )

        slot.tag = tag
        slot.tensors = staged
        slot.resident_bytes = staged_bytes
        slot.in_use = True
        slot.load_count += 1
        self.stats.total_loads += 1
        self._refresh_current_bytes()
        return slot

    def release_slot(self, slot_id: int, flush_cache: bool = True) -> int:
        """Explicitly clear all tensor references in `slot_id` and reclaim memory."""
        if slot_id not in (0, 1):
            raise ValueError(f"Invalid slot_id: {slot_id}")

        slot = self._slots[slot_id]
        freed = slot.resident_bytes
        had_data = bool(slot.tensors) or slot.in_use
        slot.tensors.clear()
        slot.tag = None
        slot.resident_bytes = 0
        slot.in_use = False
        if had_data:
            slot.eviction_count += 1
            self.stats.total_evictions += 1

        self._refresh_current_bytes()
        if flush_cache and had_data:
            flushed = flush_accelerator_cache(self.backend, run_gc=True)
            if flushed:
                self.stats.cache_flushes += 1
        return freed

    def release_all(self) -> int:
        """Evict both slots and perform a full memory cleanup."""
        freed = self.release_slot(0, flush_cache=False)
        freed += self.release_slot(1, flush_cache=False)
        flushed = flush_accelerator_cache(self.backend, run_gc=True)
        if flushed:
            self.stats.cache_flushes += 1
        return freed

    @contextmanager
    def use_slot(
        self,
        slot_id: int,
        tag: str,
        tensors: Mapping[str, Any],
        release_on_exit: bool = True,
    ) -> Iterator[BufferSlot]:
        """Context-managed staging ensuring cleanup even when exceptions occur."""
        slot = self.stage_into_slot(slot_id=slot_id, tag=tag, tensors=tensors)
        try:
            yield slot
        finally:
            if release_on_exit:
                self.release_slot(slot_id, flush_cache=True)

    def snapshot(self) -> dict[str, Any]:
        return {
            "stats": self.stats.to_dict(),
            "slots": [self._slots[0].to_dict(), self._slots[1].to_dict()],
        }
