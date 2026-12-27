"""Crash-Safe Atomic Macro-Batch Checkpoint Manager for Avishkar-Core v3.2.

Works cleanly on both VPS (persistent disk path) and Kaggle/Colab Notebooks
(non-tmpfs temp storage root). Every artifact is written to a sibling temporary
file and atomically promoted via `os.replace(...)`, with `checkpoint_state.json`
committed LAST so a power loss or session timeout mid-save can never corrupt an
existing valid checkpoint.

Artifacts managed inside `checkpoint_dir`:
  - `overlay_weights.safetensors`    : dirty compiled overlay tensors
  - `running_diag_c0.safetensors`    : per-tensor diagonal covariance state
  - `reference_weights.safetensors`  : stage0 & stage1 trust-region anchor weights
  - `checkpoint_state.json`          : atomic commit metadata & stream cursors
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from core.storage_resolver import ResolvedStorage
from runtime.layer_streamer import SafeTensorMmapStore

STATE_FILENAME = "checkpoint_state.json"
OVERLAY_FILENAME = "overlay_weights.safetensors"
DIAG_C0_FILENAME = "running_diag_c0.safetensors"
REF_WEIGHTS_FILENAME = "reference_weights.safetensors"

_EMPTY_SENTINEL_KEY = "__avishkar_empty_checkpoint_sentinel__"
_STAGE0_REF_PREFIX = "stage0::"
_STAGE1_REF_PREFIX = "stage1::"


class CheckpointError(RuntimeError):
    """Raised when atomic checkpoint save/load or resume validation fails."""


@dataclass
class CheckpointState:
    """Serializable progress & stage state stored in `checkpoint_state.json`."""

    model_id: str
    stage0_done: bool = False
    stage1_done: bool = False
    stage2_done: bool = False
    stage1_records_done: int = 0
    stage2_records_done: int = 0
    stage1_batches_done: int = 0
    stage2_batches_done: int = 0
    stage0_tensor_names: list[str] = field(default_factory=list)
    stage1_tensor_names: list[str] = field(default_factory=list)
    stage2_tensor_names: list[str] = field(default_factory=list)
    timestamp: str = ""
    schema_version: str = "3.2"
    stage1_tokens_processed: int = 0
    stage2_tokens_processed: int = 0
    stage2_thinking_kept: int = 0
    stage2_thinking_dropped: int = 0
    stage1_layers_touched: list[int] = field(default_factory=list)
    stage2_layers_touched: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "stage0_done": bool(self.stage0_done),
            "stage1_done": bool(self.stage1_done),
            "stage2_done": bool(self.stage2_done),
            "stage1_records_done": int(self.stage1_records_done),
            "stage2_records_done": int(self.stage2_records_done),
            "stage1_batches_done": int(self.stage1_batches_done),
            "stage2_batches_done": int(self.stage2_batches_done),
            "stage0_tensor_names": sorted(set(self.stage0_tensor_names)),
            "stage1_tensor_names": sorted(set(self.stage1_tensor_names)),
            "stage2_tensor_names": sorted(set(self.stage2_tensor_names)),
            "stage1_tokens_processed": int(self.stage1_tokens_processed),
            "stage2_tokens_processed": int(self.stage2_tokens_processed),
            "stage2_thinking_kept": int(self.stage2_thinking_kept),
            "stage2_thinking_dropped": int(self.stage2_thinking_dropped),
            "stage1_layers_touched": sorted(set(int(x) for x in self.stage1_layers_touched)),
            "stage2_layers_touched": sorted(set(int(x) for x in self.stage2_layers_touched)),
            "timestamp": self.timestamp or datetime.now(timezone.utc).isoformat(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CheckpointState:
        return cls(
            schema_version=str(raw.get("schema_version", "3.2")),
            model_id=str(raw.get("model_id", "")),
            stage0_done=bool(raw.get("stage0_done", False)),
            stage1_done=bool(raw.get("stage1_done", False)),
            stage2_done=bool(raw.get("stage2_done", False)),
            stage1_records_done=int(raw.get("stage1_records_done", 0)),
            stage2_records_done=int(raw.get("stage2_records_done", 0)),
            stage1_batches_done=int(raw.get("stage1_batches_done", 0)),
            stage2_batches_done=int(raw.get("stage2_batches_done", 0)),
            stage0_tensor_names=[str(x) for x in raw.get("stage0_tensor_names", [])],
            stage1_tensor_names=[str(x) for x in raw.get("stage1_tensor_names", [])],
            stage2_tensor_names=[str(x) for x in raw.get("stage2_tensor_names", [])],
            stage1_tokens_processed=int(raw.get("stage1_tokens_processed", 0)),
            stage2_tokens_processed=int(raw.get("stage2_tokens_processed", 0)),
            stage2_thinking_kept=int(raw.get("stage2_thinking_kept", 0)),
            stage2_thinking_dropped=int(raw.get("stage2_thinking_dropped", 0)),
            stage1_layers_touched=[int(x) for x in raw.get("stage1_layers_touched", [])],
            stage2_layers_touched=[int(x) for x in raw.get("stage2_layers_touched", [])],
            timestamp=str(raw.get("timestamp", "")),
        )


@dataclass
class LoadedCheckpoint:
    """In-memory restored checkpoint bundle ready to hydrate pipeline & overlay."""

    state: CheckpointState
    overlay_weights: dict[str, Any]
    running_diag_c0: dict[str, Any]
    stage0_reference_weights: dict[str, Any]
    stage1_reference_weights: dict[str, Any]
    checkpoint_dir: Path


def resolve_checkpoint_dir(
    checkpoint_dir_setting: str = "auto",
    temp_storage: ResolvedStorage | None = None,
    fallback_root: str | Path | None = None,
) -> Path:
    """Resolve persistent (VPS) or temp-storage-backed (Kaggle/Colab) checkpoint directory."""
    cleaned = (checkpoint_dir_setting or "auto").strip()
    if not cleaned or cleaned.lower() == "auto":
        if temp_storage is not None:
            return (temp_storage.root_dir / "checkpoints").resolve()
        base = Path(fallback_root) if fallback_root is not None else Path(".cache/avishkar")
        return (base.expanduser().resolve() / "checkpoints")
    return Path(cleaned).expanduser().resolve()


def _require_torch_and_safetensors() -> tuple[Any, Any, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        from safetensors.torch import load_file, save_file  # type: ignore[import-not-found]

        return torch, save_file, load_file
    except ImportError as exc:
        raise CheckpointError(
            "Atomic safetensors checkpointing requires both `torch` and `safetensors`."
        ) from exc


def _atomic_write_json(payload: Mapping[str, Any], dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f"{dest_path.name}.tmp.{os.getpid()}")
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_save_safetensors(tensors: Mapping[str, Any], dest_path: Path) -> None:
    torch, save_file, _ = _require_torch_and_safetensors()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f"{dest_path.name}.tmp.{os.getpid()}")

    prepared: dict[str, Any] = {}
    for key, val in tensors.items():
        if isinstance(val, torch.Tensor):
            prepared[str(key)] = val.detach().to(device="cpu").contiguous()

    metadata = {"avishkar_schema": "3.2", "empty": "0"}
    if not prepared:
        prepared[_EMPTY_SENTINEL_KEY] = torch.zeros((1,), dtype=torch.uint8)
        metadata["empty"] = "1"

    try:
        save_file(prepared, str(tmp_path), metadata=metadata)
        with open(tmp_path, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _load_safetensors_dict(src_path: Path) -> dict[str, Any]:
    if not src_path.is_file():
        return {}
    _, _, load_file = _require_torch_and_safetensors()
    loaded = load_file(str(src_path), device="cpu")
    loaded.pop(_EMPTY_SENTINEL_KEY, None)
    return dict(loaded)


class CheckpointManager:
    """Manages atomic save, verification, and resume of macro-batch compilation state."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        model_id: str = "",
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
        self.model_id = str(model_id)

    @property
    def state_path(self) -> Path:
        return self.checkpoint_dir / STATE_FILENAME

    @property
    def overlay_path(self) -> Path:
        return self.checkpoint_dir / OVERLAY_FILENAME

    @property
    def diag_c0_path(self) -> Path:
        return self.checkpoint_dir / DIAG_C0_FILENAME

    @property
    def ref_weights_path(self) -> Path:
        return self.checkpoint_dir / REF_WEIGHTS_FILENAME

    def has_checkpoint(self) -> bool:
        if not self.state_path.is_file():
            return False
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            return isinstance(raw, dict) and "model_id" in raw
        except Exception:
            return False

    def save(
        self,
        state: CheckpointState,
        store: SafeTensorMmapStore | None = None,
        overlay_weights: Mapping[str, Any] | None = None,
        running_diag_c0: Mapping[str, Any] | None = None,
        stage0_reference_weights: Mapping[str, Any] | None = None,
        stage1_reference_weights: Mapping[str, Any] | None = None,
    ) -> CheckpointState:
        """Atomically persist tensor state FIRST and commit `checkpoint_state.json` LAST."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # 1. Gather dirty overlay tensors
        resolved_overlay: dict[str, Any] = {}
        if overlay_weights is not None:
            resolved_overlay.update(overlay_weights)
        elif store is not None:
            for name in store.dirty_tensor_names:
                t_val, from_ov = store.read_tensor(name)
                if from_ov:
                    resolved_overlay[name] = t_val

        # 2. Pack stage0 & stage1 reference anchors cleanly without key collisions
        packed_refs: dict[str, Any] = {}
        if stage0_reference_weights:
            for k, v in stage0_reference_weights.items():
                packed_refs[f"{_STAGE0_REF_PREFIX}{k}"] = v
        if stage1_reference_weights:
            for k, v in stage1_reference_weights.items():
                packed_refs[f"{_STAGE1_REF_PREFIX}{k}"] = v

        # 3. Write tensor files atomically before committing JSON state
        _atomic_save_safetensors(resolved_overlay, self.overlay_path)
        _atomic_save_safetensors(running_diag_c0 or {}, self.diag_c0_path)
        _atomic_save_safetensors(packed_refs, self.ref_weights_path)

        # 4. Stamp UTC timestamp & commit checkpoint_state.json atomically LAST
        state.timestamp = datetime.now(timezone.utc).isoformat()
        if not state.model_id and self.model_id:
            state.model_id = self.model_id
        _atomic_write_json(state.to_dict(), self.state_path)
        return state

    def load(
        self,
        expected_model_id: str | None = None,
        strict_model_match: bool = True,
    ) -> LoadedCheckpoint | None:
        """Load the latest valid atomic checkpoint, or return None if absent."""
        if not self.state_path.is_file():
            return None

        try:
            raw_state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CheckpointError(
                f"Corrupted checkpoint state file '{self.state_path}': {exc}"
            ) from exc

        state = CheckpointState.from_dict(raw_state)
        target_model = expected_model_id if expected_model_id is not None else self.model_id
        if (
            strict_model_match
            and target_model
            and state.model_id
            and state.model_id != target_model
        ):
            raise CheckpointError(
                f"Checkpoint model_id mismatch: checkpoint belongs to '{state.model_id}', "
                f"current run is '{target_model}'."
            )

        overlay_weights = _load_safetensors_dict(self.overlay_path)
        running_diag_c0 = _load_safetensors_dict(self.diag_c0_path)
        packed_refs = _load_safetensors_dict(self.ref_weights_path)

        stage0_refs: dict[str, Any] = {}
        stage1_refs: dict[str, Any] = {}
        for k, v in packed_refs.items():
            if k.startswith(_STAGE0_REF_PREFIX):
                stage0_refs[k[len(_STAGE0_REF_PREFIX) :]] = v
            elif k.startswith(_STAGE1_REF_PREFIX):
                stage1_refs[k[len(_STAGE1_REF_PREFIX) :]] = v
            else:
                stage0_refs[k] = v

        return LoadedCheckpoint(
            state=state,
            overlay_weights=overlay_weights,
            running_diag_c0=running_diag_c0,
            stage0_reference_weights=stage0_refs,
            stage1_reference_weights=stage1_refs,
            checkpoint_dir=self.checkpoint_dir,
        )

    def restore_into_store(
        self,
        store: SafeTensorMmapStore,
        loaded: LoadedCheckpoint,
    ) -> int:
        """Hydrate a SafeTensorMmapStore overlay from a loaded checkpoint."""
        store.clear_overlay()
        count = 0
        for name, tensor in loaded.overlay_weights.items():
            store.write_overlay(name, tensor)
            count += 1
        return count

    def clear(self) -> None:
        """Delete checkpoint artifacts inside `checkpoint_dir` cleanly."""
        for fname in (STATE_FILENAME, OVERLAY_FILENAME, DIAG_C0_FILENAME, REF_WEIGHTS_FILENAME):
            fpath = self.checkpoint_dir / fname
            if fpath.exists():
                fpath.unlink()
