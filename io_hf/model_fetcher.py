"""Resumable model fetcher and zero-RAM safetensors manifest builder.

Resolves either a local model directory or a Hugging Face Hub repository into a
ModelManifest without loading tensor payloads into RAM or VRAM. Supports
metadata-only fetching for fast scanning, smart scratch/temp storage routing
for HF Hub caches and model downloads, and pure-Python safetensors header
inspection so tensor-to-shard mappings work across every device.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import re
import struct
from typing import Any, Callable, Sequence

from config.env_loader import AvishkarConfig
from core.storage_resolver import ResolvedStorage, resolve_temp_storage
from io_hf.hf_auth import create_hf_api, is_local_model_path, validate_repo_id

MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap

METADATA_ALLOW_PATTERNS = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "chat_template.jinja",
    "chat_template.json",
    "*.safetensors.index.json",
    "*.bin.index.json",
)

WEIGHT_IGNORE_PATTERNS = (
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.onnx",
    "*.tflite",
    "flax_model*",
    "tf_model*",
    "rust_model*",
    "original/*",
)


class ModelFetchError(RuntimeError):
    """Raised when a base model cannot be resolved, downloaded, or indexed."""


@dataclass(frozen=True)
class ModelManifest:
    """Zero-RAM structural manifest of a fetched or locally mapped model."""

    source: str
    local_dir: Path
    is_local_source: bool
    metadata_only: bool
    config_path: Path | None
    tokenizer_config_path: Path | None
    generation_config_path: Path | None
    weight_index_path: Path | None
    weight_files: tuple[Path, ...]
    uses_safetensors: bool
    shard_count: int
    total_weight_bytes: int
    tensor_count: int
    tensor_to_shard: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "local_dir": str(self.local_dir),
            "is_local_source": self.is_local_source,
            "metadata_only": self.metadata_only,
            "config_path": str(self.config_path) if self.config_path else None,
            "tokenizer_config_path": (
                str(self.tokenizer_config_path) if self.tokenizer_config_path else None
            ),
            "generation_config_path": (
                str(self.generation_config_path) if self.generation_config_path else None
            ),
            "weight_index_path": str(self.weight_index_path) if self.weight_index_path else None,
            "weight_files": [str(p) for p in self.weight_files],
            "uses_safetensors": self.uses_safetensors,
            "shard_count": self.shard_count,
            "total_weight_bytes": self.total_weight_bytes,
            "total_weight_gb": round(self.total_weight_bytes / (1024 ** 3), 4),
            "tensor_count": self.tensor_count,
        }

    def summary_line(self) -> str:
        fmt = "safetensors" if self.uses_safetensors else "pytorch-bin/meta"
        gb = self.total_weight_bytes / (1024 ** 3)
        return (
            f"Model={self.source} | Format={fmt} | Shards={self.shard_count} | "
            f"Tensors={self.tensor_count} | Size={gb:.3f}GB | Dir={self.local_dir}"
        )


def _sanitize_cache_dirname(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", repo_id.strip())


def read_safetensors_header(file_path: Path) -> dict[str, Any]:
    """Read ONLY the JSON metadata header of a .safetensors file (zero weight copy)."""
    if not file_path.is_file():
        raise ModelFetchError(f"Safetensors file does not exist: {file_path}")

    file_size = file_path.stat().st_size
    if file_size < 8:
        raise ModelFetchError(f"Corrupt safetensors file (too small): {file_path}")

    with file_path.open("rb") as fh:
        raw_len = fh.read(8)
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ModelFetchError(
                f"Invalid safetensors header length ({header_len} bytes) in {file_path}"
            )
        if header_len > file_size - 8:
            raise ModelFetchError(
                f"Truncated safetensors header ({header_len} > {file_size - 8}) in {file_path}"
            )
        header_bytes = fh.read(header_len)

    try:
        parsed = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelFetchError(f"Malformed safetensors JSON header in {file_path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ModelFetchError(f"Safetensors header must be a JSON object in {file_path}")
    return parsed


def _parse_weight_index(index_path: Path) -> dict[str, str]:
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelFetchError(f"Failed to parse weight index {index_path}: {exc}") from exc

    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict):
        return {}
    return {str(k): str(v) for k, v in weight_map.items()}


def build_model_manifest(
    model_dir: str | Path,
    source: str | None = None,
    is_local_source: bool = True,
    metadata_only: bool = False,
) -> ModelManifest:
    """Scan a local model directory and build a ModelManifest without loading weights."""
    root = Path(model_dir).expanduser().resolve()
    if not root.is_dir():
        raise ModelFetchError(f"Model directory does not exist: {root}")

    config_path = root / "config.json"
    if not config_path.is_file():
        raise ModelFetchError(f"Missing required config.json inside {root}")

    tok_cfg = root / "tokenizer_config.json"
    gen_cfg = root / "generation_config.json"

    st_index = root / "model.safetensors.index.json"
    bin_index = root / "pytorch_model.bin.index.json"
    st_files = tuple(sorted(p for p in root.glob("*.safetensors") if p.is_file()))
    bin_files = tuple(sorted(p for p in root.glob("*.bin") if p.is_file()))

    uses_safetensors = bool(st_files or st_index.is_file())
    if uses_safetensors:
        weight_files = st_files
        weight_index_path = st_index if st_index.is_file() else None
    else:
        weight_files = bin_files
        weight_index_path = bin_index if bin_index.is_file() else None

    tensor_to_shard: dict[str, str] = {}
    if weight_index_path is not None:
        tensor_to_shard = _parse_weight_index(weight_index_path)
    elif uses_safetensors and weight_files:
        for shard in weight_files:
            header = read_safetensors_header(shard)
            for tensor_name in header:
                if tensor_name != "__metadata__":
                    tensor_to_shard[tensor_name] = shard.name

    total_bytes = sum(p.stat().st_size for p in weight_files)
    shard_count = len(weight_files) if weight_files else len(set(tensor_to_shard.values()))

    return ModelManifest(
        source=source or str(root),
        local_dir=root,
        is_local_source=is_local_source,
        metadata_only=metadata_only,
        config_path=config_path,
        tokenizer_config_path=tok_cfg if tok_cfg.is_file() else None,
        generation_config_path=gen_cfg if gen_cfg.is_file() else None,
        weight_index_path=weight_index_path,
        weight_files=weight_files,
        uses_safetensors=uses_safetensors,
        shard_count=shard_count,
        total_weight_bytes=total_bytes,
        tensor_count=len(tensor_to_shard),
        tensor_to_shard=tensor_to_shard,
    )


def _select_download_patterns(
    repo_files: Sequence[str],
    metadata_only: bool,
) -> tuple[list[str] | None, list[str]]:
    if metadata_only:
        return list(METADATA_ALLOW_PATTERNS), list(WEIGHT_IGNORE_PATTERNS)

    ignore = list(WEIGHT_IGNORE_PATTERNS)
    has_safetensors = any(name.endswith(".safetensors") for name in repo_files)
    if has_safetensors:
        # Avoid pulling duplicate legacy PyTorch .bin weights when safetensors exist.
        ignore.extend(["*.bin", "*.bin.index.json", "*.pt", "*.pth"])
    return None, ignore


def _callable_accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def resolve_model_download_paths(
    config: AvishkarConfig,
    repo_id: str,
    storage: ResolvedStorage | None = None,
    auto_resolve_storage: bool = False,
) -> tuple[Path, Path | None]:
    """Resolve `(local_model_dir, hf_hub_cache_dir)` using ResolvedStorage when active."""
    sanitized = _sanitize_cache_dirname(repo_id)
    active_storage = storage

    if active_storage is None:
        raw_temp = getattr(config, "temp_storage_dir", "auto").strip()
        is_explicit_temp = bool(raw_temp) and raw_temp.lower() != "auto"
        if is_explicit_temp or auto_resolve_storage:
            active_storage = resolve_temp_storage(
                temp_storage_dir=raw_temp or "auto",
                cache_dir=config.cache_dir,
                create_dirs=True,
            )

    if active_storage is not None:
        active_storage.apply_hf_env(overwrite=True)
        local_target = (active_storage.model_download_dir / sanitized).resolve()
        return local_target, active_storage.hf_hub_cache.resolve()

    local_target = (config.cache_dir / "models" / sanitized).resolve()
    return local_target, None


def fetch_model(
    config: AvishkarConfig,
    model_id: str | None = None,
    revision: str | None = None,
    metadata_only: bool = False,
    downloader: Callable[..., str] | None = None,
    file_lister: Callable[[str], Sequence[str]] | None = None,
    storage: ResolvedStorage | None = None,
    auto_resolve_storage: bool = False,
) -> ModelManifest:
    """Resolve a local model directory or download from Hugging Face Hub safely."""
    target_ref = (model_id if model_id is not None else config.base_model_id).strip()
    validated_ref = validate_repo_id(target_ref, allow_local_path=True)

    if is_local_model_path(validated_ref):
        return build_model_manifest(
            Path(validated_ref),
            source=target_ref,
            is_local_source=True,
            metadata_only=metadata_only,
        )

    local_target, hub_cache_dir = resolve_model_download_paths(
        config=config,
        repo_id=validated_ref,
        storage=storage,
        auto_resolve_storage=auto_resolve_storage,
    )
    local_target.mkdir(parents=True, exist_ok=True)
    token = config.hf_token.strip() or None

    repo_files: Sequence[str] = ()
    if file_lister is not None:
        repo_files = tuple(file_lister(validated_ref))
    elif not metadata_only:
        try:
            api = create_hf_api(config)
            repo_files = tuple(api.list_repo_files(repo_id=validated_ref, revision=revision))
        except Exception:
            repo_files = ()

    allow_patterns, ignore_patterns = _select_download_patterns(repo_files, metadata_only)

    if downloader is not None:
        dl_kwargs: dict[str, Any] = {
            "repo_id": validated_ref,
            "local_dir": str(local_target),
            "revision": revision,
            "token": token,
            "allow_patterns": allow_patterns,
            "ignore_patterns": ignore_patterns,
        }
        if hub_cache_dir is not None and _callable_accepts_kwarg(downloader, "cache_dir"):
            dl_kwargs["cache_dir"] = str(hub_cache_dir)
        resolved_dir = downloader(**dl_kwargs)
    else:
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ModelFetchError(
                "huggingface_hub is required to download remote Hugging Face models."
            ) from exc

        snap_kwargs: dict[str, Any] = {
            "repo_id": validated_ref,
            "revision": revision,
            "local_dir": str(local_target),
            "token": token,
            "allow_patterns": allow_patterns,
            "ignore_patterns": ignore_patterns,
        }
        if hub_cache_dir is not None:
            snap_kwargs["cache_dir"] = str(hub_cache_dir)

        try:
            resolved_dir = snapshot_download(**snap_kwargs)
        except Exception as exc:
            raise ModelFetchError(
                f"Failed to fetch model '{validated_ref}' from Hugging Face Hub: {exc}"
            ) from exc

    return build_model_manifest(
        Path(resolved_dir),
        source=validated_ref,
        is_local_source=False,
        metadata_only=metadata_only,
    )
