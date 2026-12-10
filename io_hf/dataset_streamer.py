"""Zero-RAM dataset streamer for Pre-Compile (Stage 1) and Fine-Compile (Stage 2).

Streams local files/directories (.jsonl, .jsonl.gz, .json, .txt, .parquet) and
remote Hugging Face dataset repositories without materializing full datasets in
RAM. Uses lazy imports for optional packages (`datasets`, `pyarrow`,
`huggingface_hub`) so minimal and Termux hosts stay fully operational.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from config.env_loader import AvishkarConfig
from io_hf.hf_auth import is_local_model_path, validate_repo_id

FINETUNE_REQUIRED_KEYS = frozenset({"id", "mode", "system", "user", "Max_Thinking", "assistant"})
PRETRAIN_TEXT_KEYS = ("text", "content", "document", "body", "prompt")
SUPPORTED_LOCAL_SUFFIXES = (".jsonl", ".jsonl.gz", ".json", ".txt", ".parquet")


class DatasetStreamError(RuntimeError):
    """Raised when a dataset source cannot be opened, parsed, or validated."""


@dataclass(frozen=True)
class PretrainRecord:
    """Normalized Stage 1 (Pre-Compile) streaming text sample."""

    record_id: str
    text: str
    source_meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.record_id,
            "text": self.text,
            "source_meta": dict(self.source_meta),
        }


@dataclass(frozen=True)
class FinetuneRecord:
    """Exact-schema Stage 2 (Fine-Compile) streaming record."""

    id: str
    mode: str
    system: str
    user: str
    max_thinking: str
    assistant: str

    def to_schema_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "mode": self.mode,
            "system": self.system,
            "user": self.user,
            "Max_Thinking": self.max_thinking,
            "assistant": self.assistant,
        }


@dataclass
class DatasetStreamStats:
    """Live telemetry updated while iterating a dataset stream."""

    stage: str
    source: str
    auto_skipped: bool = False
    is_local: bool = False
    backend: str = "none"
    records_yielded: int = 0
    records_skipped: int = 0
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "source": self.source or "<auto-skip>",
            "auto_skipped": self.auto_skipped,
            "is_local": self.is_local,
            "backend": self.backend,
            "records_yielded": self.records_yielded,
            "records_skipped": self.records_skipped,
            "last_error": self.last_error,
        }

    def summary_line(self) -> str:
        if self.auto_skipped:
            return f"Stage={self.stage} | Status=AUTO_SKIPPED (empty repo)"
        return (
            f"Stage={self.stage} | Source={self.source} | Backend={self.backend} | "
            f"Yielded={self.records_yielded} | Skipped={self.records_skipped}"
        )


def _match_supported_suffix(path: Path) -> str | None:
    lower_name = path.name.lower()
    for suffix in SUPPORTED_LOCAL_SUFFIXES:
        if lower_name.endswith(suffix):
            return suffix
    return None


def _collect_local_files(path: Path) -> list[Path]:
    if path.is_file():
        if _match_supported_suffix(path) is None:
            raise DatasetStreamError(f"Unsupported local dataset file format: {path}")
        return [path]
    if path.is_dir():
        files = sorted(
            p for p in path.rglob("*") if p.is_file() and _match_supported_suffix(p) is not None
        )
        if not files:
            raise DatasetStreamError(f"No supported dataset files found inside directory: {path}")
        return files
    raise DatasetStreamError(f"Local dataset path does not exist: {path}")


def _iter_local_file(file_path: Path) -> Iterator[Any]:
    suffix = _match_supported_suffix(file_path)
    if suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                cleaned = raw_line.strip()
                if not cleaned:
                    continue
                try:
                    yield json.loads(cleaned)
                except json.JSONDecodeError as exc:
                    raise DatasetStreamError(
                        f"Malformed JSON on line {line_no} of {file_path}: {exc}"
                    ) from exc
        return

    if suffix == ".jsonl.gz":
        with gzip.open(file_path, "rt", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                cleaned = raw_line.strip()
                if not cleaned:
                    continue
                try:
                    yield json.loads(cleaned)
                except json.JSONDecodeError as exc:
                    raise DatasetStreamError(
                        f"Malformed gzip JSON on line {line_no} of {file_path}: {exc}"
                    ) from exc
        return

    if suffix == ".json":
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetStreamError(f"Failed to parse JSON dataset {file_path}: {exc}") from exc
        if isinstance(payload, list):
            for item in payload:
                yield item
        elif isinstance(payload, dict):
            data_field = payload.get("data") or payload.get("records")
            if isinstance(data_field, list):
                for item in data_field:
                    yield item
            else:
                yield payload
        else:
            raise DatasetStreamError(f"Unsupported JSON root type in {file_path}")
        return

    if suffix == ".txt":
        with file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                cleaned = line.strip()
                if cleaned:
                    yield {"text": cleaned}
        return

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DatasetStreamError(
                f"pyarrow is required to stream parquet file {file_path}."
            ) from exc
        parquet_file = pq.ParquetFile(file_path)
        for batch in parquet_file.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                yield row
        return

    raise DatasetStreamError(f"Unhandled dataset file format: {file_path}")


def _iter_remote_dataset(
    repo_id: str,
    split: str,
    token: str | None,
    cache_dir: Path,
    stream_loader: Callable[..., Iterator[Any]] | None = None,
) -> tuple[str, Iterator[Any]]:
    if stream_loader is not None:
        return "injected_stream", iter(stream_loader(repo_id=repo_id, split=split, token=token))

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset(repo_id, split=split, streaming=True, token=token)
        return "hf_datasets_streaming", iter(ds)
    except ImportError:
        pass
    except Exception as exc:
        raise DatasetStreamError(
            f"Failed to stream Hugging Face dataset '{repo_id}' (split={split}): {exc}"
        ) from exc

    # Fallback when `datasets` is not installed: pull JSONL/JSON/TXT files via huggingface_hub
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DatasetStreamError(
            "Neither `datasets` nor `huggingface_hub` is installed to stream remote datasets."
        ) from exc

    safe_name = repo_id.replace("/", "__")
    dest = (cache_dir / "datasets" / safe_name).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    try:
        local_dir = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(dest),
                token=token,
                allow_patterns=["*.jsonl", "*.jsonl.gz", "*.json", "*.txt", "*.parquet"],
            )
        )
    except Exception as exc:
        raise DatasetStreamError(
            f"Failed fallback snapshot download for dataset '{repo_id}': {exc}"
        ) from exc

    files = _collect_local_files(local_dir)

    def _gen() -> Iterator[Any]:
        for fp in files:
            yield from _iter_local_file(fp)

    return "hf_hub_file_stream", _gen()


def normalize_pretrain_record(raw: Any, index: int) -> PretrainRecord | None:
    """Convert a raw pre-training item into a normalized PretrainRecord."""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        return PretrainRecord(record_id=f"pre-{index:06d}", text=text, source_meta={})

    if not isinstance(raw, Mapping):
        raise DatasetStreamError(
            f"Pre-compile record #{index} must be a mapping or string, got {type(raw).__name__}"
        )

    text_val = ""
    for key in PRETRAIN_TEXT_KEYS:
        candidate = raw.get(key)
        if isinstance(candidate, str) and candidate.strip():
            text_val = candidate.strip()
            break

    if not text_val:
        return None

    rec_id = str(raw.get("id") or f"pre-{index:06d}").strip()
    meta = {
        str(k): v
        for k, v in raw.items()
        if k not in PRETRAIN_TEXT_KEYS and k != "id"
    }
    return PretrainRecord(record_id=rec_id, text=text_val, source_meta=meta)


def validate_finetune_record(raw: Any, index: int) -> FinetuneRecord:
    """Strictly validate an exact-schema Stage 2 Fine-Compile record."""
    if not isinstance(raw, Mapping):
        raise DatasetStreamError(
            f"Fine-compile record #{index} must be a JSON object, got {type(raw).__name__}"
        )

    missing = sorted(key for key in FINETUNE_REQUIRED_KEYS if key not in raw)
    if missing:
        raise DatasetStreamError(
            f"Fine-compile record #{index} missing required keys: {', '.join(missing)}"
        )

    def _as_str(field_name: str) -> str:
        val = raw[field_name]
        if val is None:
            return ""
        if not isinstance(val, str):
            raise DatasetStreamError(
                f"Fine-compile record #{index} field '{field_name}' must be str, got {type(val).__name__}"
            )
        return val

    rec_id = _as_str("id").strip()
    mode = _as_str("mode").strip()
    system = _as_str("system")
    user = _as_str("user")
    max_thinking = _as_str("Max_Thinking")
    assistant = _as_str("assistant")

    if not rec_id:
        raise DatasetStreamError(f"Fine-compile record #{index} has empty 'id'.")
    if not user.strip():
        raise DatasetStreamError(f"Fine-compile record '{rec_id}' has empty 'user' prompt.")
    if not assistant.strip():
        raise DatasetStreamError(f"Fine-compile record '{rec_id}' has empty 'assistant' target.")

    return FinetuneRecord(
        id=rec_id,
        mode=mode,
        system=system,
        user=user,
        max_thinking=max_thinking,
        assistant=assistant,
    )


def _open_raw_stream(
    source: str,
    config: AvishkarConfig,
    split: str,
    stream_loader: Callable[..., Iterator[Any]] | None,
) -> tuple[bool, str, Iterator[Any]]:
    validated = validate_repo_id(source, allow_local_path=True)
    if is_local_model_path(validated):
        files = _collect_local_files(Path(validated).expanduser().resolve())

        def _local_gen() -> Iterator[Any]:
            for fp in files:
                yield from _iter_local_file(fp)

        return True, "local_file_stream", _local_gen()

    token = config.hf_token.strip() or None
    backend, iterator = _iter_remote_dataset(
        repo_id=validated,
        split=split,
        token=token,
        cache_dir=config.cache_dir,
        stream_loader=stream_loader,
    )
    return False, backend, iterator


def stream_pretrain_dataset(
    config: AvishkarConfig,
    source_override: str | None = None,
    split: str = "train",
    max_records: int | None = None,
    skip_malformed: bool = True,
    stats: DatasetStreamStats | None = None,
    stream_loader: Callable[..., Iterator[Any]] | None = None,
) -> Iterator[PretrainRecord]:
    """Stream Stage 1 pre-compile texts; cleanly yields nothing if HF_PRETRAIN_REPO is empty."""
    source = (config.hf_pretrain_repo if source_override is None else source_override).strip()
    tracker = stats if stats is not None else DatasetStreamStats(stage="pretrain", source=source)
    tracker.stage = "pretrain"
    tracker.source = source

    if not source:
        tracker.auto_skipped = True
        tracker.backend = "auto_skip"
        return

    is_local, backend, raw_iter = _open_raw_stream(source, config, split, stream_loader)
    tracker.is_local = is_local
    tracker.backend = backend

    for idx, raw_item in enumerate(raw_iter, start=1):
        if max_records is not None and tracker.records_yielded >= max_records:
            break
        try:
            record = normalize_pretrain_record(raw_item, index=idx)
        except DatasetStreamError as exc:
            tracker.last_error = str(exc)
            if skip_malformed:
                tracker.records_skipped += 1
                continue
            raise
        if record is None:
            tracker.records_skipped += 1
            continue
        tracker.records_yielded += 1
        yield record


def stream_finetune_dataset(
    config: AvishkarConfig,
    source_override: str | None = None,
    split: str = "train",
    max_records: int | None = None,
    strict_schema: bool = True,
    stats: DatasetStreamStats | None = None,
    stream_loader: Callable[..., Iterator[Any]] | None = None,
) -> Iterator[FinetuneRecord]:
    """Stream and validate exact-schema Stage 2 fine-compile records."""
    source = (config.hf_finetune_repo if source_override is None else source_override).strip()
    tracker = stats if stats is not None else DatasetStreamStats(stage="finetune", source=source)
    tracker.stage = "finetune"
    tracker.source = source

    if not source:
        raise DatasetStreamError("HF_FINETUNE_REPO is empty; Stage 2 dataset source is required.")

    is_local, backend, raw_iter = _open_raw_stream(source, config, split, stream_loader)
    tracker.is_local = is_local
    tracker.backend = backend

    for idx, raw_item in enumerate(raw_iter, start=1):
        if max_records is not None and tracker.records_yielded >= max_records:
            break
        try:
            record = validate_finetune_record(raw_item, index=idx)
        except DatasetStreamError as exc:
            tracker.last_error = str(exc)
            if not strict_schema:
                tracker.records_skipped += 1
                continue
            raise
        tracker.records_yielded += 1
        yield record
