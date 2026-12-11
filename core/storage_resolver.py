"""Smart Temp/Scratch Storage Resolver for Avishkar-Core v3.

Selects a high-capacity, writable, non-RAM-disk (non-tmpfs/ramfs) directory for
Hugging Face caches (`HF_HOME`, `HF_HUB_CACHE`), model downloads, and export
staging across Notebook clouds (Kaggle, Colab, Jupyter) and VPS/Local hosts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Callable, Mapping, MutableMapping, Sequence
import uuid

from core.env_detector import EnvironmentProfile

BYTES_PER_GB = 1024 ** 3
NOTEBOOK_HOST_TYPES = frozenset({"colab", "kaggle", "notebook_headless"})
RAM_DISK_FS_TYPES = frozenset({"tmpfs", "ramfs", "devtmpfs"})

DEFAULT_NOTEBOOK_CANDIDATES: tuple[str, ...] = (
    "/kaggle/temp",
    "/tmp",
    "/content",
    "/kaggle/working",
)

_OCTAL_ESCAPE_RE = re.compile(r"\\([0-7]{3})")


class StorageResolverError(RuntimeError):
    """Raised when no valid writable storage directory can be resolved."""


@dataclass(frozen=True)
class MountEntry:
    """Single active mount entry parsed from /proc/mounts."""

    device: str
    mount_point: str
    fs_type: str
    options: str

    @property
    def is_ram_disk(self) -> bool:
        return self.fs_type.strip().lower() in RAM_DISK_FS_TYPES


@dataclass(frozen=True)
class StorageCandidate:
    """Inspection telemetry for one candidate scratch/temp directory."""

    path: Path
    resolved_path: Path
    exists: bool
    writable: bool
    mount_point: str
    fs_type: str
    is_ram_disk: bool
    free_bytes: int
    total_bytes: int
    accepted: bool
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "resolved_path": str(self.resolved_path),
            "exists": self.exists,
            "writable": self.writable,
            "mount_point": self.mount_point,
            "fs_type": self.fs_type,
            "is_ram_disk": self.is_ram_disk,
            "free_gb": round(self.free_bytes / BYTES_PER_GB, 3),
            "total_gb": round(self.total_bytes / BYTES_PER_GB, 3),
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True)
class ResolvedStorage:
    """Resolved scratch storage layout ready for HF caches, downloads, and staging."""

    mode: str
    host_type: str
    base_dir: Path
    root_dir: Path
    hf_home: Path
    hf_hub_cache: Path
    model_download_dir: Path
    staging_dir: Path
    mount_point: str
    fs_type: str
    is_ram_disk: bool
    free_bytes: int
    total_bytes: int
    candidates: tuple[StorageCandidate, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def free_gb(self) -> float:
        return self.free_bytes / BYTES_PER_GB

    @property
    def total_gb(self) -> float:
        return self.total_bytes / BYTES_PER_GB

    def ensure_directories(self) -> None:
        """Create root, HF cache, model download, and staging subdirectories."""
        for target in (
            self.root_dir,
            self.hf_home,
            self.hf_hub_cache,
            self.hf_home / "datasets",
            self.model_download_dir,
            self.staging_dir,
        ):
            target.mkdir(parents=True, exist_ok=True)

    def apply_hf_env(
        self,
        environ: MutableMapping[str, str] | None = None,
        overwrite: bool = True,
    ) -> dict[str, str]:
        """Wire resolved temp paths into HF_HOME, HF_HUB_CACHE, and HF_DATASETS_CACHE."""
        target_env = os.environ if environ is None else environ
        self.ensure_directories()
        desired = {
            "HF_HOME": str(self.hf_home),
            "HF_HUB_CACHE": str(self.hf_hub_cache),
            "HF_DATASETS_CACHE": str(self.hf_home / "datasets"),
        }
        applied: dict[str, str] = {}
        for key, value in desired.items():
            if overwrite or not target_env.get(key):
                target_env[key] = value
                applied[key] = value
        return applied

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "host_type": self.host_type,
            "base_dir": str(self.base_dir),
            "root_dir": str(self.root_dir),
            "hf_home": str(self.hf_home),
            "hf_hub_cache": str(self.hf_hub_cache),
            "model_download_dir": str(self.model_download_dir),
            "staging_dir": str(self.staging_dir),
            "mount_point": self.mount_point,
            "fs_type": self.fs_type,
            "is_ram_disk": self.is_ram_disk,
            "free_gb": round(self.free_gb, 3),
            "total_gb": round(self.total_gb, 3),
            "candidates": [c.to_dict() for c in self.candidates],
            "warnings": list(self.warnings),
        }

    def summary_line(self) -> str:
        ram_tag = "RAM-DISK!" if self.is_ram_disk else "disk"
        return (
            f"TempStorage[{self.mode}] | Host={self.host_type} | Root={self.root_dir} | "
            f"FS={self.fs_type} ({ram_tag}, mount={self.mount_point}) | "
            f"Free={self.free_gb:.2f}/{self.total_gb:.2f}GB"
        )


def _unescape_mount_path(raw: str) -> str:
    return _OCTAL_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def parse_proc_mounts(
    proc_mounts_text: str | None = None,
    proc_mounts_path: Path | None = None,
) -> dict[str, MountEntry]:
    """Parse /proc/mounts into a mount_point -> active MountEntry mapping."""
    raw_text = proc_mounts_text
    if raw_text is None:
        mount_file = proc_mounts_path if proc_mounts_path is not None else Path("/proc/mounts")
        if not mount_file.is_file():
            return {}
        try:
            raw_text = mount_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {}

    mounts: dict[str, MountEntry] = {}
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 4:
            continue
        device = _unescape_mount_path(parts[0])
        mount_point = _unescape_mount_path(parts[1])
        fs_type = parts[2].strip().lower()
        options = parts[3]
        if mount_point != "/":
            mount_point = mount_point.rstrip("/") or "/"
        mounts[mount_point] = MountEntry(
            device=device,
            mount_point=mount_point,
            fs_type=fs_type,
            options=options,
        )
    return mounts


def _resolve_symlink_aware(path: Path) -> Path:
    """Resolve symlinks even if the final leaf directory does not exist yet."""
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded

    missing_parts: list[str] = []
    cursor = expanded
    while not cursor.exists() and cursor != cursor.parent:
        missing_parts.append(cursor.name)
        cursor = cursor.parent

    try:
        base = Path(os.path.realpath(cursor))
    except OSError:
        base = cursor.resolve()

    for part in reversed(missing_parts):
        base = base / part
    return base


def match_mount_for_path(
    resolved_path: Path,
    mounts: Mapping[str, MountEntry],
) -> MountEntry | None:
    """Find the longest-prefix active mount entry covering `resolved_path`."""
    if not mounts:
        return None
    target = str(resolved_path)
    best_entry: MountEntry | None = None
    best_len = -1

    for mp, entry in mounts.items():
        if mp == "/":
            matched = target.startswith("/")
        else:
            matched = target == mp or target.startswith(mp + "/")
        if matched and len(mp) > best_len:
            best_len = len(mp)
            best_entry = entry

    return best_entry


def _check_directory_writable(path: Path) -> bool:
    """Perform a real create/write/unlink probe inside `path`."""
    if not path.is_dir():
        return False
    probe = path / f".avishkar_write_probe_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    try:
        with probe.open("wb") as fh:
            fh.write(b"ok")
        return True
    except OSError:
        return False
    finally:
        try:
            if probe.exists():
                probe.unlink()
        except OSError:
            pass


def _detect_notebook_host(
    env_profile: EnvironmentProfile | None,
    environ: Mapping[str, str],
    loaded_modules: Sequence[str] | None,
) -> tuple[bool, str]:
    if env_profile is not None:
        is_nb = bool(
            env_profile.is_colab
            or env_profile.is_kaggle
            or env_profile.host_type in NOTEBOOK_HOST_TYPES
        )
        return is_nb, env_profile.host_type

    modules = set(sys.modules.keys() if loaded_modules is None else loaded_modules)
    is_colab = (
        "google.colab" in modules
        or bool(environ.get("COLAB_RELEASE_TAG"))
        or bool(environ.get("COLAB_GPU"))
        or bool(environ.get("COLAB_TPU_ADDR"))
    )
    if is_colab:
        return True, "colab"
    is_kaggle = (
        bool(environ.get("KAGGLE_KERNEL_RUN_TYPE"))
        or bool(environ.get("KAGGLE_URL_BASE"))
        or bool(environ.get("KAGGLE_DATA_PROXY_TOKEN"))
    )
    if is_kaggle:
        return True, "kaggle"
    if environ.get("JPY_PARENT_PID") or environ.get("DATABRICKS_RUNTIME_VERSION"):
        return True, "notebook_headless"
    if environ.get("SSH_CONNECTION") or environ.get("SSH_TTY"):
        return False, "vps_ssh"
    return False, "local_pc"


def _inspect_candidate(
    raw_path: Path,
    mounts: Mapping[str, MountEntry],
    disk_usage_fn: Callable[[Path], Any],
    writability_checker: Callable[[Path], bool],
    reject_ram_disk: bool = True,
) -> StorageCandidate:
    resolved = _resolve_symlink_aware(raw_path)
    mount = match_mount_for_path(resolved, mounts)
    mount_point = mount.mount_point if mount is not None else "unknown"
    fs_type = mount.fs_type if mount is not None else "unknown"
    is_ram_disk = mount.is_ram_disk if mount is not None else False

    if not resolved.exists():
        return StorageCandidate(
            path=raw_path,
            resolved_path=resolved,
            exists=False,
            writable=False,
            mount_point=mount_point,
            fs_type=fs_type,
            is_ram_disk=is_ram_disk,
            free_bytes=0,
            total_bytes=0,
            accepted=False,
            rejection_reason="Directory does not exist",
        )

    if not resolved.is_dir():
        return StorageCandidate(
            path=raw_path,
            resolved_path=resolved,
            exists=True,
            writable=False,
            mount_point=mount_point,
            fs_type=fs_type,
            is_ram_disk=is_ram_disk,
            free_bytes=0,
            total_bytes=0,
            accepted=False,
            rejection_reason="Path is not a directory",
        )

    try:
        usage = disk_usage_fn(resolved)
        free_bytes = int(usage.free)
        total_bytes = int(usage.total)
    except OSError as exc:
        return StorageCandidate(
            path=raw_path,
            resolved_path=resolved,
            exists=True,
            writable=False,
            mount_point=mount_point,
            fs_type=fs_type,
            is_ram_disk=is_ram_disk,
            free_bytes=0,
            total_bytes=0,
            accepted=False,
            rejection_reason=f"Failed to query disk usage: {exc}",
        )

    if reject_ram_disk and is_ram_disk:
        return StorageCandidate(
            path=raw_path,
            resolved_path=resolved,
            exists=True,
            writable=False,
            mount_point=mount_point,
            fs_type=fs_type,
            is_ram_disk=True,
            free_bytes=free_bytes,
            total_bytes=total_bytes,
            accepted=False,
            rejection_reason=f"RAM-disk filesystem ({fs_type}) rejected",
        )

    writable = bool(writability_checker(resolved))
    if not writable:
        return StorageCandidate(
            path=raw_path,
            resolved_path=resolved,
            exists=True,
            writable=False,
            mount_point=mount_point,
            fs_type=fs_type,
            is_ram_disk=is_ram_disk,
            free_bytes=free_bytes,
            total_bytes=total_bytes,
            accepted=False,
            rejection_reason="Directory is not writable",
        )

    return StorageCandidate(
        path=raw_path,
        resolved_path=resolved,
        exists=True,
        writable=True,
        mount_point=mount_point,
        fs_type=fs_type,
        is_ram_disk=is_ram_disk,
        free_bytes=free_bytes,
        total_bytes=total_bytes,
        accepted=True,
        rejection_reason=None,
    )


def _build_resolved_storage(
    mode: str,
    host_type: str,
    selected: StorageCandidate,
    use_subdir: bool,
    candidates: Sequence[StorageCandidate],
    warnings: Sequence[str],
    create_dirs: bool,
) -> ResolvedStorage:
    base_dir = selected.resolved_path
    if use_subdir and base_dir.name != "avishkar_temp":
        root_dir = base_dir / "avishkar_temp"
    else:
        root_dir = base_dir

    hf_home = root_dir / "hf_home"
    resolved = ResolvedStorage(
        mode=mode,
        host_type=host_type,
        base_dir=base_dir,
        root_dir=root_dir,
        hf_home=hf_home,
        hf_hub_cache=hf_home / "hub",
        model_download_dir=root_dir / "models",
        staging_dir=root_dir / "staging",
        mount_point=selected.mount_point,
        fs_type=selected.fs_type,
        is_ram_disk=selected.is_ram_disk,
        free_bytes=selected.free_bytes,
        total_bytes=selected.total_bytes,
        candidates=tuple(candidates),
        warnings=tuple(warnings),
    )
    if create_dirs:
        resolved.ensure_directories()
    return resolved


def _deduplicate_paths(paths: Sequence[str | Path]) -> list[Path]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for item in paths:
        if not str(item).strip():
            continue
        p = Path(item)
        resolved = _resolve_symlink_aware(p)
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(p)
    return unique


def resolve_temp_storage(
    temp_storage_dir: str | Path | None = "auto",
    env_profile: EnvironmentProfile | None = None,
    workspace_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    loaded_modules: Sequence[str] | None = None,
    proc_mounts_path: Path | None = None,
    proc_mounts_text: str | None = None,
    notebook_candidates: Sequence[str | Path] | None = None,
    vps_candidates: Sequence[str | Path] | None = None,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    writability_checker: Callable[[Path], bool] | None = None,
    create_dirs: bool = True,
    reject_ram_disk_manual: bool = False,
) -> ResolvedStorage:
    """Resolve optimal scratch/temp storage for Notebook or VPS/Local execution."""
    env_map = os.environ if environ is None else environ
    usage_fn = shutil.disk_usage if disk_usage_fn is None else disk_usage_fn
    write_fn = _check_directory_writable if writability_checker is None else writability_checker
    mounts = parse_proc_mounts(
        proc_mounts_text=proc_mounts_text,
        proc_mounts_path=proc_mounts_path,
    )
    is_notebook, host_type = _detect_notebook_host(env_profile, env_map, loaded_modules)
    ws_path = Path(workspace_dir) if workspace_dir is not None else Path.cwd()
    cache_path = Path(cache_dir) if cache_dir is not None else (ws_path / ".cache" / "avishkar")

    raw_setting = "" if temp_storage_dir is None else str(temp_storage_dir).strip()
    is_auto = raw_setting == "" or raw_setting.lower() == "auto"
    warnings: list[str] = []

    if not is_auto:
        manual_raw = Path(raw_setting)
        manual_resolved = _resolve_symlink_aware(manual_raw)
        if manual_resolved.exists() and not manual_resolved.is_dir():
            raise StorageResolverError(
                f"Configured TEMP_STORAGE_DIR='{raw_setting}' exists and is not a directory."
            )
        if not manual_resolved.exists():
            try:
                manual_resolved.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise StorageResolverError(
                    f"Cannot create configured TEMP_STORAGE_DIR='{manual_resolved}': {exc}"
                ) from exc

        candidate = _inspect_candidate(
            raw_path=manual_raw,
            mounts=mounts,
            disk_usage_fn=usage_fn,
            writability_checker=write_fn,
            reject_ram_disk=reject_ram_disk_manual,
        )
        if not candidate.accepted:
            raise StorageResolverError(
                f"Configured TEMP_STORAGE_DIR='{manual_resolved}' failed validation: "
                f"{candidate.rejection_reason}"
            )
        if candidate.is_ram_disk:
            warnings.append(
                f"Manual TEMP_STORAGE_DIR='{manual_resolved}' resides on RAM-disk "
                f"({candidate.fs_type}); large downloads/staging may exhaust host RAM."
            )

        mode = "notebook_manual" if is_notebook else "vps_manual"
        return _build_resolved_storage(
            mode=mode,
            host_type=host_type,
            selected=candidate,
            use_subdir=False,
            candidates=(candidate,),
            warnings=warnings,
            create_dirs=create_dirs,
        )

    if is_notebook:
        raw_candidates: list[str | Path] = (
            list(notebook_candidates)
            if notebook_candidates is not None
            else [*DEFAULT_NOTEBOOK_CANDIDATES, tempfile.gettempdir()]
        )
        mode = "notebook_auto"
    else:
        warnings.append(
            f"TEMP_STORAGE_DIR is unset/'auto' on VPS/Local host '{host_type}'. "
            "Set an explicit disk path in .env (TEMP_STORAGE_DIR=/path/to/scratch) "
            "for predictable large-model staging; auto-selecting largest writable non-tmpfs disk/workspace."
        )
        raw_candidates = (
            list(vps_candidates)
            if vps_candidates is not None
            else [ws_path, cache_path, "/var/tmp", "/tmp", tempfile.gettempdir()]
        )
        mode = "vps_auto_fallback"

    deduped = _deduplicate_paths(raw_candidates)
    inspected: list[StorageCandidate] = [
        _inspect_candidate(
            raw_path=p,
            mounts=mounts,
            disk_usage_fn=usage_fn,
            writability_checker=write_fn,
            reject_ram_disk=True,
        )
        for p in deduped
    ]

    accepted = [(idx, cand) for idx, cand in enumerate(inspected) if cand.accepted]

    if not accepted:
        ws_resolved = _resolve_symlink_aware(ws_path)
        if ws_resolved not in {c.resolved_path for c in inspected}:
            ws_cand = _inspect_candidate(
                raw_path=ws_path,
                mounts=mounts,
                disk_usage_fn=usage_fn,
                writability_checker=write_fn,
                reject_ram_disk=True,
            )
            inspected.append(ws_cand)
            if ws_cand.accepted:
                accepted.append((len(inspected) - 1, ws_cand))

    if accepted:
        _, winner = max(accepted, key=lambda pair: (pair[1].free_bytes, -pair[0]))
        return _build_resolved_storage(
            mode=mode,
            host_type=host_type,
            selected=winner,
            use_subdir=True,
            candidates=inspected,
            warnings=warnings,
            create_dirs=create_dirs,
        )

    ram_candidates: list[tuple[int, StorageCandidate]] = []
    for idx, p in enumerate(deduped):
        cand = _inspect_candidate(
            raw_path=p,
            mounts=mounts,
            disk_usage_fn=usage_fn,
            writability_checker=write_fn,
            reject_ram_disk=False,
        )
        if cand.accepted:
            ram_candidates.append((idx, cand))

    if ram_candidates:
        _, fallback_winner = max(ram_candidates, key=lambda pair: (pair[1].free_bytes, -pair[0]))
        warnings.append(
            f"All candidate temp directories were RAM-disks (tmpfs/ramfs) or unwritable; "
            f"falling back to '{fallback_winner.resolved_path}' ({fallback_winner.fs_type})."
        )
        return _build_resolved_storage(
            mode=f"{mode}_ram_fallback",
            host_type=host_type,
            selected=fallback_winner,
            use_subdir=True,
            candidates=inspected,
            warnings=warnings,
            create_dirs=create_dirs,
        )

    reasons = "; ".join(f"{c.path}: {c.rejection_reason}" for c in inspected)
    raise StorageResolverError(f"No writable scratch/temp directory found. Checked: {reasons}")
