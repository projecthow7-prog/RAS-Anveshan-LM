"""Hardware, memory, and compute-backend probe for Avishkar-Core v3.2.

All heavy ML/GPU packages (torch, triton, safetensors, tokenizers, psutil) are
imported lazily so minimal environments, Python 3.14 workspaces without torch,
and Android Termux hosts operate cleanly in safe control/diagnostics mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping

from config.env_loader import AvishkarConfig

BYTES_PER_GB = 1024 ** 3

_DTYPE_OVERRIDE_MAP: dict[str, str] = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "fp32": "float32",
    "float32": "float32",
}


class BackendUnavailableError(RuntimeError):
    """Raised in strict mode when a requested compute backend is unavailable."""


@dataclass(frozen=True)
class RawHardwareSnapshot:
    """Raw platform and accelerator facts gathered before policy resolution."""

    os_name: str
    os_release: str
    arch: str
    python_version: str
    cpu_cores: int
    total_ram_gb: float
    available_ram_gb: float
    is_termux: bool
    torch_installed: bool
    torch_version: str | None
    cuda_available: bool
    is_rocm: bool
    mps_available: bool
    triton_installed: bool
    triton_version: str | None
    safetensors_installed: bool
    tokenizers_installed: bool
    rust_native_ext_installed: bool
    gpu_name: str | None
    gpu_count: int
    total_vram_gb: float
    free_vram_gb: float
    bf16_supported: bool
    cuda_compute_capability: tuple[int, int] | None = None


@dataclass(frozen=True)
class DeviceProfile:
    """Resolved compute profile used by runtime, streamer, and compiler."""

    os_name: str
    arch: str
    python_version: str
    cpu_cores: int
    is_termux: bool
    requested_backend: str
    backend: str
    torch_device: str | None
    torch_installed: bool
    torch_version: str | None
    triton_enabled: bool
    triton_version: str | None
    native_io_engine: str
    safetensors_available: bool
    tokenizers_available: bool
    gpu_name: str | None
    gpu_count: int
    total_ram_gb: float
    available_ram_gb: float
    effective_ram_gb: float
    total_vram_gb: float
    free_vram_gb: float
    effective_vram_gb: float
    double_buffer_slot_gb: float
    recommended_dtype: str
    can_compile_weights: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)
    cuda_compute_capability: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "arch": self.arch,
            "python_version": self.python_version,
            "cpu_cores": self.cpu_cores,
            "is_termux": self.is_termux,
            "requested_backend": self.requested_backend,
            "backend": self.backend,
            "torch_device": self.torch_device,
            "torch_installed": self.torch_installed,
            "torch_version": self.torch_version,
            "triton_enabled": self.triton_enabled,
            "triton_version": self.triton_version,
            "native_io_engine": self.native_io_engine,
            "safetensors_available": self.safetensors_available,
            "tokenizers_available": self.tokenizers_available,
            "gpu_name": self.gpu_name,
            "gpu_count": self.gpu_count,
            "cuda_compute_capability": (
                list(self.cuda_compute_capability)
                if self.cuda_compute_capability is not None
                else None
            ),
            "total_ram_gb": self.total_ram_gb,
            "available_ram_gb": self.available_ram_gb,
            "effective_ram_gb": self.effective_ram_gb,
            "total_vram_gb": self.total_vram_gb,
            "free_vram_gb": self.free_vram_gb,
            "effective_vram_gb": self.effective_vram_gb,
            "double_buffer_slot_gb": self.double_buffer_slot_gb,
            "recommended_dtype": self.recommended_dtype,
            "can_compile_weights": self.can_compile_weights,
            "warnings": list(self.warnings),
        }

    def summary_line(self) -> str:
        cc_str = (
            f", sm_{self.cuda_compute_capability[0]}{self.cuda_compute_capability[1]}"
            if self.cuda_compute_capability is not None
            else ""
        )
        gpu_part = (
            f"{self.gpu_name} ({self.effective_vram_gb:.2f}GB VRAM{cc_str})"
            if self.gpu_name and self.effective_vram_gb > 0
            else "No GPU"
        )
        triton_part = "Triton=ON" if self.triton_enabled else "Triton=OFF"
        return (
            f"Backend={self.backend} | Device={self.torch_device or 'none'} | "
            f"{gpu_part} | RAM={self.effective_ram_gb:.2f}GB | "
            f"Slot={self.double_buffer_slot_gb:.2f}GB | {triton_part} | "
            f"IO={self.native_io_engine} | Dtype={self.recommended_dtype}"
        )


def _round_gb(value: float) -> float:
    return round(max(0.0, value), 3)


def _detect_termux(environ: Mapping[str, str]) -> bool:
    if environ.get("TERMUX_VERSION"):
        return True
    prefix = environ.get("PREFIX", "")
    return "com.termux" in prefix


def _probe_system_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) without hard external dependencies."""
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        return _round_gb(vm.total / BYTES_PER_GB), _round_gb(vm.available / BYTES_PER_GB)
    except Exception:
        pass

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            values_kb: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split(":")
                if len(parts) != 2:
                    continue
                key = parts[0].strip()
                fields = parts[1].strip().split()
                if fields and fields[0].isdigit():
                    values_kb[key] = int(fields[0])
            total_kb = values_kb.get("MemTotal", 0)
            avail_kb = values_kb.get(
                "MemAvailable",
                values_kb.get("MemFree", 0) + values_kb.get("Cached", 0),
            )
            if total_kb > 0:
                return (
                    _round_gb((total_kb * 1024) / BYTES_PER_GB),
                    _round_gb((avail_kb * 1024) / BYTES_PER_GB),
                )
        except OSError:
            pass

    if platform.system().lower() == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            total_bytes = int(out)
            total_gb = _round_gb(total_bytes / BYTES_PER_GB)
            return total_gb, _round_gb(total_gb * 0.7)
        except Exception:
            pass

    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                total_gb = _round_gb((page_size * phys_pages) / BYTES_PER_GB)
                return total_gb, _round_gb(total_gb * 0.7)
        except (ValueError, OSError):
            pass

    return 4.0, 2.0


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _probe_min_cuda_capability(torch_mod: Any, gpu_count: int) -> tuple[int, int] | None:
    """Capture minimum (major, minor) CUDA compute capability across all visible GPUs."""
    caps: list[tuple[int, int]] = []
    for idx in range(max(0, int(gpu_count))):
        cap: tuple[int, int] | None = None
        try:
            raw = torch_mod.cuda.get_device_capability(idx)
            if isinstance(raw, (tuple, list)) and len(raw) >= 2:
                cap = (int(raw[0]), int(raw[1]))
        except Exception:
            cap = None
        if cap is None:
            try:
                props = torch_mod.cuda.get_device_properties(idx)
                cap = (int(props.major), int(props.minor))
            except Exception:
                cap = None
        if cap is not None:
            caps.append(cap)
    return min(caps) if caps else None


def collect_raw_hardware_snapshot(
    environ: Mapping[str, str] | None = None,
) -> RawHardwareSnapshot:
    """Inspect the live host safely without crashing on missing ML wheels."""
    env_map = os.environ if environ is None else environ
    os_name = platform.system().lower() or "unknown"
    os_release = platform.release() or "unknown"
    arch = platform.machine().lower() or "unknown"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    cpu_cores = os.cpu_count() or 1
    total_ram_gb, avail_ram_gb = _probe_system_ram_gb()
    is_termux = _detect_termux(env_map)

    safetensors_ok = _module_present("safetensors")
    tokenizers_ok = _module_present("tokenizers")
    rust_native_ok = _module_present("avishkar_native")

    triton_installed = False
    triton_version: str | None = None
    if _module_present("triton"):
        try:
            import triton  # type: ignore[import-not-found]

            triton_installed = True
            triton_version = str(getattr(triton, "__version__", "unknown"))
        except Exception:
            triton_installed = False

    torch_installed = False
    torch_version: str | None = None
    cuda_available = False
    is_rocm = False
    mps_available = False
    gpu_name: str | None = None
    gpu_count = 0
    total_vram_gb = 0.0
    free_vram_gb = 0.0
    bf16_supported = False
    cuda_compute_capability: tuple[int, int] | None = None

    if _module_present("torch"):
        try:
            import torch  # type: ignore[import-not-found]

            torch_installed = True
            torch_version = str(getattr(torch, "__version__", "unknown"))
            hip_version = getattr(getattr(torch, "version", None), "hip", None)
            is_rocm = bool(hip_version)

            if hasattr(torch, "cuda") and torch.cuda.is_available():
                cuda_available = True
                gpu_count = int(torch.cuda.device_count())
                if gpu_count > 0:
                    props = torch.cuda.get_device_properties(0)
                    gpu_name = str(props.name)
                    total_vram_gb = _round_gb(props.total_memory / BYTES_PER_GB)
                    if not is_rocm:
                        cuda_compute_capability = _probe_min_cuda_capability(torch, gpu_count)
                    try:
                        free_bytes, _ = torch.cuda.mem_get_info(0)
                        free_vram_gb = _round_gb(free_bytes / BYTES_PER_GB)
                    except Exception:
                        free_vram_gb = _round_gb(total_vram_gb * 0.85)
                    try:
                        bf16_supported = bool(torch.cuda.is_bf16_supported())
                    except Exception:
                        bf16_supported = False

            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                mps_available = True
                if not gpu_name:
                    gpu_name = "Apple Silicon MPS"
                    gpu_count = 1
                    total_vram_gb = _round_gb(total_ram_gb * 0.65)
                    free_vram_gb = _round_gb(avail_ram_gb * 0.65)
                    bf16_supported = True
        except Exception:
            torch_installed = False

    return RawHardwareSnapshot(
        os_name=os_name,
        os_release=os_release,
        arch=arch,
        python_version=py_ver,
        cpu_cores=cpu_cores,
        total_ram_gb=total_ram_gb,
        available_ram_gb=avail_ram_gb,
        is_termux=is_termux,
        torch_installed=torch_installed,
        torch_version=torch_version,
        cuda_available=cuda_available,
        is_rocm=is_rocm,
        mps_available=mps_available,
        triton_installed=triton_installed,
        triton_version=triton_version,
        safetensors_installed=safetensors_ok,
        tokenizers_installed=tokenizers_ok,
        rust_native_ext_installed=rust_native_ok,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        total_vram_gb=total_vram_gb,
        free_vram_gb=free_vram_gb,
        bf16_supported=bf16_supported,
        cuda_compute_capability=cuda_compute_capability,
    )


def _auto_select_backend(snap: RawHardwareSnapshot) -> str:
    if not snap.torch_installed:
        return "control"
    if snap.cuda_available:
        return "rocm" if snap.is_rocm else "cuda"
    if snap.mps_available:
        return "mps"
    return "cpu"


def _backend_supported(backend: str, snap: RawHardwareSnapshot) -> bool:
    if backend == "control":
        return True
    if not snap.torch_installed:
        return False
    if backend == "cuda":
        return snap.cuda_available and not snap.is_rocm
    if backend == "rocm":
        return snap.cuda_available and snap.is_rocm
    if backend == "mps":
        return snap.mps_available
    if backend == "cpu":
        return True
    return False


def _resolve_recommended_dtype(
    selected_backend: str,
    snap: RawHardwareSnapshot,
    model_dtype_policy: str,
    warnings: list[str],
) -> str:
    """Resolve hardware-aware dtype: Ampere+ -> bf16, Volta/Turing -> fp16, older/CPU -> fp32."""
    policy = (model_dtype_policy or "auto").strip().lower()
    if policy != "auto":
        resolved = _DTYPE_OVERRIDE_MAP.get(policy, "float32")
        if (
            resolved == "bfloat16"
            and selected_backend == "cuda"
            and snap.cuda_compute_capability is not None
            and snap.cuda_compute_capability[0] < 8
        ):
            major, minor = snap.cuda_compute_capability
            warnings.append(
                f"MODEL_DTYPE=bf16 forced on CUDA sm_{major}{minor} (lacks native BF16 Tensor Cores; "
                "expect slower software emulation than fp16)."
            )
        elif resolved == "float16" and selected_backend == "cpu":
            warnings.append(
                "MODEL_DTYPE=fp16 forced on CPU; some CPU kernels may upcast or run slower than fp32."
            )
        return resolved

    if selected_backend == "cuda":
        if snap.cuda_compute_capability is not None:
            major, _minor = snap.cuda_compute_capability
            if major >= 8:
                return "bfloat16"
            if major == 7:
                return "float16"
            return "float32"
        return "bfloat16" if snap.bf16_supported else "float16"
    if selected_backend == "rocm":
        return "bfloat16" if snap.bf16_supported else "float16"
    if selected_backend == "mps":
        return "float16"
    return "float32"


def resolve_device_profile(
    snap: RawHardwareSnapshot,
    config: AvishkarConfig | None = None,
    strict: bool = False,
) -> DeviceProfile:
    """Apply policy rules and config caps onto a raw hardware snapshot."""
    warnings: list[str] = []
    requested = config.compute_backend if config is not None else "auto"
    triton_policy = config.enable_triton if config is not None else "auto"
    native_policy = config.native_accel if config is not None else "auto"
    model_dtype_policy = getattr(config, "model_dtype", "auto") if config is not None else "auto"
    cap_vram = config.max_vram_gb if config is not None else 0.0
    cap_ram = config.max_ram_gb if config is not None else 0.0

    if requested == "auto":
        selected = _auto_select_backend(snap)
    elif _backend_supported(requested, snap):
        selected = requested
    else:
        fallback = _auto_select_backend(snap)
        msg = f"Requested backend '{requested}' unavailable; falling back to '{fallback}'."
        if strict:
            raise BackendUnavailableError(msg)
        warnings.append(msg)
        selected = fallback

    if snap.is_termux and selected == "control":
        warnings.append(
            "Termux/non-torch environment active: running in safe Control/Diagnostics Mode."
        )
    elif not snap.torch_installed:
        warnings.append(
            "PyTorch is not installed: running in safe Control/Diagnostics Mode (weight compilation disabled)."
        )

    device_map = {
        "cuda": "cuda:0",
        "rocm": "cuda:0",
        "mps": "mps",
        "cpu": "cpu",
        "control": None,
    }
    torch_device = device_map[selected]

    triton_capable = selected == "cuda" and snap.os_name == "linux" and snap.triton_installed
    if triton_policy == "false":
        triton_enabled = False
    elif triton_policy == "true":
        if triton_capable:
            triton_enabled = True
        else:
            triton_enabled = False
            warnings.append(
                "ENABLE_TRITON=true requested, but Linux NVIDIA CUDA + Triton is unavailable; using PyTorch native."
            )
    else:
        triton_enabled = triton_capable

    rust_io_ready = snap.safetensors_installed or snap.rust_native_ext_installed
    if native_policy == "python":
        native_io_engine = "python"
    elif native_policy == "rust":
        if rust_io_ready:
            native_io_engine = "rust"
        else:
            native_io_engine = "python"
            warnings.append(
                "NATIVE_ACCEL=rust requested, but Rust-backed safetensors/native extension is missing; using Python fallback."
            )
    else:
        native_io_engine = "rust" if rust_io_ready else "python"

    base_ram = snap.available_ram_gb if snap.available_ram_gb > 0 else snap.total_ram_gb
    effective_ram_gb = _round_gb(min(base_ram, cap_ram) if cap_ram > 0 else base_ram)

    if selected in {"cuda", "rocm", "mps"}:
        base_vram = snap.free_vram_gb if snap.free_vram_gb > 0 else snap.total_vram_gb
        effective_vram_gb = _round_gb(min(base_vram, cap_vram) if cap_vram > 0 else base_vram)
        # Reserve 20% headroom for activations/allocator, split remaining across 2 double-buffer slots
        slot_gb = _round_gb(max(0.25, (effective_vram_gb * 0.80) / 2.0))
    else:
        effective_vram_gb = 0.0
        slot_gb = _round_gb(max(0.25, (effective_ram_gb * 0.40) / 2.0))

    recommended_dtype = _resolve_recommended_dtype(
        selected_backend=selected,
        snap=snap,
        model_dtype_policy=model_dtype_policy,
        warnings=warnings,
    )

    return DeviceProfile(
        os_name=snap.os_name,
        arch=snap.arch,
        python_version=snap.python_version,
        cpu_cores=snap.cpu_cores,
        is_termux=snap.is_termux,
        requested_backend=requested,
        backend=selected,
        torch_device=torch_device,
        torch_installed=snap.torch_installed,
        torch_version=snap.torch_version,
        triton_enabled=triton_enabled,
        triton_version=snap.triton_version if triton_enabled else None,
        native_io_engine=native_io_engine,
        safetensors_available=snap.safetensors_installed,
        tokenizers_available=snap.tokenizers_installed,
        gpu_name=snap.gpu_name if selected in {"cuda", "rocm", "mps"} else None,
        gpu_count=snap.gpu_count if selected in {"cuda", "rocm", "mps"} else 0,
        total_ram_gb=snap.total_ram_gb,
        available_ram_gb=snap.available_ram_gb,
        effective_ram_gb=effective_ram_gb,
        total_vram_gb=snap.total_vram_gb if selected in {"cuda", "rocm", "mps"} else 0.0,
        free_vram_gb=snap.free_vram_gb if selected in {"cuda", "rocm", "mps"} else 0.0,
        effective_vram_gb=effective_vram_gb,
        double_buffer_slot_gb=slot_gb,
        recommended_dtype=recommended_dtype,
        can_compile_weights=selected in {"cuda", "rocm", "mps", "cpu"},
        warnings=tuple(warnings),
        cuda_compute_capability=(
            snap.cuda_compute_capability if selected == "cuda" else None
        ),
    )


def probe_device(
    config: AvishkarConfig | None = None,
    strict: bool = False,
    environ: Mapping[str, str] | None = None,
) -> DeviceProfile:
    """Collect live host hardware details and return a resolved DeviceProfile."""
    snapshot = collect_raw_hardware_snapshot(environ=environ)
    return resolve_device_profile(snapshot, config=config, strict=strict)
