"""Master .env configuration loader and validator for Avishkar-Core v3.2.

Uses python-dotenv when available and seamlessly falls back to a built-in
POSIX/.env parser so Termux, minimal VPS, and fresh Python environments run
without heavy upfront dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping

VALID_INTERFACES = frozenset({"auto", "cli", "telegram"})
VALID_BACKENDS = frozenset({"auto", "cuda", "rocm", "mps", "cpu", "control"})
VALID_NATIVE_ACCEL = frozenset({"auto", "rust", "python"})
VALID_TRITON_MODES = frozenset({"auto", "true", "false"})
VALID_MODEL_DTYPES = frozenset({"auto", "bf16", "fp16", "fp32"})
DEFAULT_PROTECTED_LANGUAGES: tuple[str, ...] = ("hi", "en", "hinglish", "code")

_LANG_TOKEN_RE = re.compile(r"^[a-z0-9_+-]+$")


class ConfigValidationError(ValueError):
    """Raised when one or more configuration entries fail validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        message = "Configuration validation failed:\n- " + "\n- ".join(errors)
        super().__init__(message)


def _strip_inline_comment(raw: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(raw):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or raw[idx - 1].isspace():
                return raw[:idx].rstrip()
    return raw.strip()


def _unescape_double_quoted(val: str) -> str:
    replacements = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        '"': '"',
        "\\": "\\",
    }
    out: list[str] = []
    idx = 0
    length = len(val)
    while idx < length:
        ch = val[idx]
        if ch == "\\" and idx + 1 < length and val[idx + 1] in replacements:
            out.append(replacements[val[idx + 1]])
            idx += 2
        else:
            out.append(ch)
            idx += 1
    return "".join(out)


def parse_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse a .env file into a key-value dict using dotenv or built-in fallback."""
    if not env_path.exists():
        return {}

    try:
        from dotenv import dotenv_values  # type: ignore[import-not-found]

        loaded = dotenv_values(env_path)
        return {str(k): ("" if v is None else str(v)) for k, v in loaded.items() if k}
    except ImportError:
        pass

    parsed: dict[str, str] = {}
    text = env_path.read_text(encoding="utf-8")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and len(line) > 7:
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = _unescape_double_quoted(value[1:-1])
        elif len(value) >= 2 and value[0] == "'" and value[-1] == "'":
            value = value[1:-1]
        else:
            value = _strip_inline_comment(value)
        parsed[key] = value
    return parsed


def _parse_bool(name: str, raw: str, default: bool, errors: list[str]) -> bool:
    cleaned = raw.strip().lower()
    if cleaned == "":
        return default
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    errors.append(f"{name} must be a boolean (true/false), got {raw!r}")
    return default


def _parse_float(
    name: str,
    raw: str,
    default: float,
    min_value: float,
    strict_min: bool,
    errors: list[str],
    max_value: float | None = None,
) -> float:
    cleaned = raw.strip()
    if cleaned == "":
        return default
    try:
        value = float(cleaned)
    except ValueError:
        errors.append(f"{name} must be a numeric value, got {raw!r}")
        return default
    if not math.isfinite(value):
        errors.append(f"{name} must be a finite number, got {raw!r}")
        return default
    if strict_min and value <= min_value:
        errors.append(f"{name} must be > {min_value}, got {value}")
    elif not strict_min and value < min_value:
        errors.append(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        errors.append(f"{name} must be <= {max_value}, got {value}")
    return value


def _parse_int(
    name: str,
    raw: str,
    default: int,
    min_value: int,
    errors: list[str],
) -> int:
    cleaned = raw.strip()
    if cleaned == "":
        return default
    try:
        value = int(cleaned)
    except ValueError:
        errors.append(f"{name} must be an integer, got {raw!r}")
        return default
    if value < min_value:
        errors.append(f"{name} must be >= {min_value}, got {value}")
    return value


def _parse_optional_int(name: str, raw: str, errors: list[str]) -> int | None:
    cleaned = raw.strip()
    if cleaned == "":
        return None
    try:
        return int(cleaned)
    except ValueError:
        errors.append(f"{name} must be an integer, got {raw!r}")
        return None


def _parse_enum(
    name: str,
    raw: str,
    default: str,
    allowed: frozenset[str],
    errors: list[str],
) -> str:
    cleaned = raw.strip().lower() or default
    if cleaned not in allowed:
        choices = ", ".join(sorted(allowed))
        errors.append(f"{name} must be one of [{choices}], got {raw!r}")
        return default
    return cleaned


def _parse_protected_languages(
    name: str,
    raw: str,
    default: tuple[str, ...],
    errors: list[str],
) -> tuple[str, ...]:
    cleaned = raw.strip()
    if cleaned == "":
        return default

    parsed: list[str] = []
    seen: set[str] = set()
    for part in cleaned.split(","):
        tok = part.strip().lower()
        if not tok:
            continue
        if not _LANG_TOKEN_RE.match(tok):
            errors.append(f"{name} contains invalid language token {part!r}")
            continue
        if tok not in seen:
            seen.add(tok)
            parsed.append(tok)

    if not parsed:
        errors.append(f"{name} must list at least one protected language/group, got {raw!r}")
        return default
    return tuple(parsed)


def mask_secret(secret: str) -> str:
    """Return a non-reversible masked representation safe for logs and UI."""
    cleaned = secret.strip()
    if not cleaned:
        return "<unset>"
    if len(cleaned) <= 6:
        return "***"
    return f"{cleaned[:3]}***{cleaned[-3:]}"


@dataclass(frozen=True)
class AvishkarConfig:
    """Validated runtime configuration for Avishkar-Core v3.2."""

    hf_token: str
    base_model_id: str
    hf_pretrain_repo: str
    hf_finetune_repo: str
    hf_output_repo: str
    hf_output_private: bool
    telegram_bot_token: str
    telegram_admin_id: int | None
    max_vram_gb: float
    max_ram_gb: float
    shard_size_gb: float
    force_interface: str
    compute_backend: str
    native_accel: str
    enable_triton: str
    artifacts_dir: Path
    cache_dir: Path
    source_env_file: Path | None = None
    temp_storage_dir: str = "auto"
    enable_language_pruning: bool = True
    protected_languages: tuple[str, ...] = DEFAULT_PROTECTED_LANGUAGES
    other_language_retention: float = 0.01
    language_prune_max_ppl_ratio: float = 1.05
    thinking_max_new_tokens: int = 512
    thinking_repetition_penalty: float = 1.08
    model_dtype: str = "auto"
    grad_checkpoint_seq_len: int = 1024
    stage1_max_relative_delta: float = 0.15
    stage2_max_relative_delta: float = 0.08
    anchor_stage2_on_stage1: bool = True
    max_weight_drift_ratio: float = 0.18
    checkpoint_every_batches: int = 25
    auto_resume: bool = False
    checkpoint_dir: str = "auto"

    @property
    def has_pretrain_stage(self) -> bool:
        return bool(self.hf_pretrain_repo)

    @property
    def has_finetune_stage(self) -> bool:
        return bool(self.hf_finetune_repo)

    @property
    def has_telegram_config(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_admin_id is not None)

    def validate_for_stage(self, stage: str) -> None:
        """Enforce stage-specific required settings right before execution."""
        stage_key = stage.strip().lower()
        errors: list[str] = []

        if stage_key in {"fetch", "scan", "compile"} and not self.base_model_id:
            errors.append("BASE_MODEL_ID is required for model fetch/scan/compile.")
        if stage_key == "compile" and not self.hf_finetune_repo and not self.hf_pretrain_repo:
            errors.append(
                "At least one of HF_PRETRAIN_REPO or HF_FINETUNE_REPO is required for compilation."
            )
        if stage_key == "upload":
            if not self.hf_token:
                errors.append("HF_TOKEN is required to upload compiled weights.")
            if not self.hf_output_repo:
                errors.append("HF_OUTPUT_REPO is required to upload compiled weights.")
        if stage_key == "telegram":
            if not self.telegram_bot_token:
                errors.append("TELEGRAM_BOT_TOKEN is required to launch Telegram terminal.")
            if self.telegram_admin_id is None:
                errors.append("TELEGRAM_ADMIN_ID is required to lock Telegram terminal.")

        if errors:
            raise ConfigValidationError(errors)

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize config with secrets masked for terminal/Telegram display."""
        return {
            "hf_token": mask_secret(self.hf_token),
            "base_model_id": self.base_model_id or "<unset>",
            "hf_pretrain_repo": self.hf_pretrain_repo or "<auto-skip>",
            "hf_finetune_repo": self.hf_finetune_repo or "<unset>",
            "hf_output_repo": self.hf_output_repo or "<unset>",
            "hf_output_private": self.hf_output_private,
            "telegram_bot_token": mask_secret(self.telegram_bot_token),
            "telegram_admin_id": self.telegram_admin_id,
            "max_vram_gb": self.max_vram_gb,
            "max_ram_gb": self.max_ram_gb,
            "shard_size_gb": self.shard_size_gb,
            "force_interface": self.force_interface,
            "compute_backend": self.compute_backend,
            "native_accel": self.native_accel,
            "enable_triton": self.enable_triton,
            "artifacts_dir": str(self.artifacts_dir),
            "cache_dir": str(self.cache_dir),
            "temp_storage_dir": self.temp_storage_dir,
            "enable_language_pruning": self.enable_language_pruning,
            "protected_languages": list(self.protected_languages),
            "other_language_retention": self.other_language_retention,
            "language_prune_max_ppl_ratio": self.language_prune_max_ppl_ratio,
            "thinking_max_new_tokens": self.thinking_max_new_tokens,
            "thinking_repetition_penalty": self.thinking_repetition_penalty,
            "model_dtype": self.model_dtype,
            "grad_checkpoint_seq_len": self.grad_checkpoint_seq_len,
            "stage1_max_relative_delta": self.stage1_max_relative_delta,
            "stage2_max_relative_delta": self.stage2_max_relative_delta,
            "anchor_stage2_on_stage1": self.anchor_stage2_on_stage1,
            "max_weight_drift_ratio": self.max_weight_drift_ratio,
            "checkpoint_every_batches": self.checkpoint_every_batches,
            "auto_resume": self.auto_resume,
            "checkpoint_dir": self.checkpoint_dir,
            "has_pretrain_stage": self.has_pretrain_stage,
            "has_telegram_config": self.has_telegram_config,
            "source_env_file": str(self.source_env_file) if self.source_env_file else "<none>",
        }


def load_config(
    env_file: str | Path = ".env",
    environ: Mapping[str, str] | None = None,
    override_with_file: bool = False,
) -> AvishkarConfig:
    """Load and validate AvishkarConfig from .env and process environment.

    By default, live environment variables take precedence over values in the
    .env file. Set override_with_file=True when file values should win.
    """
    env_path = Path(env_file)
    file_values = parse_dotenv_file(env_path)
    runtime_env = dict(os.environ if environ is None else environ)

    merged: dict[str, str] = {}
    if override_with_file:
        merged.update(runtime_env)
        merged.update(file_values)
    else:
        merged.update(file_values)
        merged.update(runtime_env)

    def get_str(key: str, default: str = "") -> str:
        return merged.get(key, default).strip()

    errors: list[str] = []

    hf_output_private = _parse_bool("HF_OUTPUT_PRIVATE", get_str("HF_OUTPUT_PRIVATE"), True, errors)
    telegram_admin_id = _parse_optional_int("TELEGRAM_ADMIN_ID", get_str("TELEGRAM_ADMIN_ID"), errors)
    max_vram_gb = _parse_float("MAX_VRAM_GB", get_str("MAX_VRAM_GB"), 0.0, 0.0, False, errors)
    max_ram_gb = _parse_float("MAX_RAM_GB", get_str("MAX_RAM_GB"), 0.0, 0.0, False, errors)
    shard_size_gb = _parse_float("SHARD_SIZE_GB", get_str("SHARD_SIZE_GB"), 4.0, 0.0, True, errors)
    force_interface = _parse_enum(
        "FORCE_INTERFACE", get_str("FORCE_INTERFACE"), "auto", VALID_INTERFACES, errors
    )
    compute_backend = _parse_enum(
        "COMPUTE_BACKEND", get_str("COMPUTE_BACKEND"), "auto", VALID_BACKENDS, errors
    )
    native_accel = _parse_enum(
        "NATIVE_ACCEL", get_str("NATIVE_ACCEL"), "auto", VALID_NATIVE_ACCEL, errors
    )
    enable_triton = _parse_enum(
        "ENABLE_TRITON", get_str("ENABLE_TRITON"), "auto", VALID_TRITON_MODES, errors
    )

    artifacts_dir = Path(get_str("ARTIFACTS_DIR") or "artifacts")
    cache_dir = Path(get_str("CACHE_DIR") or ".cache/avishkar")
    temp_storage_dir = get_str("TEMP_STORAGE_DIR") or "auto"

    enable_language_pruning = _parse_bool(
        "ENABLE_LANGUAGE_PRUNING", get_str("ENABLE_LANGUAGE_PRUNING"), True, errors
    )
    protected_languages = _parse_protected_languages(
        "PROTECTED_LANGUAGES",
        get_str("PROTECTED_LANGUAGES"),
        DEFAULT_PROTECTED_LANGUAGES,
        errors,
    )
    other_language_retention = _parse_float(
        "OTHER_LANGUAGE_RETENTION",
        get_str("OTHER_LANGUAGE_RETENTION"),
        0.01,
        0.0,
        False,
        errors,
        max_value=1.0,
    )
    language_prune_max_ppl_ratio = _parse_float(
        "LANGUAGE_PRUNE_MAX_PPL_RATIO",
        get_str("LANGUAGE_PRUNE_MAX_PPL_RATIO"),
        1.05,
        1.0,
        False,
        errors,
    )
    thinking_max_new_tokens = _parse_int(
        "THINKING_MAX_NEW_TOKENS",
        get_str("THINKING_MAX_NEW_TOKENS"),
        512,
        1,
        errors,
    )
    thinking_repetition_penalty = _parse_float(
        "THINKING_REPETITION_PENALTY",
        get_str("THINKING_REPETITION_PENALTY"),
        1.08,
        1.0,
        False,
        errors,
        max_value=2.5,
    )
    model_dtype = _parse_enum(
        "MODEL_DTYPE", get_str("MODEL_DTYPE"), "auto", VALID_MODEL_DTYPES, errors
    )
    grad_checkpoint_seq_len = _parse_int(
        "GRAD_CHECKPOINT_SEQ_LEN",
        get_str("GRAD_CHECKPOINT_SEQ_LEN"),
        1024,
        0,
        errors,
    )
    stage1_max_relative_delta = _parse_float(
        "STAGE1_MAX_RELATIVE_DELTA",
        get_str("STAGE1_MAX_RELATIVE_DELTA"),
        0.15,
        0.0,
        True,
        errors,
        max_value=1.0,
    )
    stage2_max_relative_delta = _parse_float(
        "STAGE2_MAX_RELATIVE_DELTA",
        get_str("STAGE2_MAX_RELATIVE_DELTA"),
        0.08,
        0.0,
        True,
        errors,
        max_value=1.0,
    )
    anchor_stage2_on_stage1 = _parse_bool(
        "ANCHOR_STAGE2_ON_STAGE1",
        get_str("ANCHOR_STAGE2_ON_STAGE1"),
        True,
        errors,
    )
    max_weight_drift_ratio = _parse_float(
        "MAX_WEIGHT_DRIFT_RATIO",
        get_str("MAX_WEIGHT_DRIFT_RATIO"),
        0.18,
        0.0,
        True,
        errors,
        max_value=1.0,
    )
    checkpoint_every_batches = _parse_int(
        "CHECKPOINT_EVERY_BATCHES",
        get_str("CHECKPOINT_EVERY_BATCHES"),
        25,
        0,
        errors,
    )
    auto_resume = _parse_bool(
        "AUTO_RESUME",
        get_str("AUTO_RESUME"),
        False,
        errors,
    )
    checkpoint_dir = get_str("CHECKPOINT_DIR") or "auto"

    if errors:
        raise ConfigValidationError(errors)

    return AvishkarConfig(
        hf_token=get_str("HF_TOKEN"),
        base_model_id=get_str("BASE_MODEL_ID"),
        hf_pretrain_repo=get_str("HF_PRETRAIN_REPO"),
        hf_finetune_repo=get_str("HF_FINETUNE_REPO"),
        hf_output_repo=get_str("HF_OUTPUT_REPO"),
        hf_output_private=hf_output_private,
        telegram_bot_token=get_str("TELEGRAM_BOT_TOKEN"),
        telegram_admin_id=telegram_admin_id,
        max_vram_gb=max_vram_gb,
        max_ram_gb=max_ram_gb,
        shard_size_gb=shard_size_gb,
        force_interface=force_interface,
        compute_backend=compute_backend,
        native_accel=native_accel,
        enable_triton=enable_triton,
        artifacts_dir=artifacts_dir,
        cache_dir=cache_dir,
        source_env_file=env_path if env_path.exists() else None,
        temp_storage_dir=temp_storage_dir,
        enable_language_pruning=enable_language_pruning,
        protected_languages=protected_languages,
        other_language_retention=other_language_retention,
        language_prune_max_ppl_ratio=language_prune_max_ppl_ratio,
        thinking_max_new_tokens=thinking_max_new_tokens,
        thinking_repetition_penalty=thinking_repetition_penalty,
        model_dtype=model_dtype,
        grad_checkpoint_seq_len=grad_checkpoint_seq_len,
        stage1_max_relative_delta=stage1_max_relative_delta,
        stage2_max_relative_delta=stage2_max_relative_delta,
        anchor_stage2_on_stage1=anchor_stage2_on_stage1,
        max_weight_drift_ratio=max_weight_drift_ratio,
        checkpoint_every_batches=checkpoint_every_batches,
        auto_resume=auto_resume,
        checkpoint_dir=checkpoint_dir,
    )
