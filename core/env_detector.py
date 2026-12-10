"""Runtime host environment & dual-interface detector for Avishkar-Core v3.

Distinguishes interactive local/VPS/Codespaces/Termux terminals from notebook
and headless cloud runtimes (Google Colab, Kaggle, non-TTY jobs) to route
control cleanly between the Local CLI and the Admin-Locked Telegram Terminal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
from typing import Any, Collection, Mapping

from config.env_loader import AvishkarConfig

HEADLESS_HOST_TYPES = frozenset({"colab", "kaggle", "notebook_headless", "headless_cloud"})


@dataclass(frozen=True)
class EnvironmentProfile:
    """Detected execution environment and resolved UI interface routing."""

    host_type: str
    is_colab: bool
    is_kaggle: bool
    is_termux: bool
    is_codespaces: bool
    is_container: bool
    is_ssh: bool
    is_interactive_tty: bool
    is_headless: bool
    force_interface: str
    recommended_interface: str
    selected_interface: str
    interface_ready: bool
    reason: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_type": self.host_type,
            "is_colab": self.is_colab,
            "is_kaggle": self.is_kaggle,
            "is_termux": self.is_termux,
            "is_codespaces": self.is_codespaces,
            "is_container": self.is_container,
            "is_ssh": self.is_ssh,
            "is_interactive_tty": self.is_interactive_tty,
            "is_headless": self.is_headless,
            "force_interface": self.force_interface,
            "recommended_interface": self.recommended_interface,
            "selected_interface": self.selected_interface,
            "interface_ready": self.interface_ready,
            "reason": self.reason,
            "warnings": list(self.warnings),
        }

    def summary_line(self) -> str:
        status = "READY" if self.interface_ready else "NEEDS_CONFIG"
        return (
            f"Host={self.host_type} | TTY={self.is_interactive_tty} | "
            f"Interface={self.selected_interface} ({status}) | Reason={self.reason}"
        )


def _live_tty_check() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


def _detect_container(environ: Mapping[str, str], dockerenv_exists: bool) -> bool:
    if dockerenv_exists:
        return True
    container_hints = (
        "KUBERNETES_SERVICE_HOST",
        "CONTAINER",
        "CODESPACES",
        "GITPOD_WORKSPACE_ID",
        "RUNPOD_POD_ID",
        "VAST_CONTAINERLABEL",
    )
    return any(bool(environ.get(key)) for key in container_hints)


def detect_environment(
    config: AvishkarConfig | None = None,
    environ: Mapping[str, str] | None = None,
    loaded_modules: Collection[str] | None = None,
    is_tty: bool | None = None,
    dockerenv_exists: bool | None = None,
) -> EnvironmentProfile:
    """Inspect host signals and select CLI vs Telegram control interface."""
    env_map = os.environ if environ is None else environ
    modules = sys.modules.keys() if loaded_modules is None else loaded_modules
    tty_active = _live_tty_check() if is_tty is None else bool(is_tty)
    in_docker = Path("/.dockerenv").exists() if dockerenv_exists is None else bool(dockerenv_exists)

    is_colab = (
        "google.colab" in modules
        or bool(env_map.get("COLAB_RELEASE_TAG"))
        or bool(env_map.get("COLAB_GPU"))
        or bool(env_map.get("COLAB_TPU_ADDR"))
    )
    is_kaggle = (
        bool(env_map.get("KAGGLE_KERNEL_RUN_TYPE"))
        or bool(env_map.get("KAGGLE_URL_BASE"))
        or bool(env_map.get("KAGGLE_DATA_PROXY_TOKEN"))
    )
    is_termux = bool(env_map.get("TERMUX_VERSION")) or ("com.termux" in env_map.get("PREFIX", ""))
    is_codespaces = bool(env_map.get("CODESPACES"))
    is_ssh = bool(env_map.get("SSH_CONNECTION") or env_map.get("SSH_TTY"))
    is_container = _detect_container(env_map, in_docker)
    is_notebook = bool(env_map.get("JPY_PARENT_PID") or env_map.get("DATABRICKS_RUNTIME_VERSION"))

    if is_colab:
        host_type = "colab"
    elif is_kaggle:
        host_type = "kaggle"
    elif is_termux:
        host_type = "termux"
    elif is_codespaces:
        host_type = "codespaces"
    elif is_notebook and not tty_active:
        host_type = "notebook_headless"
    elif not tty_active:
        host_type = "headless_cloud" if is_container else "headless_local"
    elif is_ssh:
        host_type = "vps_ssh"
    else:
        host_type = "local_pc"

    # Colab and Kaggle never get a standard interactive CLI even if a pseudo-TTY exists.
    is_headless = host_type in HEADLESS_HOST_TYPES or not tty_active
    recommended = "telegram" if (is_colab or is_kaggle or is_headless) else "cli"

    force_interface = config.force_interface if config is not None else "auto"
    has_telegram = config.has_telegram_config if config is not None else False
    warnings: list[str] = []

    if force_interface == "cli":
        selected = "cli"
        if is_colab or is_kaggle or not tty_active:
            warnings.append(
                f"FORCE_INTERFACE=cli set on '{host_type}' (non-interactive); prompts may block."
            )
            interface_ready = tty_active
            reason = f"Forced CLI on {host_type}"
        else:
            interface_ready = True
            reason = f"Forced CLI on interactive {host_type}"
    elif force_interface == "telegram":
        selected = "telegram"
        interface_ready = has_telegram
        if not has_telegram:
            warnings.append(
                "Telegram interface selected, but TELEGRAM_BOT_TOKEN or TELEGRAM_ADMIN_ID is unset."
            )
            reason = "Forced Telegram (missing credentials)"
        else:
            reason = f"Forced Admin-Locked Telegram on {host_type}"
    else:
        selected = recommended
        if selected == "telegram":
            interface_ready = has_telegram
            if not has_telegram:
                warnings.append(
                    f"Headless/notebook host '{host_type}' requires Telegram terminal; set TELEGRAM_BOT_TOKEN and TELEGRAM_ADMIN_ID in .env."
                )
                reason = f"Auto-selected Telegram for {host_type} (credentials required)"
            else:
                reason = f"Auto-selected Admin-Locked Telegram for {host_type}"
        else:
            interface_ready = True
            reason = f"Auto-selected local CLI for interactive {host_type}"

    return EnvironmentProfile(
        host_type=host_type,
        is_colab=is_colab,
        is_kaggle=is_kaggle,
        is_termux=is_termux,
        is_codespaces=is_codespaces,
        is_container=is_container,
        is_ssh=is_ssh,
        is_interactive_tty=tty_active,
        is_headless=is_headless,
        force_interface=force_interface,
        recommended_interface=recommended,
        selected_interface=selected,
        interface_ready=interface_ready,
        reason=reason,
        warnings=tuple(warnings),
    )
