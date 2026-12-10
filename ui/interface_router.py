"""Environment-aware Dual Interface Router (Local CLI vs Telegram Terminal).

Inspects `EnvironmentProfile` and `AvishkarConfig` to instantiate and run the
right interactive control interface without ever blocking on stdin inside
Google Colab, Kaggle Notebooks, or headless cloud containers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, TextIO

from ui.cli_terminal import CLITerminal, ProgressEvent, TerminalHooks
from ui.telegram_terminal import TelegramAuthError, TelegramTerminal


class InterfaceRouterError(RuntimeError):
    """Raised when the required control interface cannot be launched safely."""


@dataclass(frozen=True)
class InterfaceLaunchPlan:
    """Auditable routing decision produced before instantiating a terminal."""

    selected_interface: str  # "cli" | "telegram"
    host_type: str
    is_headless: bool
    interface_ready: bool
    reason: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_interface": self.selected_interface,
            "host_type": self.host_type,
            "is_headless": self.is_headless,
            "interface_ready": self.interface_ready,
            "reason": self.reason,
            "warnings": list(self.warnings),
        }

    def summary_line(self) -> str:
        ready_tag = "READY" if self.interface_ready else "BLOCKED"
        return (
            f"InterfaceRouter -> {self.selected_interface.upper()} ({ready_tag}) | "
            f"Host={self.host_type} | Reason={self.reason}"
        )


class InterfaceRouter:
    """Unified controller selecting and operating either CLITerminal or TelegramTerminal."""

    def __init__(
        self,
        hooks: TerminalHooks,
        cli_input: TextIO | None = None,
        cli_output: TextIO | None = None,
        prefer_rich: bool = True,
        telegram_sender: Callable[[int, str], None] | None = None,
    ) -> None:
        self.hooks = hooks
        self.cli_input = cli_input
        self.cli_output = cli_output
        self.prefer_rich = prefer_rich
        self.telegram_sender = telegram_sender
        self._terminal: CLITerminal | TelegramTerminal | None = None

    def plan(self) -> InterfaceLaunchPlan:
        """Compute the launch plan from EnvironmentProfile without side effects."""
        env = self.hooks.env_profile
        selected = env.selected_interface
        warnings = list(env.warnings)
        ready = env.interface_ready
        reason = env.reason

        # Hard safety guard: never allow interactive CLI on Colab/Kaggle notebooks
        if selected == "cli" and (env.is_colab or env.is_kaggle):
            selected = "telegram"
            ready = self.hooks.config.has_telegram_config
            warnings.append(
                f"Local CLI is disabled on '{env.host_type}'; redirected to Admin-Locked Telegram Terminal."
            )
            reason = f"Notebook safety redirect to Telegram on {env.host_type}"

        return InterfaceLaunchPlan(
            selected_interface=selected,
            host_type=env.host_type,
            is_headless=env.is_headless,
            interface_ready=ready,
            reason=reason,
            warnings=tuple(warnings),
        )

    def build_terminal(self) -> CLITerminal | TelegramTerminal:
        """Instantiate the selected terminal or raise InterfaceRouterError if unconfigured."""
        if self._terminal is not None:
            return self._terminal

        launch_plan = self.plan()
        if launch_plan.selected_interface == "telegram":
            if not launch_plan.interface_ready:
                raise InterfaceRouterError(
                    f"Headless/notebook host '{launch_plan.host_type}' requires Telegram Terminal, "
                    "but TELEGRAM_BOT_TOKEN or TELEGRAM_ADMIN_ID is unset in .env."
                )
            try:
                self._terminal = TelegramTerminal(
                    hooks=self.hooks,
                    sender_fn=self.telegram_sender,
                )
            except TelegramAuthError as exc:
                raise InterfaceRouterError(str(exc)) from exc
            return self._terminal

        if not launch_plan.interface_ready and self.cli_input is None:
            raise InterfaceRouterError(
                f"Local CLI selected on non-interactive host '{launch_plan.host_type}' without input stream."
            )

        self._terminal = CLITerminal(
            hooks=self.hooks,
            input_stream=self.cli_input,
            output_stream=self.cli_output,
            prefer_rich=self.prefer_rich,
        )
        return self._terminal

    def push_progress(
        self,
        stage: str,
        current: int,
        total: int,
        detail: str,
    ) -> ProgressEvent:
        """Push a progress update to whichever terminal is active (or record in hooks)."""
        if self._terminal is not None:
            return self._terminal.push_progress(stage, current, total, detail)
        return self.hooks.record_progress(stage, current, total, detail)

    def launch(
        self,
        max_cli_turns: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Build and start the resolved interface (or return readiness payload in dry_run)."""
        launch_plan = self.plan()
        terminal = self.build_terminal()

        if dry_run:
            return {
                "launched": False,
                "dry_run": True,
                "interface": launch_plan.selected_interface,
                "terminal_type": terminal.__class__.__name__,
                "plan": launch_plan.to_dict(),
            }

        if isinstance(terminal, CLITerminal):
            turns = terminal.run_interactive(max_turns=max_cli_turns)
            return {
                "launched": True,
                "interface": "cli",
                "terminal_type": "CLITerminal",
                "turns_executed": turns,
                "plan": launch_plan.to_dict(),
            }

        terminal.run_live()
        return {
            "launched": True,
            "interface": "telegram",
            "terminal_type": "TelegramTerminal",
            "stats": terminal.stats.to_dict(),
            "plan": launch_plan.to_dict(),
        }
