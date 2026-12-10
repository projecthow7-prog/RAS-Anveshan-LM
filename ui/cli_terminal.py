"""Rich Local CLI Terminal & Shared Control Hooks for Avishkar-Core v3.

Used on interactive local PC, VPS SSH, Codespaces TTY, and Termux terminals.
Uses `rich` lazily when installed and degrades cleanly to pure-Python stdout
formatting without external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import sys
from typing import Any, Callable, TextIO

from compiler.stage_pipeline import TwoStageCompilationReport
from compiler.verification_gate import VerificationReport
from config.env_loader import AvishkarConfig
from core.device_probe import DeviceProfile
from core.env_detector import EnvironmentProfile
from scanner.model_scanner import ModelProfile
from scanner.profile_reporter import render_profile_text


@dataclass
class ProgressEvent:
    """Single progress milestone recorded during fetch, scan, compile, or upload."""

    stage: str
    current: int
    total: int
    detail: str
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def format_line(self) -> str:
        pct = (100.0 * self.current / self.total) if self.total > 0 else 0.0
        return f"[{self.stage}] {self.current}/{self.total} ({pct:5.1f}%) - {self.detail}"


@dataclass
class TerminalHooks:
    """Runtime callbacks shared by both Local CLI and Admin-Locked Telegram Terminal."""

    config: AvishkarConfig
    device_profile: DeviceProfile
    env_profile: EnvironmentProfile
    model_profile: ModelProfile | None = None
    compile_report: TwoStageCompilationReport | None = None
    verification_report: VerificationReport | None = None
    test_prompt_fn: Callable[[str], str] | None = None
    verify_fn: Callable[[], VerificationReport] | None = None
    rollback_fn: Callable[[], int] | None = None
    upload_fn: Callable[[], dict[str, Any]] | None = None
    progress_log: list[ProgressEvent] = field(default_factory=list)
    upload_approved: bool = False
    upload_result: dict[str, Any] | None = None

    def record_progress(self, stage: str, current: int, total: int, detail: str) -> ProgressEvent:
        event = ProgressEvent(stage=stage, current=current, total=total, detail=detail)
        self.progress_log.append(event)
        return event

    def latest_progress_line(self) -> str:
        if not self.progress_log:
            return "No progress events recorded yet."
        return self.progress_log[-1].format_line()

    def build_status_dict(self) -> dict[str, Any]:
        safe_cfg = self.config.to_safe_dict()
        verify_ok = bool(
            self.verification_report is not None and self.verification_report.upload_allowed
        )
        modified_count = (
            len(self.compile_report.all_modified_tensors)
            if self.compile_report is not None
            else 0
        )
        return {
            "model": safe_cfg["base_model_id"],
            "output_repo": safe_cfg["hf_output_repo"],
            "backend": self.device_profile.backend,
            "device": self.device_profile.torch_device or "control",
            "host": self.env_profile.host_type,
            "interface": self.env_profile.selected_interface,
            "profile_scanned": self.model_profile is not None,
            "is_thinking_model": (
                self.model_profile.thinking.is_thinking_model
                if self.model_profile is not None
                else None
            ),
            "modified_tensors": modified_count,
            "verification_passed": verify_ok,
            "upload_approved": self.upload_approved,
            "upload_completed": self.upload_result is not None,
            "latest_progress": self.latest_progress_line(),
        }


def execute_terminal_command(
    raw_command: str,
    hooks: TerminalHooks,
    compact_profile: bool = False,
) -> tuple[str, bool]:
    """Dispatch a single user command uniformly across CLI and Telegram.

    Returns:
        (reply_text, should_exit)
    """
    cleaned = raw_command.strip()
    if not cleaned:
        return "", False

    # Normalize optional leading slash so CLI and Telegram share identical commands
    if cleaned.startswith("/"):
        cleaned = cleaned[1:].strip()

    parts = cleaned.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"help", "start", "?"}:
        return (
            "\n".join(
                [
                    "Avishkar-Core v3 Terminal Commands:",
                    "  status          - Show hardware, environment, compile & gate status",
                    "  profile         - Show scanned ModelProfile report",
                    "  progress        - Show recent pipeline progress milestones",
                    "  test <prompt>   - Run live streaming inference test against compiled weights",
                    "  verify          - Run or inspect Anti-Parrot Multi-Hop Verification Gate",
                    "  rollback        - Revert compiled overlay weights back to base shards",
                    "  approve_upload  - Approve & execute verified HF upload (requires Gate PASS)",
                    "  exit / quit     - Close interactive session",
                ]
            ),
            False,
        )

    if cmd in {"exit", "quit", "stop"}:
        return "Closing Avishkar-Core v3 interactive session.", True

    if cmd == "status":
        st = hooks.build_status_dict()
        lines = [
            "=== Avishkar-Core v3 Status ===",
            f"Model           : {st['model']}",
            f"Output Repo     : {st['output_repo']}",
            f"Compute         : {hooks.device_profile.summary_line()}",
            f"Environment     : {hooks.env_profile.summary_line()}",
            f"Model Profile   : {'SCANNED' if st['profile_scanned'] else 'NOT_SCANNED'} "
            f"(thinking={st['is_thinking_model']})",
            f"Modified Weights: {st['modified_tensors']} tensors",
            f"Verify Gate     : {'PASS (upload allowed)' if st['verification_passed'] else 'NOT PASSED / BLOCKED'}",
            f"Upload State    : {'COMPLETED' if st['upload_completed'] else ('APPROVED' if st['upload_approved'] else 'PENDING')}",
            f"Latest Progress : {st['latest_progress']}",
        ]
        return "\n".join(lines), False

    if cmd == "profile":
        if hooks.model_profile is None:
            return "Model profile is not available yet. Run the Universal Model Scanner first.", False
        if compact_profile:
            from scanner.profile_reporter import render_profile_telegram

            return render_profile_telegram(hooks.model_profile), False
        return render_profile_text(hooks.model_profile), False

    if cmd == "progress":
        if not hooks.progress_log:
            return "No progress milestones recorded yet.", False
        recent = hooks.progress_log[-10:]
        return "\n".join(ev.format_line() for ev in recent), False

    if cmd == "test":
        if not arg:
            return "Usage: test <your prompt>", False
        if hooks.test_prompt_fn is None:
            return "Live inference test callback is not attached in this session.", False
        try:
            response = hooks.test_prompt_fn(arg)
        except Exception as exc:
            return f"Live test failed: {exc}", False
        return f"[Model Response]\n{response}", False

    if cmd == "verify":
        if hooks.verify_fn is not None:
            try:
                hooks.verification_report = hooks.verify_fn()
            except Exception as exc:
                return f"Verification gate error: {exc}", False
        if hooks.verification_report is None:
            return "No verification report available yet.", False
        rep = hooks.verification_report
        lines = [rep.summary_line()]
        if rep.failure_reasons:
            lines.append("Failures:")
            for reason in rep.failure_reasons:
                lines.append(f"  - {reason}")
        return "\n".join(lines), False

    if cmd == "rollback":
        if hooks.rollback_fn is None:
            return "Rollback handler is not attached in this session.", False
        try:
            reverted = int(hooks.rollback_fn())
        except Exception as exc:
            return f"Rollback failed: {exc}", False
        hooks.upload_approved = False
        hooks.verification_report = None
        hooks.record_progress("rollback", reverted, max(1, reverted), "Overlay rolled back to base shards.")
        return f"Rollback complete: reverted {reverted} modified tensor(s) to base weights.", False

    if cmd == "approve_upload":
        if hooks.verification_report is None or not hooks.verification_report.upload_allowed:
            return (
                "UPLOAD BLOCKED: Anti-Parrot Verification Gate must PASS before upload is allowed. "
                "Run 'verify' first.",
                False,
            )
        hooks.upload_approved = True
        if hooks.upload_fn is None:
            hooks.record_progress("upload", 1, 1, "Upload approved (manual/dry-run mode).")
            return "Upload APPROVED (no upload callback attached; ready for exporter).", False
        try:
            result = hooks.upload_fn()
            hooks.upload_result = result
        except Exception as exc:
            hooks.upload_approved = False
            return f"Upload failed: {exc}", False
        hooks.record_progress("upload", 1, 1, "Verified sharded upload completed.")
        repo = result.get("repo_id", hooks.config.hf_output_repo or "<local>")
        url = result.get("url", result.get("export_dir", ""))
        return f"Upload COMPLETE -> repo={repo} | target={url}", False

    return f"Unknown command: '{cmd}'. Type 'help' for available commands.", False


class CLITerminal:
    """Interactive Local CLI controller using Rich when available, else plain text."""

    def __init__(
        self,
        hooks: TerminalHooks,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
        prefer_rich: bool = True,
    ) -> None:
        self.hooks = hooks
        self.input_stream = sys.stdin if input_stream is None else input_stream
        self.output_stream = sys.stdout if output_stream is None else output_stream
        self.prefer_rich = prefer_rich
        self._rich_console: Any = None
        if prefer_rich:
            try:
                from rich.console import Console  # type: ignore[import-not-found]

                self._rich_console = Console(file=self.output_stream, force_terminal=False)
            except Exception:
                self._rich_console = None

    def emit(self, text: str, title: str | None = None) -> None:
        if not text:
            return
        if self._rich_console is not None and title:
            try:
                from rich.panel import Panel  # type: ignore[import-not-found]

                self._rich_console.print(Panel(text, title=title, expand=False))
                return
            except Exception:
                pass
        if title:
            self.output_stream.write(f"\n--- {title} ---\n{text}\n")
        else:
            self.output_stream.write(f"{text}\n")
        self.output_stream.flush()

    def push_progress(self, stage: str, current: int, total: int, detail: str) -> ProgressEvent:
        event = self.hooks.record_progress(stage, current, total, detail)
        self.emit(event.format_line())
        return event

    def render_banner(self) -> None:
        banner = "\n".join(
            [
                f"Device : {self.hooks.device_profile.summary_line()}",
                f"Env    : {self.hooks.env_profile.summary_line()}",
                "Type 'help' for commands, 'test <prompt>' to test live, or 'exit' to quit.",
            ]
        )
        self.emit(banner, title="Avishkar-Core v3 — Local CLI Terminal")

    def handle_command(self, raw_command: str) -> tuple[str, bool]:
        reply, should_exit = execute_terminal_command(
            raw_command=raw_command,
            hooks=self.hooks,
            compact_profile=False,
        )
        if reply:
            self.emit(reply)
        return reply, should_exit

    def run_interactive(self, max_turns: int | None = None) -> int:
        """Run the interactive REPL loop until exit/EOF (or max_turns in tests)."""
        self.render_banner()
        turns = 0
        while True:
            if max_turns is not None and turns >= max_turns:
                break
            self.output_stream.write("avishkar> ")
            self.output_stream.flush()
            raw_line = self.input_stream.readline()
            if raw_line == "":
                self.emit("EOF received; closing Local CLI Terminal.")
                break
            turns += 1
            _, should_exit = self.handle_command(raw_line)
            if should_exit:
                break
        return turns
