"""Admin-Locked Telegram Bot Chat Terminal for Avishkar-Core v3.

Designed for Google Colab, Kaggle Notebooks, and headless cloud hosts where
interactive local TTY access is unavailable. Strictly locked to
`TELEGRAM_ADMIN_ID`: every message from any other user ID is rejected without
executing commands or leaking secrets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from config.env_loader import ConfigValidationError, mask_secret
from ui.cli_terminal import ProgressEvent, TerminalHooks, execute_terminal_command

TELEGRAM_API_BASE = "https://api.telegram.org"
MAX_TELEGRAM_MESSAGE_CHARS = 3900


class TelegramAuthError(PermissionError):
    """Raised when Telegram terminal credentials are missing or invalid."""


@dataclass
class TelegramIncomingMessage:
    """Normalized Telegram message envelope for polling and offline tests."""

    update_id: int
    user_id: int
    chat_id: int
    text: str
    username: str | None = None


@dataclass
class TelegramDispatchResult:
    """Auditable outcome of processing one incoming Telegram message."""

    update_id: int
    user_id: int
    chat_id: int
    authorized: bool
    reply_text: str
    should_stop: bool = False


@dataclass
class TelegramTerminalStats:
    """Security and messaging telemetry for the Telegram terminal."""

    authorized_commands: int = 0
    unauthorized_attempts: int = 0
    messages_sent: int = 0
    last_unauthorized_user_id: int | None = None
    transport_backend: str = "uninitialized"
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "authorized_commands": self.authorized_commands,
            "unauthorized_attempts": self.unauthorized_attempts,
            "messages_sent": self.messages_sent,
            "last_unauthorized_user_id": self.last_unauthorized_user_id,
            "transport_backend": self.transport_backend,
            "errors": list(self.errors),
        }


def split_telegram_chunks(text: str, max_chars: int = MAX_TELEGRAM_MESSAGE_CHARS) -> list[str]:
    """Split long reports cleanly under Telegram's 4096-character message ceiling."""
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, max_chars)
        if split_at <= 0:
            split_at = max_chars
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip("\n")
    return chunks


class TelegramTerminal:
    """TELEGRAM_ADMIN_ID-locked remote chat terminal for headless cloud hosts."""

    def __init__(
        self,
        hooks: TerminalHooks,
        sender_fn: Callable[[int, str], None] | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.hooks = hooks
        self._bot_token = hooks.config.telegram_bot_token.strip()
        self.admin_id = hooks.config.telegram_admin_id
        self.timeout_sec = float(timeout_sec)
        self._sender_fn = sender_fn
        self.stats = TelegramTerminalStats()

        if not self._bot_token or self.admin_id is None:
            raise TelegramAuthError(
                "TelegramTerminal requires both TELEGRAM_BOT_TOKEN and TELEGRAM_ADMIN_ID in .env."
            )

        self.stats.transport_backend = (
            "injected_sender" if sender_fn is not None else self._detect_transport()
        )

    @staticmethod
    def _detect_transport() -> str:
        try:
            import telegram  # type: ignore[import-not-found]

            _ = telegram
            return "python_telegram_bot"
        except ImportError:
            return "stdlib_https"

    def is_authorized(self, user_id: int | None) -> bool:
        """Strict integer check against TELEGRAM_ADMIN_ID."""
        if user_id is None or self.admin_id is None:
            return False
        try:
            return int(user_id) == int(self.admin_id)
        except (TypeError, ValueError):
            return False

    def build_online_notification(self) -> str:
        """Build automatic completion & ready notification pushed to TELEGRAM_ADMIN_ID."""
        lines = [
            "Avishkar-Core v3 — Compilation Complete & Admin Terminal ONLINE",
            f"Model   : {self.hooks.config.base_model_id}",
            f"Host    : {self.hooks.env_profile.host_type} | Backend: {self.hooks.device_profile.backend}",
        ]
        if self.hooks.compile_report is not None:
            cr = self.hooks.compile_report
            lines.append(
                f"Compile : {len(set(cr.all_modified_tensors))} tensor(s) modified | "
                f"Stage1={'SKIP' if cr.stage1.skipped else 'OK'} | "
                f"Stage2={'SKIP' if cr.stage2.skipped else 'OK'}"
            )
        if self.hooks.verification_report is not None:
            vr = self.hooks.verification_report
            loc = vr.locality_audit
            lines.append(vr.summary_line())
            lines.append(
                f"PPL     : {loc.base_perplexity:.3f} -> {loc.compiled_perplexity:.3f} "
                f"({loc.perplexity_delta_ratio:+.2%})"
            )
        lines.append("Commands: /status | /test <prompt> | /verify | /approve_upload | /rollback | /exit")
        return "\n".join(lines)

    def _sanitize_error(self, exc: Exception) -> str:
        msg = str(exc)
        if self._bot_token and self._bot_token in msg:
            msg = msg.replace(self._bot_token, mask_secret(self._bot_token))
        return msg or exc.__class__.__name__

    def _api_call_urllib(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{TELEGRAM_API_BASE}/bot{self._bot_token}/{method}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "Avishkar-Core/3.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or not parsed.get("ok"):
                raise RuntimeError(f"Telegram API '{method}' returned non-ok response.")
            return parsed
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
            safe_err = self._sanitize_error(exc)
            self.stats.errors.append(safe_err)
            raise RuntimeError(safe_err) from None

    def send_text(self, chat_id: int, text: str) -> int:
        """Send chunked text safely to `chat_id`; returns number of messages sent."""
        chunks = split_telegram_chunks(text)
        sent = 0
        for chunk in chunks:
            if self._sender_fn is not None:
                self._sender_fn(int(chat_id), chunk)
            else:
                self._api_call_urllib("sendMessage", {"chat_id": int(chat_id), "text": chunk})
            self.stats.messages_sent += 1
            sent += 1
        return sent

    def push_progress(self, stage: str, current: int, total: int, detail: str) -> ProgressEvent:
        """Record progress and push live notification directly to TELEGRAM_ADMIN_ID."""
        event = self.hooks.record_progress(stage, current, total, detail)
        if self.admin_id is not None:
            self.send_text(self.admin_id, event.format_line())
        return event

    def handle_message(self, msg: TelegramIncomingMessage) -> TelegramDispatchResult:
        """Authorize and dispatch one incoming Telegram message."""
        if not self.is_authorized(msg.user_id):
            self.stats.unauthorized_attempts += 1
            self.stats.last_unauthorized_user_id = msg.user_id
            print(
                f"[TelegramAuth] Denied user_id={msg.user_id} (chat_id={msg.chat_id}); "
                f"expected TELEGRAM_ADMIN_ID={self.admin_id}",
                flush=True,
            )
            denial = "Access denied: this Avishkar-Core v3 terminal is locked to its configured admin."
            self.send_text(msg.chat_id, denial)
            return TelegramDispatchResult(
                update_id=msg.update_id,
                user_id=msg.user_id,
                chat_id=msg.chat_id,
                authorized=False,
                reply_text=denial,
                should_stop=False,
            )

        self.stats.authorized_commands += 1
        reply, should_stop = execute_terminal_command(
            raw_command=msg.text,
            hooks=self.hooks,
            compact_profile=True,
        )
        if not reply:
            reply = "Empty command ignored. Send /help for available commands."
        self.send_text(msg.chat_id, reply)
        return TelegramDispatchResult(
            update_id=msg.update_id,
            user_id=msg.user_id,
            chat_id=msg.chat_id,
            authorized=True,
            reply_text=reply,
            should_stop=should_stop,
        )

    def handle_raw_update(self, update: dict[str, Any]) -> TelegramDispatchResult | None:
        """Parse a raw Telegram Bot API update dict and dispatch it safely."""
        message = update.get("message") or update.get("edited_message")
        if not isinstance(message, dict):
            return None
        text = message.get("text")
        if not isinstance(text, str):
            return None
        sender = message.get("from") or {}
        chat = message.get("chat") or {}
        if "id" not in sender or "id" not in chat:
            return None

        envelope = TelegramIncomingMessage(
            update_id=int(update.get("update_id", 0)),
            user_id=int(sender["id"]),
            chat_id=int(chat["id"]),
            text=text,
            username=str(sender["username"]) if sender.get("username") else None,
        )
        return self.handle_message(envelope)

    def _notify_admin_online(self) -> None:
        if self.admin_id is None:
            return
        try:
            self.send_text(self.admin_id, self.build_online_notification())
            print(f"[Telegram] Online notification sent to admin_id={self.admin_id}.", flush=True)
        except Exception as exc:
            print(
                f"[Telegram] Could not push startup notification to admin_id={self.admin_id}: "
                f"{self._sanitize_error(exc)}",
                flush=True,
            )

    def run_polling_stdlib(
        self,
        max_polls: int | None = None,
        poll_interval_sec: float = 1.0,
    ) -> int:
        """Zero-dependency long-polling loop via Telegram HTTPS Bot API."""
        self._notify_admin_online()
        offset = 0
        polls = 0
        handled = 0
        while max_polls is None or polls < max_polls:
            polls += 1
            resp = self._api_call_urllib(
                "getUpdates",
                {"offset": offset, "timeout": 10, "allowed_updates": ["message"]},
            )
            updates = resp.get("result", [])
            if isinstance(updates, list):
                for upd in updates:
                    if not isinstance(upd, dict):
                        continue
                    uid = int(upd.get("update_id", 0))
                    offset = max(offset, uid + 1)
                    res = self.handle_raw_update(upd)
                    if res is not None:
                        handled += 1
                        if res.should_stop:
                            return handled
            if max_polls is None or polls < max_polls:
                time.sleep(poll_interval_sec)
        return handled

    def run_live(self) -> None:
        """Start the live Admin-Locked Telegram Bot (python-telegram-bot or stdlib HTTPS)."""
        try:
            self.hooks.config.validate_for_stage("telegram")
        except ConfigValidationError as exc:
            raise TelegramAuthError(str(exc)) from exc

        try:
            from telegram.ext import (  # type: ignore[import-not-found]
                ApplicationBuilder,
                MessageHandler,
                filters,
            )

            async def _on_text(update: Any, context: Any) -> None:
                if update.effective_user is None or update.effective_chat is None:
                    return
                if update.message is None or not update.message.text:
                    return
                env = TelegramIncomingMessage(
                    update_id=int(update.update_id),
                    user_id=int(update.effective_user.id),
                    chat_id=int(update.effective_chat.id),
                    text=str(update.message.text),
                    username=update.effective_user.username,
                )
                if not self.is_authorized(env.user_id):
                    self.stats.unauthorized_attempts += 1
                    self.stats.last_unauthorized_user_id = env.user_id
                    print(
                        f"[TelegramAuth] Denied user_id={env.user_id} (chat_id={env.chat_id}); "
                        f"expected TELEGRAM_ADMIN_ID={self.admin_id}",
                        flush=True,
                    )
                    await update.message.reply_text(
                        "Access denied: this Avishkar-Core v3 terminal is locked to its configured admin."
                    )
                    return

                self.stats.authorized_commands += 1
                reply, should_stop = execute_terminal_command(
                    raw_command=env.text,
                    hooks=self.hooks,
                    compact_profile=True,
                )
                for chunk in split_telegram_chunks(reply or "Done."):
                    await update.message.reply_text(chunk)
                    self.stats.messages_sent += 1
                if should_stop:
                    context.application.stop_running()

            self.stats.transport_backend = "python_telegram_bot"
            self._notify_admin_online()
            app = ApplicationBuilder().token(self._bot_token).build()
            app.add_handler(MessageHandler(filters.TEXT, _on_text))
            print(
                f"[Telegram] Bot polling started (admin_id={self.admin_id}). "
                "Ensure no other instance uses this bot token.",
                flush=True,
            )
            app.run_polling(drop_pending_updates=True)
            return
        except ImportError:
            self.stats.transport_backend = "stdlib_https"
            self.run_polling_stdlib()
