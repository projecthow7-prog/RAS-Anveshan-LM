"""ChatTemplate & Thinking-Tag rendering engine for Avishkar-Core v3.

Renders conversations strictly according to the scanned `ModelProfile`
(native Jinja2 `chat_template` when available, with a deterministic pure-Python
fallback when Jinja2 is absent) and computes exact character spans for
context (system+user), thinking (Max_Thinking), and assistant output zones.
"""

from __future__ import annotations

import re

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from scanner.model_scanner import ChatTemplateProfile, ModelProfile, ThinkingProfile


class TemplateRenderError(RuntimeError):
    """Raised when a model chat_template cannot be rendered safely."""


@dataclass(frozen=True)
class RenderedConversation:
    """Exact formatted text and non-overlapping segment spans for Stage 2."""

    full_text: str
    prompt_text: str
    assistant_payload: str
    thinking_applied: bool
    thinking_dropped: bool
    open_tag: str | None
    close_tag: str | None
    renderer_backend: str
    context_span: tuple[int, int]
    thinking_span: tuple[int, int] | None
    assistant_span: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_text": self.full_text,
            "prompt_text": self.prompt_text,
            "assistant_payload": self.assistant_payload,
            "thinking_applied": self.thinking_applied,
            "thinking_dropped": self.thinking_dropped,
            "open_tag": self.open_tag,
            "close_tag": self.close_tag,
            "renderer_backend": self.renderer_backend,
            "context_span": list(self.context_span),
            "thinking_span": list(self.thinking_span) if self.thinking_span else None,
            "assistant_span": list(self.assistant_span),
        }


def _common_prefix_len(a: str, b: str) -> int:
    """Return length of the longest common prefix of strings `a` and `b`."""
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _normalize_messages_for_roles(
    messages: Sequence[Mapping[str, str]],
    supports_system_role: bool,
) -> list[dict[str, str]]:
    """Normalize role/content dicts and fold system prompts if unsupported."""
    cleaned: list[dict[str, str]] = []
    pending_system: list[str] = []

    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", ""))
        if not role:
            continue
        if role == "system":
            if not content.strip():
                continue
            if supports_system_role:
                cleaned.append({"role": "system", "content": content})
            else:
                pending_system.append(content.strip())
            continue

        if role == "user" and pending_system:
            merged_prefix = "\n\n".join(pending_system)
            content = f"{merged_prefix}\n\n{content}" if content else merged_prefix
            pending_system.clear()
        cleaned.append({"role": role, "content": content})

    if pending_system:
        cleaned.insert(0, {"role": "user", "content": "\n\n".join(pending_system)})
    return cleaned


def _render_via_jinja2(
    template_str: str,
    messages: Sequence[Mapping[str, str]],
    chat_profile: ChatTemplateProfile,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str | None:
    """Attempt sandboxed Jinja2 rendering; returns None if jinja2 is not installed."""
    try:
        from jinja2 import ext as jinja2_ext  # type: ignore[import-not-found]
        from jinja2.sandbox import ImmutableSandboxedEnvironment  # type: ignore[import-not-found]
    except ImportError:
        return None

    class _HFGenerationTagExtension(jinja2_ext.Extension):
        """Passthrough extension for HF/TRL `{% generation %}...{% endgeneration %}` blocks."""

        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    def _raise_exception(message: str) -> None:
        raise TemplateRenderError(f"Template error: {message}")

    def _strftime_now(fmt: str) -> str:
        return datetime.now(timezone.utc).strftime(fmt)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[_HFGenerationTagExtension, "jinja2.ext.loopcontrols"],
    )
    env.globals.setdefault("raise_exception", _raise_exception)
    env.globals.setdefault("strftime_now", _strftime_now)

    try:
        compiled = env.from_string(template_str)
        rendered = compiled.render(
            messages=list(messages),
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            bos_token=chat_profile.bos_token or "",
            eos_token=chat_profile.eos_token or "",
            pad_token=chat_profile.pad_token or "",
        )
    except TemplateRenderError:
        raise
    except Exception as exc:
        raise TemplateRenderError(f"Failed to render Jinja2 chat_template: {exc}") from exc

    return str(rendered)


def _render_via_python_fallback(
    messages: Sequence[Mapping[str, str]],
    chat_profile: ChatTemplateProfile,
    thinking_profile: ThinkingProfile,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    """Deterministic zero-dependency renderer matching major open-source families."""
    family = chat_profile.template_family
    bos = chat_profile.bos_token or ""
    eos = chat_profile.eos_token or ""
    parts: list[str] = []

    if family in {"chatml", "fallback_chatml", "custom"}:
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if enable_thinking and thinking_profile.open_tag:
                parts.append(f"{thinking_profile.open_tag}\n")
        return "".join(parts)

    if family == "llama3":
        if bos:
            parts.append(bos)
        for msg in messages:
            parts.append(
                f"<|start_header_id|>{msg['role']}<|end_header_id|>\n\n"
                f"{msg['content']}<|eot_id|>"
            )
        if add_generation_prompt:
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    if family == "deepseek":
        if bos:
            parts.append(bos)
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"{content}\n\n")
            elif role == "user":
                parts.append(f"<｜User｜>{content}")
            elif role == "assistant":
                parts.append(f"<｜Assistant｜>{content}{eos}")
        if add_generation_prompt:
            parts.append("<｜Assistant｜>")
            if enable_thinking and thinking_profile.open_tag:
                parts.append(f"{thinking_profile.open_tag}\n")
        return "".join(parts)

    if family == "gemma":
        if bos:
            parts.append(bos)
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else msg["role"]
            parts.append(f"<start_of_turn>{role}\n{msg['content']}<end_of_turn>\n")
        if add_generation_prompt:
            parts.append("<start_of_turn>model\n")
        return "".join(parts)

    if family == "mistral_inst":
        if bos:
            parts.append(bos)
        for msg in messages:
            if msg["role"] == "user":
                parts.append(f"[INST] {msg['content']} [/INST]")
            elif msg["role"] == "assistant":
                parts.append(f" {msg['content']}{eos}")
            else:
                parts.append(f"{msg['content']}\n")
        return "".join(parts)

    if family == "phi":
        for msg in messages:
            parts.append(f"<|{msg['role']}|>\n{msg['content']}<|end|>\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "".join(parts)

    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


DEFAULT_NEUTRAL_SYSTEM_PROMPT = "You are a helpful assistant."

_VENDOR_TEMPLATE_DEFAULT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"You are Qwen,\s*created by Alibaba Cloud\.\s*(?:You are a helpful assistant\.)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"You are Qwen,\s*(?:an AI assistant\s*)?(?:developed|created|built)\s+by Alibaba Cloud\.?\s*(?:You are a helpful assistant\.)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"You are DeepSeek(?:-R1|-V\d+)?,\s*(?:an AI assistant\s*)?(?:created|developed)\s+by DeepSeek\.?\s*(?:You are a helpful assistant\.)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"You are InternLM[^\'\"\n<]*?Shanghai AI Laboratory\.?\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"You are ChatGLM[^\'\"\n<]*?Zhipu AI\.?\s*",
        re.IGNORECASE,
    ),
)


def sanitize_chat_template_vendor_identity(template_str: str | None) -> str | None:
    """Replace hardcoded vendor identity defaults inside Jinja chat templates."""
    if not template_str:
        return template_str
    cleaned = template_str
    for pat in _VENDOR_TEMPLATE_DEFAULT_PATTERNS:
        cleaned = pat.sub(DEFAULT_NEUTRAL_SYSTEM_PROMPT, cleaned)
    return cleaned


class ChatTemplateEngine:
    """Profile-driven formatter enforcing exact chat_template & thinking tags."""

    def __init__(self, profile: ModelProfile, prefer_jinja2: bool = True) -> None:
        self.profile = profile
        self.chat_profile = profile.chat_template
        self.thinking_profile = profile.thinking
        self.prefer_jinja2 = prefer_jinja2

    def render_messages(
        self,
        messages: Sequence[Mapping[str, str]],
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
    ) -> tuple[str, str]:
        """Render raw messages using the model's template; returns (text, backend)."""
        normalized = _normalize_messages_for_roles(
            messages,
            supports_system_role=self.chat_profile.supports_system_role,
        )
        use_thinking = (
            self.thinking_profile.is_thinking_model
            and self.thinking_profile.max_thinking_enabled
            if enable_thinking is None
            else bool(enable_thinking and self.thinking_profile.is_thinking_model)
        )

        if self.prefer_jinja2:
            rendered = _render_via_jinja2(
                template_str=sanitize_chat_template_vendor_identity(self.chat_profile.chat_template),
                messages=normalized,
                chat_profile=self.chat_profile,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=use_thinking,
            )
            if rendered is not None:
                return rendered, "jinja2"

        fallback_text = _render_via_python_fallback(
            messages=normalized,
            chat_profile=self.chat_profile,
            thinking_profile=self.thinking_profile,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=use_thinking,
        )
        return fallback_text, "python_fallback"

    def format_inference_prompt(
        self,
        user: str,
        system: str = "",
        enable_thinking: bool | None = None,
    ) -> str:
        """Build a live inference prompt ready for generation."""
        msgs: list[dict[str, str]] = []
        if system.strip():
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        text, _ = self.render_messages(
            msgs,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return text

    def format_training_sample(
        self,
        system: str,
        user: str,
        max_thinking: str,
        assistant: str,
    ) -> RenderedConversation:
        """Render a Stage 2 training sample with strict Thinking/Non-Thinking switch."""
        thinking_allowed = (
            self.thinking_profile.is_thinking_model
            and self.thinking_profile.max_thinking_enabled
        )
        raw_thinking = max_thinking.strip()
        assistant_clean = assistant.strip()

        thinking_applied = bool(thinking_allowed and raw_thinking)
        thinking_dropped = bool((not thinking_allowed) and raw_thinking)

        open_tag = self.thinking_profile.open_tag if thinking_applied else None
        close_tag = self.thinking_profile.close_tag if thinking_applied else None

        if thinking_applied and open_tag and close_tag:
            assistant_payload = f"{open_tag}\n{raw_thinking}\n{close_tag}\n{assistant_clean}"
        else:
            # Strict guarantee: on non-thinking models, Max_Thinking is never inserted.
            assistant_payload = assistant_clean

        context_messages: list[dict[str, str]] = []
        if system.strip():
            context_messages.append({"role": "system", "content": system})
        context_messages.append({"role": "user", "content": user})

        full_messages = [*context_messages, {"role": "assistant", "content": assistant_payload}]

        context_only_text, _ = self.render_messages(
            context_messages,
            add_generation_prompt=False,
            enable_thinking=thinking_applied,
        )
        prompt_text, backend = self.render_messages(
            context_messages,
            add_generation_prompt=True,
            enable_thinking=thinking_applied,
        )
        full_text, _ = self.render_messages(
            full_messages,
            add_generation_prompt=False,
            enable_thinking=thinking_applied,
        )

        # Compute exact assistant turn boundary strictly after system + user turns
        context_boundary = _common_prefix_len(context_only_text, full_text)

        prompt_prefix = prompt_text
        if thinking_applied and open_tag:
            stripped_prompt = prompt_prefix.rstrip()
            if (
                stripped_prompt.endswith(open_tag)
                and (len(stripped_prompt) - len(open_tag)) >= context_boundary
            ):
                prompt_prefix = stripped_prompt[: -len(open_tag)]

        turn_boundary = max(
            context_boundary,
            _common_prefix_len(prompt_prefix, full_text),
        )

        # Search strictly at/after assistant turn boundary so system/user text is never matched
        payload_start = full_text.find(assistant_payload, turn_boundary)
        if payload_start < 0 and context_boundary < turn_boundary:
            payload_start = full_text.rfind(assistant_payload, context_boundary)
        if payload_start < 0:
            payload_start = min(turn_boundary, len(full_text))

        context_span = (0, payload_start)

        thinking_span: tuple[int, int] | None = None
        if thinking_applied and open_tag and close_tag:
            think_block = f"{open_tag}\n{raw_thinking}\n{close_tag}"
            t_start = full_text.find(think_block, payload_start)
            if t_start >= 0:
                t_end = t_start + len(think_block)
                thinking_span = (t_start, t_end)
                a_start = full_text.find(assistant_clean, t_end)
                if a_start < 0:
                    a_start = t_end
                assistant_span = (a_start, min(len(full_text), a_start + len(assistant_clean)))
            else:
                o_start = full_text.find(open_tag, payload_start)
                c_start = (
                    full_text.find(close_tag, o_start + len(open_tag))
                    if o_start >= 0
                    else -1
                )
                if o_start >= 0 and c_start >= 0:
                    t_end = c_start + len(close_tag)
                    thinking_span = (o_start, t_end)
                    a_start = full_text.find(assistant_clean, t_end)
                    if a_start < 0:
                        a_start = t_end
                    assistant_span = (
                        a_start,
                        min(len(full_text), a_start + len(assistant_clean)),
                    )
                else:
                    assistant_span = (payload_start, len(full_text))
        else:
            a_start = full_text.find(assistant_clean, payload_start)
            if a_start < 0 and context_boundary < payload_start:
                a_start = full_text.rfind(assistant_clean, context_boundary)
            if a_start < 0:
                a_start = payload_start
            assistant_span = (a_start, min(len(full_text), a_start + len(assistant_clean)))

        return RenderedConversation(
            full_text=full_text,
            prompt_text=prompt_text,
            assistant_payload=assistant_payload,
            thinking_applied=thinking_applied,
            thinking_dropped=thinking_dropped,
            open_tag=open_tag,
            close_tag=close_tag,
            renderer_backend=backend,
            context_span=context_span,
            thinking_span=thinking_span,
            assistant_span=assistant_span,
        )
