"""Universal Model Scanner -> artifacts/model_profile.json for Avishkar-Core v3.

Inspects any open-source model directory (config, tokenizer metadata,
chat_template, tensor graph via AdapterRegistry, and optional lightweight live
probes) to produce a zero-guesswork ModelProfile before dataset compilation or
weight modification begins.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from adapters.base_adapter import AdapterRegistry, ModelTopology, build_default_registry
from io_hf.model_fetcher import ModelManifest

PROFILE_SCHEMA_VERSION = "avishkar-model-profile/v3"

KNOWN_THINKING_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("<|thought|>", "<|/thought|>"),
    ("<thought>", "</thought>"),
    ("<reasoning>", "</reasoning>"),
    ("<|start_thought|>", "<|end_thought|>"),
    ("<|inner_thought|>", "<|/inner_thought|>"),
)

FALLBACK_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

DYNAMIC_ROLE_EXPR_RE = re.compile(
    r"\{\{[^}]*message(?:\[['\"]role['\"]\]|\.role)[^}]*\}\}",
    re.IGNORECASE,
)

MAX_TOKENIZER_JSON_SCAN_BYTES = 32 * 1024 * 1024  # 32 MiB cap for fast scanning


class ModelScanError(RuntimeError):
    """Raised when required model metadata is unreadable or invalid."""


@dataclass(frozen=True)
class ThinkingProfile:
    """Detected native thinking capability and tag contract."""

    is_thinking_model: bool
    max_thinking_enabled: bool
    open_tag: str | None
    close_tag: str | None
    reasoning_flow: str
    thinking_depth: str
    detection_signals: tuple[str, ...]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_thinking_model": self.is_thinking_model,
            "max_thinking_enabled": self.max_thinking_enabled,
            "open_tag": self.open_tag,
            "close_tag": self.close_tag,
            "reasoning_flow": self.reasoning_flow,
            "thinking_depth": self.thinking_depth,
            "detection_signals": list(self.detection_signals),
            "confidence": round(self.confidence, 3),
        }


@dataclass(frozen=True)
class ChatTemplateProfile:
    """Extracted or fallback chat template and role formatting specification."""

    has_chat_template: bool
    template_source: str
    chat_template: str
    fallback_used: bool
    template_family: str
    supports_system_role: bool
    supported_roles: tuple[str, ...]
    bos_token: str | None
    eos_token: str | None
    pad_token: str | None
    add_generation_prompt_supported: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_chat_template": self.has_chat_template,
            "template_source": self.template_source,
            "chat_template": self.chat_template,
            "fallback_used": self.fallback_used,
            "template_family": self.template_family,
            "supports_system_role": self.supports_system_role,
            "supported_roles": list(self.supported_roles),
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "pad_token": self.pad_token,
            "add_generation_prompt_supported": self.add_generation_prompt_supported,
        }


@dataclass(frozen=True)
class ConversationBehaviorProfile:
    """Instruction-following, reply style, and layer-zone behavioral summary."""

    instruction_following_ready: bool
    reply_behavior: str
    probe_mode: str
    probe_notes: tuple[str, ...]
    knowledge_layer_band: tuple[int, ...]
    reasoning_layer_band: tuple[int, ...]
    conversation_style_layer_band: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction_following_ready": self.instruction_following_ready,
            "reply_behavior": self.reply_behavior,
            "probe_mode": self.probe_mode,
            "probe_notes": list(self.probe_notes),
            "knowledge_layer_band": list(self.knowledge_layer_band),
            "reasoning_layer_band": list(self.reasoning_layer_band),
            "conversation_style_layer_band": list(self.conversation_style_layer_band),
        }


@dataclass(frozen=True)
class ModelProfile:
    """Complete scanned profile saved to artifacts/model_profile.json."""

    schema_version: str
    scanned_at_utc: str
    model_source: str
    local_dir: str
    uses_safetensors: bool
    shard_count: int
    tensor_count: int
    total_weight_bytes: int
    topology: ModelTopology
    thinking: ThinkingProfile
    chat_template: ChatTemplateProfile
    conversation: ConversationBehaviorProfile

    def to_dict(self, include_layer_details: bool = True) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scanned_at_utc": self.scanned_at_utc,
            "model_source": self.model_source,
            "local_dir": self.local_dir,
            "weights": {
                "uses_safetensors": self.uses_safetensors,
                "shard_count": self.shard_count,
                "tensor_count": self.tensor_count,
                "total_weight_bytes": self.total_weight_bytes,
                "total_weight_gb": round(self.total_weight_bytes / (1024 ** 3), 4),
            },
            # Top-level fast-access switches consumed by Stage 2 compiler
            "is_thinking_model": self.thinking.is_thinking_model,
            "max_thinking_enabled": self.thinking.max_thinking_enabled,
            "topology": self.topology.to_dict(include_layer_details=include_layer_details),
            "thinking_profile": self.thinking.to_dict(),
            "chat_template_profile": self.chat_template.to_dict(),
            "conversation_profile": self.conversation.to_dict(),
        }

    def save(
        self,
        output_path: str | Path,
        include_layer_details: bool = True,
    ) -> Path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            self.to_dict(include_layer_details=include_layer_details),
            indent=2,
            ensure_ascii=False,
        )
        target.write_text(payload + "\n", encoding="utf-8")
        return target


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelScanError(f"Failed to parse JSON file {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        return {}
    return parsed


def _extract_token_str(raw_token: Any) -> str | None:
    if isinstance(raw_token, str) and raw_token:
        return raw_token
    if isinstance(raw_token, dict):
        content = raw_token.get("content")
        if isinstance(content, str) and content:
            return content
    return None


def _collect_special_tokens(
    model_dir: Path,
    tok_cfg: Mapping[str, Any],
    special_map: Mapping[str, Any],
) -> set[str]:
    tokens: set[str] = set()

    added_decoder = tok_cfg.get("added_tokens_decoder")
    if isinstance(added_decoder, Mapping):
        for entry in added_decoder.values():
            tok = _extract_token_str(entry)
            if tok:
                tokens.add(tok)

    extra = tok_cfg.get("additional_special_tokens")
    if isinstance(extra, list):
        for item in extra:
            tok = _extract_token_str(item)
            if tok:
                tokens.add(tok)

    for value in special_map.values():
        if isinstance(value, list):
            for item in value:
                tok = _extract_token_str(item)
                if tok:
                    tokens.add(tok)
        else:
            tok = _extract_token_str(value)
            if tok:
                tokens.add(tok)

    added_tokens_file = model_dir / "added_tokens.json"
    if added_tokens_file.is_file():
        added_dict = _load_json_if_exists(added_tokens_file)
        for key in added_dict:
            if isinstance(key, str) and key:
                tokens.add(key)

    tokenizer_json = model_dir / "tokenizer.json"
    if tokenizer_json.is_file() and tokenizer_json.stat().st_size <= MAX_TOKENIZER_JSON_SCAN_BYTES:
        try:
            tok_data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
            if isinstance(tok_data, dict) and isinstance(tok_data.get("added_tokens"), list):
                for entry in tok_data["added_tokens"]:
                    tok = _extract_token_str(entry)
                    if tok:
                        tokens.add(tok)
        except (OSError, json.JSONDecodeError):
            pass

    return tokens


def _extract_chat_template(
    model_dir: Path,
    tok_cfg: Mapping[str, Any],
) -> tuple[bool, str, str]:
    raw_tpl = tok_cfg.get("chat_template")
    if isinstance(raw_tpl, str) and raw_tpl.strip():
        return True, "tokenizer_config.json", raw_tpl
    if isinstance(raw_tpl, list):
        for entry in raw_tpl:
            if isinstance(entry, dict) and entry.get("name") == "default":
                tpl = entry.get("template")
                if isinstance(tpl, str) and tpl.strip():
                    return True, "tokenizer_config.json[default]", tpl
        for entry in raw_tpl:
            if isinstance(entry, dict):
                tpl = entry.get("template")
                if isinstance(tpl, str) and tpl.strip():
                    name = str(entry.get("name") or "0")
                    return True, f"tokenizer_config.json[{name}]", tpl

    jinja_file = model_dir / "chat_template.jinja"
    if jinja_file.is_file():
        text = jinja_file.read_text(encoding="utf-8")
        if text.strip():
            return True, "chat_template.jinja", text

    json_file = model_dir / "chat_template.json"
    if json_file.is_file():
        data = _load_json_if_exists(json_file)
        tpl = data.get("chat_template")
        if isinstance(tpl, str) and tpl.strip():
            return True, "chat_template.json", tpl

    return False, "fallback_default", FALLBACK_CHAT_TEMPLATE


def _classify_template_family(template_str: str, fallback_used: bool) -> str:
    if fallback_used:
        return "fallback_chatml"
    if "<|im_start|>" in template_str and "<|im_end|>" in template_str:
        return "chatml"
    if "<|start_header_id|>" in template_str or "<|eot_id|>" in template_str:
        return "llama3"
    if "<|User|>" in template_str or "<｜User｜>" in template_str or "<｜Assistant｜>" in template_str:
        return "deepseek"
    if "[INST]" in template_str and "[/INST]" in template_str:
        return "mistral_inst"
    if "<start_of_turn>" in template_str and "<end_of_turn>" in template_str:
        return "gemma"
    if "<|user|>" in template_str and "<|assistant|>" in template_str:
        return "phi"
    return "custom"


def _detect_supported_roles(template_str: str) -> tuple[bool, tuple[str, ...]]:
    lower = template_str.lower()
    explicit_system = (
        ("'system'" in lower)
        or ('"system"' in lower)
        or ("system_message" in lower)
        or ("system_prompt" in lower)
    )
    dynamic_role_output = bool(DYNAMIC_ROLE_EXPR_RE.search(template_str))
    supports_system = explicit_system or dynamic_role_output

    roles: list[str] = []
    if supports_system:
        roles.append("system")
    roles.append("user")
    roles.append("assistant")
    if "'tool'" in lower or '"tool"' in lower or "tool_calls" in lower:
        roles.append("tool")
    return supports_system, tuple(roles)


def _build_chat_template_profile(
    model_dir: Path,
    tok_cfg: Mapping[str, Any],
    special_map: Mapping[str, Any],
) -> ChatTemplateProfile:
    has_tpl, source, tpl_text = _extract_chat_template(model_dir, tok_cfg)
    fallback_used = not has_tpl
    family = _classify_template_family(tpl_text, fallback_used=fallback_used)
    supports_system, roles = _detect_supported_roles(tpl_text)

    bos = _extract_token_str(tok_cfg.get("bos_token")) or _extract_token_str(
        special_map.get("bos_token")
    )
    eos = _extract_token_str(tok_cfg.get("eos_token")) or _extract_token_str(
        special_map.get("eos_token")
    )
    pad = _extract_token_str(tok_cfg.get("pad_token")) or _extract_token_str(
        special_map.get("pad_token")
    )
    add_gen_prompt = "add_generation_prompt" in tpl_text

    return ChatTemplateProfile(
        has_chat_template=has_tpl,
        template_source=source,
        chat_template=tpl_text,
        fallback_used=fallback_used,
        template_family=family,
        supports_system_role=supports_system,
        supported_roles=roles,
        bos_token=bos,
        eos_token=eos,
        pad_token=pad,
        add_generation_prompt_supported=add_gen_prompt,
    )


def _detect_thinking_profile(
    config_dict: Mapping[str, Any],
    gen_cfg: Mapping[str, Any],
    chat_profile: ChatTemplateProfile,
    special_tokens: set[str],
    live_probe_result: Mapping[str, Any] | None,
) -> ThinkingProfile:
    signals: list[str] = []
    open_tag: str | None = None
    close_tag: str | None = None
    score = 0.0

    # 1. Live lightweight probe takes highest evidentiary weight if supplied
    if live_probe_result:
        emitted = live_probe_result.get("emitted_thinking_tags")
        if isinstance(emitted, (list, tuple)) and len(emitted) == 2:
            o_tag, c_tag = str(emitted[0]), str(emitted[1])
            if o_tag and c_tag:
                open_tag, close_tag = o_tag, c_tag
                signals.append(f"live_probe_emitted:{o_tag}...{c_tag}")
                score += 0.70

    # 2. Check tokenizer special/added tokens for explicit thinking delimiters
    for o_tag, c_tag in KNOWN_THINKING_TAG_PAIRS:
        if o_tag in special_tokens and c_tag in special_tokens:
            if open_tag is None:
                open_tag, close_tag = o_tag, c_tag
            signals.append(f"tokenizer_special_tokens:{o_tag}+{c_tag}")
            score += 0.55
            break

    # 3. Inspect chat_template (only when native template exists)
    tpl_text = chat_profile.chat_template if chat_profile.has_chat_template else ""
    switchable_thinking = "enable_thinking" in tpl_text
    if switchable_thinking:
        signals.append("chat_template:enable_thinking_flag")
        score += 0.35

    for o_tag, c_tag in KNOWN_THINKING_TAG_PAIRS:
        if o_tag in tpl_text and c_tag in tpl_text:
            if open_tag is None:
                open_tag, close_tag = o_tag, c_tag
            signals.append(f"chat_template_tags:{o_tag}+{c_tag}")
            score += 0.50
            break
        if o_tag in tpl_text and open_tag is None:
            open_tag, close_tag = o_tag, c_tag
            signals.append(f"chat_template_open_tag:{o_tag}")
            score += 0.40
            break

    # 4. Check config.json & generation_config.json explicit reasoning metadata
    for source_name, cfg_map in (("config.json", config_dict), ("generation_config.json", gen_cfg)):
        for key in ("thinking_token_id", "think_start_token_id", "reasoning_parser"):
            if cfg_map.get(key) is not None:
                signals.append(f"{source_name}:{key}")
                score += 0.35
                if open_tag is None:
                    open_tag, close_tag = "<think>", "</think>"

    is_thinking = bool(open_tag and close_tag and score >= 0.40)

    if not is_thinking:
        return ThinkingProfile(
            is_thinking_model=False,
            max_thinking_enabled=False,
            open_tag=None,
            close_tag=None,
            reasoning_flow="direct_non_thinking",
            thinking_depth="none",
            detection_signals=tuple(signals) if signals else ("no_native_thinking_tags_detected",),
            confidence=0.95 if not signals else max(0.5, 1.0 - score),
        )

    reasoning_flow = (
        "hybrid_switchable_thinking" if switchable_thinking else "native_explicit_thinking"
    )
    thinking_depth = "adaptive_switchable" if switchable_thinking else "deep_native_cot"
    return ThinkingProfile(
        is_thinking_model=True,
        max_thinking_enabled=True,
        open_tag=open_tag,
        close_tag=close_tag,
        reasoning_flow=reasoning_flow,
        thinking_depth=thinking_depth,
        detection_signals=tuple(signals),
        confidence=min(1.0, score),
    )


def _build_conversation_profile(
    topology: ModelTopology,
    thinking: ThinkingProfile,
    chat_profile: ChatTemplateProfile,
    live_probe_result: Mapping[str, Any] | None,
) -> ConversationBehaviorProfile:
    notes: list[str] = []
    if live_probe_result:
        probe_mode = "live_probe_verified"
        follows = bool(live_probe_result.get("follows_instructions", chat_profile.has_chat_template))
        note = live_probe_result.get("note")
        if note:
            notes.append(str(note))
        else:
            notes.append("Live lightweight prompt probe completed successfully.")
    else:
        probe_mode = "static_metadata_only"
        follows = chat_profile.has_chat_template
        if chat_profile.has_chat_template:
            notes.append(
                f"Detected native {chat_profile.template_family} chat template from {chat_profile.template_source}."
            )
        else:
            notes.append(
                "No native chat_template found; safe fallback ChatML template assigned for Stage 2 Fine-Compile."
            )

    if thinking.is_thinking_model:
        reply_behavior = "thinking_then_answer"
        notes.append(
            f"Thinking enabled ({thinking.open_tag}...{thinking.close_tag}); Max_Thinking will route to reasoning layers."
        )
    elif follows:
        reply_behavior = "direct_instruction_reply"
        notes.append(
            "Non-thinking instruction model; Max_Thinking strictly disabled while preserving reasoning/conversation layer zones."
        )
    else:
        reply_behavior = "base_completion_with_fallback_template"
        notes.append(
            "Base/non-chat model detected; Max_Thinking disabled and fallback chat template applied."
        )

    if topology.moe.is_moe:
        shared_note = "with shared expert" if topology.moe.has_shared_expert else "routed experts only"
        notes.append(
            f"MoE topology ({topology.moe.num_experts} experts, top_k={topology.moe.top_k}, {shared_note})."
        )

    return ConversationBehaviorProfile(
        instruction_following_ready=follows,
        reply_behavior=reply_behavior,
        probe_mode=probe_mode,
        probe_notes=tuple(notes),
        knowledge_layer_band=topology.zones.knowledge_layers,
        reasoning_layer_band=topology.zones.reasoning_thinking_layers,
        conversation_style_layer_band=topology.zones.conversation_style_layer_band
        if hasattr(topology.zones, "conversation_style_layer_band")
        else topology.zones.conversation_style_layers,
    )


def scan_model(
    manifest: ModelManifest,
    registry: AdapterRegistry | None = None,
    probe_fn: Callable[[ModelManifest, ModelTopology, ChatTemplateProfile], Mapping[str, Any]] | None = None,
    save_path: str | Path | None = None,
    hf_bridge: Any = None,
    enable_live_probe: bool = False,
) -> ModelProfile:
    """Scan a ModelManifest and return (optionally saving) a complete ModelProfile."""
    model_dir = manifest.local_dir
    if manifest.config_path is None or not manifest.config_path.is_file():
        raise ModelScanError(f"config.json missing for model at {model_dir}")

    config_dict = _load_json_if_exists(manifest.config_path)
    tok_cfg = _load_json_if_exists(model_dir / "tokenizer_config.json")
    special_map = _load_json_if_exists(model_dir / "special_tokens_map.json")
    gen_cfg = _load_json_if_exists(model_dir / "generation_config.json")

    active_registry = registry if registry is not None else build_default_registry()
    tensor_names = sorted(manifest.tensor_to_shard.keys())
    adapter = active_registry.resolve(config_dict, tensor_names)
    topology = adapter.inspect_topology(config_dict, tensor_names)

    chat_profile = _build_chat_template_profile(model_dir, tok_cfg, special_map)
    special_tokens = _collect_special_tokens(model_dir, tok_cfg, special_map)

    live_probe_result: Mapping[str, Any] | None = None
    if probe_fn is not None:
        live_probe_result = probe_fn(manifest, topology, chat_profile)
    elif hf_bridge is not None:
        live_probe_result = hf_bridge.run_live_probe().to_scanner_dict()
    elif enable_live_probe and not manifest.metadata_only:
        from runtime.hf_forward_bridge import HFForwardBridge

        with HFForwardBridge(manifest.local_dir) as _probe_bridge:
            live_probe_result = _probe_bridge.run_live_probe().to_scanner_dict()

    thinking = _detect_thinking_profile(
        config_dict=config_dict,
        gen_cfg=gen_cfg,
        chat_profile=chat_profile,
        special_tokens=special_tokens,
        live_probe_result=live_probe_result,
    )
    conversation = _build_conversation_profile(
        topology=topology,
        thinking=thinking,
        chat_profile=chat_profile,
        live_probe_result=live_probe_result,
    )

    profile = ModelProfile(
        schema_version=PROFILE_SCHEMA_VERSION,
        scanned_at_utc=datetime.now(timezone.utc).isoformat(),
        model_source=manifest.source,
        local_dir=str(manifest.local_dir),
        uses_safetensors=manifest.uses_safetensors,
        shard_count=manifest.shard_count,
        tensor_count=manifest.tensor_count,
        total_weight_bytes=manifest.total_weight_bytes,
        topology=topology,
        thinking=thinking,
        chat_template=chat_profile,
        conversation=conversation,
    )

    if save_path is not None:
        profile.save(save_path)
    return profile
