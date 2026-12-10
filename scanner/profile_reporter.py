"""Screen, Telegram, and JSON artifact reporter for ModelProfile."""

from __future__ import annotations

import io
from pathlib import Path
import sys
from typing import Any, TextIO

from scanner.model_scanner import ModelProfile


def _format_layer_band(layers: tuple[int, ...]) -> str:
    if not layers:
        return "none"
    if len(layers) == 1:
        return f"[{layers[0]}]"
    contiguous = all(layers[i] + 1 == layers[i + 1] for i in range(len(layers) - 1))
    if contiguous:
        return f"[{layers[0]}..{layers[-1]}] ({len(layers)} layers)"
    return f"{list(layers)}"


def render_profile_text(profile: ModelProfile) -> str:
    """Render a deterministic, dependency-free terminal report of ModelProfile."""
    topo = profile.topology
    moe = topo.moe
    think = profile.thinking
    chat = profile.chat_template
    conv = profile.conversation

    weight_gb = profile.total_weight_bytes / (1024 ** 3)
    moe_line = (
        f"MoE ({moe.num_experts} experts, top_k={moe.top_k}, "
        f"shared_expert={'YES' if moe.has_shared_expert else 'NO'}, "
        f"moe_layers={len(moe.moe_layer_indices)})"
        if moe.is_moe
        else "Dense Transformer"
    )
    think_line = (
        f"ENABLED ({think.open_tag} ... {think.close_tag}) | flow={think.reasoning_flow}"
        if think.is_thinking_model
        else "DISABLED (Non-Thinking Model -> Max_Thinking strictly dropped)"
    )
    tpl_line = (
        f"NATIVE ({chat.template_family} via {chat.template_source})"
        if chat.has_chat_template
        else f"FALLBACK ({chat.template_family}; no native chat_template found)"
    )

    lines = [
        "=" * 74,
        " AVISHKAR-CORE v3 — UNIVERSAL MODEL PROFILE REPORT",
        "=" * 74,
        f" Model Source    : {profile.model_source}",
        f" Adapter Plugin  : {topo.adapter_name} ({topo.architecture} / {topo.model_type})",
        f" Topology        : {moe_line}",
        f" Dimensions      : layers={topo.num_layers}, hidden={topo.hidden_size}, "
        f"heads={topo.num_attention_heads}/{topo.num_key_value_heads}, vocab={topo.vocab_size}",
        f" Weights         : {'safetensors' if profile.uses_safetensors else 'legacy/meta'} | "
        f"shards={profile.shard_count} | tensors={profile.tensor_count} | size={weight_gb:.3f}GB",
        "-" * 74,
        f" Thinking Mode   : {think_line}",
        f" Max_Thinking Sw : {'ON' if think.max_thinking_enabled else 'OFF'} "
        f"(confidence={think.confidence:.2f})",
        f" Chat Template   : {tpl_line}",
        f" Supported Roles : {', '.join(chat.supported_roles)} | system={chat.supports_system_role}",
        f" Reply Behavior  : {conv.reply_behavior} | probe={conv.probe_mode}",
        "-" * 74,
        f" Knowledge Band  : {_format_layer_band(conv.knowledge_layer_band)}",
        f" Reasoning Band  : {_format_layer_band(conv.reasoning_layer_band)}",
        f" Conv/Style Band : {_format_layer_band(conv.conversation_style_layer_band)}",
        "-" * 74,
        " Signals & Notes :",
    ]
    for sig in think.detection_signals:
        lines.append(f"   * [signal] {sig}")
    for note in conv.probe_notes:
        lines.append(f"   * [note]   {note}")
    lines.append("=" * 74)
    return "\n".join(lines)


def render_profile_telegram(profile: ModelProfile) -> str:
    """Render a compact summary suitable for the Telegram Admin Terminal."""
    topo = profile.topology
    moe = topo.moe
    think = profile.thinking
    chat = profile.chat_template
    conv = profile.conversation

    topo_tag = (
        f"MoE ({moe.num_experts}E / Top-{moe.top_k} / Shared={'Yes' if moe.has_shared_expert else 'No'})"
        if moe.is_moe
        else "Dense"
    )
    think_tag = (
        f"Thinking ON ({think.open_tag}...{think.close_tag})"
        if think.is_thinking_model
        else "Non-Thinking (Max_Thinking OFF)"
    )
    tpl_tag = f"{chat.template_family} ({'native' if chat.has_chat_template else 'fallback'})"

    return "\n".join(
        [
            "Avishkar-Core v3 | Model Profile",
            f"- Model: {profile.model_source}",
            f"- Adapter: {topo.adapter_name} ({topo.architecture})",
            f"- Topology: {topo_tag} | Layers: {topo.num_layers}",
            f"- Thinking: {think_tag}",
            f"- ChatTemplate: {tpl_tag} | Roles: {', '.join(chat.supported_roles)}",
            f"- Zones: K={_format_layer_band(conv.knowledge_layer_band)} | "
            f"R={_format_layer_band(conv.reasoning_layer_band)} | "
            f"S={_format_layer_band(conv.conversation_style_layer_band)}",
        ]
    )


def display_model_profile(
    profile: ModelProfile,
    stream: TextIO | None = None,
    prefer_rich: bool = True,
) -> str:
    """Display ModelProfile on screen (rich if available, else plain text)."""
    target_stream = sys.stdout if stream is None else stream
    plain_report = render_profile_text(profile)

    if prefer_rich:
        try:
            from rich.console import Console  # type: ignore[import-not-found]
            from rich.panel import Panel  # type: ignore[import-not-found]
            from rich.table import Table  # type: ignore[import-not-found]

            topo = profile.topology
            think = profile.thinking
            chat = profile.chat_template
            conv = profile.conversation

            table = Table(show_header=False, box=None, pad_edge=False)
            table.add_column("Field", style="bold cyan", no_wrap=True)
            table.add_column("Value")
            table.add_row("Model", profile.model_source)
            table.add_row("Adapter", f"{topo.adapter_name} ({topo.architecture})")
            table.add_row(
                "Topology",
                (
                    f"MoE ({topo.moe.num_experts} experts, top_k={topo.moe.top_k}, "
                    f"shared={topo.moe.has_shared_expert})"
                    if topo.moe.is_moe
                    else f"Dense ({topo.num_layers} layers)"
                ),
            )
            table.add_row(
                "Thinking",
                (
                    f"ON ({think.open_tag}...{think.close_tag}) [{think.reasoning_flow}]"
                    if think.is_thinking_model
                    else "OFF (Non-Thinking -> Max_Thinking dropped)"
                ),
            )
            table.add_row(
                "Chat Template",
                f"{chat.template_family} ({'native' if chat.has_chat_template else 'fallback'})",
            )
            table.add_row("Knowledge Band", _format_layer_band(conv.knowledge_layer_band))
            table.add_row("Reasoning Band", _format_layer_band(conv.reasoning_layer_band))
            table.add_row("Style Band", _format_layer_band(conv.conversation_style_layer_band))

            console = Console(file=target_stream, force_terminal=False, width=96)
            console.print(Panel(table, title="Avishkar-Core v3 — Model Profile", expand=False))
            return plain_report
        except Exception:
            pass

    target_stream.write(plain_report + "\n")
    target_stream.flush()
    return plain_report


def save_and_report_profile(
    profile: ModelProfile,
    artifacts_dir: str | Path,
    filename: str = "model_profile.json",
    display: bool = True,
    stream: TextIO | None = None,
    prefer_rich: bool = True,
) -> tuple[Path, str]:
    """Save artifacts/model_profile.json and display the summary report on screen."""
    out_path = Path(artifacts_dir) / filename
    saved_path = profile.save(out_path)
    if display:
        report = display_model_profile(profile, stream=stream, prefer_rich=prefer_rich)
    else:
        report = render_profile_text(profile)
    return saved_path, report


def profile_summary_to_buffer(profile: ModelProfile, prefer_rich: bool = False) -> str:
    """Helper to capture screen report output in a string buffer."""
    buf = io.StringIO()
    display_model_profile(profile, stream=buf, prefer_rich=prefer_rich)
    return buf.getvalue()
