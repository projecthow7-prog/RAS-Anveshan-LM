"""Exact-schema Stage 1 & Stage 2 dataset compiler for Avishkar-Core v3.

Consumes streaming records from `io_hf/dataset_streamer.py` and `ModelProfile`
from `scanner/model_scanner.py` to emit layer-routed, token-mapped compilation
samples while strictly enforcing the Thinking vs Non-Thinking switch:
- Thinking models: keep Max_Thinking ON and route
    system+user  -> attention/context layers
    Max_Thinking -> reasoning_thinking_layers (+ MoE reasoning/shared experts)
    assistant    -> conversation_style_layers
- Non-Thinking models: drop Max_Thinking completely regardless of record mode,
  and route ONLY system+user+assistant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Iterable, Iterator, Sequence

from compiler.template_engine import ChatTemplateEngine, RenderedConversation
from io_hf.dataset_streamer import FinetuneRecord, PretrainRecord
from scanner.model_scanner import ModelProfile

FALLBACK_TOKEN_RE = re.compile(r"<\|[^|]+\|>|</?[a-zA-Z0-9_]+>|\s+|\w+|[^\w\s]")


@dataclass(frozen=True)
class LayerRoutingPlan:
    """Explicit target layers and MoE routing policy for a compiled sample."""

    stage: str
    context_attention_layers: tuple[int, ...]
    knowledge_layers: tuple[int, ...]
    reasoning_thinking_layers: tuple[int, ...]
    conversation_style_layers: tuple[int, ...]
    moe_enabled: bool
    update_shared_expert: bool
    moe_top_k: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "context_attention_layers": list(self.context_attention_layers),
            "knowledge_layers": list(self.knowledge_layers),
            "reasoning_thinking_layers": list(self.reasoning_thinking_layers),
            "conversation_style_layers": list(self.conversation_style_layers),
            "moe_enabled": self.moe_enabled,
            "update_shared_expert": self.update_shared_expert,
            "moe_top_k": self.moe_top_k,
        }


@dataclass(frozen=True)
class CompiledPretrainSample:
    """Stage 1 compiled sample routed to knowledge layers (+ active MoE experts)."""

    record_id: str
    text: str
    token_ids: tuple[int, ...]
    target_layers: tuple[int, ...]
    routing: LayerRoutingPlan
    source_meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "text_len": len(self.text),
            "token_count": len(self.token_ids),
            "target_layers": list(self.target_layers),
            "routing": self.routing.to_dict(),
            "source_meta": dict(self.source_meta),
        }


@dataclass(frozen=True)
class CompiledFinetuneSample:
    """Stage 2 compiled sample with exact segment token masks and layer routing."""

    record_id: str
    original_mode: str
    effective_mode: str
    rendered: RenderedConversation
    token_ids: tuple[int, ...]
    segment_labels: tuple[str, ...]  # per-token: "context" | "thinking" | "assistant" | "special"
    context_token_indices: tuple[int, ...]
    thinking_token_indices: tuple[int, ...]
    assistant_token_indices: tuple[int, ...]
    routing: LayerRoutingPlan
    max_thinking_dropped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "original_mode": self.original_mode,
            "effective_mode": self.effective_mode,
            "max_thinking_dropped": self.max_thinking_dropped,
            "thinking_applied": self.rendered.thinking_applied,
            "renderer_backend": self.rendered.renderer_backend,
            "token_count": len(self.token_ids),
            "context_tokens": len(self.context_token_indices),
            "thinking_tokens": len(self.thinking_token_indices),
            "assistant_tokens": len(self.assistant_token_indices),
            "routing": self.routing.to_dict(),
            "full_text": self.rendered.full_text,
        }


@dataclass
class DatasetCompileStats:
    """Accumulated telemetry across compiled Stage 1 / Stage 2 streams."""

    stage: str
    is_thinking_model: bool
    records_compiled: int = 0
    thinking_records_kept: int = 0
    thinking_records_dropped: int = 0
    total_tokens: int = 0
    total_context_tokens: int = 0
    total_thinking_tokens: int = 0
    total_assistant_tokens: int = 0
    truncated_samples: int = 0
    tokenizer_backend: str = "deterministic_fallback"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "is_thinking_model": self.is_thinking_model,
            "records_compiled": self.records_compiled,
            "thinking_records_kept": self.thinking_records_kept,
            "thinking_records_dropped": self.thinking_records_dropped,
            "total_tokens": self.total_tokens,
            "total_context_tokens": self.total_context_tokens,
            "total_thinking_tokens": self.total_thinking_tokens,
            "total_assistant_tokens": self.total_assistant_tokens,
            "truncated_samples": self.truncated_samples,
            "tokenizer_backend": self.tokenizer_backend,
            "warnings": list(self.warnings),
        }

    def summary_line(self) -> str:
        return (
            f"Compile[{self.stage}] | ThinkingModel={self.is_thinking_model} | "
            f"Compiled={self.records_compiled} | ThinkKept={self.thinking_records_kept} | "
            f"ThinkDropped={self.thinking_records_dropped} | Tokens={self.total_tokens} | "
            f"Tokenizer={self.tokenizer_backend}"
        )


def _deterministic_tokenize_with_offsets(
    text: str,
    vocab_size: int,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Dependency-free deterministic tokenizer returning token IDs + char offsets."""
    modulus = max(256, vocab_size if vocab_size > 0 else 65536)
    ids: list[int] = []
    offsets: list[tuple[int, int]] = []
    for match in FALLBACK_TOKEN_RE.finditer(text):
        piece = match.group(0)
        # Deterministic FNV-1a 32-bit hash for reproducible cross-run IDs
        h = 2166136261
        for byte in piece.encode("utf-8"):
            h ^= byte
            h = (h * 16777619) & 0xFFFFFFFF
        ids.append(1 + (h % (modulus - 1)))
        offsets.append((match.start(), match.end()))
    return ids, offsets


def _encode_with_offsets(
    text: str,
    tokenizer: Any,
    vocab_size: int,
) -> tuple[list[int], list[tuple[int, int]], str]:
    """Encode text with offsets using HF/Rust tokenizer or deterministic fallback."""
    if tokenizer is not None:
        # 1. Custom callable tokenizer returning (ids, offsets)
        if callable(tokenizer) and not hasattr(tokenizer, "encode"):
            ids, offsets = tokenizer(text)
            return list(ids), list(offsets), "custom_callable"

        # 2. transformers PreTrainedTokenizerFast / PreTrainedTokenizer
        if callable(tokenizer):
            try:
                encoded = tokenizer(
                    text,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                )
                if "input_ids" in encoded and "offset_mapping" in encoded:
                    return (
                        [int(x) for x in encoded["input_ids"]],
                        [(int(s), int(e)) for s, e in encoded["offset_mapping"]],
                        "hf_fast_tokenizer",
                    )
            except Exception:
                pass

        # 3. Rust `tokenizers.Tokenizer`
        encode_fn = getattr(tokenizer, "encode", None)
        if callable(encode_fn):
            try:
                enc = encode_fn(text, add_special_tokens=False)
                if hasattr(enc, "ids") and hasattr(enc, "offsets"):
                    return (
                        [int(x) for x in enc.ids],
                        [(int(s), int(e)) for s, e in enc.offsets],
                        "rust_tokenizers",
                    )
            except Exception:
                pass

    ids, offsets = _deterministic_tokenize_with_offsets(text, vocab_size=vocab_size)
    return ids, offsets, "deterministic_fallback"


def _overlap(span_a: tuple[int, int], span_b: tuple[int, int]) -> int:
    return max(0, min(span_a[1], span_b[1]) - max(span_a[0], span_b[0]))


def _assign_token_segments(
    offsets: Sequence[tuple[int, int]],
    rendered: RenderedConversation,
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    labels: list[str] = []
    ctx_idx: list[int] = []
    think_idx: list[int] = []
    asst_idx: list[int] = []

    for tok_i, offset in enumerate(offsets):
        if offset[1] <= offset[0]:
            labels.append("special")
            continue

        if rendered.thinking_span is not None and _overlap(offset, rendered.thinking_span) > 0:
            labels.append("thinking")
            think_idx.append(tok_i)
        elif _overlap(offset, rendered.assistant_span) > 0:
            labels.append("assistant")
            asst_idx.append(tok_i)
        elif _overlap(offset, rendered.context_span) > 0:
            labels.append("context")
            ctx_idx.append(tok_i)
        else:
            labels.append("special")

    return tuple(labels), tuple(ctx_idx), tuple(think_idx), tuple(asst_idx)


class DatasetCompiler:
    """Profile-aware compiler for Stage 1 Pre-Compile and Stage 2 Fine-Compile."""

    def __init__(
        self,
        profile: ModelProfile,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        prefer_jinja2: bool = True,
    ) -> None:
        self.profile = profile
        self.tokenizer = tokenizer
        self.template_engine = ChatTemplateEngine(profile, prefer_jinja2=prefer_jinja2)
        model_max = profile.topology.max_position_embeddings
        if max_seq_len is not None and max_seq_len > 0:
            self.max_seq_len = max_seq_len
        elif model_max > 0:
            self.max_seq_len = min(model_max, 8192)
        else:
            self.max_seq_len = 4096

    def _build_routing_plan(self, stage: str, thinking_applied: bool) -> LayerRoutingPlan:
        topo = self.profile.topology
        all_layers = tuple(range(topo.num_layers))
        know = topo.zones.knowledge_layers
        reason = topo.zones.reasoning_thinking_layers if thinking_applied else ()
        style = topo.zones.conversation_style_layers

        return LayerRoutingPlan(
            stage=stage,
            context_attention_layers=all_layers,
            knowledge_layers=know,
            reasoning_thinking_layers=reason,
            conversation_style_layers=style,
            moe_enabled=topo.moe.is_moe,
            update_shared_expert=bool(topo.moe.is_moe and topo.moe.has_shared_expert),
            moe_top_k=topo.moe.top_k if topo.moe.is_moe else 0,
        )

    def compile_pretrain_record(
        self,
        record: PretrainRecord,
        stats: DatasetCompileStats | None = None,
    ) -> CompiledPretrainSample:
        """Compile a Stage 1 record targeting knowledge layers (+ active MoE experts)."""
        ids, _, tok_backend = _encode_with_offsets(
            record.text,
            tokenizer=self.tokenizer,
            vocab_size=self.profile.topology.vocab_size,
        )
        truncated = False
        if len(ids) > self.max_seq_len:
            ids = ids[: self.max_seq_len]
            truncated = True

        routing = self._build_routing_plan(stage="pretrain", thinking_applied=False)
        if stats is not None:
            stats.records_compiled += 1
            stats.total_tokens += len(ids)
            stats.tokenizer_backend = tok_backend
            if truncated:
                stats.truncated_samples += 1

        return CompiledPretrainSample(
            record_id=record.record_id,
            text=record.text,
            token_ids=tuple(ids),
            target_layers=routing.knowledge_layers,
            routing=routing,
            source_meta=dict(record.source_meta),
        )

    def compile_finetune_record(
        self,
        record: FinetuneRecord,
        stats: DatasetCompileStats | None = None,
    ) -> CompiledFinetuneSample:
        """Compile an exact-schema Stage 2 record with strict Thinking switch."""
        rendered = self.template_engine.format_training_sample(
            system=record.system,
            user=record.user,
            max_thinking=record.max_thinking,
            assistant=record.assistant,
        )

        # Defense-in-depth invariant: Non-Thinking models must NEVER carry thinking spans.
        if not self.profile.thinking.is_thinking_model:
            assert rendered.thinking_applied is False
            assert rendered.thinking_span is None

        ids, offsets, tok_backend = _encode_with_offsets(
            rendered.full_text,
            tokenizer=self.tokenizer,
            vocab_size=self.profile.topology.vocab_size,
        )
        truncated = False
        if len(ids) > self.max_seq_len:
            ids = ids[: self.max_seq_len]
            offsets = offsets[: self.max_seq_len]
            truncated = True

        labels, ctx_idx, think_idx, asst_idx = _assign_token_segments(offsets, rendered)
        if not self.profile.thinking.is_thinking_model:
            think_idx = ()

        effective_mode = "Max_Thinking" if rendered.thinking_applied else "Direct_NoThinking"
        routing = self._build_routing_plan(
            stage="finetune",
            thinking_applied=rendered.thinking_applied,
        )

        if stats is not None:
            stats.records_compiled += 1
            stats.total_tokens += len(ids)
            stats.total_context_tokens += len(ctx_idx)
            stats.total_thinking_tokens += len(think_idx)
            stats.total_assistant_tokens += len(asst_idx)
            stats.tokenizer_backend = tok_backend
            if rendered.thinking_applied:
                stats.thinking_records_kept += 1
            if rendered.thinking_dropped:
                stats.thinking_records_dropped += 1
            if truncated:
                stats.truncated_samples += 1

        return CompiledFinetuneSample(
            record_id=record.id,
            original_mode=record.mode,
            effective_mode=effective_mode,
            rendered=rendered,
            token_ids=tuple(ids),
            segment_labels=labels,
            context_token_indices=ctx_idx,
            thinking_token_indices=think_idx,
            assistant_token_indices=asst_idx,
            routing=routing,
            max_thinking_dropped=rendered.thinking_dropped,
        )

    def compile_pretrain_stream(
        self,
        records: Iterable[PretrainRecord],
        stats: DatasetCompileStats | None = None,
    ) -> Iterator[CompiledPretrainSample]:
        tracker = (
            stats
            if stats is not None
            else DatasetCompileStats(
                stage="pretrain",
                is_thinking_model=self.profile.thinking.is_thinking_model,
            )
        )
        for rec in records:
            yield self.compile_pretrain_record(rec, stats=tracker)

    def compile_finetune_stream(
        self,
        records: Iterable[FinetuneRecord],
        stats: DatasetCompileStats | None = None,
    ) -> Iterator[CompiledFinetuneSample]:
        tracker = (
            stats
            if stats is not None
            else DatasetCompileStats(
                stage="finetune",
                is_thinking_model=self.profile.thinking.is_thinking_model,
            )
        )
        for rec in records:
            yield self.compile_finetune_record(rec, stats=tracker)
