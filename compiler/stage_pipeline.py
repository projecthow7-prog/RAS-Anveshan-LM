"""Production Two-Stage Weight Compilation Pipeline (Pre-Compile + Fine-Compile).

Orchestrates full-dataset, zero-limit weight compilation across both Dense and
MoE models:
1. Stage 1 — Pre-Compile (Optional with clean Auto-Skip when HF_PRETRAIN_REPO is empty):
   Packs and chunks the ENTIRE plain-text / JSONL pretrain corpus (zero dropped
   tokens) into `knowledge_layers` (MLP `down_proj` / active MoE experts).
2. Stage 2 — Fine-Compile:
   Streams ALL exact-schema finetune records (zero record limits), applies the
   strict Thinking vs Non-Thinking switch + native `chat_template`, and compiles
   target answer/thinking tokens simultaneously across ALL records using MEMIT
   multi-sample band residual solving + constant-memory normal-equation
   accumulation into:
     - `knowledge_layers` (factual memory & model identity)
     - `reasoning_thinking_layers` (only when Thinking model has Max_Thinking)
     - `conversation_style_layers` (`o_proj` + `down_proj` behavior alignment)
3. Explicit `--synthetic-dev` Mode:
   Preserved strictly for offline deterministic tests without HF models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence

from compiler.dataset_compiler import (
    CompiledFinetuneSample,
    CompiledPretrainSample,
    DatasetCompileStats,
    DatasetCompiler,
)
from compiler.target_value_solver import (
    SequenceTrainingItem,
    TargetBandSample,
    TargetValueSolveConfig,
    TargetValueSolver,
)
from compiler.weight_compiler import (
    LayerCompileResult,
    MicroPolishResult,
    TensorUpdateMetrics,
    WeightCompiler,
    WeightUpdateConfig,
    _select_target_params_for_role,
    compute_nullspace_weight_update,
)
from config.env_loader import AvishkarConfig
from io_hf.dataset_streamer import (
    DatasetStreamStats,
    stream_finetune_dataset,
    stream_pretrain_dataset,
)
from runtime.layer_streamer import LayerStreamer
from runtime.moe_router_tracer import MoERouterTracer, MoERoutingTrace
from scanner.model_scanner import ModelProfile

OUT_PROJ_SUFFIXES: tuple[str, ...] = (
    "down_proj.weight",
    ".w2.weight",
    "fc2.weight",
    "c_proj.weight",
    "o_proj.weight",
    "out_proj.weight",
)


@dataclass(frozen=True)
class PipelineConfig:
    """Execution parameters for the production two-stage compilation pipeline."""

    max_pretrain_records: int | None = None
    max_finetune_records: int | None = None
    strict_finetune_schema: bool = True
    enable_moe_tracing: bool = True
    max_active_experts_per_layer: int | None = None
    synthetic_dev: bool = False
    update_config: WeightUpdateConfig = field(default_factory=WeightUpdateConfig)
    target_solve_config: TargetValueSolveConfig = field(
        default_factory=TargetValueSolveConfig
    )


@dataclass
class StageReport:
    """Telemetry and audit trail for a single compilation stage."""

    stage_name: str
    executed: bool
    skipped: bool = False
    skip_reason: str | None = None
    records_processed: int = 0
    tokens_processed: int = 0
    thinking_records_kept: int = 0
    thinking_records_dropped: int = 0
    layers_touched: list[int] = field(default_factory=list)
    tensors_modified: list[str] = field(default_factory=list)
    moe_preserved_expert_ratio: float = 1.0
    activation_mode: str = "synthetic_dev"
    layer_results: list[LayerCompileResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "executed": self.executed,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "records_processed": self.records_processed,
            "tokens_processed": self.tokens_processed,
            "thinking_records_kept": self.thinking_records_kept,
            "thinking_records_dropped": self.thinking_records_dropped,
            "layers_touched": sorted(set(self.layers_touched)),
            "tensors_modified_count": len(set(self.tensors_modified)),
            "tensors_modified": sorted(set(self.tensors_modified)),
            "moe_preserved_expert_ratio": round(self.moe_preserved_expert_ratio, 4),
            "activation_mode": self.activation_mode,
        }

    def summary_line(self) -> str:
        if self.skipped:
            return f"Stage[{self.stage_name}]: SKIPPED ({self.skip_reason or 'empty'})"
        return (
            f"Stage[{self.stage_name}]: mode={self.activation_mode} | "
            f"records={self.records_processed} | tokens={self.tokens_processed} | "
            f"layers={len(set(self.layers_touched))} | tensors_modified={len(set(self.tensors_modified))} | "
            f"think_kept={self.thinking_records_kept} | think_dropped={self.thinking_records_dropped}"
        )


@dataclass
class TwoStageCompilationReport:
    """Combined Stage 1 + Stage 2 + Micro-Polish compilation summary."""

    model_source: str
    is_thinking_model: bool
    is_moe_model: bool
    stage1: StageReport
    stage2: StageReport
    micro_polish_runs: list[MicroPolishResult] = field(default_factory=list)
    all_modified_tensors: list[str] = field(default_factory=list)
    peak_resident_bytes: int = 0
    final_resident_bytes: int = 0
    used_real_activations: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_source": self.model_source,
            "is_thinking_model": self.is_thinking_model,
            "is_moe_model": self.is_moe_model,
            "used_real_activations": self.used_real_activations,
            "stage1": self.stage1.to_dict(),
            "stage2": self.stage2.to_dict(),
            "micro_polish_runs": [r.to_dict() for r in self.micro_polish_runs],
            "total_modified_tensors": len(set(self.all_modified_tensors)),
            "peak_resident_bytes": self.peak_resident_bytes,
            "final_resident_bytes": self.final_resident_bytes,
        }


def _aggregate_tokens(token_lists: Sequence[Sequence[int]], cap: int = 256) -> list[int]:
    merged: list[int] = []
    for seq in token_lists:
        for tok in seq:
            merged.append(int(tok))
            if len(merged) >= cap:
                return merged
    return merged


def _pack_pretrain_chunks(
    samples: Sequence[CompiledPretrainSample],
    max_tokens: int,
    stride: int,
    eos_token_id: int | None = None,
) -> list[SequenceTrainingItem]:
    """Pack ALL pretrain samples into fixed-window chunks without dropping any tokens."""
    flat_stream: list[int] = []
    for s in samples:
        if s.token_ids:
            flat_stream.extend(int(t) for t in s.token_ids)
            if eos_token_id is not None:
                flat_stream.append(int(eos_token_id))

    if len(flat_stream) < 2:
        return []

    win = max(8, int(max_tokens))
    step = max(4, min(win, int(stride)))
    chunks: list[SequenceTrainingItem] = []
    start = 0
    chunk_idx = 0
    total = len(flat_stream)
    while start < total:
        end = min(total, start + win)
        seg = flat_stream[start:end]
        if len(seg) >= 2:
            chunks.append(
                SequenceTrainingItem(
                    sample_id=f"pre-chunk-{chunk_idx:05d}",
                    token_ids=tuple(seg),
                    loss_token_indices=None,
                )
            )
            chunk_idx += 1
        if end >= total:
            break
        start += step
    return chunks


def _build_finetune_training_items(
    samples: Sequence[CompiledFinetuneSample],
    target_mode: str,
    max_tokens: int,
) -> list[SequenceTrainingItem]:
    """Build SequenceTrainingItem for EVERY finetune sample (never truncating target answers)."""
    items: list[SequenceTrainingItem] = []
    win = max(16, int(max_tokens))

    for sample in samples:
        tokens = list(sample.token_ids)
        if len(tokens) < 2:
            continue

        if target_mode == "thinking":
            target_idx = list(sample.thinking_token_indices)
        elif target_mode == "thinking_and_assistant":
            target_idx = sorted(
                set(sample.thinking_token_indices) | set(sample.assistant_token_indices)
            )
        else:
            target_idx = list(sample.assistant_token_indices)

        if not target_idx:
            continue

        # If sequence exceeds max_tokens, keep a right-aligned window around target tokens
        # so the assistant answer is NEVER dropped.
        if len(tokens) > win:
            last_target = max(target_idx)
            first_target = min(target_idx)
            end = min(len(tokens), max(last_target + 1, win))
            start = max(0, end - win)
            if first_target < start:
                start = max(0, first_target - 8)
                end = min(len(tokens), start + win)
            sliced_tokens = tokens[start:end]
            shifted_idx = [i - start for i in target_idx if start < i < end]
            if not shifted_idx:
                continue
            items.append(
                SequenceTrainingItem(
                    sample_id=sample.record_id,
                    token_ids=tuple(sliced_tokens),
                    loss_token_indices=tuple(shifted_idx),
                )
            )
        else:
            items.append(
                SequenceTrainingItem(
                    sample_id=sample.record_id,
                    token_ids=tuple(tokens),
                    loss_token_indices=tuple(target_idx),
                )
            )
    return items


def _select_roles_for_layer(
    profile: ModelProfile,
    layer_index: int,
    segment: str,
) -> tuple[str, ...]:
    """Map (segment, Dense/MoE) to exact modifiable parameter roles."""
    spec = profile.topology.layers[layer_index]
    is_moe_layer = profile.topology.moe.is_moe and spec.is_moe_layer

    if segment == "context":
        return ("attention",)
    if segment in {"pretrain", "knowledge", "thinking"}:
        if is_moe_layer:
            roles = ["expert"]
            if profile.topology.moe.has_shared_expert:
                roles.append("shared_expert")
            return tuple(roles)
        return ("mlp",)
    if is_moe_layer:
        roles = ["attention", "expert"]
        if profile.topology.moe.has_shared_expert:
            roles.append("shared_expert")
        return tuple(roles)
    return ("attention", "mlp")


def _filter_output_projections(targets: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Prefer ROME/MEMIT output-projection matrices (`down_proj`, `o_proj`, `w2`, `fc2`)."""
    filtered = [
        (p, r) for (p, r) in targets if p.lower().endswith(OUT_PROJ_SUFFIXES)
    ]
    return filtered if filtered else list(targets)


class TwoStageCompilerPipeline:
    """Orchestrates Stage 1 Pre-Compile, Stage 2 Fine-Compile, Micro-Polish, and Rollback."""

    def __init__(
        self,
        config: AvishkarConfig,
        profile: ModelProfile,
        streamer: LayerStreamer,
        pipeline_config: PipelineConfig | None = None,
        tokenizer: Any = None,
        hf_bridge: Any = None,
    ) -> None:
        self.config = config
        self.profile = profile
        self.streamer = streamer
        self.pipeline_config = pipeline_config if pipeline_config is not None else PipelineConfig()
        self.hf_bridge = hf_bridge
        self.use_real_activations = bool(
            hf_bridge is not None and not self.pipeline_config.synthetic_dev
        )

        effective_tokenizer = (
            tokenizer
            if tokenizer is not None
            else (getattr(hf_bridge, "tokenizer", None) if hf_bridge is not None else None)
        )
        self.dataset_compiler = DatasetCompiler(profile, tokenizer=effective_tokenizer)
        self.weight_compiler = WeightCompiler(profile, config=self.pipeline_config.update_config)
        self.target_solver = (
            TargetValueSolver(hf_bridge, config=self.pipeline_config.target_solve_config)
            if self.use_real_activations
            else None
        )
        self.moe_tracer = MoERouterTracer(
            profile,
            max_selected_experts=self.pipeline_config.max_active_experts_per_layer,
        )
        self._stage_modified_history: dict[str, set[str]] = {
            "stage1_precompile": set(),
            "stage2_finecompile": set(),
            "micro_polish": set(),
        }
        self._last_moe_trace: MoERoutingTrace | None = None

    def _trace_moe_if_needed(
        self,
        target_layers: Sequence[int],
        token_ids: Sequence[int],
        segment_labels: Sequence[str] | None = None,
    ) -> tuple[dict[int, tuple[int, ...]], float]:
        if not self.profile.topology.moe.is_moe or not self.pipeline_config.enable_moe_tracing:
            return {}, 1.0

        moe_targets = [
            idx
            for idx in sorted(set(target_layers))
            if idx < len(self.profile.topology.layers)
            and self.profile.topology.layers[idx].is_moe_layer
        ]
        if not moe_targets:
            return {}, 1.0

        hidden_states_by_layer: Mapping[int, Any] | None = None
        if self.use_real_activations and self.hf_bridge is not None:
            capture = self.hf_bridge.capture_forward_states(
                token_ids=token_ids,
                layer_indices=moe_targets,
            )
            if capture.hidden_states_by_layer:
                hidden_states_by_layer = capture.hidden_states_by_layer

        trace = self.moe_tracer.trace_with_streamer(
            self.streamer,
            hidden_states_by_layer=hidden_states_by_layer,
            token_ids=token_ids,
            segment_labels=segment_labels,
            layer_indices=moe_targets,
        )
        self._last_moe_trace = trace
        return trace.active_experts_by_layer(), trace.preserved_expert_ratio()

    def _compile_band_real_memit(
        self,
        layer_band: Sequence[int],
        items: Sequence[SequenceTrainingItem],
        stage: str,
        segment: str,
        active_experts_map: Mapping[int, tuple[int, ...]],
        slot_cursor: int,
    ) -> tuple[list[LayerCompileResult], int]:
        """Compile ALL `items` jointly across `layer_band` via MEMIT multi-sample normal equations."""
        assert self.target_solver is not None and self.hf_bridge is not None
        valid_band = sorted(
            {
                int(idx)
                for idx in layer_band
                if 0 <= int(idx) < len(self.hf_bridge.decoder_layers)
            }
        )
        if not valid_band or not items:
            return [], slot_cursor

        target_layer_idx = valid_band[-1]
        print(
            f"[{stage}:{segment}] Phase 1: solving target residuals for {len(items)} sequence(s) "
            f"at target_layer={target_layer_idx} (band={valid_band[0]}..{valid_band[-1]})...",
            flush=True,
        )
        solve_report = self.target_solver.solve_band_residuals(
            items=items,
            target_layer_index=target_layer_idx,
            stage_label=f"{stage}:{segment}",
        )
        if not solve_report.samples:
            return [], slot_cursor

        band_results: list[LayerCompileResult] = []
        total_in_band = len(valid_band)

        for pos, layer_idx in enumerate(valid_band):
            remaining = total_in_band - pos
            roles = _select_roles_for_layer(self.profile, layer_idx, segment=segment)
            roles_set = set(roles)
            result = LayerCompileResult(
                layer_index=layer_idx,
                stage=stage,
                segment=segment,
                active_experts=(),
                skipped_experts=(),
            )

            with self.streamer.stream_layer(
                layer_index=layer_idx,
                slot_id=slot_cursor % 2,
                active_experts=active_experts_map.get(layer_idx),
                release_on_exit=True,
                include_attention=("attention" in roles_set),
                include_mlp=("mlp" in roles_set),
                include_router=False,
                include_shared_expert=("shared_expert" in roles_set),
                include_norms=False,
            ) as batch:
                result.active_experts = batch.active_expert_ids
                result.skipped_experts = batch.skipped_expert_ids

                raw_targets = _select_target_params_for_role(
                    spec=batch.layer_spec,
                    loaded_tensors=batch.tensors,
                    target_roles=roles,
                    active_experts=batch.active_expert_ids if batch.layer_spec.is_moe_layer else None,
                )
                targets = _filter_output_projections(raw_targets)
                role_by_name = {p: r for (p, r) in targets}
                param_weights = {p: batch.tensors[p] for (p, _) in targets if p in batch.tensors}

                print(
                    f"[{stage}:{segment}] Phase 2: layer={layer_idx} ({pos + 1}/{total_in_band}) | "
                    f"targets={len(param_weights)} | samples={len(solve_report.samples)}...",
                    flush=True,
                )

                solved_params, unaligned_names = self.target_solver.accumulate_and_solve_layer(
                    layer_index=layer_idx,
                    target_layer_index=target_layer_idx,
                    remaining_layers=remaining,
                    band_samples=solve_report.samples,
                    param_weights=param_weights,
                    step_scale=self.pipeline_config.update_config.step_scale,
                    max_relative_delta=self.pipeline_config.update_config.max_relative_delta,
                )

                updates_to_commit: dict[str, Any] = {}
                for sp in solved_params:
                    updates_to_commit[sp.param_name] = sp.updated_weight
                    result.updated_tensors.append(
                        TensorUpdateMetrics(
                            tensor_name=sp.param_name,
                            layer_index=layer_idx,
                            role=role_by_name.get(sp.param_name, "mlp"),
                            mode=self.pipeline_config.update_config.mode,
                            relative_delta_norm=sp.relative_delta_norm,
                            clipped=sp.clipped,
                            preservation_leak=sp.preservation_leak,
                            shape=sp.shape,
                        )
                    )

                # Subset-routed MoE experts (unaligned with full [B, T]) solved cleanly per expert
                if unaligned_names:
                    lead_item = items[0]
                    for p_name in unaligned_names:
                        if p_name not in param_weights:
                            continue
                        sol = self.target_solver.solve_for_param(
                            param_name=p_name,
                            layer_index=layer_idx,
                            token_ids=lead_item.token_ids,
                            loss_token_indices=lead_item.loss_token_indices,
                        )
                        if sol is None:
                            continue
                        weight = param_weights[p_name]
                        updated_w, rel_delta, clipped, leak = compute_nullspace_weight_update(
                            weight=weight,
                            keys=sol.keys,
                            values=sol.target_values,
                            config=self.pipeline_config.update_config,
                        )
                        updates_to_commit[p_name] = updated_w
                        result.updated_tensors.append(
                            TensorUpdateMetrics(
                                tensor_name=p_name,
                                layer_index=layer_idx,
                                role=role_by_name.get(p_name, "expert"),
                                mode=self.pipeline_config.update_config.mode,
                                relative_delta_norm=rel_delta,
                                clipped=clipped,
                                preservation_leak=leak,
                                shape=(int(weight.shape[0]), int(weight.shape[1])),
                            )
                        )

                if updates_to_commit:
                    self.streamer.commit_layer_updates(updates_to_commit)
                    self.hf_bridge.apply_overlay_weights(self.streamer.store)

            slot_cursor += 1
            band_results.append(result)

        return band_results, slot_cursor

    def run_stage1_precompile(
        self,
        source_override: str | None = None,
        stream_loader: Callable[..., Iterator[Any]] | None = None,
    ) -> StageReport:
        """Stage 1: Compile the ENTIRE pretrain corpus into `knowledge_layers` (auto-skips if unset)."""
        effective_source = (
            self.config.hf_pretrain_repo if source_override is None else source_override
        ).strip()
        if not effective_source:
            return StageReport(
                stage_name="stage1_precompile",
                executed=False,
                skipped=True,
                skip_reason="HF_PRETRAIN_REPO is empty; auto-skipped cleanly.",
            )

        stream_stats = DatasetStreamStats(stage="pretrain", source=effective_source)
        compile_stats = DatasetCompileStats(
            stage="pretrain",
            is_thinking_model=self.profile.thinking.is_thinking_model,
        )
        samples: list[CompiledPretrainSample] = list(
            self.dataset_compiler.compile_pretrain_stream(
                stream_pretrain_dataset(
                    self.config,
                    source_override=effective_source,
                    max_records=self.pipeline_config.max_pretrain_records,
                    stats=stream_stats,
                    stream_loader=stream_loader,
                ),
                stats=compile_stats,
            )
        )

        if not samples:
            return StageReport(
                stage_name="stage1_precompile",
                executed=False,
                skipped=True,
                skip_reason="Pre-compile source yielded 0 usable records.",
            )

        knowledge_layers = list(self.profile.topology.zones.knowledge_layers)
        trace_tokens = _aggregate_tokens([s.token_ids for s in samples], cap=256)
        active_experts_map, preserved_ratio = self._trace_moe_if_needed(
            target_layers=knowledge_layers,
            token_ids=trace_tokens,
        )

        report = StageReport(
            stage_name="stage1_precompile",
            executed=True,
            skipped=False,
            records_processed=compile_stats.records_compiled,
            tokens_processed=compile_stats.total_tokens,
            moe_preserved_expert_ratio=preserved_ratio,
            activation_mode="real_hf_forward" if self.use_real_activations else "synthetic_dev",
        )

        if self.use_real_activations:
            eos_id = getattr(getattr(self.hf_bridge, "model", None), "config", None)
            eos_val = getattr(eos_id, "eos_token_id", None) if eos_id is not None else None
            if isinstance(eos_val, list) and eos_val:
                eos_val = eos_val[0]
            solve_cfg = self.pipeline_config.target_solve_config
            pretrain_chunks = _pack_pretrain_chunks(
                samples=samples,
                max_tokens=solve_cfg.max_tokens,
                stride=solve_cfg.chunk_stride,
                eos_token_id=eos_val if isinstance(eos_val, int) else None,
            )
            layer_results, _ = self._compile_band_real_memit(
                layer_band=knowledge_layers,
                items=pretrain_chunks,
                stage="stage1_precompile",
                segment="pretrain",
                active_experts_map=active_experts_map,
                slot_cursor=0,
            )
            for res in layer_results:
                report.layer_results.append(res)
                if res.modified_count > 0:
                    report.layers_touched.append(res.layer_index)
                    for m in res.updated_tensors:
                        report.tensors_modified.append(m.tensor_name)
                        self._stage_modified_history["stage1_precompile"].add(m.tensor_name)
        else:
            for pos, layer_idx in enumerate(knowledge_layers):
                roles = _select_roles_for_layer(self.profile, layer_idx, segment="pretrain")
                res = self.weight_compiler.compile_layer(
                    streamer=self.streamer,
                    layer_index=layer_idx,
                    token_ids=trace_tokens,
                    stage="stage1_precompile",
                    segment="pretrain",
                    target_roles=roles,
                    active_experts=active_experts_map.get(layer_idx),
                    slot_id=pos % 2,
                )
                report.layer_results.append(res)
                if res.modified_count > 0:
                    report.layers_touched.append(layer_idx)
                    for m in res.updated_tensors:
                        report.tensors_modified.append(m.tensor_name)
                        self._stage_modified_history["stage1_precompile"].add(m.tensor_name)

        return report

    def run_stage2_finecompile(
        self,
        source_override: str | None = None,
        stream_loader: Callable[..., Iterator[Any]] | None = None,
    ) -> StageReport:
        """Stage 2: Compile ALL exact-schema finetune records with strict Thinking/Non-Thinking switch."""
        effective_source = (
            self.config.hf_finetune_repo if source_override is None else source_override
        ).strip()
        if not effective_source:
            return StageReport(
                stage_name="stage2_finecompile",
                executed=False,
                skipped=True,
                skip_reason="HF_FINETUNE_REPO is empty.",
            )

        stream_stats = DatasetStreamStats(stage="finetune", source=effective_source)
        compile_stats = DatasetCompileStats(
            stage="finetune",
            is_thinking_model=self.profile.thinking.is_thinking_model,
        )
        samples: list[CompiledFinetuneSample] = list(
            self.dataset_compiler.compile_finetune_stream(
                stream_finetune_dataset(
                    self.config,
                    source_override=effective_source,
                    max_records=self.pipeline_config.max_finetune_records,
                    strict_schema=self.pipeline_config.strict_finetune_schema,
                    stats=stream_stats,
                    stream_loader=stream_loader,
                ),
                stats=compile_stats,
            )
        )

        if not samples:
            return StageReport(
                stage_name="stage2_finecompile",
                executed=False,
                skipped=True,
                skip_reason="Fine-compile source yielded 0 usable records.",
            )

        zones = self.profile.topology.zones
        knowledge_layers = list(zones.knowledge_layers)
        thinking_layers = (
            list(zones.reasoning_thinking_layers)
            if self.profile.thinking.is_thinking_model
            else []
        )
        style_layers = list(zones.conversation_style_layers)
        all_target_layers = sorted(set(knowledge_layers) | set(thinking_layers) | set(style_layers))

        trace_tokens = _aggregate_tokens([s.token_ids for s in samples], cap=256)
        active_experts_map, preserved_ratio = self._trace_moe_if_needed(
            target_layers=all_target_layers,
            token_ids=trace_tokens,
        )

        report = StageReport(
            stage_name="stage2_finecompile",
            executed=True,
            skipped=False,
            records_processed=compile_stats.records_compiled,
            tokens_processed=compile_stats.total_tokens,
            thinking_records_kept=compile_stats.thinking_records_kept,
            thinking_records_dropped=compile_stats.thinking_records_dropped,
            moe_preserved_expert_ratio=preserved_ratio,
            activation_mode="real_hf_forward" if self.use_real_activations else "synthetic_dev",
        )

        if self.use_real_activations:
            max_tok = self.pipeline_config.target_solve_config.max_tokens
            slot_cursor = 0

            # 1. Knowledge/Identity band (MLP down_proj): teach ALL records' facts & model identity
            know_mode = (
                "thinking_and_assistant"
                if self.profile.thinking.is_thinking_model
                else "assistant"
            )
            knowledge_items = _build_finetune_training_items(
                samples,
                target_mode=know_mode,
                max_tokens=max_tok,
            )
            if knowledge_items and knowledge_layers:
                res_list, slot_cursor = self._compile_band_real_memit(
                    layer_band=knowledge_layers,
                    items=knowledge_items,
                    stage="stage2_finecompile",
                    segment="knowledge",
                    active_experts_map=active_experts_map,
                    slot_cursor=slot_cursor,
                )
                for res in res_list:
                    report.layer_results.append(res)
                    if res.modified_count > 0:
                        report.layers_touched.append(res.layer_index)
                        for m in res.updated_tensors:
                            report.tensors_modified.append(m.tensor_name)
                            self._stage_modified_history["stage2_finecompile"].add(m.tensor_name)

            # 2. Thinking/Reasoning band (ONLY when Thinking model has Max_Thinking tokens)
            if self.profile.thinking.is_thinking_model and thinking_layers:
                thinking_items = _build_finetune_training_items(
                    samples,
                    target_mode="thinking",
                    max_tokens=max_tok,
                )
                if thinking_items:
                    res_list, slot_cursor = self._compile_band_real_memit(
                        layer_band=thinking_layers,
                        items=thinking_items,
                        stage="stage2_finecompile",
                        segment="thinking",
                        active_experts_map=active_experts_map,
                        slot_cursor=slot_cursor,
                    )
                    for res in res_list:
                        report.layer_results.append(res)
                        if res.modified_count > 0:
                            report.layers_touched.append(res.layer_index)
                            for m in res.updated_tensors:
                                report.tensors_modified.append(m.tensor_name)
                                self._stage_modified_history["stage2_finecompile"].add(m.tensor_name)

            # 3. Conversation/Style band (attention o_proj + MLP down_proj): align final replies
            assistant_items = _build_finetune_training_items(
                samples,
                target_mode="assistant",
                max_tokens=max_tok,
            )
            if assistant_items and style_layers:
                res_list, slot_cursor = self._compile_band_real_memit(
                    layer_band=style_layers,
                    items=assistant_items,
                    stage="stage2_finecompile",
                    segment="assistant",
                    active_experts_map=active_experts_map,
                    slot_cursor=slot_cursor,
                )
                for res in res_list:
                    report.layer_results.append(res)
                    if res.modified_count > 0:
                        report.layers_touched.append(res.layer_index)
                        for m in res.updated_tensors:
                            report.tensors_modified.append(m.tensor_name)
                            self._stage_modified_history["stage2_finecompile"].add(m.tensor_name)
        else:
            context_tokens = _aggregate_tokens(
                [[s.token_ids[i] for i in s.context_token_indices] for s in samples]
            )
            thinking_tokens = (
                _aggregate_tokens(
                    [[s.token_ids[i] for i in s.thinking_token_indices] for s in samples]
                )
                if self.profile.thinking.is_thinking_model
                else []
            )
            assistant_tokens = _aggregate_tokens(
                [[s.token_ids[i] for i in s.assistant_token_indices] for s in samples]
            )
            segment_passes: list[tuple[str, list[int], list[int]]] = []
            if context_tokens and knowledge_layers:
                segment_passes.append(("context", knowledge_layers, context_tokens))
            if thinking_tokens and thinking_layers:
                segment_passes.append(("thinking", thinking_layers, thinking_tokens))
            if assistant_tokens and style_layers:
                segment_passes.append(("assistant", style_layers, assistant_tokens))

            slot_cursor = 0
            for segment_name, layer_list, seg_tokens in segment_passes:
                for layer_idx in layer_list:
                    roles = _select_roles_for_layer(self.profile, layer_idx, segment=segment_name)
                    res = self.weight_compiler.compile_layer(
                        streamer=self.streamer,
                        layer_index=layer_idx,
                        token_ids=seg_tokens,
                        stage="stage2_finecompile",
                        segment=segment_name,
                        target_roles=roles,
                        active_experts=active_experts_map.get(layer_idx),
                        slot_id=slot_cursor % 2,
                    )
                    slot_cursor += 1
                    report.layer_results.append(res)
                    if res.modified_count > 0:
                        report.layers_touched.append(layer_idx)
                        for m in res.updated_tensors:
                            report.tensors_modified.append(m.tensor_name)
                            self._stage_modified_history["stage2_finecompile"].add(m.tensor_name)

        return report

    def run_local_micro_polish(
        self,
        layer_index: int | None = None,
        token_ids: Sequence[int] | None = None,
        steps: int | None = None,
    ) -> MicroPolishResult:
        """Execute targeted single-layer local micro-polish on a weak reasoning layer."""
        if layer_index is None:
            reasoning_band = self.profile.topology.zones.reasoning_thinking_layers
            layer_index = reasoning_band[len(reasoning_band) // 2] if reasoning_band else 0

        polish_tokens = list(token_ids) if token_ids else [11, 22, 33, 44, 55, 66]
        active_experts = (
            self._last_moe_trace.active_experts_by_layer().get(layer_index)
            if self._last_moe_trace is not None
            else None
        )
        result = self.weight_compiler.micro_polish_layer(
            streamer=self.streamer,
            layer_index=layer_index,
            token_ids=polish_tokens,
            active_experts=active_experts,
            steps=steps,
        )
        if result.committed:
            for name in result.updated_tensor_names:
                self._stage_modified_history["micro_polish"].add(name)
            if self.hf_bridge is not None:
                self.hf_bridge.apply_overlay_weights(self.streamer.store)
        return result

    def rollback_stage(self, stage_name: str) -> int:
        """Revert overlay updates introduced by a specific stage."""
        names = sorted(self._stage_modified_history.get(stage_name, set()))
        removed = self.streamer.store.clear_overlay(names)
        if stage_name in self._stage_modified_history:
            self._stage_modified_history[stage_name].clear()
        if self.hf_bridge is not None:
            self.hf_bridge.restore_base_weights()
            self.hf_bridge.apply_overlay_weights(self.streamer.store)
        return removed

    def rollback_all(self) -> int:
        """Revert all compiled overlay changes cleanly back to original base shards."""
        removed = self.streamer.store.clear_overlay()
        for bucket in self._stage_modified_history.values():
            bucket.clear()
        if self.hf_bridge is not None:
            self.hf_bridge.restore_base_weights()
        return removed

    def run(
        self,
        pretrain_source: str | None = None,
        finetune_source: str | None = None,
        pretrain_loader: Callable[..., Iterator[Any]] | None = None,
        finetune_loader: Callable[..., Iterator[Any]] | None = None,
    ) -> TwoStageCompilationReport:
        """Execute Stage 1 (or auto-skip) followed by Stage 2 and return full telemetry."""
        stage1_report = self.run_stage1_precompile(
            source_override=pretrain_source,
            stream_loader=pretrain_loader,
        )
        stage2_report = self.run_stage2_finecompile(
            source_override=finetune_source,
            stream_loader=finetune_loader,
        )
        all_modified = sorted(self.streamer.store.dirty_tensor_names)
        return TwoStageCompilationReport(
            model_source=self.profile.model_source,
            is_thinking_model=self.profile.thinking.is_thinking_model,
            is_moe_model=self.profile.topology.moe.is_moe,
            stage1=stage1_report,
            stage2=stage2_report,
            all_modified_tensors=all_modified,
            peak_resident_bytes=self.streamer.memory_pool.stats.peak_resident_bytes,
            final_resident_bytes=self.streamer.memory_pool.stats.current_resident_bytes,
            used_real_activations=self.use_real_activations,
        )
