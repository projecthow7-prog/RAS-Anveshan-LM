"""Two-Stage Weight Compilation Pipeline (Pre-Compile + Fine-Compile) for Avishkar-Core v3.

Orchestrates:
1. Stage 1 — Pre-Compile (Optional with clean Auto-Skip when HF_PRETRAIN_REPO is empty):
   Streams domain knowledge into `knowledge_layers` (and active MoE domain experts).
2. Stage 2 — Fine-Compile:
   Streams exact-schema records, applies Thinking vs Non-Thinking switch + exact
   `chat_template`, traces MoE routers, and compiles segment-routed updates
   layer-by-layer into the zero-leak overlay.
3. Real Production Activations vs Explicit Synthetic Dev Mode:
   When `hf_bridge` is attached (and `synthetic_dev=False`), uses real forward
   `hidden_states_by_layer` for MoE tracing and real `(K, V*)` from
   `TargetValueSolver` (causal-LM cross-entropy loss) instead of synthetic pairs.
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
from compiler.target_value_solver import TargetValueSolveConfig, TargetValueSolver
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


@dataclass(frozen=True)
class PipelineConfig:
    """Execution limits and strategy switches for the two-stage pipeline."""

    max_pretrain_records: int | None = None
    max_finetune_records: int | None = None
    strict_finetune_schema: bool = True
    enable_moe_tracing: bool = True
    max_active_experts_per_layer: int | None = None
    synthetic_dev: bool = False
    update_config: WeightUpdateConfig = field(default_factory=WeightUpdateConfig)
    target_solve_config: TargetValueSolveConfig = field(
        default_factory=lambda: TargetValueSolveConfig(steps=3, lr=0.45, max_tokens=96)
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


def _aggregate_tokens(token_lists: Sequence[Sequence[int]], cap: int = 128) -> list[int]:
    merged: list[int] = []
    for seq in token_lists:
        for tok in seq:
            merged.append(int(tok))
            if len(merged) >= cap:
                return merged
    return merged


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
    if segment == "pretrain":
        if is_moe_layer:
            roles = ["expert"]
            if profile.topology.moe.has_shared_expert:
                roles.append("shared_expert")
            return tuple(roles)
        return ("mlp",)
    if segment == "thinking":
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

    def _compile_layer_real_kv(
        self,
        layer_index: int,
        full_token_ids: Sequence[int],
        loss_token_indices: Sequence[int] | None,
        stage: str,
        segment: str,
        target_roles: Sequence[str],
        active_experts: Sequence[int] | None,
        slot_id: int,
    ) -> LayerCompileResult:
        """Compile a single layer using real (K, V*) solved from causal-LM cross-entropy loss."""
        assert self.target_solver is not None and self.hf_bridge is not None
        roles_set = set(target_roles)
        result = LayerCompileResult(
            layer_index=layer_index,
            stage=stage,
            segment=segment,
            active_experts=(),
            skipped_experts=(),
        )

        with self.streamer.stream_layer(
            layer_index=layer_index,
            slot_id=slot_id,
            active_experts=active_experts,
            release_on_exit=True,
            include_attention=("attention" in roles_set),
            include_mlp=("mlp" in roles_set),
            include_router=False,
            include_shared_expert=("shared_expert" in roles_set),
            include_norms=False,
        ) as batch:
            result.active_experts = batch.active_expert_ids
            result.skipped_experts = batch.skipped_expert_ids

            all_targets = _select_target_params_for_role(
                spec=batch.layer_spec,
                loaded_tensors=batch.tensors,
                target_roles=target_roles,
                active_experts=batch.active_expert_ids if batch.layer_spec.is_moe_layer else None,
            )
            # ROME/MEMIT output-projection targeting: compile down_proj/w2/fc2/o_proj
            # instead of all 7 projections per layer (~3.5x fewer solves, higher locality).
            out_proj_suffixes = (
                "down_proj.weight",
                ".w2.weight",
                "fc2.weight",
                "c_proj.weight",
                "o_proj.weight",
                "out_proj.weight",
            )
            filtered_targets = [
                (p, r) for (p, r) in all_targets if p.lower().endswith(out_proj_suffixes)
            ]
            targets = filtered_targets if filtered_targets else all_targets
            print(
                f"[{stage}:{segment}] layer={layer_index} | targets={len(targets)} | solving real (K, V*)...",
                flush=True,
            )

            updates_to_commit: dict[str, Any] = {}
            for param_name, role_tag in targets:
                sol = self.target_solver.solve_for_param(
                    param_name=param_name,
                    layer_index=layer_index,
                    token_ids=full_token_ids,
                    loss_token_indices=loss_token_indices,
                )
                if sol is None:
                    # Unrouted MoE expert on this batch -> remain 100% untouched
                    continue

                weight = batch.tensors[param_name]
                updated_w, rel_delta, clipped, leak = compute_nullspace_weight_update(
                    weight=weight,
                    keys=sol.keys,
                    values=sol.target_values,
                    config=self.pipeline_config.update_config,
                )
                updates_to_commit[param_name] = updated_w
                result.updated_tensors.append(
                    TensorUpdateMetrics(
                        tensor_name=param_name,
                        layer_index=layer_index,
                        role=role_tag,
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

        return result

    def run_stage1_precompile(
        self,
        source_override: str | None = None,
        stream_loader: Callable[..., Iterator[Any]] | None = None,
    ) -> StageReport:
        """Stage 1: Stream domain corpus into knowledge layers (auto-skips if unset)."""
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
        merged_tokens = _aggregate_tokens([s.token_ids for s in samples])
        active_experts_map, preserved_ratio = self._trace_moe_if_needed(
            target_layers=knowledge_layers,
            token_ids=merged_tokens,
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

        for pos, layer_idx in enumerate(knowledge_layers):
            roles = _select_roles_for_layer(self.profile, layer_idx, segment="pretrain")
            if self.use_real_activations:
                res = self._compile_layer_real_kv(
                    layer_index=layer_idx,
                    full_token_ids=merged_tokens,
                    loss_token_indices=None,
                    stage="stage1_precompile",
                    segment="pretrain",
                    target_roles=roles,
                    active_experts=active_experts_map.get(layer_idx),
                    slot_id=pos % 2,
                )
            else:
                res = self.weight_compiler.compile_layer(
                    streamer=self.streamer,
                    layer_index=layer_idx,
                    token_ids=merged_tokens,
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
        """Stage 2: Compile exact-schema dataset with strict Thinking/Non-Thinking switch."""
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

        full_seq_tokens = _aggregate_tokens([s.token_ids for s in samples])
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

        # Primary sample indices for exact masked cross-entropy loss in real-activation mode
        lead = samples[0]
        lead_full_tokens = list(lead.token_ids)
        lead_think_indices = (
            list(lead.thinking_token_indices) if self.profile.thinking.is_thinking_model else []
        )
        lead_asst_indices = list(lead.assistant_token_indices)
        lead_ctx_indices = list(lead.context_token_indices)

        zones = self.profile.topology.zones
        context_layers = list(zones.knowledge_layers)
        thinking_layers = (
            list(zones.reasoning_thinking_layers)
            if (self.profile.thinking.is_thinking_model and thinking_tokens)
            else []
        )
        style_layers = list(zones.conversation_style_layers)

        all_target_layers = sorted(set(context_layers) | set(thinking_layers) | set(style_layers))
        trace_tokens = full_seq_tokens if self.use_real_activations else _aggregate_tokens(
            [context_tokens, thinking_tokens, assistant_tokens]
        )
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

        segment_passes: list[tuple[str, list[int], list[int], list[int] | None]] = []
        if context_tokens and context_layers:
            segment_passes.append(("context", context_layers, context_tokens, lead_ctx_indices or None))
        if thinking_tokens and thinking_layers:
            segment_passes.append(("thinking", thinking_layers, thinking_tokens, lead_think_indices or None))
        if assistant_tokens and style_layers:
            segment_passes.append(("assistant", style_layers, assistant_tokens, lead_asst_indices or None))

        slot_cursor = 0
        for segment_name, layer_list, seg_tokens, loss_idx in segment_passes:
            for layer_idx in layer_list:
                roles = _select_roles_for_layer(self.profile, layer_idx, segment=segment_name)
                if self.use_real_activations:
                    res = self._compile_layer_real_kv(
                        layer_index=layer_idx,
                        full_token_ids=lead_full_tokens,
                        loss_token_indices=loss_idx,
                        stage="stage2_finecompile",
                        segment=segment_name,
                        target_roles=roles,
                        active_experts=active_experts_map.get(layer_idx),
                        slot_id=slot_cursor % 2,
                    )
                else:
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
