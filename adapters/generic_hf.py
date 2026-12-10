"""Universal Hugging Face Transformer & MoE adapter plugin for Avishkar-Core v3.

Handles standard Dense and MoE causal LLMs (Qwen, Llama, DeepSeek, Mixtral,
Gemma, Phi, Mistral, GPT-NeoX, GPT-2, Falcon, and multimodal text backbones)
purely from `config.json` and tensor-name graph inspection without hardcoding
a single model family.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from typing import Any, Mapping, Sequence

from adapters.base_adapter import (
    BaseModelAdapter,
    LayerSpec,
    ModelTopology,
    MoESpec,
    compute_default_layer_zones,
)

# Ordered from most specific (multimodal/nested) to generic transformer stacks
LAYER_INDEX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "language_model.model.layers.{layer}.",
        re.compile(r"^(language_model\.model\.layers\.)(\d+)\.(.+)$"),
    ),
    (
        "model.language_model.layers.{layer}.",
        re.compile(r"^(model\.language_model\.layers\.)(\d+)\.(.+)$"),
    ),
    (
        "model.layers.{layer}.",
        re.compile(r"^(model\.layers\.)(\d+)\.(.+)$"),
    ),
    (
        "model.decoder.layers.{layer}.",
        re.compile(r"^(model\.decoder\.layers\.)(\d+)\.(.+)$"),
    ),
    (
        "transformer.h.{layer}.",
        re.compile(r"^(transformer\.h\.)(\d+)\.(.+)$"),
    ),
    (
        "transformer.layers.{layer}.",
        re.compile(r"^(transformer\.layers\.)(\d+)\.(.+)$"),
    ),
    (
        "gpt_neox.layers.{layer}.",
        re.compile(r"^(gpt_neox\.layers\.)(\d+)\.(.+)$"),
    ),
    (
        "backbone.layers.{layer}.",
        re.compile(r"^(backbone\.layers\.)(\d+)\.(.+)$"),
    ),
    (
        "layers.{layer}.",
        re.compile(r"^(layers\.)(\d+)\.(.+)$"),
    ),
)

EXPERT_ID_PATTERN = re.compile(
    r"(?:experts|routed_experts|block_sparse_moe\.experts|mlp\.experts)\.(\d+)\."
)
SHARED_EXPERT_TOKENS = ("shared_expert", "shared_experts", "shared_mlp")
ROUTER_PATTERNS = (
    re.compile(r"(?:^|\.)(?:block_sparse_moe|moe|mlp|feed_forward)\.gate\.(?:weight|bias)$"),
    re.compile(r"(?:^|\.)(?:router|gate_router|moe_gate)\.(?:weight|bias)$"),
    re.compile(r"(?:^|\.)shared_expert_gate\.(?:weight|bias)$"),
)
ATTN_TOKENS = (
    "self_attn",
    "attention",
    ".attn.",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "c_attn",
    "query_key_value",
    "wqkv",
)
MLP_TOKENS = (
    ".mlp.",
    "feed_forward",
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "fc1",
    "fc2",
    "c_fc",
    "c_proj",
    "w1",
    "w2",
    "w3",
)
NORM_TOKENS = ("layernorm", "layer_norm", "rms_norm", "rmsnorm", ".ln_", ".norm.")


def _unwrap_text_config(config_dict: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = config_dict.get("text_config")
    if isinstance(nested, Mapping) and nested:
        merged = dict(config_dict)
        merged.update(nested)
        return merged
    return config_dict


def _pick_int(cfg: Mapping[str, Any], keys: Sequence[str], default: int = 0) -> int:
    for key in keys:
        val = cfg.get(key)
        if isinstance(val, bool):
            continue
        if isinstance(val, int) and val >= 0:
            return val
    return default


def _extract_layer_match(tensor_name: str) -> tuple[str, int, str] | None:
    for template, pattern in LAYER_INDEX_PATTERNS:
        match = pattern.match(tensor_name)
        if match:
            return template, int(match.group(2)), match.group(3)
    return None


def _is_router_param(subpath: str) -> bool:
    lower = subpath.lower()
    if any(tok in lower for tok in SHARED_EXPERT_TOKENS):
        return "gate" in lower and "proj" not in lower
    return any(pat.search(lower) for pat in ROUTER_PATTERNS)


def _infer_pattern_template(param_names: Sequence[str], layer_prefix_template: str) -> str | None:
    if not param_names:
        return None
    sample = param_names[0]
    match = _extract_layer_match(sample)
    if match is None:
        return sample
    _, _, subpath = match
    normalized = EXPERT_ID_PATTERN.sub("experts.{expert}.", subpath)
    return f"{layer_prefix_template}{normalized}"


class GenericHFAdapter(BaseModelAdapter):
    """Universal adapter covering Dense and MoE Hugging Face architectures."""

    name = "generic_hf"
    priority = 10

    def can_handle(
        self,
        config_dict: Mapping[str, Any],
        tensor_names: Sequence[str],
    ) -> bool:
        cfg = _unwrap_text_config(config_dict)
        has_cfg_signal = any(
            key in cfg
            for key in (
                "model_type",
                "architectures",
                "num_hidden_layers",
                "n_layer",
                "num_layers",
                "hidden_size",
                "n_embd",
            )
        )
        if has_cfg_signal:
            return True
        return any(_extract_layer_match(name) is not None for name in tensor_names)

    def inspect_topology(
        self,
        config_dict: Mapping[str, Any],
        tensor_names: Sequence[str],
    ) -> ModelTopology:
        cfg = _unwrap_text_config(config_dict)

        arch_list = cfg.get("architectures")
        if isinstance(arch_list, list) and arch_list:
            architecture = str(arch_list[0])
        else:
            architecture = str(cfg.get("model_type") or "UnknownTransformer")

        model_type = str(cfg.get("model_type") or "unknown").lower()
        hidden_size = _pick_int(cfg, ("hidden_size", "n_embd", "d_model", "dim"), 0)
        num_heads = _pick_int(cfg, ("num_attention_heads", "n_head", "num_heads"), 0)
        num_kv_heads = _pick_int(
            cfg,
            ("num_key_value_heads", "num_kv_heads", "n_head_kv"),
            num_heads,
        )
        vocab_size = _pick_int(cfg, ("vocab_size",), 0)
        max_pos = _pick_int(
            cfg,
            ("max_position_embeddings", "n_positions", "seq_length", "max_seq_len"),
            0,
        )
        tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

        template_counts: Counter[str] = Counter()
        per_layer_attn: dict[int, list[str]] = defaultdict(list)
        per_layer_mlp: dict[int, list[str]] = defaultdict(list)
        per_layer_router: dict[int, list[str]] = defaultdict(list)
        per_layer_experts: dict[int, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
        per_layer_shared: dict[int, list[str]] = defaultdict(list)
        per_layer_norm: dict[int, list[str]] = defaultdict(list)
        per_layer_other: dict[int, list[str]] = defaultdict(list)
        per_layer_prefix: dict[int, str] = {}

        embed_params: list[str] = []
        lm_head_params: list[str] = []
        final_norm_params: list[str] = []

        detected_expert_ids: set[int] = set()
        all_router_params: list[str] = []
        all_expert_params: list[str] = []
        all_shared_params: list[str] = []

        for raw_name in sorted(set(tensor_names)):
            matched = _extract_layer_match(raw_name)
            if matched is None:
                lower = raw_name.lower()
                if any(tok in lower for tok in ("embed_tokens", "wte", "embed_in", "word_embeddings")):
                    embed_params.append(raw_name)
                elif any(tok in lower for tok in ("lm_head", "embed_out", "output.weight")):
                    lm_head_params.append(raw_name)
                elif any(tok in lower for tok in ("norm", "ln_f", "final_layer_norm")):
                    final_norm_params.append(raw_name)
                continue

            template, layer_idx, subpath = matched
            template_counts[template] += 1
            per_layer_prefix[layer_idx] = template.format(layer=layer_idx)
            lower_sub = f".{subpath.lower()}"

            expert_match = EXPERT_ID_PATTERN.search(subpath)
            if expert_match is not None:
                expert_id = int(expert_match.group(1))
                detected_expert_ids.add(expert_id)
                per_layer_experts[layer_idx][expert_id].append(raw_name)
                all_expert_params.append(raw_name)
            elif any(tok in lower_sub for tok in SHARED_EXPERT_TOKENS):
                if _is_router_param(subpath):
                    per_layer_router[layer_idx].append(raw_name)
                    all_router_params.append(raw_name)
                else:
                    per_layer_shared[layer_idx].append(raw_name)
                    all_shared_params.append(raw_name)
            elif _is_router_param(subpath):
                per_layer_router[layer_idx].append(raw_name)
                all_router_params.append(raw_name)
            elif any(tok in lower_sub for tok in NORM_TOKENS):
                per_layer_norm[layer_idx].append(raw_name)
            elif any(tok in lower_sub for tok in ATTN_TOKENS):
                per_layer_attn[layer_idx].append(raw_name)
            elif any(tok in lower_sub for tok in MLP_TOKENS):
                per_layer_mlp[layer_idx].append(raw_name)
            else:
                per_layer_other[layer_idx].append(raw_name)

        layer_prefix_template = (
            template_counts.most_common(1)[0][0]
            if template_counts
            else "model.layers.{layer}."
        )

        cfg_num_layers = _pick_int(
            cfg,
            ("num_hidden_layers", "n_layer", "num_layers", "num_decoder_layers"),
            0,
        )
        max_observed_layer = (max(per_layer_prefix.keys()) + 1) if per_layer_prefix else 0
        num_layers = max(cfg_num_layers, max_observed_layer)

        cfg_num_experts = _pick_int(
            cfg,
            ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"),
            0,
        )
        cfg_top_k = _pick_int(
            cfg,
            ("num_experts_per_tok", "top_k", "num_selected_experts", "moe_top_k"),
            0,
        )
        cfg_shared_experts = _pick_int(cfg, ("n_shared_experts", "num_shared_experts"), 0)
        has_shared_cfg = bool(
            cfg_shared_experts > 0
            or cfg.get("shared_expert_intermediate_size")
            or cfg.get("has_shared_expert")
        )

        num_experts = max(cfg_num_experts, len(detected_expert_ids))
        is_moe = bool(num_experts > 1 or all_expert_params or all_router_params)
        top_k = cfg_top_k if cfg_top_k > 0 else (2 if is_moe else 0)
        has_shared_expert = bool(has_shared_cfg or all_shared_params)
        num_shared = cfg_shared_experts if cfg_shared_experts > 0 else (1 if has_shared_expert else 0)

        layers: list[LayerSpec] = []
        moe_layer_indices: list[int] = []
        for idx in range(num_layers):
            expert_map = {
                eid: tuple(sorted(params))
                for eid, params in sorted(per_layer_experts.get(idx, {}).items())
            }
            router_p = tuple(sorted(per_layer_router.get(idx, ())))
            shared_p = tuple(sorted(per_layer_shared.get(idx, ())))
            layer_is_moe = bool(expert_map or router_p or (is_moe and not per_layer_mlp.get(idx)))
            if layer_is_moe and is_moe:
                moe_layer_indices.append(idx)

            layers.append(
                LayerSpec(
                    layer_index=idx,
                    prefix=per_layer_prefix.get(idx, layer_prefix_template.format(layer=idx)),
                    attention_params=tuple(sorted(per_layer_attn.get(idx, ()))),
                    mlp_params=tuple(sorted(per_layer_mlp.get(idx, ()))),
                    router_params=router_p,
                    expert_params=expert_map,
                    shared_expert_params=shared_p,
                    norm_params=tuple(sorted(per_layer_norm.get(idx, ()))),
                    other_params=tuple(sorted(per_layer_other.get(idx, ()))),
                    is_moe_layer=layer_is_moe,
                )
            )

        moe_spec = MoESpec(
            is_moe=is_moe,
            num_experts=num_experts if is_moe else 0,
            top_k=top_k if is_moe else 0,
            has_shared_expert=has_shared_expert if is_moe else False,
            num_shared_experts=num_shared if is_moe else 0,
            router_param_pattern=_infer_pattern_template(all_router_params, layer_prefix_template),
            expert_param_pattern=_infer_pattern_template(all_expert_params, layer_prefix_template),
            shared_expert_param_pattern=_infer_pattern_template(
                all_shared_params, layer_prefix_template
            ),
            moe_layer_indices=tuple(moe_layer_indices),
        )

        zones = compute_default_layer_zones(num_layers)

        return ModelTopology(
            adapter_name=self.name,
            architecture=architecture,
            model_type=model_type,
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            vocab_size=vocab_size,
            max_position_embeddings=max_pos,
            layer_prefix_template=layer_prefix_template,
            embed_params=tuple(sorted(embed_params)),
            lm_head_params=tuple(sorted(lm_head_params)),
            final_norm_params=tuple(sorted(final_norm_params)),
            tie_word_embeddings=tie_word_embeddings,
            moe=moe_spec,
            zones=zones,
            layers=tuple(layers),
        )
