"""Subsystem 3 Integration Test: Adapter Registry + Generic HF + Model Scanner + Reporter."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

from adapters.base_adapter import AdapterRegistry, build_default_registry
from io_hf.model_fetcher import build_model_manifest
from scanner.model_scanner import PROFILE_SCHEMA_VERSION, scan_model
from scanner.profile_reporter import (
    display_model_profile,
    profile_summary_to_buffer,
    render_profile_telegram,
    save_and_report_profile,
)


def _write_safetensors(path: Path, tensors: dict[str, list[int]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    offset = 0
    for name, shape in tensors.items():
        numel = 1
        for dim in shape:
            numel *= dim
        raw = b"\x00" * (numel * 2)
        header[name] = {
            "dtype": "F16",
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(payload)


class TestSubsystem03Integration(unittest.TestCase):
    """End-to-end integration tests across all Subsystem 3 modules."""

    def test_thinking_moe_full_scan_artifact_and_dual_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "deepseek_r1_moe"
            model_dir.mkdir()

            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DeepseekV3ForCausalLM"],
                        "model_type": "deepseek_v3",
                        "num_hidden_layers": 8,
                        "hidden_size": 2048,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "vocab_size": 128256,
                        "max_position_embeddings": 65536,
                        "n_routed_experts": 16,
                        "num_experts_per_tok": 2,
                        "n_shared_experts": 1,
                    }
                ),
                encoding="utf-8",
            )
            (model_dir / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "bos_token": "<｜begin▁of▁sentence｜>",
                        "eos_token": "<｜end▁of▁sentence｜>",
                        "chat_template": (
                            "{% for message in messages %}"
                            "{% if message['role'] == 'user' %}<｜User｜>{{ message['content'] }}{% endif %}"
                            "{% if message['role'] == 'assistant' %}<｜Assistant｜>{{ message['content'] }}{% endif %}"
                            "{% endfor %}"
                            "{% if add_generation_prompt %}<｜Assistant｜><think>\n{% endif %}"
                        ),
                        "added_tokens_decoder": {
                            "128010": {"content": "<think>"},
                            "128011": {"content": "</think>"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            _write_safetensors(
                model_dir / "model-00001-of-00002.safetensors",
                {
                    "model.embed_tokens.weight": [32, 8],
                    "model.layers.0.self_attn.q_proj.weight": [8, 8],
                    "model.layers.0.mlp.down_proj.weight": [8, 8],
                },
            )
            _write_safetensors(
                model_dir / "model-00002-of-00002.safetensors",
                {
                    "model.layers.1.self_attn.q_proj.weight": [8, 8],
                    "model.layers.1.mlp.gate.weight": [16, 8],
                    "model.layers.1.mlp.experts.0.down_proj.weight": [8, 8],
                    "model.layers.1.mlp.experts.1.down_proj.weight": [8, 8],
                    "model.layers.1.mlp.shared_experts.down_proj.weight": [8, 8],
                    "lm_head.weight": [32, 8],
                },
            )
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                            "model.layers.0.mlp.down_proj.weight": "model-00001-of-00002.safetensors",
                            "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
                            "model.layers.1.mlp.gate.weight": "model-00002-of-00002.safetensors",
                            "model.layers.1.mlp.experts.0.down_proj.weight": "model-00002-of-00002.safetensors",
                            "model.layers.1.mlp.experts.1.down_proj.weight": "model-00002-of-00002.safetensors",
                            "model.layers.1.mlp.shared_experts.down_proj.weight": "model-00002-of-00002.safetensors",
                            "lm_head.weight": "model-00002-of-00002.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )

            manifest = build_model_manifest(model_dir, source="org/deepseek-r1-mini")
            registry = build_default_registry()
            profile = scan_model(manifest, registry=registry)

            buf = io.StringIO()
            saved_path, report_text = save_and_report_profile(
                profile,
                artifacts_dir=root / "artifacts",
                display=True,
                stream=buf,
                prefer_rich=False,
            )

            self.assertEqual(saved_path.name, "model_profile.json")
            self.assertTrue(saved_path.is_file())
            self.assertIn("AVISHKAR-CORE v3", buf.getvalue())
            self.assertIn("ENABLED (<think> ... </think>)", report_text)

            data = json.loads(saved_path.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], PROFILE_SCHEMA_VERSION)
            self.assertTrue(data["is_thinking_model"])
            self.assertTrue(data["max_thinking_enabled"])
            self.assertEqual(data["topology"]["topology_kind"], "moe")
            self.assertEqual(data["topology"]["moe"]["num_experts"], 16)
            self.assertEqual(data["topology"]["moe"]["top_k"], 2)
            self.assertTrue(data["topology"]["moe"]["has_shared_expert"])
            self.assertEqual(data["chat_template_profile"]["template_family"], "deepseek")
            self.assertTrue(data["chat_template_profile"]["has_chat_template"])
            self.assertNotIn(0, data["topology"]["moe"]["moe_layer_indices"])
            self.assertIn(1, data["topology"]["moe"]["moe_layer_indices"])

            tg_summary = render_profile_telegram(profile)
            self.assertIn("MoE (16E / Top-2 / Shared=Yes)", tg_summary)
            self.assertIn("Thinking ON (<think>...</think>)", tg_summary)

    def test_non_thinking_dense_fallback_and_live_probe_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "dense_base"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["LlamaForCausalLM"],
                        "model_type": "llama",
                        "num_hidden_layers": 6,
                        "hidden_size": 768,
                        "num_attention_heads": 12,
                        "num_key_value_heads": 4,
                        "vocab_size": 32000,
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                model_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": [16, 8],
                    "model.layers.0.self_attn.q_proj.weight": [8, 8],
                    "model.layers.0.mlp.down_proj.weight": [8, 8],
                },
            )

            manifest = build_model_manifest(model_dir, source="org/llama-nonthinking")

            # Static scan -> Non-Thinking + fallback template + conversation/reasoning zones intact
            static_profile = scan_model(manifest)
            self.assertFalse(static_profile.thinking.is_thinking_model)
            self.assertFalse(static_profile.thinking.max_thinking_enabled)
            self.assertFalse(static_profile.chat_template.has_chat_template)
            self.assertTrue(static_profile.chat_template.fallback_used)
            self.assertTrue(len(static_profile.conversation.knowledge_layer_band) > 0)
            self.assertTrue(len(static_profile.conversation.reasoning_layer_band) > 0)
            self.assertTrue(len(static_profile.conversation.conversation_style_layer_band) > 0)

            # Live probe detects emitted custom thinking tags on same model
            def live_probe(m, topo, chat_tpl):
                return {
                    "emitted_thinking_tags": ("<|begin_of_thought|>", "<|end_of_thought|>"),
                    "follows_instructions": True,
                    "note": "Live probe confirmed explicit thought tags.",
                }

            probed_profile = scan_model(manifest, probe_fn=live_probe)
            self.assertTrue(probed_profile.thinking.is_thinking_model)
            self.assertTrue(probed_profile.thinking.max_thinking_enabled)
            self.assertEqual(probed_profile.thinking.open_tag, "<|begin_of_thought|>")
            self.assertEqual(probed_profile.thinking.close_tag, "<|end_of_thought|>")
            self.assertEqual(probed_profile.conversation.probe_mode, "live_probe_verified")

    def test_future_plugin_dropin_and_multimodal_text_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # A. Multimodal config with nested text_config handled by generic_hf
            vlm_dir = root / "multimodal_vlm"
            vlm_dir.mkdir()
            (vlm_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Gemma3ForConditionalGeneration"],
                        "model_type": "gemma3",
                        "text_config": {
                            "num_hidden_layers": 4,
                            "hidden_size": 1024,
                            "num_attention_heads": 8,
                            "vocab_size": 256000,
                        },
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                vlm_dir / "model.safetensors",
                {
                    "language_model.model.layers.0.self_attn.q_proj.weight": [8, 8],
                    "language_model.model.layers.0.mlp.down_proj.weight": [8, 8],
                },
            )
            vlm_manifest = build_model_manifest(vlm_dir, source="org/gemma3-vlm")
            vlm_profile = scan_model(vlm_manifest)
            self.assertEqual(vlm_profile.topology.adapter_name, "generic_hf")
            self.assertEqual(vlm_profile.topology.num_layers, 4)
            self.assertEqual(
                vlm_profile.topology.layer_prefix_template,
                "language_model.model.layers.{layer}.",
            )
            # Exercise display_model_profile with prefer_rich=True to ensure safe rendering
            rich_buf = io.StringIO()
            display_model_profile(vlm_profile, stream=rich_buf, prefer_rich=True)
            self.assertGreater(len(rich_buf.getvalue().strip()), 0)

            # B. Future custom architecture plugin dropped into external directory
            plugins_dir = root / "custom_adapters"
            plugins_dir.mkdir()
            (plugins_dir / "future_hybrid_net.py").write_text(
                "from adapters.base_adapter import (\n"
                "    BaseModelAdapter, LayerSpec, ModelTopology, MoESpec, compute_default_layer_zones\n"
                ")\n"
                "class FutureHybridNetAdapter(BaseModelAdapter):\n"
                "    name = 'future_hybrid_net'\n"
                "    priority = 95\n"
                "    def can_handle(self, config_dict, tensor_names):\n"
                "        return config_dict.get('model_type') == 'future_hybrid_net'\n"
                "    def inspect_topology(self, config_dict, tensor_names):\n"
                "        n = int(config_dict.get('num_blocks', 4))\n"
                "        layers = tuple(\n"
                "            LayerSpec(layer_index=i, prefix=f'blocks.{i}.', mlp_params=(f'blocks.{i}.ffn.w',))\n"
                "            for i in range(n)\n"
                "        )\n"
                "        return ModelTopology(\n"
                "            adapter_name=self.name, architecture='FutureHybridNet',\n"
                "            model_type='future_hybrid_net', num_layers=n, hidden_size=512,\n"
                "            num_attention_heads=8, num_key_value_heads=8, vocab_size=64000,\n"
                "            max_position_embeddings=32768, layer_prefix_template='blocks.{layer}.',\n"
                "            embed_params=('tok_emb.weight',), lm_head_params=('head.weight',),\n"
                "            final_norm_params=('norm.weight',), tie_word_embeddings=False,\n"
                "            moe=MoESpec(is_moe=False), zones=compute_default_layer_zones(n), layers=layers,\n"
                "        )\n",
                encoding="utf-8",
            )
            fut_dir = root / "future_model"
            fut_dir.mkdir()
            (fut_dir / "config.json").write_text(
                json.dumps({"model_type": "future_hybrid_net", "num_blocks": 5}),
                encoding="utf-8",
            )
            _write_safetensors(fut_dir / "model.safetensors", {"blocks.0.ffn.w": [4, 4]})

            reg = AdapterRegistry()
            reg.discover_plugins()
            reg.discover_plugins(plugins_dir)
            fut_manifest = build_model_manifest(fut_dir, source="org/future-hybrid-2027")
            fut_profile = scan_model(fut_manifest, registry=reg)
            self.assertEqual(fut_profile.topology.adapter_name, "future_hybrid_net")
            self.assertEqual(fut_profile.topology.num_layers, 5)
            rendered = profile_summary_to_buffer(fut_profile, prefer_rich=False)
            self.assertIn("future_hybrid_net", rendered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
