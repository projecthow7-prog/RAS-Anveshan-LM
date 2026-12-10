"""Subsystem 5 Integration Test: DoubleBufferPool + LayerStreamer + MoERouterTracer."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from compiler.dataset_compiler import DatasetCompiler
from config.env_loader import load_config
from core.device_probe import probe_device
from io_hf.dataset_streamer import FinetuneRecord
from io_hf.model_fetcher import build_model_manifest
from runtime.layer_streamer import LayerStreamer, RawTensorSlice, SafeTensorMmapStore
from runtime.memory_pool import DoubleBufferPool, MemoryBudgetExceededError
from runtime.moe_router_tracer import MoERouterTracer
from scanner.model_scanner import scan_model


def _make_hybrid_moe_model(root: Path) -> Path:
    """Create a 4-layer hybrid model: layer 0 dense, layers 1..3 MoE (8E, top_k=2, shared)."""
    model_dir = root / "hybrid_moe_4l"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_hidden_layers": 4,
                "hidden_size": 16,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 128,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": (
                    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
                ),
                "added_tokens_decoder": {
                    "10": {"content": "<think>"},
                    "11": {"content": "</think>"},
                },
            }
        ),
        encoding="utf-8",
    )

    shard0: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.ones(128, 16, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.full((16, 16), 1.0),
        "model.layers.0.mlp.down_proj.weight": torch.full((16, 16), 2.0),
        "model.layers.0.input_layernorm.weight": torch.ones(16),
    }
    shard1: dict[str, torch.Tensor] = {
        "model.norm.weight": torch.ones(16),
        "lm_head.weight": torch.ones(128, 16, dtype=torch.float32),
    }
    weight_map: dict[str, str] = {k: "model-00001-of-00002.safetensors" for k in shard0}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard1})

    # Router gate strongly routes all positive-feature tokens to experts 1 and 6
    gate = torch.full((8, 16), -3.0, dtype=torch.float32)
    gate[1, :] = 4.0
    gate[6, :] = 3.5

    for layer_idx in (1, 2, 3):
        target = shard0 if layer_idx == 1 else shard1
        sname = "model-00001-of-00002.safetensors" if layer_idx == 1 else "model-00002-of-00002.safetensors"
        layer_t: dict[str, torch.Tensor] = {
            f"model.layers.{layer_idx}.self_attn.q_proj.weight": torch.full((16, 16), float(layer_idx)),
            f"model.layers.{layer_idx}.mlp.gate.weight": gate.clone(),
            f"model.layers.{layer_idx}.mlp.shared_experts.down_proj.weight": torch.full((16, 16), 10.0),
            f"model.layers.{layer_idx}.input_layernorm.weight": torch.ones(16),
        }
        for eid in range(8):
            layer_t[f"model.layers.{layer_idx}.mlp.experts.{eid}.down_proj.weight"] = torch.full(
                (16, 16), float(layer_idx * 100 + eid)
            )
        target.update(layer_t)
        for k in layer_t:
            weight_map[k] = sname

    save_file(shard0, str(model_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(model_dir / "model-00002-of-00002.safetensors"))
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )
    return model_dir


def _make_dense_model(root: Path) -> Path:
    model_dir = root / "dense_4l"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 4,
                "hidden_size": 16,
                "num_attention_heads": 4,
                "vocab_size": 64,
            }
        ),
        encoding="utf-8",
    )
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.ones(64, 16, dtype=torch.float32),
        "lm_head.weight": torch.ones(64, 16, dtype=torch.float32),
    }
    for idx in range(4):
        tensors[f"model.layers.{idx}.self_attn.q_proj.weight"] = torch.full((16, 16), float(idx + 1))
        tensors[f"model.layers.{idx}.mlp.down_proj.weight"] = torch.full((16, 16), float(idx + 10))
    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir


class TestSubsystem05Integration(unittest.TestCase):
    """Verify full Sub-5 zero-leak double-buffered streaming & MoE router tracing."""

    def test_hybrid_moe_router_trace_selective_streaming_and_overlay_rollback(self) -> None:
        cfg = load_config(env_file=".env.example", environ={})
        dev = probe_device(config=cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = _make_hybrid_moe_model(Path(tmpdir))
            manifest = build_model_manifest(model_dir, source="org/hybrid-moe-4l")
            profile = scan_model(manifest)

            # Compile a real Thinking sample to supply token_ids + segment_labels
            compiler = DatasetCompiler(profile)
            compiled = compiler.compile_finetune_record(
                FinetuneRecord(
                    id="idn-000501",
                    mode="Max_Thinking",
                    system="Be exact.",
                    user="Compute trace.",
                    max_thinking="Active experts route tokens efficiently.",
                    assistant="Only active Top-K experts are updated.",
                )
            )
            self.assertGreater(len(compiled.thinking_token_indices), 0)

            pool = DoubleBufferPool(dev, slot_capacity_bytes=2 * 1024 * 1024, enforce_budget=True)
            tracer = MoERouterTracer(profile, min_activation_share=0.10, max_selected_experts=2)

            hidden = torch.ones(len(compiled.token_ids), 16, dtype=torch.float32)
            hidden_map = {1: hidden, 2: hidden, 3: hidden}

            with LayerStreamer(manifest, profile, pool) as streamer:
                trace = tracer.trace_with_streamer(
                    streamer,
                    hidden_states_by_layer=hidden_map,
                    segment_labels=compiled.segment_labels,
                )
                self.assertTrue(trace.is_moe_model)
                self.assertEqual(sorted(trace.layer_traces.keys()), [1, 2, 3])
                self.assertAlmostEqual(trace.preserved_expert_ratio(), 6.0 / 8.0, places=4)
                self.assertEqual(pool.stats.current_resident_bytes, 0)

                plan = trace.active_experts_by_layer()
                self.assertEqual(plan, {1: (1, 6), 2: (1, 6), 3: (1, 6)})

                # Stream all 4 layers using traced plan (layer 0 dense + layers 1..3 selective MoE)
                visited_layers: list[int] = []
                for batch in streamer.iter_layers(active_experts_by_layer=plan):
                    visited_layers.append(batch.layer_index)
                    if batch.layer_index == 0:
                        self.assertEqual(batch.active_expert_ids, ())
                        self.assertEqual(batch.skipped_expert_ids, ())
                    else:
                        self.assertEqual(batch.active_expert_ids, (1, 6))
                        self.assertEqual(batch.skipped_expert_ids, (0, 2, 3, 4, 5, 7))
                        # Ensure untouched experts were never loaded
                        for untouched in batch.skipped_expert_ids:
                            key = f"model.layers.{batch.layer_index}.mlp.experts.{untouched}.down_proj.weight"
                            self.assertNotIn(key, batch.tensors)
                        # Update ONLY active expert 1 and shared expert
                        exp1_key = f"model.layers.{batch.layer_index}.mlp.experts.1.down_proj.weight"
                        shared_key = f"model.layers.{batch.layer_index}.mlp.shared_experts.down_proj.weight"
                        streamer.commit_layer_updates(
                            {
                                exp1_key: batch.tensors[exp1_key] + 50.0,
                                shared_key: batch.tensors[shared_key] + 2.5,
                            }
                        )

                self.assertEqual(visited_layers, [0, 1, 2, 3])
                self.assertEqual(pool.stats.current_resident_bytes, 0)
                # Peak memory must remain strictly bounded below full model weight bytes
                self.assertLess(pool.stats.peak_resident_bytes, manifest.total_weight_bytes)

                # Verify untouched expert 0 on layer 2 is 100% preserved, while active expert 1 has overlay
                t_untouched, from_ov_u = streamer.store.read_tensor(
                    "model.layers.2.mlp.experts.0.down_proj.weight"
                )
                self.assertFalse(from_ov_u)
                self.assertAlmostEqual(float(t_untouched.mean().item()), 200.0, places=4)

                t_updated, from_ov_a = streamer.store.read_tensor(
                    "model.layers.2.mlp.experts.1.down_proj.weight"
                )
                self.assertTrue(from_ov_a)
                self.assertAlmostEqual(float(t_updated.mean().item()), 251.0, places=4)

                # Selective single-tensor rollback preserves sibling overlay updates
                removed = streamer.store.clear_overlay(
                    ["model.layers.2.mlp.experts.1.down_proj.weight"]
                )
                self.assertEqual(removed, 1)
                t_reverted, from_ov_r = streamer.store.read_tensor(
                    "model.layers.2.mlp.experts.1.down_proj.weight"
                )
                self.assertFalse(from_ov_r)
                self.assertAlmostEqual(float(t_reverted.mean().item()), 201.0, places=4)

                t_shared_kept, from_ov_s = streamer.store.read_tensor(
                    "model.layers.2.mlp.shared_experts.down_proj.weight"
                )
                self.assertTrue(from_ov_s)
                self.assertAlmostEqual(float(t_shared_kept.mean().item()), 12.5, places=4)

            self.assertEqual(streamer.store.open_shard_count, 0)
            self.assertEqual(pool.stats.current_resident_bytes, 0)

    def test_dense_ping_pong_auxiliary_and_exception_cleanup(self) -> None:
        cfg = load_config(env_file=".env.example", environ={})
        dev = probe_device(config=cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = _make_dense_model(Path(tmpdir))
            manifest = build_model_manifest(model_dir, source="org/dense-4l")
            profile = scan_model(manifest)

            pool = DoubleBufferPool(dev, slot_capacity_bytes=512 * 1024, enforce_budget=True)
            tracer = MoERouterTracer(profile)

            with LayerStreamer(manifest, profile, pool) as streamer:
                # Dense model router trace cleanly returns no-op
                dense_trace = tracer.trace_with_streamer(streamer)
                self.assertFalse(dense_trace.is_moe_model)
                self.assertEqual(dense_trace.active_experts_by_layer(), {})

                # Auxiliary embed streaming cleans up on exit
                with streamer.stream_auxiliary_tensors(profile.topology.embed_params) as aux_slot:
                    self.assertIn("model.embed_tokens.weight", aux_slot.tensors)
                self.assertEqual(pool.stats.current_resident_bytes, 0)

                # Ping-pong slot alternation across all 4 dense layers
                slots_used = [b.slot_id for b in streamer.iter_layers()]
                self.assertEqual(slots_used, [0, 1, 0, 1])
                self.assertEqual(pool.stats.current_resident_bytes, 0)

                # Exception inside stream_layer still evicts slot (zero leak)
                with self.assertRaises(RuntimeError):
                    with streamer.stream_layer(0, slot_id=0) as batch:
                        self.assertGreater(batch.resident_bytes, 0)
                        raise RuntimeError("Simulated mid-layer compute abort")
                self.assertEqual(pool.stats.current_resident_bytes, 0)

            # Budget guard blocks oversized layer staging
            tiny_pool = DoubleBufferPool(dev, slot_capacity_bytes=64, enforce_budget=True)
            with LayerStreamer(manifest, profile, tiny_pool) as tiny_streamer:
                with self.assertRaises(MemoryBudgetExceededError):
                    with tiny_streamer.stream_layer(0):
                        pass
                self.assertEqual(tiny_pool.stats.current_resident_bytes, 0)

    def test_pure_python_mmap_fallback_and_clean_close(self) -> None:
        cfg = load_config(env_file=".env.example", environ={})
        dev = probe_device(config=cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = _make_dense_model(Path(tmpdir))
            manifest = build_model_manifest(model_dir, source="org/dense-py-mmap")
            profile = scan_model(manifest)

            store = SafeTensorMmapStore(manifest, prefer_rust_safetensors=False)
            self.assertEqual(store.io_backend, "python_mmap")
            pool = DoubleBufferPool(dev, slot_capacity_bytes=512 * 1024, enforce_budget=True)

            with LayerStreamer(manifest, profile, pool, store=store) as streamer:
                with streamer.stream_layer(1) as batch:
                    self.assertEqual(len(batch.loaded_params), 2)
                    sample_val = next(iter(batch.tensors.values()))
                    self.assertIsInstance(sample_val, RawTensorSlice)
                    self.assertEqual(sample_val.shape, (16, 16))
            self.assertEqual(pool.stats.current_resident_bytes, 0)
            store.close()
            self.assertEqual(store.open_shard_count, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
