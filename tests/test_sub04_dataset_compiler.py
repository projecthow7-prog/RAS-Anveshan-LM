"""Subsystem 4 Integration Test: ChatTemplateEngine + DatasetCompiler end-to-end."""

from __future__ import annotations

import json
from pathlib import Path
import re
import struct
import tempfile
import unittest

from compiler.dataset_compiler import DatasetCompileStats, DatasetCompiler
from compiler.template_engine import ChatTemplateEngine
from config.env_loader import load_config
from io_hf.dataset_streamer import (
    DatasetStreamStats,
    stream_finetune_dataset,
    stream_pretrain_dataset,
)
from io_hf.model_fetcher import build_model_manifest
from scanner.model_scanner import scan_model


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


def _mock_custom_tokenizer(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Deterministic word/tag tokenizer returning exact (ids, char_offsets)."""
    ids: list[int] = []
    offsets: list[tuple[int, int]] = []
    for idx, m in enumerate(re.finditer(r"<[^>]+>|\S+", text), start=1):
        ids.append(100 + idx)
        offsets.append((m.start(), m.end()))
    return ids, offsets


class TestSubsystem04Integration(unittest.TestCase):
    """Verify full stream -> scan -> template -> token-segment compilation pipeline."""

    def test_thinking_moe_end_to_end_system_fold_and_spans(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Build a Thinking MoE model whose template has NO explicit system branch
            model_dir = root / "deepseek_think_moe"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DeepseekV3ForCausalLM"],
                        "model_type": "deepseek_v3",
                        "num_hidden_layers": 8,
                        "hidden_size": 1024,
                        "num_attention_heads": 8,
                        "num_key_value_heads": 2,
                        "vocab_size": 64000,
                        "max_position_embeddings": 16384,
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
                        "bos_token": "<｜begin▁of▁sentence｜>",
                        "eos_token": "<｜end▁of▁sentence｜>",
                        "chat_template": (
                            "{{ bos_token }}"
                            "{% for message in messages %}"
                            "{% if message['role'] == 'user' %}<｜User｜>{{ message['content'] }}{% endif %}"
                            "{% if message['role'] == 'assistant' %}<｜Assistant｜>{{ message['content'] }}{{ eos_token }}{% endif %}"
                            "{% endfor %}"
                            "{% if add_generation_prompt %}<｜Assistant｜><think>\n{% endif %}"
                        ),
                        "added_tokens_decoder": {
                            "1000": {"content": "<think>"},
                            "1001": {"content": "</think>"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                model_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": [16, 8],
                    "model.layers.0.self_attn.q_proj.weight": [8, 8],
                    "model.layers.0.mlp.gate.weight": [8, 8],
                    "model.layers.0.mlp.experts.0.down_proj.weight": [8, 8],
                    "model.layers.0.mlp.shared_experts.down_proj.weight": [8, 8],
                },
            )

            ft_file = root / "finetune.jsonl"
            records = [
                {
                    "id": "idn-000001",
                    "mode": "Max_Thinking",
                    "system": "SYSTEM_RULE_ALPHA",
                    "user": "Solve 17 * 23 step by step.",
                    "Max_Thinking": "THOUGHT_STEP: 17*20=340 and 17*3=51, total 391.",
                    "assistant": "The product of 17 and 23 is 391.",
                },
                {
                    "id": "idn-000002",
                    "mode": "Direct",
                    "system": "",
                    "user": "Say hello.",
                    "Max_Thinking": "",
                    "assistant": "Hello.",
                },
            ]
            ft_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            cfg = load_config(
                env_file=".env.example",
                environ={
                    "BASE_MODEL_ID": str(model_dir),
                    "HF_FINETUNE_REPO": str(ft_file),
                },
            )
            profile = scan_model(build_model_manifest(model_dir, source="org/deepseek-think"))
            self.assertTrue(profile.thinking.is_thinking_model)
            self.assertFalse(profile.chat_template.supports_system_role)

            compiler = DatasetCompiler(profile, tokenizer=_mock_custom_tokenizer)
            stream_stats = DatasetStreamStats(stage="finetune", source=str(ft_file))
            compile_stats = DatasetCompileStats(stage="finetune", is_thinking_model=True)

            compiled = list(
                compiler.compile_finetune_stream(
                    stream_finetune_dataset(cfg, stats=stream_stats),
                    stats=compile_stats,
                )
            )

            self.assertEqual(len(compiled), 2)
            self.assertEqual(compile_stats.records_compiled, 2)
            self.assertEqual(compile_stats.thinking_records_kept, 1)
            self.assertEqual(compile_stats.thinking_records_dropped, 0)
            self.assertEqual(compile_stats.tokenizer_backend, "custom_callable")

            first = compiled[0]
            # System prompt folded cleanly into user turn because template lacks system role
            self.assertIn("SYSTEM_RULE_ALPHA", first.rendered.full_text)
            self.assertTrue(first.rendered.thinking_applied)
            self.assertFalse(first.max_thinking_dropped)
            self.assertIn("<think>\nTHOUGHT_STEP:", first.rendered.full_text)
            self.assertIn("</think>\nThe product of 17 and 23 is 391.", first.rendered.full_text)

            # Verify strictly non-overlapping token index partitions
            ctx_set = set(first.context_token_indices)
            think_set = set(first.thinking_token_indices)
            asst_set = set(first.assistant_token_indices)
            self.assertGreater(len(ctx_set), 0)
            self.assertGreater(len(think_set), 0)
            self.assertGreater(len(asst_set), 0)
            self.assertTrue(ctx_set.isdisjoint(think_set))
            self.assertTrue(ctx_set.isdisjoint(asst_set))
            self.assertTrue(think_set.isdisjoint(asst_set))

            # Verify MoE + reasoning layer routing
            self.assertTrue(first.routing.moe_enabled)
            self.assertTrue(first.routing.update_shared_expert)
            self.assertEqual(first.routing.moe_top_k, 2)
            self.assertEqual(
                first.routing.reasoning_thinking_layers,
                profile.topology.zones.reasoning_thinking_layers,
            )

            # Second record has empty Max_Thinking -> Direct_NoThinking even on Thinking model
            second = compiled[1]
            self.assertFalse(second.rendered.thinking_applied)
            self.assertFalse(second.max_thinking_dropped)
            self.assertEqual(second.effective_mode, "Direct_NoThinking")
            self.assertEqual(second.thinking_token_indices, ())

            # Inference prompt formatting
            infer_prompt = compiler.template_engine.format_inference_prompt(
                user="Explain entropy.",
                system="Be concise.",
            )
            self.assertIn("Be concise.", infer_prompt)
            self.assertIn("Explain entropy.", infer_prompt)
            self.assertTrue(infer_prompt.endswith("<think>\n"))

    def test_non_thinking_dense_strict_drop_fallback_parity_and_pretrain(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            model_dir = root / "llama3_nonthink"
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
                        "vocab_size": 128256,
                    }
                ),
                encoding="utf-8",
            )
            (model_dir / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "bos_token": "<|begin_of_text|>",
                        "eos_token": "<|eot_id|>",
                        "chat_template": (
                            "{{ bos_token }}"
                            "{% for message in messages %}"
                            "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
                            "{{ message['content'] }}<|eot_id|>"
                            "{% endfor %}"
                            "{% if add_generation_prompt %}"
                            "<|start_header_id|>assistant<|end_header_id|>\n\n"
                            "{% endif %}"
                        ),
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

            pre_file = root / "pretrain.jsonl"
            pre_file.write_text(
                json.dumps({"id": "pre-01", "text": " ".join(f"tok{i}" for i in range(40))}) + "\n",
                encoding="utf-8",
            )

            ft_file = root / "finetune.jsonl"
            ft_row = {
                "id": "idn-000099",
                "mode": "Max_Thinking",
                "system": "Answer accurately.",
                "user": "What is the capital of Japan?",
                "Max_Thinking": "MUST_NEVER_LEAK_INNER_MONOLOGUE_9999",
                "assistant": "The capital of Japan is Tokyo.",
            }
            ft_file.write_text(json.dumps(ft_row) + "\n", encoding="utf-8")

            cfg = load_config(
                env_file=".env.example",
                environ={
                    "HF_PRETRAIN_REPO": str(pre_file),
                    "HF_FINETUNE_REPO": str(ft_file),
                },
            )
            profile = scan_model(build_model_manifest(model_dir, source="org/llama3-nonthink"))
            self.assertFalse(profile.thinking.is_thinking_model)
            self.assertFalse(profile.thinking.max_thinking_enabled)

            # Verify Jinja2 vs Python fallback rendering parity on Llama3 template
            eng_jinja = ChatTemplateEngine(profile, prefer_jinja2=True)
            eng_py = ChatTemplateEngine(profile, prefer_jinja2=False)
            r_jinja = eng_jinja.format_training_sample(
                system=ft_row["system"],
                user=ft_row["user"],
                max_thinking=ft_row["Max_Thinking"],
                assistant=ft_row["assistant"],
            )
            r_py = eng_py.format_training_sample(
                system=ft_row["system"],
                user=ft_row["user"],
                max_thinking=ft_row["Max_Thinking"],
                assistant=ft_row["assistant"],
            )
            self.assertEqual(r_jinja.full_text, r_py.full_text)
            self.assertEqual(r_jinja.prompt_text, r_py.prompt_text)

            # Verify strict Max_Thinking drop & zero leakage in DatasetCompiler
            compiler_ft = DatasetCompiler(profile, max_seq_len=256)
            ft_stats = DatasetCompileStats(stage="finetune", is_thinking_model=False)
            ft_samples = list(
                compiler_ft.compile_finetune_stream(
                    stream_finetune_dataset(cfg),
                    stats=ft_stats,
                )
            )
            self.assertEqual(len(ft_samples), 1)
            item = ft_samples[0]
            self.assertTrue(item.max_thinking_dropped)
            self.assertFalse(item.rendered.thinking_applied)
            self.assertEqual(item.effective_mode, "Direct_NoThinking")
            self.assertNotIn("MUST_NEVER_LEAK_INNER_MONOLOGUE_9999", item.rendered.full_text)
            self.assertEqual(item.thinking_token_indices, ())
            self.assertEqual(item.routing.reasoning_thinking_layers, ())
            self.assertEqual(ft_stats.thinking_records_dropped, 1)
            self.assertEqual(ft_stats.thinking_records_kept, 0)

            # Verify Stage 1 Pre-Compile truncation & knowledge layer routing
            compiler_pre = DatasetCompiler(profile, max_seq_len=16)
            pre_stats = DatasetCompileStats(stage="pretrain", is_thinking_model=False)
            pre_samples = list(
                compiler_pre.compile_pretrain_stream(
                    stream_pretrain_dataset(cfg),
                    stats=pre_stats,
                )
            )
            self.assertEqual(len(pre_samples), 1)
            self.assertEqual(len(pre_samples[0].token_ids), 16)
            self.assertEqual(pre_stats.truncated_samples, 1)
            self.assertEqual(
                pre_samples[0].target_layers,
                profile.topology.zones.knowledge_layers,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
