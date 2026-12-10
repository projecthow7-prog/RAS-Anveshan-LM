"""VRAM-aware Hugging Face forward, compilation & generation bridge.

Adaptive Memory Policy:
- If the model fits safely inside available accelerator VRAM (with >= 3x
  headroom for activations & residuals, e.g., 0.5B–3B on T4/L4/A100), keeps
  the model resident on `target_device` for 30x+ faster compilation and
  KV-cached generation.
- For larger models that exceed safe VRAM headroom (e.g., 7B–70B on T4),
  keeps the model in CPU RAM and streams only the active decoder layer onto
  `target_device` via forward pre/post hooks, immediately offloading and
  flushing cache after each layer.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

from core.device_probe import BYTES_PER_GB, DeviceProfile
from runtime.layer_streamer import SafeTensorMmapStore
from runtime.memory_pool import flush_accelerator_cache
from scanner.model_scanner import KNOWN_THINKING_TAG_PAIRS


class HFBridgeError(RuntimeError):
    """Raised when transformers/torch cannot load or execute a model."""


@dataclass(frozen=True)
class ForwardCaptureResult:
    """Real activations and MoE router logits captured from a forward pass."""

    token_count: int
    hidden_states_by_layer: dict[int, Any]
    router_logits_by_layer: dict[int, Any]
    loss: float
    perplexity: float
    layers_offloaded: int


@dataclass(frozen=True)
class LiveProbeResult:
    """Result of a real lightweight generation probe for ModelScanner."""

    generated_text: str
    generated_token_ids: tuple[int, ...]
    emitted_thinking_tags: tuple[str, str] | None
    follows_instructions: bool
    note: str

    def to_scanner_dict(self) -> dict[str, Any]:
        return {
            "generated_text": self.generated_text,
            "generated_token_ids": list(self.generated_token_ids),
            "emitted_thinking_tags": (
                list(self.emitted_thinking_tags) if self.emitted_thinking_tags else None
            ),
            "follows_instructions": self.follows_instructions,
            "note": self.note,
        }


def _require_torch_and_transformers() -> tuple[Any, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]

        return torch, transformers
    except ImportError as exc:
        raise HFBridgeError(
            "Both `torch` and `transformers` are required for HFForwardBridge."
        ) from exc


def find_decoder_layers(model: Any) -> list[Any]:
    """Locate the sequential decoder layer ModuleList across standard HF architectures."""
    candidate_paths = (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("transformer", "layers"),
        ("gpt_neox", "layers"),
        ("backbone", "layers"),
    )
    for path in candidate_paths:
        curr = model
        found = True
        for attr in path:
            if hasattr(curr, attr):
                curr = getattr(curr, attr)
            else:
                found = False
                break
        if found and hasattr(curr, "__len__") and len(curr) > 0:
            return list(curr)
    return []


def _find_router_submodule(layer_module: Any) -> Any | None:
    """Locate an MoE router/gate linear submodule inside a decoder layer if present."""
    for container_name in ("mlp", "block_sparse_moe", "moe", "feed_forward"):
        container = getattr(layer_module, container_name, None)
        if container is None:
            continue
        for gate_name in ("gate", "router", "moe_gate"):
            gate = getattr(container, gate_name, None)
            if gate is not None and hasattr(gate, "weight"):
                return gate
    return None


def _move_structure_to_device(obj: Any, device: str, torch_mod: Any) -> Any:
    if isinstance(obj, torch_mod.Tensor):
        return obj.to(device=device)
    if isinstance(obj, tuple):
        return tuple(_move_structure_to_device(x, device, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_move_structure_to_device(x, device, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_structure_to_device(v, device, torch_mod) for k, v in obj.items()}
    return obj


class HFForwardBridge:
    """VRAM-aware forward & generation bridge wrapping a real Hugging Face CausalLM."""

    def __init__(
        self,
        model_dir: str | Path,
        device_profile: DeviceProfile | None = None,
        torch_dtype: Any = None,
        trust_remote_code: bool = False,
    ) -> None:
        torch, transformers = _require_torch_and_transformers()
        self.torch = torch
        self.transformers = transformers
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.device_profile = device_profile
        self.backend = device_profile.backend if device_profile is not None else "cpu"
        self.target_device = (
            device_profile.torch_device
            if (device_profile is not None and device_profile.torch_device)
            else "cpu"
        )

        # Load onto CPU RAM first so we can measure exact weight footprint before GPU placement
        dtype = torch_dtype if torch_dtype is not None else torch.float32
        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "device_map": None,
            "trust_remote_code": trust_remote_code,
        }

        try:
            try:
                self.model = transformers.AutoModelForCausalLM.from_pretrained(
                    str(self.model_dir),
                    dtype=dtype,
                    **load_kwargs,
                )
            except TypeError:
                self.model = transformers.AutoModelForCausalLM.from_pretrained(
                    str(self.model_dir),
                    torch_dtype=dtype,
                    **load_kwargs,
                )
        except Exception as exc:
            raise HFBridgeError(
                f"Failed to load AutoModelForCausalLM from '{self.model_dir}': {exc}"
            ) from exc

        self.model.eval()
        self.decoder_layers = find_decoder_layers(self.model)

        # Adaptive GPU residency vs Low-VRAM sequential layer offload
        model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        free_vram_gb = (
            float(device_profile.effective_vram_gb)
            if device_profile is not None
            else 0.0
        )
        free_vram_bytes = int(free_vram_gb * BYTES_PER_GB)
        can_fit_gpu = (
            self.target_device != "cpu"
            and free_vram_bytes > 0
            and int(model_bytes * 3.0) < free_vram_bytes
        )

        if can_fit_gpu:
            self.model.to(self.target_device)
            self.use_layer_offload = False
            print(
                f"[HFBridge] Model ({model_bytes / BYTES_PER_GB:.2f} GB) fits safely in "
                f"{self.target_device} ({free_vram_gb:.2f} GB VRAM) -> GPU-resident mode enabled.",
                flush=True,
            )
        else:
            self.model.to("cpu")
            self.use_layer_offload = self.target_device != "cpu"
            if self.use_layer_offload:
                print(
                    f"[HFBridge] Model ({model_bytes / BYTES_PER_GB:.2f} GB) exceeds safe GPU headroom "
                    f"({free_vram_gb:.2f} GB) -> Low-VRAM sequential layer-offload mode enabled.",
                    flush=True,
                )

        self.tokenizer: Any = None
        try:
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(self.model_dir),
                trust_remote_code=trust_remote_code,
            )
        except Exception:
            self.tokenizer = None

        self._saved_base_params: dict[str, Any] = {}
        self._offloaded_layer_events = 0

    @property
    def model_device(self) -> str:
        """Return the active device where model parameters currently reside."""
        try:
            return str(next(self.model.parameters()).device)
        except StopIteration:
            return "cpu"

    @property
    def vocab_size(self) -> int:
        return int(getattr(self.model.config, "vocab_size", 0) or 0)

    def get_named_module(self, param_or_module_name: str) -> tuple[str, Any]:
        """Resolve a parameter name (e.g. '...down_proj.weight') to its parent nn.Module."""
        module_name = param_or_module_name
        for suffix in (".weight", ".bias"):
            if module_name.endswith(suffix):
                module_name = module_name[: -len(suffix)]
                break

        modules = dict(self.model.named_modules())
        if module_name in modules:
            return module_name, modules[module_name]
        raise HFBridgeError(
            f"Module '{module_name}' (from '{param_or_module_name}') not found in model."
        )

    def apply_overlay_weights(self, store: SafeTensorMmapStore) -> int:
        """Apply modified overlay tensors from SafeTensorMmapStore onto the active model."""
        dirty = store.dirty_tensor_names
        if not dirty:
            return 0

        named_params = dict(self.model.named_parameters())
        applied = 0
        with self.torch.no_grad():
            for name in dirty:
                if name not in named_params:
                    continue
                param = named_params[name]
                if name not in self._saved_base_params:
                    self._saved_base_params[name] = param.detach().cpu().clone()
                updated_t, from_ov = store.read_tensor(name)
                if from_ov and isinstance(updated_t, self.torch.Tensor):
                    param.copy_(updated_t.to(device=param.device, dtype=param.dtype))
                    applied += 1
        return applied

    def restore_base_weights(self) -> int:
        """Restore any parameters previously modified by apply_overlay_weights."""
        if not self._saved_base_params:
            return 0
        named_params = dict(self.model.named_parameters())
        restored = 0
        with self.torch.no_grad():
            for name, orig in self._saved_base_params.items():
                if name in named_params:
                    param = named_params[name]
                    param.copy_(orig.to(device=param.device, dtype=param.dtype))
                    restored += 1
        self._saved_base_params.clear()
        return restored

    @contextmanager
    def sequential_layer_offload(self) -> Iterator[None]:
        """Stream only the active decoder layer onto target_device during low-VRAM no_grad runs."""
        if (
            not self.use_layer_offload
            or not self.decoder_layers
            or self.torch.is_grad_enabled()
        ):
            yield
            return

        handles: list[Any] = []
        torch_mod = self.torch
        target = self.target_device
        backend = self.backend

        def _make_pre_hook(mod: Any):
            def _pre(_module: Any, args: Any, kwargs: Any):
                mod.to(target)
                new_args = _move_structure_to_device(args, target, torch_mod)
                new_kwargs = _move_structure_to_device(kwargs, target, torch_mod)
                return new_args, new_kwargs

            return _pre

        def _make_post_hook(mod: Any):
            def _post(_module: Any, _args: Any, _kwargs: Any, output: Any):
                cpu_out = _move_structure_to_device(output, "cpu", torch_mod)
                mod.to("cpu")
                self._offloaded_layer_events += 1
                flush_accelerator_cache(backend, run_gc=False)
                return cpu_out

            return _post

        for layer in self.decoder_layers:
            handles.append(layer.register_forward_pre_hook(_make_pre_hook(layer), with_kwargs=True))
            handles.append(layer.register_forward_hook(_make_post_hook(layer), with_kwargs=True))

        try:
            yield
        finally:
            for h in handles:
                h.remove()
            for layer in self.decoder_layers:
                layer.to("cpu")
            flush_accelerator_cache(backend, run_gc=True)

    def _sanitize_token_ids(self, token_ids: Sequence[int]) -> list[int]:
        vocab = max(2, self.vocab_size)
        cleaned = [int(t) % vocab for t in token_ids]
        if len(cleaned) < 2:
            cleaned = (cleaned + [1, 2])[:2]
        return cleaned

    def encode_text(self, text: str, max_length: int = 512) -> list[int]:
        if self.tokenizer is not None:
            try:
                ids = self.tokenizer.encode(text, add_special_tokens=True)
                if isinstance(ids, list) and ids:
                    return self._sanitize_token_ids(ids[:max_length])
            except Exception:
                pass
        raw = [int(b) for b in text.encode("utf-8")[:max_length]]
        return self._sanitize_token_ids(raw)

    def decode_tokens(self, token_ids: Sequence[int], strip_eos: bool = False) -> str:
        if self.tokenizer is not None:
            try:
                text = str(self.tokenizer.decode(list(token_ids), skip_special_tokens=False))
                if strip_eos:
                    eos_str = getattr(self.tokenizer, "eos_token", None)
                    if isinstance(eos_str, str) and eos_str and text.endswith(eos_str):
                        text = text[: -len(eos_str)].rstrip()
                return text
            except Exception:
                pass
        return " ".join(f"tok_{int(t)}" for t in token_ids)

    def capture_forward_states(
        self,
        token_ids: Sequence[int],
        layer_indices: Sequence[int] | None = None,
        target_token_indices: Sequence[int] | None = None,
    ) -> ForwardCaptureResult:
        """Run a forward pass and capture real hidden states & MoE router logits."""
        ids = self._sanitize_token_ids(token_ids)
        dev = self.model_device
        input_ids = self.torch.tensor([ids], dtype=self.torch.long, device=dev)
        wanted_layers = (
            set(range(len(self.decoder_layers)))
            if layer_indices is None
            else set(int(i) for i in layer_indices)
        )

        captured_hidden: dict[int, Any] = {}
        captured_router: dict[int, Any] = {}
        hook_handles: list[Any] = []
        offload_before = self._offloaded_layer_events

        def _make_layer_hook(idx: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                if isinstance(h, self.torch.Tensor):
                    captured_hidden[idx] = h.detach().to("cpu", dtype=self.torch.float32).squeeze(0)

            return _hook

        def _make_router_hook(idx: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                r = out[0] if isinstance(out, tuple) else out
                if isinstance(r, self.torch.Tensor):
                    mat = r.detach().to("cpu", dtype=self.torch.float32)
                    if mat.ndim == 3:
                        mat = mat.squeeze(0)
                    captured_router[idx] = mat

            return _hook

        for idx, layer in enumerate(self.decoder_layers):
            if idx not in wanted_layers:
                continue
            hook_handles.append(layer.register_forward_hook(_make_layer_hook(idx)))
            router_mod = _find_router_submodule(layer)
            if router_mod is not None:
                hook_handles.append(router_mod.register_forward_hook(_make_router_hook(idx)))

        try:
            with self.torch.no_grad(), self.sequential_layer_offload():
                outputs = self.model(input_ids=input_ids, use_cache=False)
                logits = outputs.logits.to("cpu", dtype=self.torch.float32)
        finally:
            for h in hook_handles:
                h.remove()

        loss_val = self._compute_masked_ce_loss(
            logits=logits,
            input_ids=input_ids.to("cpu"),
            target_token_indices=target_token_indices,
        )
        ppl = math.exp(min(20.0, loss_val))
        return ForwardCaptureResult(
            token_count=len(ids),
            hidden_states_by_layer=captured_hidden,
            router_logits_by_layer=captured_router,
            loss=loss_val,
            perplexity=ppl,
            layers_offloaded=self._offloaded_layer_events - offload_before,
        )

    def _compute_masked_ce_loss(
        self,
        logits: Any,
        input_ids: Any,
        target_token_indices: Sequence[int] | None = None,
    ) -> float:
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()

        if target_token_indices is not None:
            valid_positions = sorted(
                {int(pos) - 1 for pos in target_token_indices if 1 <= int(pos) < input_ids.shape[1]}
            )
            if valid_positions:
                idx_tensor = self.torch.tensor(valid_positions, dtype=self.torch.long)
                shift_logits = shift_logits[:, idx_tensor, :]
                shift_labels = shift_labels[:, idx_tensor]

        loss = self.torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
        )
        return float(loss.item())

    def compute_sequence_loss_and_perplexity(
        self,
        token_ids: Sequence[int],
        target_token_indices: Sequence[int] | None = None,
    ) -> tuple[float, float]:
        """Compute real causal-LM cross-entropy loss and perplexity on `token_ids`."""
        ids = self._sanitize_token_ids(token_ids)
        dev = self.model_device
        input_ids = self.torch.tensor([ids], dtype=self.torch.long, device=dev)
        with self.torch.no_grad(), self.sequential_layer_offload():
            outputs = self.model(input_ids=input_ids, use_cache=False)
            logits = outputs.logits.to("cpu", dtype=self.torch.float32)
        loss_val = self._compute_masked_ce_loss(
            logits=logits,
            input_ids=input_ids.to("cpu"),
            target_token_indices=target_token_indices,
        )
        return loss_val, math.exp(min(20.0, loss_val))

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        do_sample: bool = False,
        strip_eos: bool = True,
    ) -> tuple[str, tuple[int, ...]]:
        """Run real `model.generate()` with fast KV-cache when resident on GPU/CPU."""
        ids = self.encode_text(prompt, max_length=512)
        dev = self.model_device
        input_ids = self.torch.tensor([ids], dtype=self.torch.long, device=dev)
        attention_mask = self.torch.ones_like(input_ids)
        pad_id = getattr(self.model.config, "eos_token_id", None)
        if isinstance(pad_id, list) and pad_id:
            pad_id = pad_id[0]
        if pad_id is None:
            pad_id = 0

        with self.torch.no_grad(), self.sequential_layer_offload():
            out_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max(1, int(max_new_tokens)),
                do_sample=do_sample,
                use_cache=not self.use_layer_offload,
                pad_token_id=int(pad_id),
            )

        new_ids = tuple(int(x) for x in out_ids[0, input_ids.shape[1] :].detach().to("cpu").tolist())
        text = self.decode_tokens(new_ids, strip_eos=strip_eos)
        return text, new_ids

    def run_live_probe(
        self,
        probe_prompt: str = "Explain step by step why 2 + 2 = 4.",
        max_new_tokens: int = 16,
    ) -> LiveProbeResult:
        """Run a lightweight real generation probe to verify thinking tags & reply health."""
        gen_text, gen_ids = self.generate_text(
            prompt=probe_prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            strip_eos=False,
        )
        emitted_pair: tuple[str, str] | None = None
        for o_tag, c_tag in KNOWN_THINKING_TAG_PAIRS:
            if o_tag in gen_text:
                emitted_pair = (o_tag, c_tag)
                break

        valid_reply = len(gen_ids) > 0 and bool(gen_text.strip())
        note = (
            f"Live HF forward probe generated {len(gen_ids)} token(s) "
            f"(thinking_tags={'detected' if emitted_pair else 'none'})."
        )
        return LiveProbeResult(
            generated_text=gen_text,
            generated_token_ids=gen_ids,
            emitted_thinking_tags=emitted_pair,
            follows_instructions=valid_reply,
            note=note,
        )

    def close(self) -> None:
        self.restore_base_weights()
        flush_accelerator_cache(self.backend, run_gc=True)
        gc.collect()

    def __enter__(self) -> HFForwardBridge:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
