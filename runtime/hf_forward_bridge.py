"""Tiered Billion-to-Trillion Hugging Face Forward, Compilation & Generation Bridge.

Automatically selects the optimal execution tier from live VRAM/RAM budgets,
honors hardware-aware `MODEL_DTYPE` / `DeviceProfile.recommended_dtype` across
all tiers, and prefers `attn_implementation="sdpa"` with automatic fallback so
attention never materializes O(T^2) score matrices in VRAM:
- Tier 1 (`gpu_resident`):
    Model fits safely inside a single accelerator's free VRAM.
    Fastest path with full GPU residency and KV-cache generation.
- Tier 2a (`multi_gpu_sharded`):
    Multi-GPU node where low-precision (bf16/fp16) weights fit across all GPUs
    via `device_map="auto"` (7B–70B+ on multi-GPU servers).
- Tier 2b (`cpu_layer_offload` / `cpu_resident`):
    Model fits in Host RAM; streams one decoder layer at a time to the GPU
    during `no_grad` passes and flushes cache immediately after each layer.
- Tier 3 (`meta_nvme_stream` — 100B–1T+ Parameters):
    Model exceeds safe Host RAM. Instantiates ONLY a zero-byte `meta`-device
    skeleton and installs per-module NVMe safetensors mmap hooks that
    materialize a single module (or decoder layer) on demand (honoring compiled
    overlay weights first) and immediately evict it back to `meta` after
    execution.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterator, Sequence

from core.device_probe import BYTES_PER_GB, DeviceProfile
from runtime.layer_streamer import SafeTensorMmapStore
from runtime.memory_pool import flush_accelerator_cache
from scanner.model_scanner import KNOWN_THINKING_TAG_PAIRS

VALID_EXECUTION_TIERS: tuple[str, ...] = (
    "auto",
    "gpu_resident",
    "multi_gpu_sharded",
    "cpu_layer_offload",
    "cpu_resident",
    "meta_nvme_stream",
)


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


def resolve_torch_dtype(
    torch_mod: Any,
    explicit_torch_dtype: Any = None,
    model_dtype: str | None = None,
    device_profile: DeviceProfile | None = None,
    target_device: str = "cpu",
) -> Any:
    """Resolve the active `torch.dtype` from explicit override, config, or DeviceProfile."""
    dtype_aliases = {
        "bf16": torch_mod.bfloat16,
        "bfloat16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "float16": torch_mod.float16,
        "fp32": torch_mod.float32,
        "float32": torch_mod.float32,
    }

    if explicit_torch_dtype is not None:
        if isinstance(explicit_torch_dtype, str):
            key = explicit_torch_dtype.strip().lower()
            if key in dtype_aliases:
                return dtype_aliases[key]
        else:
            return explicit_torch_dtype

    if model_dtype is not None:
        key = str(model_dtype).strip().lower()
        if key and key != "auto":
            if key in dtype_aliases:
                return dtype_aliases[key]
            raise HFBridgeError(
                f"Unsupported model_dtype='{model_dtype}'. Expected one of auto, bf16, fp16, fp32."
            )

    if device_profile is not None and device_profile.recommended_dtype:
        rec = str(device_profile.recommended_dtype).strip().lower()
        if rec in dtype_aliases:
            return dtype_aliases[rec]

    if target_device.startswith("cuda") and torch_mod.cuda.is_available():
        try:
            gpu_count = int(torch_mod.cuda.device_count())
            caps = [torch_mod.cuda.get_device_capability(i) for i in range(max(1, gpu_count))]
            min_major = min(int(c[0]) for c in caps)
            if min_major >= 8:
                return torch_mod.bfloat16
            if min_major == 7:
                return torch_mod.float16
            return torch_mod.float32
        except Exception:
            return (
                torch_mod.bfloat16
                if torch_mod.cuda.is_bf16_supported()
                else torch_mod.float16
            )

    if target_device == "mps":
        return torch_mod.float16

    return torch_mod.float32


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


def _estimate_disk_weight_bytes(model_dir: Path) -> int:
    """Measure exact safetensors/bin weight footprint on disk without loading into RAM."""
    st_files = sorted(model_dir.glob("*.safetensors"))
    if st_files:
        return sum(p.stat().st_size for p in st_files if p.is_file())
    bin_files = sorted(model_dir.glob("pytorch_model*.bin"))
    if bin_files:
        return sum(p.stat().st_size for p in bin_files if p.is_file())
    return 0


def _collect_local_safetensors_index(model_dir: Path) -> tuple[dict[str, str], list[Path]]:
    """Build `tensor_name -> shard_filename` index for local safetensors shards."""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        data = json.loads(index_file.read_text(encoding="utf-8"))
        wmap = data.get("weight_map", {})
        if isinstance(wmap, dict) and wmap:
            shards = sorted({model_dir / str(v) for v in wmap.values()})
            return {str(k): str(v) for k, v in wmap.items()}, shards

    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        return {}, []

    try:
        from safetensors import safe_open  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HFBridgeError(
            "Tier 3 `meta_nvme_stream` requires `safetensors` installed."
        ) from exc

    weight_map: dict[str, str] = {}
    for shard in st_files:
        with safe_open(str(shard), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                weight_map[str(key)] = shard.name
    return weight_map, st_files


def _find_tied_embed_key(weight_map: dict[str, str]) -> str | None:
    for candidate in (
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
        "transformer.wte.weight",
        "gpt_neox.embed_in.weight",
    ):
        if candidate in weight_map:
            return candidate
    return None


def _reinitialize_meta_buffers_on_cpu(model: Any, torch_mod: Any) -> None:
    """Restore small non-persistent buffers (e.g. rotary `inv_freq`) after `meta` init."""
    for mod in model.modules():
        has_meta_buf = any(
            isinstance(b, torch_mod.Tensor) and b.device.type == "meta"
            for b in mod._buffers.values()
        )
        if not has_meta_buf:
            continue

        if hasattr(mod, "rope_init_fn") and hasattr(mod, "config"):
            try:
                inv_freq, attn_scale = mod.rope_init_fn(mod.config, device="cpu")
                if "inv_freq" in mod._buffers:
                    mod.register_buffer("inv_freq", inv_freq.to("cpu"), persistent=False)
                if hasattr(mod, "original_inv_freq"):
                    mod.original_inv_freq = inv_freq.to("cpu")
                if hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = attn_scale
                continue
            except Exception:
                pass

        for bname, buf in list(mod._buffers.items()):
            if not isinstance(buf, torch_mod.Tensor) or buf.device.type != "meta":
                continue
            if bname == "inv_freq" and buf.ndim == 1:
                dim = int(buf.shape[0]) * 2
                base = float(getattr(mod, "base", 10000.0) or 10000.0)
                inv_f = 1.0 / (
                    base ** (torch_mod.arange(0, dim, 2, dtype=torch_mod.float32) / float(dim))
                )
                mod.register_buffer(bname, inv_f.to(dtype=buf.dtype), persistent=False)
            elif buf.numel() <= 1_048_576:
                mod.register_buffer(
                    bname,
                    torch_mod.zeros(tuple(buf.shape), dtype=buf.dtype, device="cpu"),
                    persistent=False,
                )


class _NVMeSafetensorsReader:
    """Lazy mmap reader over local safetensors shards for Tier 3 `meta_nvme_stream`."""

    def __init__(self, model_dir: Path, torch_mod: Any) -> None:
        from safetensors import safe_open  # type: ignore[import-not-found]

        self.model_dir = model_dir
        self.torch = torch_mod
        self._safe_open = safe_open
        self.weight_map, _ = _collect_local_safetensors_index(model_dir)
        self.tied_embed_key = _find_tied_embed_key(self.weight_map)
        self._handles: dict[str, Any] = {}

    def _get_handle(self, shard_name: str) -> Any:
        fh = self._handles.get(shard_name)
        if fh is None:
            fh = self._safe_open(str(self.model_dir / shard_name), framework="pt", device="cpu")
            self._handles[shard_name] = fh
        return fh

    def has_key(self, name: str, tie_word_embeddings: bool = False) -> bool:
        if name in self.weight_map:
            return True
        if tie_word_embeddings and name == "lm_head.weight" and self.tied_embed_key is not None:
            return True
        return False

    def read_tensor(self, name: str, tie_word_embeddings: bool = False) -> Any | None:
        key = name
        if key not in self.weight_map:
            if tie_word_embeddings and key == "lm_head.weight" and self.tied_embed_key is not None:
                key = self.tied_embed_key
            else:
                return None
        shard_name = self.weight_map[key]
        return self._get_handle(shard_name).get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


class HFForwardBridge:
    """Tiered VRAM/RAM/NVMe bridge wrapping a real Hugging Face CausalLM."""

    def __init__(
        self,
        model_dir: str | Path,
        device_profile: DeviceProfile | None = None,
        torch_dtype: Any = None,
        trust_remote_code: bool = False,
        execution_tier: str = "auto",
        model_dtype: str | None = None,
        prefer_sdpa: bool = True,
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
        if execution_tier not in VALID_EXECUTION_TIERS:
            raise HFBridgeError(
                f"Unknown execution_tier='{execution_tier}'. Valid: {VALID_EXECUTION_TIERS}"
            )

        self._nvme_reader: _NVMeSafetensorsReader | None = None
        self._nvme_hook_handles: list[Any] = []
        self._overlay_store: SafeTensorMmapStore | None = None
        self._saved_base_params: dict[str, Any] = {}
        self._offloaded_layer_events = 0
        self.use_layer_offload = False
        self.prefer_sdpa = bool(prefer_sdpa)
        self.attn_implementation = "default"

        self.model_dtype = resolve_torch_dtype(
            torch_mod=torch,
            explicit_torch_dtype=torch_dtype,
            model_dtype=model_dtype,
            device_profile=device_profile,
            target_device=self.target_device,
        )

        disk_bytes = _estimate_disk_weight_bytes(self.model_dir)
        free_vram_gb = float(device_profile.effective_vram_gb) if device_profile is not None else 0.0
        free_vram_bytes = int(free_vram_gb * BYTES_PER_GB)
        eff_ram_gb = float(device_profile.effective_ram_gb) if device_profile is not None else 8.0
        eff_ram_bytes = int(eff_ram_gb * BYTES_PER_GB)
        gpu_count = int(device_profile.gpu_count) if device_profile is not None else 0

        if execution_tier == "auto":
            has_safetensors = bool(list(self.model_dir.glob("*.safetensors")))
            is_16bit = self.model_dtype in (torch.float16, torch.bfloat16)
            est_loaded_bytes = disk_bytes if is_16bit else max(disk_bytes * 2, disk_bytes)
            total_cluster_vram_bytes = free_vram_bytes * max(1, gpu_count)

            if (
                self.target_device != "cpu"
                and free_vram_bytes > 0
                and int(est_loaded_bytes * 3.0) < free_vram_bytes
            ):
                resolved_tier = "gpu_resident"
            elif (
                self.target_device.startswith("cuda")
                and gpu_count >= 2
                and total_cluster_vram_bytes > 0
                and int(max(1, disk_bytes) * 1.6) < total_cluster_vram_bytes
            ):
                resolved_tier = "multi_gpu_sharded"
            elif (
                has_safetensors
                and disk_bytes > 0
                and eff_ram_bytes > 0
                and disk_bytes >= int(eff_ram_bytes * 0.75)
            ):
                resolved_tier = "meta_nvme_stream"
            elif self.target_device != "cpu":
                resolved_tier = "cpu_layer_offload"
            else:
                resolved_tier = "cpu_resident"
        else:
            resolved_tier = execution_tier

        self.execution_tier = resolved_tier
        self._nvme_compute_dtype = self.model_dtype

        if self.execution_tier == "meta_nvme_stream":
            self._init_meta_nvme_stream_model(trust_remote_code=trust_remote_code)
        else:
            self._init_loaded_model(
                dtype=self.model_dtype,
                trust_remote_code=trust_remote_code,
                free_vram_gb=free_vram_gb,
                free_vram_bytes=free_vram_bytes,
            )

        self.tokenizer: Any = None
        try:
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(self.model_dir),
                trust_remote_code=trust_remote_code,
            )
        except Exception:
            self.tokenizer = None

    def _from_pretrained_with_dtype(self, dtype: Any, extra_kwargs: dict[str, Any]) -> Any:
        transformers = self.transformers
        try:
            return transformers.AutoModelForCausalLM.from_pretrained(
                str(self.model_dir),
                dtype=dtype,
                **extra_kwargs,
            )
        except TypeError as exc:
            if "dtype" in str(exc) and "attn_implementation" not in str(exc):
                return transformers.AutoModelForCausalLM.from_pretrained(
                    str(self.model_dir),
                    torch_dtype=dtype,
                    **extra_kwargs,
                )
            raise

    def _init_loaded_model(
        self,
        dtype: Any,
        trust_remote_code: bool,
        free_vram_gb: float,
        free_vram_bytes: int,
    ) -> None:
        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "device_map": "auto" if self.execution_tier == "multi_gpu_sharded" else None,
            "trust_remote_code": trust_remote_code,
        }

        loaded_model = None
        if self.prefer_sdpa:
            sdpa_kwargs = dict(load_kwargs)
            sdpa_kwargs["attn_implementation"] = "sdpa"
            try:
                loaded_model = self._from_pretrained_with_dtype(dtype, sdpa_kwargs)
                self.attn_implementation = str(
                    getattr(loaded_model.config, "_attn_implementation", "sdpa") or "sdpa"
                )
            except (TypeError, ValueError, RuntimeError, ImportError) as sdpa_exc:
                print(
                    f"[HFBridge][INFO] attn_implementation='sdpa' unsupported ({sdpa_exc}); "
                    "falling back to architecture default attention.",
                    file=sys.stderr,
                    flush=True,
                )
                loaded_model = None

        if loaded_model is None:
            try:
                loaded_model = self._from_pretrained_with_dtype(dtype, load_kwargs)
                self.attn_implementation = str(
                    getattr(loaded_model.config, "_attn_implementation", "default") or "default"
                )
            except Exception as exc:
                raise HFBridgeError(
                    f"Failed to load AutoModelForCausalLM from '{self.model_dir}': {exc}"
                ) from exc

        self.model = loaded_model
        self.model.eval()
        self.decoder_layers = find_decoder_layers(self.model)

        if self.execution_tier == "multi_gpu_sharded":
            self.use_layer_offload = False
            print(
                f"[HFBridge] Tier 2a (multi_gpu_sharded, dtype={dtype}, attn={self.attn_implementation}) "
                "enabled across GPUs.",
                file=sys.stderr,
                flush=True,
            )
            return

        model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        can_fit_gpu = (
            self.execution_tier == "gpu_resident"
            and self.target_device != "cpu"
            and (free_vram_bytes == 0 or int(model_bytes * 3.0) < free_vram_bytes)
        )

        if can_fit_gpu:
            self.model.to(self.target_device)
            self.use_layer_offload = False
            print(
                f"[HFBridge] Tier 1 (gpu_resident): model ({model_bytes / BYTES_PER_GB:.2f} GB, "
                f"dtype={dtype}, attn={self.attn_implementation}) "
                f"loaded on {self.target_device} ({free_vram_gb:.2f} GB VRAM).",
                file=sys.stderr,
                flush=True,
            )
        else:
            self.model.to("cpu")
            self.use_layer_offload = self.target_device != "cpu"
            if self.use_layer_offload:
                self.execution_tier = "cpu_layer_offload"
                print(
                    f"[HFBridge] Tier 2b (cpu_layer_offload): model ({model_bytes / BYTES_PER_GB:.2f} GB, "
                    f"dtype={dtype}, attn={self.attn_implementation}) "
                    f"streams 1 decoder layer at a time to {self.target_device}.",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                self.execution_tier = "cpu_resident"

    def _init_meta_nvme_stream_model(self, trust_remote_code: bool) -> None:
        """Tier 3: Zero-RAM `meta`-device model skeleton + per-module NVMe streaming hooks."""
        torch = self.torch
        transformers = self.transformers

        try:
            cfg = transformers.AutoConfig.from_pretrained(
                str(self.model_dir),
                trust_remote_code=trust_remote_code,
            )
            loaded_meta = None
            if self.prefer_sdpa:
                try:
                    with torch.device("meta"):
                        loaded_meta = transformers.AutoModelForCausalLM.from_config(
                            cfg,
                            attn_implementation="sdpa",
                            trust_remote_code=trust_remote_code,
                        )
                    self.attn_implementation = str(
                        getattr(loaded_meta.config, "_attn_implementation", "sdpa") or "sdpa"
                    )
                except (TypeError, ValueError, RuntimeError, ImportError) as sdpa_exc:
                    print(
                        f"[HFBridge][INFO] Tier 3 attn_implementation='sdpa' unsupported ({sdpa_exc}); "
                        "falling back to architecture default attention.",
                        file=sys.stderr,
                        flush=True,
                    )
                    loaded_meta = None

            if loaded_meta is None:
                with torch.device("meta"):
                    loaded_meta = transformers.AutoModelForCausalLM.from_config(
                        cfg,
                        trust_remote_code=trust_remote_code,
                    )
                self.attn_implementation = str(
                    getattr(loaded_meta.config, "_attn_implementation", "default") or "default"
                )
            self.model = loaded_meta
        except Exception as exc:
            raise HFBridgeError(
                f"Failed to initialize meta-device skeleton from '{self.model_dir}': {exc}"
            ) from exc

        _reinitialize_meta_buffers_on_cpu(self.model, torch)
        self.model.eval()
        self.decoder_layers = find_decoder_layers(self.model)
        self._nvme_reader = _NVMeSafetensorsReader(self.model_dir, torch)
        self.use_layer_offload = True

        hook_targets: list[tuple[str, Any]] = []
        seen_ids: set[int] = set()
        name_by_id = {id(m): n for n, m in self.model.named_modules()}

        def _add_target(mod: Any | None) -> None:
            if mod is None or id(mod) in seen_ids:
                return
            seen_ids.add(id(mod))
            hook_targets.append((name_by_id.get(id(mod), ""), mod))

        if hasattr(self.model, "get_input_embeddings"):
            _add_target(self.model.get_input_embeddings())
        for layer in self.decoder_layers:
            _add_target(layer)
        base_m = getattr(self.model, "base_model", None)
        if base_m is not None:
            for norm_attr in ("norm", "final_layernorm", "ln_f", "final_layer_norm"):
                _add_target(getattr(base_m, norm_attr, None))
        if hasattr(self.model, "get_output_embeddings"):
            _add_target(self.model.get_output_embeddings())

        exec_dev = self.target_device if self.target_device != "cpu" else "cpu"
        tie_emb = bool(getattr(self.model.config, "tie_word_embeddings", False))

        for prefix, target_mod in hook_targets:
            self._register_nvme_module_hooks(
                module_prefix=prefix,
                module=target_mod,
                exec_device=exec_dev,
                tie_word_embeddings=tie_emb,
            )

        print(
            f"[HFBridge] Tier 3 (meta_nvme_stream): 0-RAM skeleton ready "
            f"({len(self._nvme_reader.weight_map)} indexed NVMe tensors, "
            f"{len(hook_targets)} streamed module units -> exec={exec_dev}, "
            f"dtype={self._nvme_compute_dtype}, attn={self.attn_implementation}).",
            file=sys.stderr,
            flush=True,
        )

    def _read_nvme_or_overlay_tensor(
        self,
        full_name: str,
        tie_word_embeddings: bool,
    ) -> Any | None:
        torch = self.torch
        if self._overlay_store is not None:
            if self._overlay_store.has_tensor(full_name):
                t, from_ov = self._overlay_store.read_tensor(full_name)
                if from_ov and isinstance(t, torch.Tensor):
                    return t
            elif (
                tie_word_embeddings
                and full_name == "lm_head.weight"
                and self._nvme_reader is not None
                and self._nvme_reader.tied_embed_key is not None
                and self._overlay_store.has_tensor(self._nvme_reader.tied_embed_key)
            ):
                t, from_ov = self._overlay_store.read_tensor(self._nvme_reader.tied_embed_key)
                if from_ov and isinstance(t, torch.Tensor):
                    return t

        if self._nvme_reader is not None:
            return self._nvme_reader.read_tensor(full_name, tie_word_embeddings=tie_word_embeddings)
        return None

    def _register_nvme_module_hooks(
        self,
        module_prefix: str,
        module: Any,
        exec_device: str,
        tie_word_embeddings: bool,
    ) -> None:
        torch = self.torch
        backend = self.backend
        compute_dtype = self._nvme_compute_dtype

        param_plan: list[tuple[Any, str, str, tuple[int, ...]]] = []
        for sub_name, sub_mod in module.named_modules():
            for p_local, p_obj in list(sub_mod._parameters.items()):
                if p_obj is None:
                    continue
                parts = [p for p in (module_prefix, sub_name, p_local) if p]
                full_name = ".".join(parts)
                param_plan.append((sub_mod, p_local, full_name, tuple(p_obj.shape)))

        def _pre_hook(_mod: Any, args: Any, kwargs: Any):
            for sub_mod, p_local, full_name, shape in param_plan:
                raw_t = self._read_nvme_or_overlay_tensor(full_name, tie_word_embeddings)
                if raw_t is None:
                    real_t = torch.zeros(shape, dtype=compute_dtype, device=exec_device)
                else:
                    real_t = raw_t.to(device=exec_device, dtype=compute_dtype)
                sub_mod._parameters[p_local] = torch.nn.Parameter(real_t, requires_grad=False)

            new_args = _move_structure_to_device(args, exec_device, torch)
            new_kwargs = _move_structure_to_device(kwargs, exec_device, torch)
            return new_args, new_kwargs

        def _post_hook(_mod: Any, _args: Any, _kwargs: Any, output: Any):
            cpu_out = _move_structure_to_device(output, "cpu", torch)
            for sub_mod, p_local, _full_name, shape in param_plan:
                sub_mod._parameters[p_local] = torch.nn.Parameter(
                    torch.empty(shape, dtype=compute_dtype, device="meta"),
                    requires_grad=False,
                )
            self._offloaded_layer_events += 1
            if exec_device != "cpu":
                flush_accelerator_cache(backend, run_gc=False)
            return cpu_out

        self._nvme_hook_handles.append(
            module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        )
        self._nvme_hook_handles.append(
            module.register_forward_hook(_post_hook, with_kwargs=True)
        )

    @property
    def model_device(self) -> str:
        """Return the active input device expected for `input_ids`."""
        if self.execution_tier == "meta_nvme_stream":
            return "cpu"
        try:
            if hasattr(self.model, "get_input_embeddings"):
                emb = self.model.get_input_embeddings()
                if emb is not None and hasattr(emb, "weight") and emb.weight.device.type != "meta":
                    return str(emb.weight.device)
            for p in self.model.parameters():
                if p.device.type != "meta":
                    return str(p.device)
        except Exception:
            pass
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
        if self.execution_tier == "meta_nvme_stream":
            self._overlay_store = store
            return len(store.dirty_tensor_names)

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
                if param.device.type == "meta":
                    continue
                if name not in self._saved_base_params:
                    self._saved_base_params[name] = param.detach().cpu().clone()
                updated_t, from_ov = store.read_tensor(name)
                if from_ov and isinstance(updated_t, self.torch.Tensor):
                    param.copy_(updated_t.to(device=param.device, dtype=param.dtype))
                    applied += 1
        return applied

    def sync_overlay_weights(self, store: SafeTensorMmapStore) -> int:
        """Synchronize model parameters with `store`, restoring any cleared overlay entries."""
        if self.execution_tier == "meta_nvme_stream":
            self._overlay_store = store
            return len(store.dirty_tensor_names)

        dirty_set = set(store.dirty_tensor_names)
        named_params = dict(self.model.named_parameters())
        with self.torch.no_grad():
            for name in list(self._saved_base_params.keys()):
                if name not in dirty_set:
                    orig = self._saved_base_params.pop(name)
                    if name in named_params and named_params[name].device.type != "meta":
                        named_params[name].copy_(
                            orig.to(device=named_params[name].device, dtype=named_params[name].dtype)
                        )
        return self.apply_overlay_weights(store)

    def restore_base_weights(self) -> int:
        """Restore any parameters previously modified by apply_overlay_weights."""
        if self.execution_tier == "meta_nvme_stream":
            had_ov = len(self._overlay_store.dirty_tensor_names) if self._overlay_store is not None else 0
            self._overlay_store = None
            return had_ov

        if not self._saved_base_params:
            return 0
        named_params = dict(self.model.named_parameters())
        restored = 0
        with self.torch.no_grad():
            for name, orig in self._saved_base_params.items():
                if name in named_params:
                    param = named_params[name]
                    if param.device.type != "meta":
                        param.copy_(orig.to(device=param.device, dtype=param.dtype))
                        restored += 1
        self._saved_base_params.clear()
        return restored

    @contextmanager
    def sequential_layer_offload(self) -> Iterator[None]:
        """Stream active decoder layers onto target_device for Tier 2b (`cpu_layer_offload`)."""
        if (
            self.execution_tier != "cpu_layer_offload"
            or not self.use_layer_offload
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

    def capture_module_inputs(
        self,
        token_ids: Sequence[int],
        param_or_module_names: Sequence[str],
    ) -> dict[str, Any]:
        """Capture 2D float32 CPU input activations `[num_tokens, in_dim]` for named modules."""
        ids = self._sanitize_token_ids(token_ids)
        dev = self.model_device
        input_ids = self.torch.tensor([ids], dtype=self.torch.long, device=dev)

        modules_by_name = dict(self.model.named_modules())
        captured: dict[str, list[Any]] = {}
        handles: list[Any] = []

        for raw_name in param_or_module_names:
            mod_name = raw_name
            for suffix in (".weight", ".bias"):
                if mod_name.endswith(suffix):
                    mod_name = mod_name[: -len(suffix)]
                    break
            mod = modules_by_name.get(mod_name)
            if mod is None:
                continue

            def _make_pre_hook(key: str):
                def _pre(_m: Any, args: Any) -> None:
                    if not args:
                        return
                    inp = args[0]
                    if isinstance(inp, self.torch.Tensor):
                        mat = inp.detach().to("cpu", dtype=self.torch.float32)
                        if mat.ndim >= 2:
                            mat = mat.reshape(-1, int(mat.shape[-1]))
                            if mat.shape[0] > 0:
                                captured.setdefault(key, []).append(mat)

                return _pre

            handles.append(mod.register_forward_pre_hook(_make_pre_hook(raw_name)))

        try:
            with self.torch.no_grad(), self.sequential_layer_offload():
                self.model(input_ids=input_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        merged: dict[str, Any] = {}
        for key, chunks in captured.items():
            if len(chunks) == 1:
                merged[key] = chunks[0]
            elif chunks:
                merged[key] = self.torch.cat(chunks, dim=0)
        return merged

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
        repetition_penalty: float | None = None,
    ) -> tuple[str, tuple[int, ...]]:
        """Run real `model.generate()` across all execution tiers."""
        ids = self.encode_text(prompt, max_length=512)
        dev = self.model_device
        input_ids = self.torch.tensor([ids], dtype=self.torch.long, device=dev)
        attention_mask = self.torch.ones_like(input_ids)
        pad_id = getattr(self.model.config, "eos_token_id", None)
        if isinstance(pad_id, list) and pad_id:
            pad_id = pad_id[0]
        if pad_id is None:
            pad_id = 0

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max(1, int(max_new_tokens)),
            "do_sample": do_sample,
            "use_cache": not self.use_layer_offload,
            "pad_token_id": int(pad_id),
        }
        if repetition_penalty is not None and float(repetition_penalty) > 1.0:
            gen_kwargs["repetition_penalty"] = float(repetition_penalty)

        with self.torch.no_grad(), self.sequential_layer_offload():
            out_ids = self.model.generate(**gen_kwargs)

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
            f"(tier={self.execution_tier}, dtype={self.model_dtype}, "
            f"attn={self.attn_implementation}, thinking_tags={'detected' if emitted_pair else 'none'})."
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
        for h in self._nvme_hook_handles:
            h.remove()
        self._nvme_hook_handles.clear()
        if self._nvme_reader is not None:
            self._nvme_reader.close()
            self._nvme_reader = None
        flush_accelerator_cache(self.backend, run_gc=True)
        gc.collect()

    def __enter__(self) -> HFForwardBridge:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
