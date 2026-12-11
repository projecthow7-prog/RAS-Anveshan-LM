"""Verification-gated sharded safetensors exporter and resumable HF auto-uploader.

Strictly enforces that `VerificationReport.upload_allowed` is True before
exporting or uploading any compiled model. Streams tensors shard-by-shard from
`SafeTensorMmapStore` (merging base shards with compiled overlay deltas),
bundles `config.json`, tokenizer assets, `artifacts/model_profile.json`, and an
auto-generated `README.md`, and performs resumable uploads to `HF_OUTPUT_REPO`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil
import struct
from typing import Any, Mapping, Sequence

from compiler.stage_pipeline import TwoStageCompilationReport
from compiler.verification_gate import VerificationReport
from config.env_loader import AvishkarConfig, ConfigValidationError, mask_secret
from core.device_probe import BYTES_PER_GB
from io_hf.hf_auth import create_hf_api, validate_repo_id
from runtime.layer_streamer import RawTensorSlice, SafeTensorMmapStore
from runtime.memory_pool import estimate_tensor_bytes
from compiler.template_engine import sanitize_chat_template_vendor_identity
from scanner.model_scanner import ModelProfile

SUPPORT_FILES_TO_BUNDLE: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
)


class UploadGateBlockedError(PermissionError):
    """Raised when export or upload is attempted without a passing Verification Gate."""


class ModelExportError(RuntimeError):
    """Raised when sharded safetensors export or bundling fails."""


class ModelUploadError(RuntimeError):
    """Raised when Hugging Face Hub repository creation or resumable upload fails."""


@dataclass(frozen=True)
class ExportManifest:
    """Audit manifest describing a verified local sharded export bundle."""

    export_dir: Path
    shard_files: tuple[Path, ...]
    index_file: Path | None
    profile_file: Path
    readme_file: Path
    verification_file: Path
    bundled_support_files: tuple[str, ...]
    tensor_count: int
    modified_tensor_count: int
    total_weight_bytes: int
    shard_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_dir": str(self.export_dir),
            "shard_files": [p.name for p in self.shard_files],
            "index_file": self.index_file.name if self.index_file else None,
            "profile_file": str(self.profile_file),
            "readme_file": str(self.readme_file),
            "verification_file": str(self.verification_file),
            "bundled_support_files": list(self.bundled_support_files),
            "tensor_count": self.tensor_count,
            "modified_tensor_count": self.modified_tensor_count,
            "total_weight_bytes": self.total_weight_bytes,
            "total_weight_gb": round(self.total_weight_bytes / BYTES_PER_GB, 4),
            "shard_count": self.shard_count,
        }


@dataclass(frozen=True)
class UploadResult:
    """Final resumable upload telemetry returned after HF Hub publication."""

    repo_id: str
    private: bool
    url: str
    export_dir: str
    files_uploaded: int
    files_skipped_resumed: int
    total_files: int
    resumed: bool
    upload_backend: str
    dry_run: bool = False
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "private": self.private,
            "url": self.url,
            "export_dir": self.export_dir,
            "files_uploaded": self.files_uploaded,
            "files_skipped_resumed": self.files_skipped_resumed,
            "total_files": self.total_files,
            "resumed": self.resumed,
            "upload_backend": self.upload_backend,
            "dry_run": self.dry_run,
            "warnings": list(self.warnings),
        }

    def summary_line(self) -> str:
        mode = "DRY-RUN" if self.dry_run else "UPLOADED"
        return (
            f"HF Export[{mode}] | Repo={self.repo_id} (private={self.private}) | "
            f"Uploaded={self.files_uploaded}/{self.total_files} "
            f"(resumed_skip={self.files_skipped_resumed}) | Backend={self.upload_backend}"
        )


def _assert_verification_gate_passed(verification_report: VerificationReport | None) -> None:
    if verification_report is None:
        raise UploadGateBlockedError(
            "VerificationReport is missing. Run Anti-Parrot Multi-Hop Verification Gate first."
        )
    if not verification_report.passed or not verification_report.upload_allowed:
        reasons = "; ".join(verification_report.failure_reasons) or "gate did not pass"
        raise UploadGateBlockedError(
            f"Export/upload blocked by Anti-Parrot Verification Gate: {reasons}"
        )


def _write_pure_python_safetensors(
    shard_path: Path,
    tensors: Mapping[str, RawTensorSlice],
    metadata: Mapping[str, str],
) -> None:
    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    payload = bytearray()
    offset = 0
    for name in sorted(tensors.keys()):
        item = tensors[name]
        raw = item.raw_bytes
        header[name] = {
            "dtype": item.dtype,
            "shape": list(item.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with shard_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(payload)


def _save_shard_to_disk(
    shard_path: Path,
    shard_tensors: Mapping[str, Any],
    metadata: Mapping[str, str],
) -> None:
    if not shard_tensors:
        raise ModelExportError(f"Refusing to write empty shard: {shard_path}")

    first_val = next(iter(shard_tensors.values()))
    if isinstance(first_val, RawTensorSlice):
        _write_pure_python_safetensors(
            shard_path,
            {k: v for k, v in shard_tensors.items() if isinstance(v, RawTensorSlice)},
            metadata=metadata,
        )
        return

    try:
        import torch  # type: ignore[import-not-found]
        from safetensors.torch import save_file  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelExportError(
            "safetensors + torch are required to write PyTorch tensor shards."
        ) from exc

    cpu_tensors: dict[str, Any] = {}
    for name, tensor_obj in shard_tensors.items():
        if not isinstance(tensor_obj, torch.Tensor):
            raise ModelExportError(
                f"Unsupported tensor type for '{name}': {type(tensor_obj).__name__}"
            )
        cpu_tensors[name] = tensor_obj.detach().cpu().contiguous()

    save_file(cpu_tensors, str(shard_path), metadata=dict(metadata))
    cpu_tensors.clear()


def _plan_shards(
    store: SafeTensorMmapStore,
    max_shard_bytes: int,
) -> tuple[list[list[str]], int]:
    """Partition tensor names into size-bounded shards without loading all weights at once."""
    tensor_names = store.list_tensors()
    if not tensor_names:
        raise ModelExportError("No tensors available in SafeTensorMmapStore to export.")

    shards: list[list[str]] = []
    current_shard: list[str] = []
    current_bytes = 0
    total_bytes = 0

    for name in tensor_names:
        tensor_obj, _ = store.read_tensor(name)
        t_bytes = max(1, estimate_tensor_bytes(tensor_obj))
        del tensor_obj

        if current_shard and (current_bytes + t_bytes > max_shard_bytes):
            shards.append(current_shard)
            current_shard = []
            current_bytes = 0

        current_shard.append(name)
        current_bytes += t_bytes
        total_bytes += t_bytes

    if current_shard:
        shards.append(current_shard)

    return shards, total_bytes


def generate_model_card_readme(
    profile: ModelProfile,
    verification_report: VerificationReport,
    compile_report: TwoStageCompilationReport | None = None,
    output_repo: str = "",
) -> str:
    """Generate a clean Hugging Face Model Card README.md (zero secrets)."""
    topo = profile.topology
    moe = topo.moe
    think = profile.thinking
    chat = profile.chat_template
    loc = verification_report.locality_audit

    tags = [
        "avishkar-core-v3",
        "weight-compiled",
        "safetensors",
        topo.topology_kind,
        "thinking-model" if think.is_thinking_model else "non-thinking-model",
    ]
    if topo.model_type and topo.model_type != "unknown":
        tags.append(topo.model_type)

    yaml_lines = [
        "---",
        f"base_model: {profile.model_source}",
        "library_name: transformers",
        "tags:",
        *[f"  - {tag}" for tag in tags],
        "---",
    ]

    repo_title = output_repo or f"{profile.model_source}-avishkar-v3"
    moe_desc = (
        f"MoE (`{moe.num_experts}` experts, `top_k={moe.top_k}`, "
        f"`shared_expert={moe.has_shared_expert}`)"
        if moe.is_moe
        else "Dense Transformer"
    )
    think_desc = (
        f"Enabled (`{think.open_tag}` ... `{think.close_tag}`, flow=`{think.reasoning_flow}`)"
        if think.is_thinking_model
        else "Disabled (`Max_Thinking` strictly dropped during Stage 2 compilation)"
    )

    stage_lines: list[str] = []
    if compile_report is not None:
        stage_lines.extend(
            [
                f"- **Stage 1 (Pre-Compile):** {compile_report.stage1.summary_line()}",
                f"- **Stage 2 (Fine-Compile):** {compile_report.stage2.summary_line()}",
                f"- **Total Modified Tensors:** `{len(set(compile_report.all_modified_tensors))}`",
            ]
        )
    else:
        stage_lines.append(
            f"- **Total Modified Tensors:** `{loc.modified_tensor_count}`"
        )

    body = [
        *yaml_lines,
        "",
        f"# {repo_title}",
        "",
        "Compiled with **Avishkar-Core v3** (Universal Hybrid Weight Compiler).",
        "",
        "## Model Profile Summary",
        f"- **Base Model:** `{profile.model_source}`",
        f"- **Adapter Plugin:** `{topo.adapter_name}` (`{topo.architecture}` / `{topo.model_type}`)",
        f"- **Topology:** {moe_desc} — `{topo.num_layers}` layers, hidden size `{topo.hidden_size}`",
        f"- **Thinking Mode:** {think_desc}",
        f"- **Chat Template:** `{chat.template_family}` (`{'native' if chat.has_chat_template else 'fallback'}`)",
        f"- **Exported At (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## Compilation Summary",
        *stage_lines,
        "",
        "## Anti-Parrot Multi-Hop Verification Gate",
        f"- **Verdict:** `{'PASS' if verification_report.passed else 'FAIL'}`",
        f"- **Direct Recall Score:** `{verification_report.direct_score:.3f}`",
        f"- **Paraphrased Generalization:** `{verification_report.paraphrased_score:.3f}`",
        f"- **Multi-Hop Reasoning Score:** `{verification_report.multihop_score:.3f}`",
        f"- **Locality Score:** `{verification_report.locality_score:.3f}`",
        f"- **Anti-Parrot / Tag Discipline:** `anti_parrot={verification_report.anti_parrot_ok}`, `tags_ok={verification_report.tag_discipline_ok}`",
        f"- **Max Weight Drift:** `{loc.max_relative_weight_drift:.5f}` | **Perplexity Delta:** `{loc.perplexity_delta_ratio:.2%}`",
        f"- **Untouched MoE Experts Preserved:** `{loc.untouched_moe_experts_preserved}`",
        "",
        "## Bundled Artifacts",
        "- Sharded `safetensors` weights (`model.safetensors` or `model-*-of-*.safetensors` + `model.safetensors.index.json`)",
        "- `config.json` and tokenizer / `chat_template` files",
        "- `artifacts/model_profile.json` and `verification_report.json`",
        "",
    ]
    return "\n".join(body)



def sanitize_exported_chat_templates(export_dir: Path) -> list[str]:
    """Scrub hardcoded vendor identity defaults from exported tokenizer/chat_template files."""
    sanitized_files: list[str] = []

    tok_cfg_path = export_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            data = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            changed = False
            if isinstance(data, dict) and "chat_template" in data:
                ct = data["chat_template"]
                if isinstance(ct, str):
                    new_ct = sanitize_chat_template_vendor_identity(ct)
                    if new_ct != ct:
                        data["chat_template"] = new_ct
                        changed = True
                elif isinstance(ct, list):
                    for item in ct:
                        if isinstance(item, dict) and isinstance(item.get("template"), str):
                            orig_t = item["template"]
                            new_t = sanitize_chat_template_vendor_identity(orig_t)
                            if new_t != orig_t:
                                item["template"] = new_t
                                changed = True
            if changed:
                tok_cfg_path.write_text(
                    json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                sanitized_files.append("tokenizer_config.json")
        except Exception:
            pass

    jinja_path = export_dir / "chat_template.jinja"
    if jinja_path.is_file():
        try:
            orig = jinja_path.read_text(encoding="utf-8")
            cleaned = sanitize_chat_template_vendor_identity(orig) or orig
            if cleaned != orig:
                jinja_path.write_text(cleaned, encoding="utf-8")
                sanitized_files.append("chat_template.jinja")
        except Exception:
            pass

    ct_json_path = export_dir / "chat_template.json"
    if ct_json_path.is_file():
        try:
            data = json.loads(ct_json_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("chat_template"), str):
                orig = data["chat_template"]
                cleaned = sanitize_chat_template_vendor_identity(orig) or orig
                if cleaned != orig:
                    data["chat_template"] = cleaned
                    ct_json_path.write_text(
                        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    sanitized_files.append("chat_template.json")
        except Exception:
            pass

    return sanitized_files


def export_verified_model(
    store: SafeTensorMmapStore,
    profile: ModelProfile,
    verification_report: VerificationReport,
    export_dir: str | Path,
    shard_size_gb: float = 4.0,
    shard_size_bytes_override: int | None = None,
    compile_report: TwoStageCompilationReport | None = None,
    output_repo: str = "",
) -> ExportManifest:
    """Export verified weights as sharded safetensors + bundled metadata & README."""
    _assert_verification_gate_passed(verification_report)

    max_shard_bytes = (
        int(shard_size_bytes_override)
        if shard_size_bytes_override is not None and shard_size_bytes_override > 0
        else max(1024 * 1024, int(float(shard_size_gb) * BYTES_PER_GB))
    )

    out_dir = Path(export_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale shard files if re-exporting into same directory
    for stale in out_dir.glob("model*.safetensors*"):
        stale.unlink()

    shard_plan, total_weight_bytes = _plan_shards(store, max_shard_bytes=max_shard_bytes)
    num_shards = len(shard_plan)
    weight_map: dict[str, str] = {}
    shard_paths: list[Path] = []

    metadata = {
        "format": "pt",
        "compiled_by": "avishkar-core-v3",
        "base_model": profile.model_source,
        "is_thinking_model": str(profile.thinking.is_thinking_model).lower(),
    }

    for shard_idx, tensor_list in enumerate(shard_plan, start=1):
        shard_name = (
            "model.safetensors"
            if num_shards == 1
            else f"model-{shard_idx:05d}-of-{num_shards:05d}.safetensors"
        )
        shard_path = out_dir / shard_name
        shard_buf: dict[str, Any] = {}
        for t_name in tensor_list:
            t_obj, _ = store.read_tensor(t_name)
            shard_buf[t_name] = t_obj
            weight_map[t_name] = shard_name

        _save_shard_to_disk(shard_path, shard_buf, metadata=metadata)
        shard_buf.clear()
        gc.collect()
        shard_paths.append(shard_path)

    index_file: Path | None = None
    if num_shards > 1:
        index_file = out_dir / "model.safetensors.index.json"
        index_payload = {
            "metadata": {
                "total_size": total_weight_bytes,
                "compiled_by": "avishkar-core-v3",
            },
            "weight_map": weight_map,
        }
        index_file.write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")

    # Copy config.json + tokenizer/chat_template files from source model directory
    src_dir = store.local_dir
    bundled_files: list[str] = []
    for fname in SUPPORT_FILES_TO_BUNDLE:
        src_file = src_dir / fname
        if src_file.is_file():
            shutil.copy2(src_file, out_dir / fname)
            bundled_files.append(fname)

    sanitize_exported_chat_templates(out_dir)

    # Save artifacts/model_profile.json (and top-level copy for convenience)
    profile_path = profile.save(out_dir / "artifacts" / "model_profile.json")
    profile.save(out_dir / "model_profile.json")

    verification_path = out_dir / "verification_report.json"
    verification_path.write_text(
        json.dumps(verification_report.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    readme_path = out_dir / "README.md"
    readme_text = generate_model_card_readme(
        profile=profile,
        verification_report=verification_report,
        compile_report=compile_report,
        output_repo=output_repo,
    )
    readme_path.write_text(readme_text, encoding="utf-8")

    return ExportManifest(
        export_dir=out_dir,
        shard_files=tuple(shard_paths),
        index_file=index_file,
        profile_file=profile_path,
        readme_file=readme_path,
        verification_file=verification_path,
        bundled_support_files=tuple(bundled_files),
        tensor_count=len(weight_map),
        modified_tensor_count=len(store.dirty_tensor_names),
        total_weight_bytes=total_weight_bytes,
        shard_count=num_shards,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _collect_uploadable_files(export_dir: Path) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for path in sorted(export_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(export_dir).as_posix()
        if rel.startswith(".") or rel.endswith(".upload_state.json"):
            continue
        files.append((path, rel))
    return files


def _sanitize_upload_error(exc: Exception, token: str) -> str:
    msg = str(exc)
    if token and token in msg:
        msg = msg.replace(token, mask_secret(token))
    return msg or exc.__class__.__name__


def upload_verified_export(
    config: AvishkarConfig,
    export_manifest: ExportManifest,
    verification_report: VerificationReport,
    repo_id_override: str | None = None,
    commit_message: str = "Upload verified Avishkar-Core v3 compiled model",
    dry_run: bool = False,
    api_client: Any = None,
) -> UploadResult:
    """Perform a verification-gated, resumable upload of `export_manifest` to HF Hub."""
    _assert_verification_gate_passed(verification_report)

    target_repo = (
        repo_id_override if repo_id_override is not None else config.hf_output_repo
    ).strip()

    if not dry_run:
        try:
            config.validate_for_stage("upload")
        except ConfigValidationError as exc:
            if not (repo_id_override and config.hf_token):
                raise ModelUploadError(str(exc)) from exc

    validated_repo = validate_repo_id(target_repo, allow_local_path=False)
    repo_url = f"https://huggingface.co/{validated_repo}"
    all_files = _collect_uploadable_files(export_manifest.export_dir)
    if not all_files:
        raise ModelUploadError(f"Export directory contains no uploadable files: {export_manifest.export_dir}")

    if dry_run:
        return UploadResult(
            repo_id=validated_repo,
            private=config.hf_output_private,
            url=repo_url,
            export_dir=str(export_manifest.export_dir),
            files_uploaded=0,
            files_skipped_resumed=0,
            total_files=len(all_files),
            resumed=False,
            upload_backend="dry_run",
            dry_run=True,
        )

    token = config.hf_token.strip()
    api = api_client if api_client is not None else create_hf_api(config)
    state_file = export_manifest.export_dir / ".avishkar_upload_state.json"

    uploaded_hashes: dict[str, str] = {}
    if state_file.is_file():
        try:
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("repo_id") == validated_repo:
                raw_map = saved.get("uploaded_files", {})
                if isinstance(raw_map, dict):
                    uploaded_hashes = {str(k): str(v) for k, v in raw_map.items()}
        except (OSError, json.JSONDecodeError):
            uploaded_hashes = {}

    try:
        api.create_repo(
            repo_id=validated_repo,
            repo_type="model",
            private=config.hf_output_private,
            exist_ok=True,
        )
    except Exception as exc:
        raise ModelUploadError(
            f"Failed to create/access HF repo '{validated_repo}': {_sanitize_upload_error(exc, token)}"
        ) from None

    # Use per-file resumable upload with SHA-256 checkpointing when upload_file is present
    if hasattr(api, "upload_file"):
        files_uploaded = 0
        files_skipped = 0
        had_prior_state = bool(uploaded_hashes)

        for local_path, rel_path in all_files:
            digest = _sha256_file(local_path)
            if uploaded_hashes.get(rel_path) == digest:
                files_skipped += 1
                continue
            try:
                api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=rel_path,
                    repo_id=validated_repo,
                    repo_type="model",
                    commit_message=f"{commit_message} ({rel_path})",
                )
            except Exception as exc:
                # Persist checkpoint immediately so the next run resumes cleanly
                state_file.write_text(
                    json.dumps(
                        {"repo_id": validated_repo, "uploaded_files": uploaded_hashes},
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                raise ModelUploadError(
                    f"Resumable upload interrupted at '{rel_path}': {_sanitize_upload_error(exc, token)}"
                ) from None

            uploaded_hashes[rel_path] = digest
            files_uploaded += 1
            state_file.write_text(
                json.dumps(
                    {"repo_id": validated_repo, "uploaded_files": uploaded_hashes},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        return UploadResult(
            repo_id=validated_repo,
            private=config.hf_output_private,
            url=repo_url,
            export_dir=str(export_manifest.export_dir),
            files_uploaded=files_uploaded,
            files_skipped_resumed=files_skipped,
            total_files=len(all_files),
            resumed=had_prior_state and files_skipped > 0,
            upload_backend="resumable_file_checkpoint",
            dry_run=False,
        )

    # Fallback to upload_large_folder / upload_folder for custom Hub clients
    if hasattr(api, "upload_large_folder"):
        try:
            api.upload_large_folder(
                folder_path=str(export_manifest.export_dir),
                repo_id=validated_repo,
                repo_type="model",
                ignore_patterns=[".avishkar_upload_state.json"],
            )
        except Exception as exc:
            raise ModelUploadError(
                f"upload_large_folder failed for '{validated_repo}': {_sanitize_upload_error(exc, token)}"
            ) from None
        return UploadResult(
            repo_id=validated_repo,
            private=config.hf_output_private,
            url=repo_url,
            export_dir=str(export_manifest.export_dir),
            files_uploaded=len(all_files),
            files_skipped_resumed=0,
            total_files=len(all_files),
            resumed=False,
            upload_backend="hf_upload_large_folder",
            dry_run=False,
        )

    if hasattr(api, "upload_folder"):
        try:
            api.upload_folder(
                folder_path=str(export_manifest.export_dir),
                repo_id=validated_repo,
                repo_type="model",
                commit_message=commit_message,
                ignore_patterns=[".avishkar_upload_state.json"],
            )
        except Exception as exc:
            raise ModelUploadError(
                f"upload_folder failed for '{validated_repo}': {_sanitize_upload_error(exc, token)}"
            ) from None
        return UploadResult(
            repo_id=validated_repo,
            private=config.hf_output_private,
            url=repo_url,
            export_dir=str(export_manifest.export_dir),
            files_uploaded=len(all_files),
            files_skipped_resumed=0,
            total_files=len(all_files),
            resumed=False,
            upload_backend="hf_upload_folder",
            dry_run=False,
        )

    raise ModelUploadError("Provided HF API client does not support upload_file or upload_folder.")
