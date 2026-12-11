"""Stage 0: Two-Tier Protected Language Pruning for Avishkar-Core v3.

Runs immediately after model load (before Stage 1 Pre-Compile) to suppress
non-target languages/scripts to `other_language_retention` (default 0.01 = 1%)
while guaranteeing 100% preservation of protected languages (Hindi/Devanagari,
English, Hinglish, Coding/Math, and special/byte tokens):

Tier (a) — Tokenizer / Head Level (zero vocab_size change):
    Classifies vocabulary tokens with UTF-8 / BPE-safe Unicode script checks.
    Keeps protected scripts, code/math symbols, special tokens, and incomplete
    UTF-8 byte subwords 100% untouched; scales non-target script rows in
    `embed_tokens` and `lm_head` to `other_language_retention` (0.01).

Tier (b) — Internal Layer Level (Orthogonal Null-Space Pruning):
    Captures real input activations on Protected Probe (Hindi + Hinglish +
    English + Coding) and Other-Language Probe (CJK, Cyrillic, Arabic, etc.)
    for each decoder layer's output projections. Builds an orthonormal basis
    `U_p` of protected activations, projects non-target activations strictly
    into the orthogonal complement `(I - U_p U_p^T)`, and updates:
        W_new = W - (1 - retention) * (W @ U_prune) @ U_prune^T
    Because `U_prune^T @ U_p = 0`, protected activations incur 0% linear drift
    while orthogonal non-target directions are pruned by 99% (1% retained).

Automatic Safety Rollback:
    Measures Protected Probe perplexity before and after Tier (a) and after
    EVERY individual decoder layer in Tier (b). If perplexity exceeds
    `max_ppl_ratio` (or produces NaN/Inf), that layer/stage is automatically
    rolled back to its exact pre-pruning weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import math
import re
import sys
from typing import Any, Callable, Mapping, Sequence
import unicodedata

from runtime.layer_streamer import LayerStreamer
from scanner.model_scanner import ModelProfile

DEFAULT_PROTECTED_PROBES: dict[str, tuple[str, ...]] = {
    "hi": (
        "भारत एक विविधताओं से भरा देश है और हिंदी हमारी प्रमुख भाषा है।",
        "द्विघात समीकरण x² - 5x + 6 = 0 के मूल x = 2 और x = 3 हैं।",
    ),
    "hinglish": (
        "Bhai yeh Python script bilkul fast chal rahi hai, memory leak zero hai.",
        "Kal server deploy karna hai, pehle unit tests aur compile check run kar lo.",
    ),
    "en": (
        "A transformer language model predicts the next token using self-attention and MLP layers.",
        "If all mammals are warm-blooded and whales are mammals, then whales are warm-blooded.",
    ),
    "code": (
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n    return -1\n",
        "SELECT user_id, COUNT(*) AS total FROM orders WHERE status = 'paid' GROUP BY user_id HAVING COUNT(*) > 5;",
    ),
}

DEFAULT_OTHER_LANGUAGE_PROBES: dict[str, str] = {
    "zh": "人工智能和大语言模型正在迅速改变现代软件工程的工作方式。",
    "ja": "自然言語処理と深層学習の技術は近年急速に進歩しています。",
    "ko": "인공지능 언어 모델은 다양한 텍스트 데이터를 학습하여 문장을 생성합니다.",
    "ru": "Современные нейронные сети эффективно обрабатывают сложные последовательности токенов.",
    "ar": "تعمل نماذج اللغة الحديثة على فهم النصوص وتوليد الإجابات بدقة عالية.",
    "th": "แบบจำลองภาษาขนาดใหญ่สามารถประมวลผลข้อความได้อย่างรวดเร็วและแม่นยำ",
}

EMBED_PARAM_CANDIDATES: tuple[str, ...] = (
    "model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "model.decoder.embed_tokens.weight",
    "transformer.wte.weight",
    "gpt_neox.embed_in.weight",
    "embed_tokens.weight",
)

LM_HEAD_PARAM_CANDIDATES: tuple[str, ...] = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.lm_head.weight",
    "embed_out.weight",
)

PRUNABLE_LAYER_PROJ_SUFFIXES: tuple[str, ...] = (
    "down_proj.weight",
    ".w2.weight",
    "fc2.weight",
    "c_proj.weight",
    "o_proj.weight",
    "out_proj.weight",
)

_BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_SPECIAL_BRACKET_RE = re.compile(r"^<\|?/?[A-Za-z0-9_.:-]+\|?>$")
_BPE_PREFIX_CHARS = frozenset({"Ġ", "▁", "Ċ", "ĉ"})

# Language tag -> protected Unicode script groups
LANGUAGE_TO_SCRIPTS: dict[str, frozenset[str]] = {
    "hi": frozenset({"DEVANAGARI"}),
    "hindi": frozenset({"DEVANAGARI"}),
    "sa": frozenset({"DEVANAGARI"}),
    "mr": frozenset({"DEVANAGARI"}),
    "ne": frozenset({"DEVANAGARI"}),
    "en": frozenset({"LATIN"}),
    "english": frozenset({"LATIN"}),
    "hinglish": frozenset({"LATIN", "DEVANAGARI"}),
    "code": frozenset({"LATIN", "GREEK_MATH"}),
    "math": frozenset({"LATIN", "GREEK_MATH"}),
    "zh": frozenset({"CJK"}),
    "ja": frozenset({"CJK", "KANA"}),
    "ko": frozenset({"HANGUL", "CJK"}),
    "ru": frozenset({"CYRILLIC"}),
    "ar": frozenset({"ARABIC"}),
    "ur": frozenset({"ARABIC"}),
    "he": frozenset({"HEBREW"}),
    "th": frozenset({"THAI"}),
    "bn": frozenset({"BENGALI"}),
    "ta": frozenset({"TAMIL"}),
    "te": frozenset({"TELUGU"}),
    "gu": frozenset({"GUJARATI"}),
    "pa": frozenset({"GURMUKHI"}),
    "kn": frozenset({"KANNADA"}),
    "ml": frozenset({"MALAYALAM"}),
    "el": frozenset({"GREEK_MATH", "GREEK"}),
}


class LanguagePruneError(RuntimeError):
    """Raised when Stage 0 language pruning receives invalid configuration."""


@dataclass(frozen=True)
class LanguagePruningConfig:
    """Configuration for Stage 0 two-tier Protected Language Pruning."""

    enabled: bool = True
    protected_languages: tuple[str, ...] = ("hi", "en", "hinglish", "code")
    other_language_retention: float = 0.01
    max_ppl_ratio: float = 1.05
    protected_energy_threshold: float = 0.995
    other_sv_rel_threshold: float = 0.05
    max_protected_rank: int = 256
    max_prune_rank: int = 128
    force_layer_pruning: bool = False

    def validate(self) -> None:
        if not self.protected_languages:
            raise LanguagePruneError("protected_languages must not be empty.")
        if not (0.0 <= self.other_language_retention <= 1.0):
            raise LanguagePruneError(
                f"other_language_retention must be in [0.0, 1.0], got {self.other_language_retention}"
            )
        if self.max_ppl_ratio < 1.0:
            raise LanguagePruneError(
                f"max_ppl_ratio must be >= 1.0, got {self.max_ppl_ratio}"
            )
        if not (0.5 <= self.protected_energy_threshold <= 1.0):
            raise LanguagePruneError("protected_energy_threshold must be in [0.5, 1.0].")


@dataclass(frozen=True)
class VocabClassification:
    """Result of classifying a tokenizer's vocabulary into protected vs prunable IDs."""

    vocab_size: int
    protected_ids: tuple[int, ...]
    prunable_ids: tuple[int, ...]
    special_ids_protected: int
    byte_or_utf8_protected: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "protected_count": len(self.protected_ids),
            "prunable_count": len(self.prunable_ids),
            "special_ids_protected": self.special_ids_protected,
            "byte_or_utf8_protected": self.byte_or_utf8_protected,
        }


@dataclass(frozen=True)
class LayerPruneResult:
    """Audit record for one Stage 0 internal decoder layer pruning pass."""

    layer_index: int
    tensors_examined: tuple[str, ...]
    tensors_pruned: tuple[str, ...]
    protected_rank_mean: float
    pruned_rank_mean: float
    max_protected_leak: float
    ppl_before: float
    ppl_after: float
    ppl_ratio: float
    accepted: bool
    rolled_back: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "tensors_examined": list(self.tensors_examined),
            "tensors_pruned": list(self.tensors_pruned),
            "protected_rank_mean": round(self.protected_rank_mean, 2),
            "pruned_rank_mean": round(self.pruned_rank_mean, 2),
            "max_protected_leak": round(self.max_protected_leak, 8),
            "ppl_before": round(self.ppl_before, 4),
            "ppl_after": round(self.ppl_after, 4),
            "ppl_ratio": round(self.ppl_ratio, 5),
            "accepted": self.accepted,
            "rolled_back": self.rolled_back,
            "reason": self.reason,
        }


@dataclass
class Stage0PruningReport:
    """Complete Stage 0 Protected Language Pruning telemetry."""

    executed: bool
    skipped: bool = False
    skip_reason: str | None = None
    protected_languages: tuple[str, ...] = ("hi", "en", "hinglish", "code")
    other_language_retention: float = 0.01
    max_ppl_ratio: float = 1.05
    vocab_size: int = 0
    protected_token_count: int = 0
    prunable_token_count: int = 0
    head_tensors_pruned: list[str] = field(default_factory=list)
    head_rolled_back: bool = False
    baseline_protected_ppl: float = 0.0
    after_head_protected_ppl: float = 0.0
    final_protected_ppl: float = 0.0
    layers_pruned: list[int] = field(default_factory=list)
    layers_rolled_back: list[int] = field(default_factory=list)
    tensors_modified: list[str] = field(default_factory=list)
    layer_results: list[LayerPruneResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": "stage0_language_pruning",
            "executed": self.executed,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "protected_languages": list(self.protected_languages),
            "other_language_retention": self.other_language_retention,
            "max_ppl_ratio": self.max_ppl_ratio,
            "vocab_size": self.vocab_size,
            "protected_token_count": self.protected_token_count,
            "prunable_token_count": self.prunable_token_count,
            "head_tensors_pruned": list(self.head_tensors_pruned),
            "head_rolled_back": self.head_rolled_back,
            "baseline_protected_ppl": round(self.baseline_protected_ppl, 4),
            "after_head_protected_ppl": round(self.after_head_protected_ppl, 4),
            "final_protected_ppl": round(self.final_protected_ppl, 4),
            "layers_pruned": sorted(set(self.layers_pruned)),
            "layers_rolled_back": sorted(set(self.layers_rolled_back)),
            "tensors_modified_count": len(set(self.tensors_modified)),
            "tensors_modified": sorted(set(self.tensors_modified)),
            "layer_results": [r.to_dict() for r in self.layer_results],
        }

    def summary_line(self) -> str:
        if self.skipped:
            return f"Stage[stage0_language_pruning]: SKIPPED ({self.skip_reason or 'disabled'})"
        return (
            f"Stage[stage0_language_pruning]: retention={self.other_language_retention} | "
            f"vocab_pruned={self.prunable_token_count}/{self.vocab_size} | "
            f"head_tensors={len(self.head_tensors_pruned)} (rb={self.head_rolled_back}) | "
            f"layers_pruned={len(self.layers_pruned)} | layers_rolled_back={len(self.layers_rolled_back)} | "
            f"protected_ppl={self.baseline_protected_ppl:.3f}->{self.final_protected_ppl:.3f}"
        )


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError as exc:
        raise LanguagePruneError("PyTorch is required for Stage 0 language pruning.") from exc


def resolve_protected_scripts(protected_languages: Sequence[str]) -> frozenset[str]:
    """Expand configured protected language tags into allowed Unicode script names."""
    scripts: set[str] = {"LATIN"}
    for lang in protected_languages:
        key = lang.strip().lower()
        mapped = LANGUAGE_TO_SCRIPTS.get(key)
        if mapped:
            scripts.update(mapped)
    return frozenset(scripts)


def classify_char_script(ch: str) -> str:
    """Classify a single Unicode character into its script group or COMMON."""
    cp = ord(ch)
    if cp < 0x0080:
        return "COMMON"
    if ch in _BPE_PREFIX_CHARS or ch == "\ufffd":
        return "COMMON"
    # Zero-width joiners/non-joiners are critical for Devanagari ligatures
    if cp in (0x200C, 0x200D):
        return "COMMON"

    cat = unicodedata.category(ch)
    if cat and cat[0] in {"Z", "P", "S", "C", "N"}:
        # Punctuation, math symbols, currency (₹), superscripts/subscripts, digits, control
        return "COMMON"

    # Explicit high-frequency script ranges
    if (0x0900 <= cp <= 0x097F) or (0xA8E0 <= cp <= 0xA8FF) or (0x1CD0 <= cp <= 0x1CFF):
        return "DEVANAGARI"
    if (0x0080 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "LATIN"
    if (0x0370 <= cp <= 0x03FF) or (0x1F00 <= cp <= 0x1FFF):
        return "GREEK_MATH"
    if (0x0400 <= cp <= 0x052F) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F):
        return "CYRILLIC"
    if (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    ):
        return "ARABIC"
    if 0x0590 <= cp <= 0x05FF:
        return "HEBREW"
    if 0x0E00 <= cp <= 0x0E7F:
        return "THAI"
    if 0x0980 <= cp <= 0x09FF:
        return "BENGALI"
    if 0x0A00 <= cp <= 0x0A7F:
        return "GURMUKHI"
    if 0x0A80 <= cp <= 0x0AFF:
        return "GUJARATI"
    if 0x0B80 <= cp <= 0x0BFF:
        return "TAMIL"
    if 0x0C00 <= cp <= 0x0C7F:
        return "TELUGU"
    if 0x0C80 <= cp <= 0x0CFF:
        return "KANNADA"
    if 0x0D00 <= cp <= 0x0D7F:
        return "MALAYALAM"
    if (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF):
        return "KANA"
    if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
        return "HANGUL"
    if (
        (0x3400 <= cp <= 0x4DBF)
        or (0x4E00 <= cp <= 0x9FFF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2FA1F)
    ):
        return "CJK"

    name = unicodedata.name(ch, "")
    if "LATIN" in name:
        return "LATIN"
    if "DEVANAGARI" in name:
        return "DEVANAGARI"
    if "CJK" in name or "IDEOGRAPH" in name:
        return "CJK"
    if "CYRILLIC" in name:
        return "CYRILLIC"
    if "ARABIC" in name:
        return "ARABIC"
    if "HANGUL" in name:
        return "HANGUL"
    if "HIRAGANA" in name or "KATAKANA" in name:
        return "KANA"
    if "GREEK" in name:
        return "GREEK_MATH"
    return "OTHER_SCRIPT"


def is_prunable_token_text(
    decoded_text: str,
    protected_scripts: frozenset[str],
    raw_token: str = "",
) -> bool:
    """Return True ONLY when a token cleanly represents a non-target script."""
    if not decoded_text or "\ufffd" in decoded_text:
        return False
    if _BYTE_TOKEN_RE.match(decoded_text) or _BYTE_TOKEN_RE.match(raw_token):
        return False
    if _SPECIAL_BRACKET_RE.match(decoded_text) or _SPECIAL_BRACKET_RE.match(raw_token):
        return False

    has_non_protected_script = False
    has_protected_script = False

    for ch in decoded_text:
        script = classify_char_script(ch)
        if script == "COMMON":
            continue
        if script in protected_scripts:
            has_protected_script = True
        else:
            has_non_protected_script = True

    # Conservative safety: never prune a token that mixes protected script chars
    return has_non_protected_script and not has_protected_script


def _collect_special_token_ids(tokenizer: Any, model_config: Any | None = None) -> set[int]:
    special: set[int] = set()
    if tokenizer is not None:
        raw_special = getattr(tokenizer, "all_special_ids", None)
        if isinstance(raw_special, (list, tuple, set)):
            for tid in raw_special:
                if isinstance(tid, int) and tid >= 0:
                    special.add(tid)
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "sep_token_id", "cls_token_id"):
            val = getattr(tokenizer, attr, None)
            if isinstance(val, int) and val >= 0:
                special.add(val)
        added = getattr(tokenizer, "added_tokens_decoder", None)
        if isinstance(added, Mapping):
            for tid, tok_obj in added.items():
                if isinstance(tid, int) and tid >= 0 and bool(getattr(tok_obj, "special", False)):
                    special.add(tid)
    if model_config is not None:
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
            val = getattr(model_config, attr, None)
            if isinstance(val, int) and val >= 0:
                special.add(val)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, int) and item >= 0:
                        special.add(item)
    return special


def classify_tokenizer_vocab(
    tokenizer: Any,
    vocab_size: int,
    protected_languages: Sequence[str],
    model_config: Any | None = None,
) -> VocabClassification:
    """Partition `[0, vocab_size)` into protected IDs vs prunable non-target script IDs."""
    vsize = max(0, int(vocab_size))
    if tokenizer is None or vsize == 0:
        return VocabClassification(
            vocab_size=vsize,
            protected_ids=tuple(range(vsize)),
            prunable_ids=(),
            special_ids_protected=0,
            byte_or_utf8_protected=vsize,
        )

    protected_scripts = resolve_protected_scripts(protected_languages)
    special_ids = _collect_special_token_ids(tokenizer, model_config=model_config)

    id_to_raw: dict[int, str] = {}
    if hasattr(tokenizer, "get_vocab"):
        try:
            vocab_map = tokenizer.get_vocab()
            if isinstance(vocab_map, Mapping):
                for tok_str, tid in vocab_map.items():
                    if isinstance(tid, int) and 0 <= tid < vsize:
                        id_to_raw[tid] = str(tok_str)
        except Exception:
            pass

    protected_ids: list[int] = []
    prunable_ids: list[int] = []
    special_protected = 0
    byte_utf8_protected = 0

    for tid in range(vsize):
        if tid in special_ids:
            protected_ids.append(tid)
            special_protected += 1
            continue

        raw_tok = id_to_raw.get(tid, "")
        if _BYTE_TOKEN_RE.match(raw_tok) or _SPECIAL_BRACKET_RE.match(raw_tok):
            protected_ids.append(tid)
            byte_utf8_protected += 1
            continue

        decoded = ""
        try:
            decoded = str(tokenizer.decode([tid], skip_special_tokens=False))
        except Exception:
            decoded = raw_tok

        if not decoded or "\ufffd" in decoded:
            protected_ids.append(tid)
            byte_utf8_protected += 1
            continue

        if is_prunable_token_text(decoded, protected_scripts=protected_scripts, raw_token=raw_tok):
            prunable_ids.append(tid)
        else:
            protected_ids.append(tid)

    return VocabClassification(
        vocab_size=vsize,
        protected_ids=tuple(protected_ids),
        prunable_ids=tuple(prunable_ids),
        special_ids_protected=special_protected,
        byte_or_utf8_protected=byte_utf8_protected,
    )


def build_protected_and_other_probes(
    protected_languages: Sequence[str],
    custom_protected_probes: Sequence[str] | None = None,
    custom_other_probes: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Construct balanced Protected (hi/en/hinglish/code) and Non-Target probe sets."""
    if custom_protected_probes is not None:
        prot = [p.strip() for p in custom_protected_probes if p and p.strip()]
    else:
        prot = []
        seen_p: set[str] = set()
        for lang in protected_languages:
            for text in DEFAULT_PROTECTED_PROBES.get(lang.strip().lower(), ()):
                if text not in seen_p:
                    seen_p.add(text)
                    prot.append(text)
        if not prot:
            for group in DEFAULT_PROTECTED_PROBES.values():
                prot.extend(group)

    if custom_other_probes is not None:
        other = [p.strip() for p in custom_other_probes if p and p.strip()]
    else:
        protected_scripts = resolve_protected_scripts(protected_languages)
        other = []
        for lang_code, text in DEFAULT_OTHER_LANGUAGE_PROBES.items():
            lang_scripts = LANGUAGE_TO_SCRIPTS.get(lang_code, frozenset())
            if lang_scripts and lang_scripts.issubset(protected_scripts):
                continue
            other.append(text)

    return prot, other


def compute_orthogonal_pruning_update(
    weight: Any,
    protected_activations: Any,
    other_activations: Any,
    retention: float = 0.01,
    protected_energy_threshold: float = 0.995,
    other_sv_rel_threshold: float = 0.05,
    max_protected_rank: int = 256,
    max_prune_rank: int = 128,
) -> tuple[Any, int, int, float]:
    """Prune non-target directions strictly in the orthogonal null-space of protected activations.

    Given `W` of shape `[out_dim, in_dim]`, `protected_activations` `[N_p, in_dim]`,
    and `other_activations` `[N_o, in_dim]`:
      1. Build orthonormal basis `U_p` (`[in_dim, r_p]`) spanning protected inputs.
      2. Project other inputs into the null-space: `X_o_perp = X_o - (X_o @ U_p) @ U_p^T`.
      3. Extract orthonormal pruning basis `U_prune` (`[in_dim, r_o]`) from `X_o_perp`
         and re-orthogonalize against `U_p`.
      4. Apply `W_new = W - (1 - retention) * (W @ U_prune) @ U_prune^T`.

    Returns:
        `(updated_weight, protected_rank, pruned_rank, protected_leak_ratio)`
    """
    torch = _require_torch()
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise LanguagePruneError("Orthogonal language pruning requires a 2D weight matrix.")

    orig_dtype = weight.dtype
    orig_device = weight.device
    alpha = float(retention)
    if alpha >= 1.0:
        return weight.detach().clone(), 0, 0, 0.0

    with torch.no_grad():
        w = weight.detach().to("cpu", dtype=torch.float32)
        in_dim = int(w.shape[1])

        x_prot = protected_activations.detach().to("cpu", dtype=torch.float32)
        x_other = other_activations.detach().to("cpu", dtype=torch.float32)
        if x_prot.ndim == 1:
            x_prot = x_prot.unsqueeze(0)
        if x_other.ndim == 1:
            x_other = x_other.unsqueeze(0)
        if int(x_prot.shape[1]) != in_dim or int(x_other.shape[1]) != in_dim:
            raise LanguagePruneError(
                f"Activation dim mismatch: W={tuple(w.shape)}, "
                f"X_prot={tuple(x_prot.shape)}, X_other={tuple(x_other.shape)}"
            )

        # 1. Protected orthonormal basis U_p (rows of Vh -> columns of U_p)
        u_p: Any = None
        prot_rank = 0
        if x_prot.shape[0] > 0 and float(torch.linalg.norm(x_prot).item()) > 1e-10:
            _, s_p, vh_p = torch.linalg.svd(x_prot, full_matrices=False)
            energy = s_p ** 2
            total_energy = float(energy.sum().item())
            if total_energy > 1e-12:
                cum_ratio = torch.cumsum(energy, dim=0) / total_energy
                above = torch.nonzero(cum_ratio >= float(protected_energy_threshold), as_tuple=False)
                req_rank = int(above[0].item()) + 1 if above.numel() > 0 else int(s_p.shape[0])
                prot_rank = min(req_rank, max_protected_rank, max(0, in_dim - 1))
                if prot_rank > 0:
                    u_p = vh_p[:prot_rank, :].transpose(0, 1).contiguous()

        # 2. Project non-target activations strictly into orthogonal complement of U_p
        if u_p is not None:
            x_other_perp = x_other - (x_other @ u_p) @ u_p.transpose(0, 1)
        else:
            x_other_perp = x_other

        if x_other_perp.shape[0] == 0 or float(torch.linalg.norm(x_other_perp).item()) < 1e-8:
            return weight.detach().clone(), prot_rank, 0, 0.0

        # 3. Extract orthogonal pruning basis U_prune from X_other_perp
        _, s_o, vh_o = torch.linalg.svd(x_other_perp, full_matrices=False)
        if s_o.numel() == 0 or float(s_o[0].item()) < 1e-8:
            return weight.detach().clone(), prot_rank, 0, 0.0

        sv_cutoff = float(s_o[0].item()) * float(other_sv_rel_threshold)
        keep_mask = s_o >= sv_cutoff
        raw_prune_rank = int(keep_mask.sum().item())
        prune_rank = min(raw_prune_rank, max_prune_rank, max(0, in_dim - prot_rank))
        if prune_rank <= 0:
            return weight.detach().clone(), prot_rank, 0, 0.0

        u_prune = vh_o[:prune_rank, :].transpose(0, 1).contiguous()

        # Re-orthogonalize U_prune against U_p via reduced QR to eliminate float32 drift
        if u_p is not None:
            u_prune = u_prune - u_p @ (u_p.transpose(0, 1) @ u_prune)
            col_norms = torch.linalg.norm(u_prune, dim=0)
            valid_cols = col_norms > 1e-6
            if not bool(valid_cols.any().item()):
                return weight.detach().clone(), prot_rank, 0, 0.0
            u_prune, _ = torch.linalg.qr(u_prune[:, valid_cols], mode="reduced")
            prune_rank = int(u_prune.shape[1])

        # 4. Apply exact rank-r orthogonal dampening: W_new = W - (1 - alpha) * (W @ U_prune) @ U_prune^T
        coeff = 1.0 - alpha
        wu = w @ u_prune
        delta = -coeff * (wu @ u_prune.transpose(0, 1))
        updated = w + delta

        if not bool(torch.isfinite(updated).all().item()):
            raise LanguagePruneError("Non-finite values produced during Stage 0 orthogonal pruning.")

        # Measure exact leak onto protected activations: ||delta @ X_prot^T|| / ||W @ X_prot^T||
        leak_ratio = 0.0
        if x_prot.shape[0] > 0:
            base_out = w @ x_prot.transpose(0, 1)
            base_norm = float(torch.linalg.norm(base_out).item())
            if base_norm > 1e-12:
                delta_out = delta @ x_prot.transpose(0, 1)
                leak_ratio = float(torch.linalg.norm(delta_out).item()) / base_norm

        out_tensor = updated.to(device=orig_device, dtype=orig_dtype).detach().clone()

    return out_tensor, prot_rank, prune_rank, leak_ratio


class ProtectedLanguagePruner:
    """Executes Stage 0 two-tier Protected Language Pruning with per-layer PPL rollback."""

    def __init__(
        self,
        profile: ModelProfile,
        config: LanguagePruningConfig | None = None,
        protected_probes: Sequence[str] | None = None,
        other_probes: Sequence[str] | None = None,
    ) -> None:
        self.profile = profile
        self.config = config if config is not None else LanguagePruningConfig()
        self.config.validate()
        self.protected_probes, self.other_probes = build_protected_and_other_probes(
            protected_languages=self.config.protected_languages,
            custom_protected_probes=protected_probes,
            custom_other_probes=other_probes,
        )

    def _measure_protected_ppl(
        self,
        hf_bridge: Any,
        probe_token_seqs: Sequence[Sequence[int]],
        perplexity_override_fn: Callable[[int | None], float] | None = None,
        layer_tag: int | None = None,
    ) -> float:
        if perplexity_override_fn is not None:
            return float(perplexity_override_fn(layer_tag))

        losses: list[float] = []
        for seq in probe_token_seqs:
            loss_val, _ = hf_bridge.compute_sequence_loss_and_perplexity(seq)
            if math.isfinite(loss_val):
                losses.append(loss_val)
        if not losses:
            return float("inf")
        mean_loss = sum(losses) / float(len(losses))
        return math.exp(min(20.0, mean_loss))

    def _find_head_tensor_names(self, streamer: LayerStreamer) -> list[str]:
        available = set(streamer.store.list_tensors())
        found: list[str] = []
        for cand in (*EMBED_PARAM_CANDIDATES, *LM_HEAD_PARAM_CANDIDATES):
            if cand in available and cand not in found:
                found.append(cand)
        return found

    def _select_layer_prunable_params(
        self,
        streamer: LayerStreamer,
        layer_index: int,
    ) -> list[str]:
        spec = self.profile.topology.layers[layer_index]
        available = set(streamer.store.list_tensors())
        candidates: list[str] = []

        for p in (*spec.mlp_params, *spec.attention_params, *spec.shared_expert_params):
            if p in available and p.lower().endswith(PRUNABLE_LAYER_PROJ_SUFFIXES):
                if p not in candidates:
                    candidates.append(p)
        for expert_params in spec.expert_params.values():
            for p in expert_params:
                if p in available and p.lower().endswith(PRUNABLE_LAYER_PROJ_SUFFIXES):
                    if p not in candidates:
                        candidates.append(p)
        return candidates

    def _restore_snapshot(
        self,
        streamer: LayerStreamer,
        hf_bridge: Any,
        snapshots: Mapping[str, tuple[bool, Any]],
    ) -> None:
        restore_dirty: dict[str, Any] = {}
        clear_names: list[str] = []
        for name, (was_dirty, tensor_obj) in snapshots.items():
            if was_dirty:
                restore_dirty[name] = tensor_obj
            else:
                clear_names.append(name)

        if clear_names:
            streamer.store.clear_overlay(clear_names)
        if restore_dirty:
            streamer.commit_layer_updates(restore_dirty)
        if hasattr(hf_bridge, "sync_overlay_weights"):
            hf_bridge.sync_overlay_weights(streamer.store)
        else:
            hf_bridge.restore_base_weights()
            hf_bridge.apply_overlay_weights(streamer.store)

    def prune(
        self,
        streamer: LayerStreamer,
        hf_bridge: Any,
        perplexity_override_fn: Callable[[int | None], float] | None = None,
    ) -> Stage0PruningReport:
        """Run Stage 0 (a) Tokenizer/Head dampening and (b) Internal Layer orthogonal pruning."""
        torch = _require_torch()

        if not self.config.enabled:
            return Stage0PruningReport(
                executed=False,
                skipped=True,
                skip_reason="ENABLE_LANGUAGE_PRUNING=false",
                protected_languages=self.config.protected_languages,
                other_language_retention=self.config.other_language_retention,
                max_ppl_ratio=self.config.max_ppl_ratio,
            )

        if hf_bridge is None:
            return Stage0PruningReport(
                executed=False,
                skipped=True,
                skip_reason="No live HFForwardBridge available (synthetic_dev mode).",
                protected_languages=self.config.protected_languages,
                other_language_retention=self.config.other_language_retention,
                max_ppl_ratio=self.config.max_ppl_ratio,
            )

        vocab_size = int(getattr(hf_bridge, "vocab_size", 0) or 0)
        tokenizer = getattr(hf_bridge, "tokenizer", None)
        model_cfg = getattr(getattr(hf_bridge, "model", None), "config", None)
        vocab_cls = classify_tokenizer_vocab(
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            protected_languages=self.config.protected_languages,
            model_config=model_cfg,
        )

        # Avoid modifying tiny ASCII-only synthetic vocabularies unless explicitly forced
        if (
            not self.config.force_layer_pruning
            and vocab_cls.prunable_ids == ()
            and vocab_size <= 256
        ):
            return Stage0PruningReport(
                executed=False,
                skipped=True,
                skip_reason=(
                    f"Vocabulary contains 0 non-target script tokens (vocab_size={vocab_size}); "
                    "nothing to prune."
                ),
                protected_languages=self.config.protected_languages,
                other_language_retention=self.config.other_language_retention,
                max_ppl_ratio=self.config.max_ppl_ratio,
                vocab_size=vocab_cls.vocab_size,
                protected_token_count=len(vocab_cls.protected_ids),
                prunable_token_count=0,
            )

        prot_seqs = [hf_bridge.encode_text(p, max_length=128) for p in self.protected_probes]
        other_seqs = [hf_bridge.encode_text(p, max_length=128) for p in self.other_probes]

        baseline_ppl = self._measure_protected_ppl(
            hf_bridge,
            prot_seqs,
            perplexity_override_fn=perplexity_override_fn,
            layer_tag=-2,
        )
        current_ppl = baseline_ppl

        report = Stage0PruningReport(
            executed=True,
            skipped=False,
            protected_languages=self.config.protected_languages,
            other_language_retention=self.config.other_language_retention,
            max_ppl_ratio=self.config.max_ppl_ratio,
            vocab_size=vocab_cls.vocab_size,
            protected_token_count=len(vocab_cls.protected_ids),
            prunable_token_count=len(vocab_cls.prunable_ids),
            baseline_protected_ppl=baseline_ppl,
            after_head_protected_ppl=baseline_ppl,
            final_protected_ppl=baseline_ppl,
        )

        # ------------------------------------------------------------------
        # Tier (a): Tokenizer / Embedding & LM-Head Row Dampening
        # ------------------------------------------------------------------
        head_names = self._find_head_tensor_names(streamer)
        if vocab_cls.prunable_ids and head_names:
            head_snapshots: dict[str, tuple[bool, Any]] = {}
            head_updates: dict[str, Any] = {}
            idx_tensor = torch.tensor(vocab_cls.prunable_ids, dtype=torch.long)

            for t_name in head_names:
                orig_t, from_ov = streamer.store.read_tensor(t_name)
                if not isinstance(orig_t, torch.Tensor) or orig_t.ndim != 2:
                    continue
                valid_idx = idx_tensor[idx_tensor < int(orig_t.shape[0])]
                if valid_idx.numel() == 0:
                    continue
                head_snapshots[t_name] = (from_ov, orig_t.detach().cpu().clone())
                updated = orig_t.detach().cpu().clone()
                if updated.is_floating_point():
                    updated_f32 = updated.to(dtype=torch.float32)
                    updated_f32[valid_idx] = updated_f32[valid_idx] * float(
                        self.config.other_language_retention
                    )
                    head_updates[t_name] = updated_f32.to(dtype=orig_t.dtype)

            if head_updates:
                streamer.commit_layer_updates(head_updates)
                if hasattr(hf_bridge, "sync_overlay_weights"):
                    hf_bridge.sync_overlay_weights(streamer.store)
                else:
                    hf_bridge.apply_overlay_weights(streamer.store)

                after_head_ppl = self._measure_protected_ppl(
                    hf_bridge,
                    prot_seqs,
                    perplexity_override_fn=perplexity_override_fn,
                    layer_tag=-1,
                )
                ratio = (after_head_ppl / baseline_ppl) if baseline_ppl > 1e-12 else 1.0
                if math.isfinite(after_head_ppl) and ratio <= self.config.max_ppl_ratio:
                    report.head_tensors_pruned.extend(sorted(head_updates.keys()))
                    report.tensors_modified.extend(sorted(head_updates.keys()))
                    report.after_head_protected_ppl = after_head_ppl
                    current_ppl = after_head_ppl
                else:
                    self._restore_snapshot(streamer, hf_bridge, head_snapshots)
                    report.head_rolled_back = True
                    report.after_head_protected_ppl = baseline_ppl

        # ------------------------------------------------------------------
        # Tier (b): Internal Layer Orthogonal Null-Space Pruning + Rollback
        # ------------------------------------------------------------------
        num_layers = min(
            len(self.profile.topology.layers),
            len(getattr(hf_bridge, "decoder_layers", ())),
        )
        for layer_idx in range(num_layers):
            target_params = self._select_layer_prunable_params(streamer, layer_idx)
            if not target_params:
                continue

            prot_acts_by_param: dict[str, list[Any]] = {}
            other_acts_by_param: dict[str, list[Any]] = {}

            for seq in prot_seqs:
                captured = hf_bridge.capture_module_inputs(seq, target_params)
                for p_name, act in captured.items():
                    prot_acts_by_param.setdefault(p_name, []).append(act)

            for seq in other_seqs:
                captured = hf_bridge.capture_module_inputs(seq, target_params)
                for p_name, act in captured.items():
                    other_acts_by_param.setdefault(p_name, []).append(act)

            layer_snapshots: dict[str, tuple[bool, Any]] = {}
            layer_updates: dict[str, Any] = {}
            prot_ranks: list[int] = []
            prune_ranks: list[int] = []
            max_leak = 0.0

            for p_name in target_params:
                p_chunks = prot_acts_by_param.get(p_name)
                o_chunks = other_acts_by_param.get(p_name)
                if not p_chunks or not o_chunks:
                    continue
                orig_w, from_ov = streamer.store.read_tensor(p_name)
                if not isinstance(orig_w, torch.Tensor) or orig_w.ndim != 2:
                    continue

                x_prot = torch.cat(p_chunks, dim=0)
                x_other = torch.cat(o_chunks, dim=0)

                updated_w, r_p, r_o, leak = compute_orthogonal_pruning_update(
                    weight=orig_w,
                    protected_activations=x_prot,
                    other_activations=x_other,
                    retention=self.config.other_language_retention,
                    protected_energy_threshold=self.config.protected_energy_threshold,
                    other_sv_rel_threshold=self.config.other_sv_rel_threshold,
                    max_protected_rank=self.config.max_protected_rank,
                    max_prune_rank=self.config.max_prune_rank,
                )
                if r_o > 0:
                    layer_snapshots[p_name] = (from_ov, orig_w.detach().cpu().clone())
                    layer_updates[p_name] = updated_w
                    prot_ranks.append(r_p)
                    prune_ranks.append(r_o)
                    max_leak = max(max_leak, leak)

            if not layer_updates:
                report.layer_results.append(
                    LayerPruneResult(
                        layer_index=layer_idx,
                        tensors_examined=tuple(target_params),
                        tensors_pruned=(),
                        protected_rank_mean=0.0,
                        pruned_rank_mean=0.0,
                        max_protected_leak=0.0,
                        ppl_before=current_ppl,
                        ppl_after=current_ppl,
                        ppl_ratio=1.0,
                        accepted=True,
                        rolled_back=False,
                        reason="No orthogonal non-target directions above threshold.",
                    )
                )
                continue

            ppl_before = current_ppl
            streamer.commit_layer_updates(layer_updates)
            if hasattr(hf_bridge, "sync_overlay_weights"):
                hf_bridge.sync_overlay_weights(streamer.store)
            else:
                hf_bridge.apply_overlay_weights(streamer.store)

            ppl_after = self._measure_protected_ppl(
                hf_bridge,
                prot_seqs,
                perplexity_override_fn=perplexity_override_fn,
                layer_tag=layer_idx,
            )
            step_ratio = (ppl_after / ppl_before) if ppl_before > 1e-12 else 1.0
            total_ratio = (ppl_after / baseline_ppl) if baseline_ppl > 1e-12 else 1.0
            within_budget = (
                math.isfinite(ppl_after)
                and step_ratio <= self.config.max_ppl_ratio
                and total_ratio <= self.config.max_ppl_ratio
            )

            mean_rp = sum(prot_ranks) / float(len(prot_ranks))
            mean_ro = sum(prune_ranks) / float(len(prune_ranks))

            if within_budget:
                current_ppl = ppl_after
                report.layers_pruned.append(layer_idx)
                report.tensors_modified.extend(sorted(layer_updates.keys()))
                report.layer_results.append(
                    LayerPruneResult(
                        layer_index=layer_idx,
                        tensors_examined=tuple(target_params),
                        tensors_pruned=tuple(sorted(layer_updates.keys())),
                        protected_rank_mean=mean_rp,
                        pruned_rank_mean=mean_ro,
                        max_protected_leak=max_leak,
                        ppl_before=ppl_before,
                        ppl_after=ppl_after,
                        ppl_ratio=step_ratio,
                        accepted=True,
                        rolled_back=False,
                        reason="Accepted within protected PPL threshold.",
                    )
                )
            else:
                self._restore_snapshot(streamer, hf_bridge, layer_snapshots)
                report.layers_rolled_back.append(layer_idx)
                report.layer_results.append(
                    LayerPruneResult(
                        layer_index=layer_idx,
                        tensors_examined=tuple(target_params),
                        tensors_pruned=(),
                        protected_rank_mean=mean_rp,
                        pruned_rank_mean=mean_ro,
                        max_protected_leak=max_leak,
                        ppl_before=ppl_before,
                        ppl_after=ppl_after,
                        ppl_ratio=step_ratio,
                        accepted=False,
                        rolled_back=True,
                        reason=(
                            f"Auto-rolled back: protected PPL ratio {step_ratio:.4f} "
                            f"(cumulative {total_ratio:.4f}) exceeded max_ppl_ratio={self.config.max_ppl_ratio:.4f}."
                        ),
                    )
                )

            gc.collect()

        report.final_protected_ppl = current_ppl
        report.tensors_modified = sorted(set(report.tensors_modified))
        print(f"[stage0_language_pruning] {report.summary_line()}", file=sys.stderr, flush=True)
        return report
