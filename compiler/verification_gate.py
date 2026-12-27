"""Anti-Parrot Multi-Hop Verification Gate for Avishkar-Core v3.2.

Evaluates compiled weights before any export or Hugging Face upload is allowed:
1. Direct recall probe
2. Paraphrased generalization probe
3. Multi-hop reasoning & thinking-tag discipline probe
4. Anti-parrot & repetition collapse detector
5. Perplexity delta + weight/locality preservation audit (supporting chained
   Stage-0 -> Stage-1 -> Stage-2 reference anchors while strictly blocking
   NaN/Inf, shape/dtype corruption, excessive Stage-2 drift, and untouched MoE
   expert mutations)

If weak multi-hop reasoning is detected while weight locality remains healthy,
the gate can invoke targeted single-layer local micro-polish via
TwoStageCompilerPipeline and re-verify before granting `upload_allowed=True`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Mapping, Sequence
import unicodedata

from compiler.stage_pipeline import TwoStageCompilerPipeline
from compiler.weight_compiler import MicroPolishResult
from runtime.layer_streamer import LayerStreamer
from scanner.model_scanner import ModelProfile

TOKEN_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "into",
        "about",
        "what",
        "when",
        "where",
        "which",
        "why",
        "how",
        "does",
        "can",
        "not",
        "but",
        "you",
        "your",
    }
)


class VerificationGateError(RuntimeError):
    """Raised when verification cannot be executed due to invalid probe setup."""


@dataclass(frozen=True)
class VerificationCase:
    """One probe test case across direct, paraphrased, or multi-hop reasoning."""

    case_id: str
    category: str  # "direct" | "paraphrased" | "multihop" | "locality"
    prompt: str
    expected_keywords: tuple[str, ...]
    forbidden_substrings: tuple[str, ...] = ()
    reasoning_hops: tuple[str, ...] = ()
    system: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "prompt": self.prompt,
            "expected_keywords": list(self.expected_keywords),
            "forbidden_substrings": list(self.forbidden_substrings),
            "reasoning_hops": list(self.reasoning_hops),
        }


@dataclass(frozen=True)
class VerificationThresholds:
    """Pass/fail thresholds enforced before allowing sharded export or upload."""

    min_direct_score: float = 0.60
    min_paraphrased_score: float = 0.55
    min_multihop_score: float = 0.55
    min_locality_score: float = 0.70
    max_parrot_ratio: float = 0.75
    max_repetition_ratio: float = 0.45
    max_perplexity_delta_ratio: float = 0.25
    max_weight_drift_ratio: float = 0.12
    require_thinking_tags_on_thinking_model: bool = True
    forbid_thinking_tags_on_nonthinking_model: bool = True

    @classmethod
    def from_config(cls, config: Any) -> VerificationThresholds:
        """Build thresholds wired from AvishkarConfig (e.g., MAX_WEIGHT_DRIFT_RATIO=0.18)."""
        drift = float(getattr(config, "max_weight_drift_ratio", cls.max_weight_drift_ratio))
        return cls(max_weight_drift_ratio=drift)


@dataclass(frozen=True)
class CaseEvaluation:
    """Detailed evaluation outcome for a single verification case."""

    case_id: str
    category: str
    passed: bool
    keyword_score: float
    hop_score: float
    parrot_ratio: float
    repetition_ratio: float
    tag_discipline_ok: bool
    forbidden_hit: bool
    response_preview: str
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "passed": self.passed,
            "keyword_score": round(self.keyword_score, 4),
            "hop_score": round(self.hop_score, 4),
            "parrot_ratio": round(self.parrot_ratio, 4),
            "repetition_ratio": round(self.repetition_ratio, 4),
            "tag_discipline_ok": self.tag_discipline_ok,
            "forbidden_hit": self.forbidden_hit,
            "response_preview": self.response_preview,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class LocalityAudit:
    """Weight integrity, perplexity delta, and MoE untouched-expert audit."""

    finite_weights_ok: bool
    modified_tensor_count: int
    max_relative_weight_drift: float
    mean_relative_weight_drift: float
    untouched_moe_experts_preserved: bool
    base_perplexity: float
    compiled_perplexity: float
    perplexity_delta_ratio: float
    locality_score: float
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "finite_weights_ok": self.finite_weights_ok,
            "modified_tensor_count": self.modified_tensor_count,
            "max_relative_weight_drift": round(self.max_relative_weight_drift, 6),
            "mean_relative_weight_drift": round(self.mean_relative_weight_drift, 6),
            "untouched_moe_experts_preserved": self.untouched_moe_experts_preserved,
            "base_perplexity": round(self.base_perplexity, 4),
            "compiled_perplexity": round(self.compiled_perplexity, 4),
            "perplexity_delta_ratio": round(self.perplexity_delta_ratio, 4),
            "locality_score": round(self.locality_score, 4),
            "notes": list(self.notes),
        }


@dataclass
class VerificationReport:
    """Final Verification Gate verdict controlling upload authorization."""

    passed: bool
    upload_allowed: bool
    model_source: str
    is_thinking_model: bool
    direct_score: float
    paraphrased_score: float
    multihop_score: float
    locality_score: float
    anti_parrot_ok: bool
    tag_discipline_ok: bool
    locality_audit: LocalityAudit
    case_evaluations: list[CaseEvaluation] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)
    recommended_micro_polish_layers: tuple[int, ...] = ()
    micro_polish_applied: list[MicroPolishResult] = field(default_factory=list)
    rolled_back: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "upload_allowed": self.upload_allowed,
            "model_source": self.model_source,
            "is_thinking_model": self.is_thinking_model,
            "direct_score": round(self.direct_score, 4),
            "paraphrased_score": round(self.paraphrased_score, 4),
            "multihop_score": round(self.multihop_score, 4),
            "locality_score": round(self.locality_score, 4),
            "anti_parrot_ok": self.anti_parrot_ok,
            "tag_discipline_ok": self.tag_discipline_ok,
            "locality_audit": self.locality_audit.to_dict(),
            "case_evaluations": [c.to_dict() for c in self.case_evaluations],
            "failure_reasons": list(self.failure_reasons),
            "recommended_micro_polish_layers": list(self.recommended_micro_polish_layers),
            "micro_polish_applied": [m.to_dict() for m in self.micro_polish_applied],
            "rolled_back": self.rolled_back,
        }

    def summary_line(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"VerifyGate={verdict} | UploadAllowed={self.upload_allowed} | "
            f"Direct={self.direct_score:.2f} | Para={self.paraphrased_score:.2f} | "
            f"MultiHop={self.multihop_score:.2f} | Locality={self.locality_score:.2f} | "
            f"AntiParrot={self.anti_parrot_ok} | TagsOK={self.tag_discipline_ok}"
        )


def _extract_unicode_words(text: str) -> list[str]:
    """Extract Unicode words preserving Indic/Devanagari combining marks (Mn/Mc/Me)."""
    normalized = unicodedata.normalize("NFC", text)
    words: list[str] = []
    buf: list[str] = []
    for ch in normalized:
        cat = unicodedata.category(ch)
        if not cat:
            if buf:
                words.append("".join(buf))
                buf = []
            continue
        lead = cat[0]
        if lead in ("L", "N"):
            buf.append(ch)
        elif lead == "M":
            if buf:
                buf.append(ch)
        else:
            if buf:
                words.append("".join(buf))
                buf = []
    if buf:
        words.append("".join(buf))
    return words


def _content_words(text: str) -> list[str]:
    return [
        w.lower()
        for w in _extract_unicode_words(text)
        if len(w) >= 3 and w.lower() not in STOPWORDS
    ]


def compute_parrot_ratio(prompt: str, response: str) -> float:
    """Estimate how much of `response` merely parrots `prompt` verbatim/lexically."""
    p_clean = " ".join(prompt.lower().split())
    r_clean = " ".join(response.lower().split())
    if not r_clean:
        return 1.0
    if p_clean and p_clean == r_clean:
        return 1.0

    if p_clean and len(p_clean) >= 12 and p_clean in r_clean:
        extra_chars = len(r_clean) - len(p_clean)
        if extra_chars < max(12, int(len(p_clean) * 0.25)):
            return 0.95

    p_words = _content_words(prompt)
    r_words = _content_words(response)
    if not r_words:
        return 1.0
    if not p_words:
        return 0.0

    p_set = set(p_words)
    overlap_count = sum(1 for w in r_words if w in p_set)
    p_ngrams = set(zip(p_words, p_words[1:], p_words[2:])) if len(p_words) >= 3 else set()
    r_ngrams = list(zip(r_words, r_words[1:], r_words[2:])) if len(r_words) >= 3 else []
    ngram_copy = (
        sum(1 for ng in r_ngrams if ng in p_ngrams) / float(len(r_ngrams))
        if r_ngrams
        else 0.0
    )

    lexical_overlap = overlap_count / float(len(r_words))
    if len(r_words) <= len(p_words) + 2:
        return max(lexical_overlap, ngram_copy)
    return max(ngram_copy, lexical_overlap * 0.75)


def compute_repetition_ratio(response: str) -> float:
    """Detect degenerate repetition loops (e.g., repeating phrases or words)."""
    words = [w.lower() for w in _extract_unicode_words(response)]
    if len(words) < 6:
        return 0.0

    trigrams = list(zip(words, words[1:], words[2:]))
    if not trigrams:
        return 0.0
    counts = Counter(trigrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    trigram_rep = repeated / float(len(trigrams))

    max_single_share = max(Counter(words).values()) / float(len(words))
    return max(trigram_rep, max(0.0, max_single_share - 0.35) * 1.5)


def _check_thinking_tag_discipline(
    response: str,
    profile: ModelProfile,
    thresholds: VerificationThresholds,
    category: str,
) -> tuple[bool, str | None]:
    known_tags = ("<think>", "</think>", "<|begin_of_thought|>", "<|end_of_thought|>")
    think = profile.thinking

    if not think.is_thinking_model:
        if thresholds.forbid_thinking_tags_on_nonthinking_model:
            for tag in known_tags:
                if tag in response:
                    return False, f"Non-thinking model leaked forbidden thinking tag '{tag}'."
        return True, None

    open_tag = think.open_tag or "<think>"
    close_tag = think.close_tag or "</think>"
    has_open = open_tag in response
    has_close = close_tag in response

    if has_open != has_close:
        return False, f"Unbalanced thinking tags ({open_tag} present={has_open}, {close_tag} present={has_close})."
    if has_open and has_close and response.find(open_tag) > response.find(close_tag):
        return False, f"Malformed thinking tag order ({close_tag} precedes {open_tag})."

    if (
        thresholds.require_thinking_tags_on_thinking_model
        and category == "multihop"
        and not (has_open and has_close)
    ):
        return False, f"Thinking model omitted required {open_tag}...{close_tag} block on multi-hop case."

    return True, None


def _strip_thinking_block(response: str, profile: ModelProfile) -> tuple[str, str]:
    """Split response into (thinking_text, final_answer_text)."""
    think = profile.thinking
    if not think.is_thinking_model or not think.open_tag or not think.close_tag:
        return "", response
    s = response.find(think.open_tag)
    e = response.find(think.close_tag)
    if s >= 0 and e > s:
        inner = response[s + len(think.open_tag) : e].strip()
        answer = (response[:s] + " " + response[e + len(think.close_tag) :]).strip()
        return inner, answer
    return "", response


def _merge_reference_anchors(
    reference_weights: Mapping[str, Any] | None = None,
    stage0_reference_weights: Mapping[str, Any] | None = None,
    stage1_reference_weights: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge Stage-0, Stage-1, and explicit reference anchors in precedence order."""
    merged: dict[str, Any] = {}
    if stage0_reference_weights:
        merged.update(stage0_reference_weights)
    if stage1_reference_weights:
        merged.update(stage1_reference_weights)
    if reference_weights:
        merged.update(reference_weights)
    return merged


def evaluate_response_case(
    case: VerificationCase,
    response: str,
    profile: ModelProfile,
    thresholds: VerificationThresholds,
) -> CaseEvaluation:
    """Score a single model response against anti-parrot, recall, hop, and tag rules."""
    notes: list[str] = []
    thinking_text, answer_text = _strip_thinking_block(response, profile)
    eval_target = answer_text if answer_text else response
    lower_full = response.lower()
    lower_answer = eval_target.lower()
    lower_think_and_ans = (thinking_text + "\n" + eval_target).lower()

    if case.expected_keywords:
        hits = sum(1 for kw in case.expected_keywords if kw.lower() in lower_answer)
        keyword_score = hits / float(len(case.expected_keywords))
    else:
        keyword_score = 1.0 if eval_target.strip() else 0.0

    if case.reasoning_hops:
        hop_hits = sum(1 for hop in case.reasoning_hops if hop.lower() in lower_think_and_ans)
        hop_score = hop_hits / float(len(case.reasoning_hops))
    else:
        hop_score = keyword_score

    forbidden_hit = False
    for bad in case.forbidden_substrings:
        if bad and bad.lower() in lower_full:
            forbidden_hit = True
            notes.append(f"Matched forbidden substring: {bad!r}")

    parrot_ratio = compute_parrot_ratio(case.prompt, eval_target)
    if parrot_ratio > thresholds.max_parrot_ratio:
        notes.append(f"Parrot ratio {parrot_ratio:.2f} > {thresholds.max_parrot_ratio:.2f}")

    repetition_ratio = compute_repetition_ratio(response)
    if repetition_ratio > thresholds.max_repetition_ratio:
        notes.append(f"Repetition ratio {repetition_ratio:.2f} > {thresholds.max_repetition_ratio:.2f}")

    tag_ok, tag_note = _check_thinking_tag_discipline(
        response=response,
        profile=profile,
        thresholds=thresholds,
        category=case.category,
    )
    if not tag_ok and tag_note:
        notes.append(tag_note)

    min_req = {
        "direct": thresholds.min_direct_score,
        "paraphrased": thresholds.min_paraphrased_score,
        "multihop": thresholds.min_multihop_score,
        "locality": thresholds.min_locality_score,
    }.get(case.category, 0.55)

    combined_score = (0.5 * keyword_score + 0.5 * hop_score) if case.category == "multihop" else keyword_score
    passed = (
        combined_score >= min_req
        and not forbidden_hit
        and parrot_ratio <= thresholds.max_parrot_ratio
        and repetition_ratio <= thresholds.max_repetition_ratio
        and tag_ok
    )

    preview = response.strip().replace("\n", " ")[:140]
    return CaseEvaluation(
        case_id=case.case_id,
        category=case.category,
        passed=passed,
        keyword_score=keyword_score,
        hop_score=hop_score,
        parrot_ratio=parrot_ratio,
        repetition_ratio=repetition_ratio,
        tag_discipline_ok=tag_ok,
        forbidden_hit=forbidden_hit,
        response_preview=preview,
        notes=tuple(notes),
    )


def audit_weight_locality(
    streamer: LayerStreamer,
    profile: ModelProfile,
    thresholds: VerificationThresholds,
    expected_untouched_experts: Mapping[int, Sequence[int]] | None = None,
    perplexity_fn: Callable[[LayerStreamer], tuple[float, float]] | None = None,
    reference_weights: Mapping[str, Any] | None = None,
    stage0_reference_weights: Mapping[str, Any] | None = None,
    stage1_reference_weights: Mapping[str, Any] | None = None,
) -> LocalityAudit:
    """Audit finite tensors, relative Frobenius weight drift, MoE preservation, and perplexity.

    Supports chained Stage-0 -> Stage-1 -> Stage-2 reference anchors:
    `effective_refs` merges `stage0_reference_weights`, `stage1_reference_weights`,
    and `reference_weights` so Stage-2 locality drift is audited cleanly against
    the post-Stage-1 (or post-Stage-0) anchor, while still strictly blocking
    NaN/Inf, shape/dtype corruption, excessive Stage-2 drift, and untouched MoE
    expert mutations.
    """
    dirty_names = streamer.store.dirty_tensor_names
    notes: list[str] = []
    finite_ok = True
    drifts: list[float] = []
    effective_refs = _merge_reference_anchors(
        reference_weights=reference_weights,
        stage0_reference_weights=stage0_reference_weights,
        stage1_reference_weights=stage1_reference_weights,
    )

    try:
        import torch  # type: ignore[import-not-found]

        has_torch = True
    except ImportError:
        torch = None
        has_torch = False

    for name in dirty_names:
        updated_t, from_ov = streamer.store.read_tensor(name)
        if not from_ov:
            continue
        if has_torch and isinstance(updated_t, torch.Tensor):
            if not bool(torch.isfinite(updated_t).all().item()):
                finite_ok = False
                notes.append(f"Non-finite values detected in modified tensor '{name}'.")
                continue

            ref_t: Any = None
            if name in effective_refs and isinstance(effective_refs[name], torch.Tensor):
                ref_t = effective_refs[name]

            if ref_t is None:
                shard_name = streamer.manifest.tensor_to_shard.get(name)
                if shard_name is not None:
                    handle = streamer.store._open_shard(shard_name)
                    base_t = handle.get_tensor(name)
                    if isinstance(base_t, torch.Tensor):
                        ref_t = base_t

            if isinstance(ref_t, torch.Tensor):
                if tuple(updated_t.shape) != tuple(ref_t.shape):
                    finite_ok = False
                    notes.append(
                        f"Shape mismatch detected in modified tensor '{name}': "
                        f"expected {tuple(ref_t.shape)}, got {tuple(updated_t.shape)}."
                    )
                    continue
                if updated_t.dtype != ref_t.dtype:
                    finite_ok = False
                    notes.append(
                        f"Dtype mismatch detected in modified tensor '{name}': "
                        f"expected {ref_t.dtype}, got {updated_t.dtype}."
                    )
                    continue

                b_f32 = ref_t.detach().to(device="cpu", dtype=torch.float32)
                u_f32 = updated_t.detach().to(device="cpu", dtype=torch.float32)
                b_norm = float(torch.linalg.norm(b_f32).item()) or 1.0
                d_norm = float(torch.linalg.norm(u_f32 - b_f32).item())
                drifts.append(d_norm / b_norm)

    max_drift = max(drifts) if drifts else 0.0
    mean_drift = (sum(drifts) / float(len(drifts))) if drifts else 0.0
    if max_drift > thresholds.max_weight_drift_ratio:
        notes.append(
            f"Max relative weight drift {max_drift:.4f} exceeds limit {thresholds.max_weight_drift_ratio:.4f}."
        )

    untouched_ok = True
    if profile.topology.moe.is_moe and expected_untouched_experts:
        dirty_set = set(dirty_names)
        for layer_idx, eids in expected_untouched_experts.items():
            if layer_idx >= len(profile.topology.layers):
                continue
            spec = profile.topology.layers[layer_idx]
            for eid in eids:
                for param_name in spec.expert_params.get(eid, ()):
                    if param_name not in dirty_set:
                        continue
                    preserved_from_ref = False
                    if (
                        has_torch
                        and param_name in effective_refs
                        and isinstance(effective_refs[param_name], torch.Tensor)
                    ):
                        cur_t, _ = streamer.store.read_tensor(param_name)
                        ref_t = effective_refs[param_name]
                        if (
                            isinstance(cur_t, torch.Tensor)
                            and tuple(cur_t.shape) == tuple(ref_t.shape)
                            and cur_t.dtype == ref_t.dtype
                            and bool(
                                torch.equal(
                                    cur_t.detach().to(device="cpu"),
                                    ref_t.detach().to(device="cpu"),
                                )
                            )
                        ):
                            preserved_from_ref = True
                    if not preserved_from_ref:
                        untouched_ok = False
                        notes.append(
                            f"Untouched MoE expert {eid} on layer {layer_idx} was unexpectedly modified ({param_name})."
                        )

    if perplexity_fn is not None:
        base_ppl, compiled_ppl = perplexity_fn(streamer)
        base_ppl = max(1e-6, float(base_ppl))
        compiled_ppl = max(1e-6, float(compiled_ppl))
        ppl_delta = (compiled_ppl - base_ppl) / base_ppl
    else:
        base_ppl = 10.0
        compiled_ppl = base_ppl * math.exp(min(5.0, mean_drift * 1.5))
        ppl_delta = (compiled_ppl - base_ppl) / base_ppl

    if ppl_delta > thresholds.max_perplexity_delta_ratio:
        notes.append(
            f"Perplexity increased by {ppl_delta:.2%} (limit {thresholds.max_perplexity_delta_ratio:.2%})."
        )

    if not finite_ok or not untouched_ok:
        locality_score = 0.0
    else:
        drift_penalty = min(1.0, max_drift / max(1e-6, thresholds.max_weight_drift_ratio * 2.0))
        ppl_penalty = min(1.0, max(0.0, ppl_delta) / max(1e-6, thresholds.max_perplexity_delta_ratio * 2.0))
        locality_score = max(0.0, 1.0 - (0.5 * drift_penalty + 0.5 * ppl_penalty))

    return LocalityAudit(
        finite_weights_ok=finite_ok,
        modified_tensor_count=len(dirty_names),
        max_relative_weight_drift=max_drift,
        mean_relative_weight_drift=mean_drift,
        untouched_moe_experts_preserved=untouched_ok,
        base_perplexity=base_ppl,
        compiled_perplexity=compiled_ppl,
        perplexity_delta_ratio=ppl_delta,
        locality_score=locality_score,
        notes=tuple(notes),
    )


def build_default_verification_cases(
    finetune_records: Sequence[Mapping[str, Any]],
    max_cases_per_category: int = 3,
    is_thinking_model: bool = True,
) -> list[VerificationCase]:
    """Auto-derive direct, paraphrased, and multi-hop probe cases from Stage 2 records."""
    cases: list[VerificationCase] = []
    for idx, rec in enumerate(finetune_records[:max_cases_per_category], start=1):
        user_q = str(rec.get("user", "")).strip()
        assistant_a = str(rec.get("assistant", "")).strip()
        thinking_t = str(rec.get("Max_Thinking", "")).strip()
        system_s = str(rec.get("system", "")).strip()
        if not user_q or not assistant_a:
            continue

        ans_words = list(dict.fromkeys(_content_words(assistant_a)))[:4]
        hop_words = (
            list(dict.fromkeys(_content_words(thinking_t)))[:3]
            if is_thinking_model
            else []
        )

        cases.append(
            VerificationCase(
                case_id=f"direct-{idx:02d}",
                category="direct",
                prompt=user_q,
                expected_keywords=tuple(ans_words),
                system=system_s,
            )
        )
        cases.append(
            VerificationCase(
                case_id=f"paraphrase-{idx:02d}",
                category="paraphrased",
                prompt=f"In your own words, explain clearly: {user_q}",
                expected_keywords=tuple(ans_words[:3]),
                system=system_s,
            )
        )
        cases.append(
            VerificationCase(
                case_id=f"multihop-{idx:02d}",
                category="multihop",
                prompt=f"Reason step by step and synthesize the conclusion for: {user_q}",
                expected_keywords=tuple(ans_words[:3]),
                reasoning_hops=tuple(hop_words),
                system=system_s,
            )
        )
    return cases


class AntiParrotVerificationGate:
    """Enforces Anti-Parrot Multi-Hop + Locality Verification before HF Upload."""

    def __init__(
        self,
        profile: ModelProfile,
        thresholds: VerificationThresholds | None = None,
    ) -> None:
        self.profile = profile
        self.thresholds = thresholds if thresholds is not None else VerificationThresholds()

    def evaluate(
        self,
        streamer: LayerStreamer,
        cases: Sequence[VerificationCase],
        responder: Callable[[VerificationCase], str],
        expected_untouched_experts: Mapping[int, Sequence[int]] | None = None,
        perplexity_fn: Callable[[LayerStreamer], tuple[float, float]] | None = None,
        reference_weights: Mapping[str, Any] | None = None,
        stage0_reference_weights: Mapping[str, Any] | None = None,
        stage1_reference_weights: Mapping[str, Any] | None = None,
    ) -> VerificationReport:
        """Run all probes + weight locality audit and emit a strict VerificationReport."""
        if not cases:
            raise VerificationGateError("VerificationGate requires at least one VerificationCase.")

        evaluations = [
            evaluate_response_case(
                case=case,
                response=str(responder(case)),
                profile=self.profile,
                thresholds=self.thresholds,
            )
            for case in cases
        ]

        def _cat_avg(cat: str, default: float = 1.0) -> float:
            items = [e for e in evaluations if e.category == cat]
            if not items:
                return default
            if cat == "multihop":
                return sum(0.5 * e.keyword_score + 0.5 * e.hop_score for e in items) / float(len(items))
            return sum(e.keyword_score for e in items) / float(len(items))

        direct_score = _cat_avg("direct")
        paraphrased_score = _cat_avg("paraphrased")
        multihop_score = _cat_avg("multihop")
        case_locality_score = _cat_avg("locality")

        anti_parrot_ok = all(
            (e.parrot_ratio <= self.thresholds.max_parrot_ratio)
            and (e.repetition_ratio <= self.thresholds.max_repetition_ratio)
            and (not e.forbidden_hit)
            for e in evaluations
        )
        tag_discipline_ok = all(e.tag_discipline_ok for e in evaluations)

        locality_audit = audit_weight_locality(
            streamer=streamer,
            profile=self.profile,
            thresholds=self.thresholds,
            expected_untouched_experts=expected_untouched_experts,
            perplexity_fn=perplexity_fn,
            reference_weights=reference_weights,
            stage0_reference_weights=stage0_reference_weights,
            stage1_reference_weights=stage1_reference_weights,
        )
        combined_locality = min(locality_audit.locality_score, case_locality_score)

        failures: list[str] = []
        if not locality_audit.finite_weights_ok:
            failures.append("Non-finite weight tensors detected in compiled overlay.")
        if not locality_audit.untouched_moe_experts_preserved:
            failures.append("Untouched MoE experts were modified outside active Top-K mask.")
        if locality_audit.max_relative_weight_drift > self.thresholds.max_weight_drift_ratio:
            failures.append(
                f"Weight drift {locality_audit.max_relative_weight_drift:.4f} exceeded max {self.thresholds.max_weight_drift_ratio:.4f}."
            )
        if locality_audit.perplexity_delta_ratio > self.thresholds.max_perplexity_delta_ratio:
            failures.append(
                f"Perplexity regression {locality_audit.perplexity_delta_ratio:.2%} exceeded max {self.thresholds.max_perplexity_delta_ratio:.2%}."
            )
        if combined_locality < self.thresholds.min_locality_score:
            failures.append(
                f"Locality score {combined_locality:.2f} below threshold {self.thresholds.min_locality_score:.2f}."
            )
        if direct_score < self.thresholds.min_direct_score:
            failures.append(
                f"Direct recall score {direct_score:.2f} below threshold {self.thresholds.min_direct_score:.2f}."
            )
        if paraphrased_score < self.thresholds.min_paraphrased_score:
            failures.append(
                f"Paraphrased generalization {paraphrased_score:.2f} below threshold {self.thresholds.min_paraphrased_score:.2f}."
            )
        if multihop_score < self.thresholds.min_multihop_score:
            failures.append(
                f"Multi-hop reasoning score {multihop_score:.2f} below threshold {self.thresholds.min_multihop_score:.2f}."
            )
        if not anti_parrot_ok:
            failures.append("Anti-parrot / repetition / forbidden-content check failed.")
        if not tag_discipline_ok:
            failures.append("Thinking-tag discipline check failed.")

        recommended_layers: tuple[int, ...] = ()
        if (
            multihop_score < self.thresholds.min_multihop_score
            and locality_audit.finite_weights_ok
            and locality_audit.untouched_moe_experts_preserved
        ):
            r_band = self.profile.topology.zones.reasoning_thinking_layers
            if r_band:
                mid = r_band[len(r_band) // 2]
                recommended_layers = (mid,)

        passed = len(failures) == 0
        return VerificationReport(
            passed=passed,
            upload_allowed=passed,
            model_source=self.profile.model_source,
            is_thinking_model=self.profile.thinking.is_thinking_model,
            direct_score=direct_score,
            paraphrased_score=paraphrased_score,
            multihop_score=multihop_score,
            locality_score=combined_locality,
            anti_parrot_ok=anti_parrot_ok,
            tag_discipline_ok=tag_discipline_ok,
            locality_audit=locality_audit,
            case_evaluations=evaluations,
            failure_reasons=failures,
            recommended_micro_polish_layers=recommended_layers,
        )

    def verify_and_polish(
        self,
        pipeline: TwoStageCompilerPipeline,
        cases: Sequence[VerificationCase],
        responder: Callable[[VerificationCase], str],
        expected_untouched_experts: Mapping[int, Sequence[int]] | None = None,
        perplexity_fn: Callable[[LayerStreamer], tuple[float, float]] | None = None,
        polish_token_ids: Sequence[int] | None = None,
        auto_rollback_on_fail: bool = False,
        reference_weights: Mapping[str, Any] | None = None,
        stage0_reference_weights: Mapping[str, Any] | None = None,
        stage1_reference_weights: Mapping[str, Any] | None = None,
    ) -> VerificationReport:
        """Verify compiled weights; if weak reasoning is found, micro-polish 1 layer & re-verify."""
        if (
            reference_weights is None
            and stage0_reference_weights is None
            and stage1_reference_weights is None
        ):
            effective_ref = (
                getattr(pipeline, "final_reference_weights", None)
                or getattr(pipeline, "stage0_reference_weights", None)
            )
        else:
            effective_ref = reference_weights

        report = self.evaluate(
            streamer=pipeline.streamer,
            cases=cases,
            responder=responder,
            expected_untouched_experts=expected_untouched_experts,
            perplexity_fn=perplexity_fn,
            reference_weights=effective_ref,
            stage0_reference_weights=stage0_reference_weights,
            stage1_reference_weights=stage1_reference_weights,
        )

        if not report.passed and report.recommended_micro_polish_layers:
            polish_results: list[MicroPolishResult] = []
            for target_layer in report.recommended_micro_polish_layers:
                res = pipeline.run_local_micro_polish(
                    layer_index=target_layer,
                    token_ids=polish_token_ids,
                )
                polish_results.append(res)

            rechecked = self.evaluate(
                streamer=pipeline.streamer,
                cases=cases,
                responder=responder,
                expected_untouched_experts=expected_untouched_experts,
                perplexity_fn=perplexity_fn,
                reference_weights=effective_ref,
                stage0_reference_weights=stage0_reference_weights,
                stage1_reference_weights=stage1_reference_weights,
            )
            rechecked.micro_polish_applied.extend(polish_results)
            report = rechecked

        if not report.passed and auto_rollback_on_fail:
            pipeline.rollback_all()
            report.rolled_back = True
            report.upload_allowed = False

        return report
