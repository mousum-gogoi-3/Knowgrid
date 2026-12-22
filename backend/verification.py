"""Conservative post-generation citation & evidence verification (Step 11B).

Design guarantees (Step 11A + Audit E-1..E-5):
- Zero new models or dependencies; deterministic baseline uses existing
  ``alnum_lower_v1`` normalization while PRESERVING negation tokens.
- Never marks an answer ``supported`` merely because it contains ``[n]`` brackets.
- Hard deterministic gates (invalid citations, missing source metadata, numeric
  mismatches, and negation-polarity mismatches) CANNOT be overridden to
  ``supported`` by the optional advisory ``judge_fn``.
- ``judge_fn`` runs safely on the caller's single owning thread (no extra model
  loads or concurrent VRAM usage) with timeout/exception/JSON-parse fallback.
- ``enable_retry`` defaults to ``False`` in Base V1 Step 11B. If streaming retry
  is enabled in a later step, already-streamed SSE tokens cannot be erased and
  a dedicated replacement event (e.g. ``replace_answer``) will be required.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from backend.bm25_index import tokenize_alnum_lower

MISSING_INFO_DISCLAIMER = (
    "This information was not found in your Source Library. "
    "The following answer is based on Qwen's pretrained knowledge, not your documents."
)

VALID_STATUSES = (
    "supported",
    "partially_supported",
    "unsupported",
    "conflicting",
    "unverified",
)

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "in", "on", "at", "to", "for", "by", "from", "with", "as", "it",
        "this", "that", "these", "those", "and", "or", "but", "if", "then",
        "than", "so", "such", "into", "over", "under", "about", "there", "their",
        "its", "they", "them", "we", "our", "you", "your", "he", "she", "his",
        "her", "has", "have", "had", "do", "does", "did", "will", "would",
        "can", "could", "should", "may", "might", "also", "very", "more", "most",
        "some", "any", "all", "each", "both", "which", "who", "what", "when",
        "where", "why", "how",
    }
)

_NEGATION_TOKENS = frozenset(
    {
        "not", "no", "never", "cannot", "cant", "dont", "doesnt", "didnt",
        "wont", "wouldnt", "shouldnt", "couldnt", "isnt", "arent", "wasnt",
        "werent", "without", "unless", "none", "neither", "nor", "forbidden",
        "prohibited", "disallow", "disallowed", "reject", "rejected",
    }
)

_CONFLICT_CUES = (
    "conflict", "contradict", "disagree", "however", "whereas", "on the other hand",
    "in contrast", "differs from", "different from",
)

_CITATION_RE = re.compile(r"\[(\d+)\]")
_CODE_SPAN_RE = re.compile(r"```.*?```|`[^`]*`", re.DOTALL)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

JudgeFn = Callable[[str, str], str]


def _strip_code(text: str) -> str:
    return _CODE_SPAN_RE.sub(" ", text or "")


def extract_citation_indices(text: str) -> list[int]:
    """Extract numeric ``[n]`` citation indices ignoring code blocks/spans."""
    cleaned = _strip_code(text)
    seen: list[int] = []
    for match in _CITATION_RE.finditer(cleaned):
        idx = int(match.group(1))
        if idx not in seen:
            seen.append(idx)
    return seen


def _content_tokens(text: str) -> set[str]:
    """Tokenize with ``alnum_lower_v1``, dropping generic stopwords BUT keeping negations."""
    return {
        tok
        for tok in tokenize_alnum_lower(text)
        if (tok in _NEGATION_TOKENS) or (tok not in _STOPWORDS and len(tok) > 1)
    }


def _extract_numbers(text: str) -> set[str]:
    return {m.group(0) for m in _NUMBER_RE.finditer(text or "")}


def _has_negation(text: str) -> bool:
    # Normalize contractions like "don't" -> "dont" before token check.
    normalized = (text or "").replace("'", "").replace("’", "")
    return any(tok in _NEGATION_TOKENS for tok in tokenize_alnum_lower(normalized))


def _best_matching_sentence(claim_non_neg: set[str], evidence_text: str) -> str:
    """Return the sentence inside ``evidence_text`` with highest overlap to the claim."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(evidence_text or "") if s.strip()]
    if not sentences or not claim_non_neg:
        return evidence_text or ""
    best = sentences[0]
    best_score = -1
    for sent in sentences:
        score = len(claim_non_neg & _content_tokens(sent))
        if score > best_score:
            best_score = score
            best = sent
    return best


def _split_claims(answer: str) -> list[str]:
    """Split an answer into substantive declarative sentences (skip disclaimer/headers)."""
    stripped = _strip_code(answer).strip()
    if not stripped:
        return []
    claims: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(stripped):
        sent = raw.strip()
        if not sent:
            continue
        if sent.startswith("#"):
            continue
        if MISSING_INFO_DISCLAIMER.lower() in sent.lower():
            continue
        # Remove citation markers only when measuring substantive length.
        bare = _CITATION_RE.sub("", sent).strip(" .,:;-—")
        if len(bare.split()) < 3:
            continue
        claims.append(sent)
    return claims


def _validate_citation_map(
    cited_indices: list[int],
    citations: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]] | None = None,
) -> tuple[list[int], list[int], dict[int, dict[str, Any]], list[str]]:
    """Validate cited ``[n]`` indices against ``citations[]`` and retrieved chunks."""
    by_index: dict[int, dict[str, Any]] = {}
    for c in citations:
        idx = c.get("index")
        if isinstance(idx, int):
            by_index[idx] = c

    chunk_lookup: set[tuple[str, str]] | None = None
    chunk_text_by_key: dict[tuple[str, str], str] = {}
    if retrieved_chunks is not None:
        chunk_lookup = set()
        for ch in retrieved_chunks:
            key = (str(ch.get("document_id", "")), str(ch.get("chunk_id", "")))
            chunk_lookup.add(key)
            chunk_text_by_key[key] = str(ch.get("text", ""))

    valid: list[int] = []
    invalid: list[int] = []
    resolved: dict[int, dict[str, Any]] = {}
    warnings: list[str] = []

    for idx in cited_indices:
        meta = by_index.get(idx)
        if meta is None:
            invalid.append(idx)
            warnings.append(f"Invalid citation [{idx}] does not match any retrieved source.")
            continue
        doc_id = str(meta.get("document_id", ""))
        chunk_id = str(meta.get("chunk_id", ""))
        filename = str(meta.get("filename", ""))
        page = meta.get("page_number")
        if not doc_id or not chunk_id or not filename:
            invalid.append(idx)
            warnings.append(f"Citation [{idx}] is missing required source metadata.")
            continue
        if page is not None and (not isinstance(page, int) or page < 1):
            invalid.append(idx)
            warnings.append(f"Citation [{idx}] has invalid page number.")
            continue
        if chunk_lookup is not None and (doc_id, chunk_id) not in chunk_lookup:
            invalid.append(idx)
            warnings.append(f"Citation [{idx}] does not belong to retrieved chunks.")
            continue

        evidence_text = chunk_text_by_key.get((doc_id, chunk_id), str(meta.get("snippet", "")))
        entry = dict(meta)
        entry["evidence_text"] = evidence_text
        valid.append(idx)
        resolved[idx] = entry

    return valid, invalid, resolved, warnings


def _run_advisory_judge(
    claim: str,
    evidence: str,
    judge_fn: JudgeFn,
    timeout_seconds: float,
) -> tuple[str | None, str]:
    """Call optional advisory ``judge_fn`` safely on the caller's owning thread.

    Note (Audit V-3): To preserve the single-active-model ``threading.RLock``
    contract without spawning competing threads or model instances, preemption
    relies on the underlying HTTP client's read timeout (e.g.
    ``LlamaGenerationClient.timeout``, default 120.0s). The post-call elapsed
    check below discards slow responses and falls back to the deterministic
    verdict.
    """
    start = time.monotonic()
    try:
        raw = judge_fn(claim, evidence)
    except Exception as exc:
        return None, f"Judge call failed ({type(exc).__name__}); kept deterministic verdict."
    elapsed = time.monotonic() - start
    if elapsed > timeout_seconds:
        return None, (
            f"Judge call exceeded soft timeout ({timeout_seconds:.1f}s, "
            "elapsed check is post-call); kept deterministic verdict."
        )

    try:
        parsed = json.loads(raw)
        verdict = str(parsed.get("verdict", "")).strip().lower()
    except (ValueError, TypeError, AttributeError):
        return None, "Judge returned malformed JSON; kept deterministic verdict."

    if verdict not in ("supported", "partially_supported", "unsupported", "conflicting"):
        return None, f"Judge returned unknown verdict '{verdict}'; kept deterministic verdict."
    return verdict, ""


class VerificationService:
    """Conservative citation and claim-level evidence verifier."""

    def __init__(
        self,
        judge_fn: JudgeFn | None = None,
        judge_timeout_seconds: float = 15.0,
        enable_retry: bool = False,
    ) -> None:
        self.judge_fn = judge_fn
        self.judge_timeout_seconds = float(judge_timeout_seconds)
        # Kept False in Base V1 Step 11B (see module docstring for SSE retry note).
        self.enable_retry = bool(enable_retry)

    def verify(
        self,
        query: str,
        answer: str,
        citations: list[dict[str, Any]],
        retrieved_chunks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Verify ``answer`` conservatively against ``citations`` & ``retrieved_chunks``."""
        method = "deterministic+judge" if self.judge_fn is not None else "deterministic"
        try:
            return self._verify_internal(query, answer, citations, retrieved_chunks, method)
        except Exception as exc:
            return {
                "status": "unverified",
                "verification_method": method,
                "valid_citations": [],
                "invalid_citations": [],
                "claim_results": [],
                "conflict_detected": False,
                "answer_source_note": "verification_error",
                "warnings": [f"Verification failed safely ({type(exc).__name__})."],
            }

    def _verify_internal(
        self,
        query: str,
        answer: str,
        citations: list[dict[str, Any]],
        retrieved_chunks: list[dict[str, Any]] | None,
        method: str,
    ) -> dict[str, Any]:
        ans = (answer or "").strip()
        cited_indices = extract_citation_indices(ans)
        valid_cites, invalid_cites, resolved, warnings = _validate_citation_map(
            cited_indices, citations, retrieved_chunks
        )

        # Case 1: Pure pretrained answer carrying exact approved disclaimer & no citations.
        if ans.startswith(MISSING_INFO_DISCLAIMER) and not cited_indices:
            return {
                "status": "unverified",
                "verification_method": method,
                "valid_citations": [],
                "invalid_citations": [],
                "claim_results": [],
                "conflict_detected": False,
                "answer_source_note": "pretrained_disclaimer_present",
                "warnings": warnings,
            }

        claims = _split_claims(ans)
        claim_results: list[dict[str, Any]] = []
        conflict_detected = False

        answer_lower = ans.lower()
        distinct_cited_docs = {
            str(resolved[i].get("document_id", "")) for i in valid_cites if i in resolved
        }
        has_conflict_cue = any(cue in answer_lower for cue in _CONFLICT_CUES)

        for claim in claims:
            claim_cites = extract_citation_indices(claim)
            claim_invalid = [i for i in claim_cites if i in invalid_cites]
            claim_valid = [i for i in claim_cites if i in resolved]

            # Hard gate 1: invalid citation in claim.
            if claim_invalid:
                claim_results.append(
                    {
                        "claim": claim,
                        "citations": claim_cites,
                        "status": "unsupported",
                        "reason": "invalid_citation",
                        "overlap": 0.0,
                        "hard_gate_failed": True,
                    }
                )
                continue

            # Hard gate 2: no valid citation backing this claim.
            if not claim_valid:
                claim_results.append(
                    {
                        "claim": claim,
                        "citations": claim_cites,
                        "status": "unsupported",
                        "reason": "missing_citation",
                        "overlap": 0.0,
                        "hard_gate_failed": True,
                    }
                )
                continue

            evidence_text = "\n".join(str(resolved[i].get("evidence_text", "")) for i in claim_valid)
            claim_bare = _CITATION_RE.sub("", claim)
            claim_terms = _content_tokens(claim_bare)
            ev_terms = _content_tokens(evidence_text)

            # Remove negation tokens from generic overlap numerator denominator balance,
            # and check negation polarity explicitly as a hard gate (Audit E-1).
            claim_non_neg = claim_terms - _NEGATION_TOKENS
            overlap = (
                len(claim_non_neg & ev_terms) / len(claim_non_neg)
                if claim_non_neg
                else 0.0
            )

            claim_nums = _extract_numbers(claim_bare)
            ev_nums = _extract_numbers(evidence_text)
            missing_nums = claim_nums - ev_nums

            claim_neg = _has_negation(claim_bare)
            # Compare negation polarity against the best-matching sentence inside each
            # cited chunk so unrelated negated sentences in the same chunk do not cause
            # false negation mismatches.
            ev_neg_per_cite = [
                _has_negation(
                    _best_matching_sentence(claim_non_neg, str(resolved[i].get("evidence_text", "")))
                )
                for i in claim_valid
            ]
            if len(set(ev_neg_per_cite)) > 1 and len(claim_valid) >= 2:
                # Two cited sources disagree on polarity!
                conflict_detected = True
                claim_results.append(
                    {
                        "claim": claim,
                        "citations": claim_cites,
                        "status": "conflicting",
                        "reason": "source_polarity_conflict",
                        "overlap": round(overlap, 3),
                        "hard_gate_failed": True,
                    }
                )
                continue

            neg_mismatch = (overlap >= 0.4) and (claim_neg != any(ev_neg_per_cite))
            hard_gate_failed = bool(missing_nums) or neg_mismatch

            if missing_nums:
                det_status = "unsupported"
                reason = f"numeric_mismatch:{sorted(missing_nums)}"
            elif neg_mismatch:
                det_status = "unsupported"
                reason = "negation_mismatch"
            elif overlap >= 0.55:
                det_status = "supported"
                reason = "evidence_overlap"
            elif overlap >= 0.25:
                det_status = "partially_supported"
                reason = "partial_overlap"
            else:
                det_status = "unsupported"
                reason = "insufficient_evidence_overlap"

            final_status = det_status

            # Optional advisory judge_fn — CANNOT override deterministic hard gates (Audit E-2).
            if self.judge_fn is not None:
                judge_verdict, judge_warn = _run_advisory_judge(
                    claim_bare.strip(), evidence_text, self.judge_fn, self.judge_timeout_seconds
                )
                if judge_warn:
                    warnings.append(judge_warn)
                elif judge_verdict is not None:
                    if judge_verdict == "conflicting":
                        conflict_detected = True
                        final_status = "conflicting"
                        reason = "judge_conflict"
                    elif hard_gate_failed and judge_verdict == "supported":
                        warnings.append(
                            "Advisory judge returned 'supported' but deterministic hard gate "
                            f"({reason}) blocked upgrade."
                        )
                    else:
                        final_status = judge_verdict
                        reason = f"judge_{judge_verdict}"

            claim_results.append(
                {
                    "claim": claim,
                    "citations": claim_cites,
                    "status": final_status,
                    "reason": reason,
                    "overlap": round(overlap, 3),
                    "hard_gate_failed": hard_gate_failed,
                }
            )

        # Conservative status rollup.
        if invalid_cites:
            overall = "unsupported"
        elif conflict_detected or (has_conflict_cue and len(distinct_cited_docs) >= 2):
            overall = "conflicting"
            conflict_detected = True
        elif not claim_results:
            overall = "unsupported" if citations else "unverified"
        else:
            statuses = [c["status"] for c in claim_results]
            if all(s == "supported" for s in statuses) and valid_cites:
                overall = "supported"
            elif any(s == "supported" for s in statuses):
                overall = "partially_supported"
            else:
                overall = "unsupported"

        return {
            "status": overall,
            "verification_method": method,
            "valid_citations": valid_cites,
            "invalid_citations": invalid_cites,
            "claim_results": claim_results,
            "conflict_detected": conflict_detected,
            "answer_source_note": "document_verified" if overall == "supported" else overall,
            "warnings": warnings,
        }
