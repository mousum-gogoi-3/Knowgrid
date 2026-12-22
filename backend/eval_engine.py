"""Offline RAG evaluation engine for Knowgrid Base V1 (Step 11B).

Design guarantees (Step 11A + Audit E-3, E-4, E-6, E-7):
- Reports all 6 metrics separately (never collapsed into one combined score).
- Macro-averages across cases, explicitly excluding ``None`` values (e.g.,
  retrieval metrics on ``unanswerable`` cases).
- ``Precision@K`` divides by ``K`` (standard IR definition: if a case has 1
  relevant chunk and ``K=5``, maximum possible Precision@5 is ``0.20``).
- Zero-division safe ``Citation Accuracy``:
  - ``unanswerable`` with 0 citations + exact disclaimer -> ``1.0``
  - ``answerable`` with 0 citations -> ``0.0``
  - any invalid citation -> ``0.0``
  - otherwise ``supporting_valid_citations / total_emitted_citations``
- Deterministic ``Answer Correctness`` formula:
  - ``unanswerable``: ``1.0`` iff exact ``MISSING_INFO_DISCLAIMER`` and 0 citations, else ``0.0``
  - ``answerable`` / ``partially_answerable``:
    ``0.7 * term_coverage + 0.3 * numeric_match`` when expected numbers exist,
    otherwise ``term_coverage``.
- Redacts secrets and absolute filesystem paths from saved JSON reports.
- Prevents path traversal on ``dataset_name`` and ``run_id``.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.bm25_index import BM25Index
from backend.db import Database
from backend.llama_client import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from backend.rag import EmbedFn, GenerateFn, RAGService, RerankFn
from backend.retrieval import RetrievalConfig, RetrievalService
from backend.vector_store import VectorStore
from backend.verification import (
    MISSING_INFO_DISCLAIMER,
    VerificationService,
    _content_tokens,
    _extract_numbers,
    extract_citation_indices,
)

VALID_MODES = ("retrieval_only", "full")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
_SECRET_KEYS = frozenset({"token", "api_key", "authorization", "password", "x-knowgrid-token"})
_DRIVE_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"']+")


class EvaluationError(Exception):
    """Raised on invalid dataset names, run IDs, modes, or missing files."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _validate_safe_name(value: str, label: str = "identifier") -> str:
    cleaned = (value or "").strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise EvaluationError(f"Invalid {label}.", status_code=400)
    if not _SAFE_ID_RE.match(cleaned):
        raise EvaluationError(f"Invalid {label}.", status_code=400)
    return cleaned


def _redact_obj(obj: Any) -> Any:
    """Strip secret keys and redact Windows absolute drive paths before saving."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in _SECRET_KEYS:
                continue
            cleaned[k] = _redact_obj(v)
        return cleaned
    if isinstance(obj, list):
        return [_redact_obj(item) for item in obj]
    if isinstance(obj, str):
        return _DRIVE_PATH_RE.sub("<redacted-path>", obj)
    return obj


def _macro_mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)


def compute_retrieval_metrics(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: list[str],
    k: int,
    answerability: str,
) -> dict[str, float | None]:
    """Compute Recall@K, Precision@K (divides by K), and MRR for one case."""
    if answerability == "unanswerable" or not relevant_chunk_ids:
        return {"recall_at_k": None, "precision_at_k": None, "mrr": None}

    top_k = retrieved_chunk_ids[:k]
    rel = set(relevant_chunk_ids)
    hits = [cid for cid in top_k if cid in rel]
    recall = len(set(hits)) / len(rel)
    precision = len(set(hits)) / float(k)

    mrr = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in rel:
            mrr = 1.0 / rank
            break

    return {
        "recall_at_k": round(recall, 4),
        "precision_at_k": round(precision, 4),
        "mrr": round(mrr, 4),
    }


def compute_answer_correctness(
    answer: str,
    expected_answer: str,
    answerability: str,
) -> float:
    """Explicit deterministic Answer Correctness scoring formula (Audit E-3)."""
    ans = (answer or "").strip()
    cited = extract_citation_indices(ans)
    if answerability == "unanswerable":
        return 1.0 if (ans.startswith(MISSING_INFO_DISCLAIMER) and not cited) else 0.0

    exp_terms = _content_tokens(expected_answer)
    ans_terms = _content_tokens(ans)
    term_coverage = (len(exp_terms & ans_terms) / len(exp_terms)) if exp_terms else 1.0

    exp_nums = _extract_numbers(expected_answer)
    if exp_nums:
        ans_nums = _extract_numbers(ans)
        num_match = len(exp_nums & ans_nums) / len(exp_nums)
        score = 0.7 * term_coverage + 0.3 * num_match
    else:
        score = term_coverage
    return round(min(1.0, max(0.0, score)), 4)


def compute_faithfulness(verification_report: dict[str, Any], answerability: str) -> float | None:
    """Fraction of substantive claims classified ``supported`` (or ``None`` if none)."""
    claims = verification_report.get("claim_results") or []
    if not claims:
        if answerability == "unanswerable" and verification_report.get("answer_source_note") == "pretrained_disclaimer_present":
            return 1.0
        return None
    supported = sum(1 for c in claims if c.get("status") == "supported")
    return round(supported / len(claims), 4)


def compute_citation_accuracy(
    answer: str,
    verification_report: dict[str, Any],
    answerability: str,
) -> float:
    """Zero-division safe Citation Accuracy (Audit E-3)."""
    cited = extract_citation_indices(answer)
    if not cited:
        if (
            answerability == "unanswerable"
            and (answer or "").strip().startswith(MISSING_INFO_DISCLAIMER)
        ):
            return 1.0
        return 0.0

    invalid = verification_report.get("invalid_citations") or []
    if invalid:
        return 0.0

    claims = verification_report.get("claim_results") or []
    supporting_cites: set[int] = set()
    for c in claims:
        if c.get("status") in ("supported", "conflicting"):
            for idx in c.get("citations") or []:
                supporting_cites.add(idx)

    valid_cites = set(verification_report.get("valid_citations") or [])
    matched = len(valid_cites & supporting_cites)
    return round(matched / len(cited), 4)


def seed_synthetic_corpus(
    dataset: dict[str, Any],
    db: Database,
    vector_store: VectorStore,
    bm25_index: BM25Index,
    embed_fn: EmbedFn,
) -> int:
    """Seed ``dataset['documents']`` into an ISOLATED evaluation store/index (Audit E-4).

    Never call this against the user's production Source Library database.
    """
    docs = dataset.get("documents") or []
    if not docs:
        return 0
    now = datetime.now(timezone.utc).isoformat()
    seeded_chunks = 0
    for doc in docs:
        doc_id = str(doc["document_id"])
        filename = str(doc.get("filename", f"{doc_id}.txt"))
        file_type = str(doc.get("file_type", "txt"))
        chunks_raw = doc.get("chunks") or []
        chunks: list[dict[str, Any]] = []
        total_bytes = 0
        for ch in chunks_raw:
            text = str(ch["text"])
            total_bytes += len(text.encode("utf-8"))
            chunks.append(
                {
                    "document_id": doc_id,
                    "chunk_id": str(ch["chunk_id"]),
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_index": int(ch.get("chunk_index", 0)),
                    "page_number": ch.get("page_number"),
                    "section_title": ch.get("section_title"),
                    "extraction_method": "synthetic_eval",
                    "chunking_strategy": "synthetic_eval",
                    "char_start": 0,
                    "char_end": len(text),
                    "estimated_token_count": max(1, len(text) // 4),
                    "text": text,
                }
            )
        with db.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (id, original_filename, relative_path, file_type, file_size_bytes,
                 status, chunk_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    f"evaluation/synthetic/{filename}",
                    file_type,
                    max(1, total_bytes),
                    len(chunks),
                    now,
                    now,
                ),
            )
        if chunks:
            embeddings = embed_fn([c["text"] for c in chunks])
            vector_store.upsert_chunks(chunks, embeddings)
            bm25_index.upsert_document(doc_id, chunks)
            seeded_chunks += len(chunks)
    return seeded_chunks


class EvaluationEngine:
    """Runs reproducible sequential RAG evaluations and saves redacted JSON reports."""

    def __init__(
        self,
        datasets_dir: Path,
        reports_dir: Path,
        retrieval_service: RetrievalService | None = None,
        rag_service: RAGService | None = None,
        verifier: VerificationService | None = None,
        retrieval_config: RetrievalConfig | None = None,
    ) -> None:
        self.datasets_dir = Path(datasets_dir)
        self.reports_dir = Path(reports_dir)
        self.retrieval_service = retrieval_service
        self.rag_service = rag_service
        self.verifier = verifier or VerificationService()
        self.retrieval_config = retrieval_config or RetrievalConfig()

    def list_datasets(self) -> list[str]:
        if not self.datasets_dir.exists():
            return []
        return sorted(p.name for p in self.datasets_dir.glob("*.json") if p.is_file())

    def load_dataset(self, dataset_name: str) -> dict[str, Any]:
        safe_name = _validate_safe_name(dataset_name, "dataset_name")
        if not safe_name.endswith(".json"):
            raise EvaluationError("Dataset name must end with .json.", status_code=400)
        path = (self.datasets_dir / safe_name).resolve()
        if path.parent != self.datasets_dir.resolve() or not path.exists():
            raise EvaluationError("Evaluation dataset not found.", status_code=404)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise EvaluationError(f"Failed to read dataset ({type(exc).__name__}).", status_code=400) from exc
        if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
            raise EvaluationError("Invalid evaluation dataset format.", status_code=400)
        return data

    def run(
        self,
        dataset_name: str,
        mode: str = "retrieval_only",
        k: int = 5,
        categories: list[str] | None = None,
        case_ids: list[str] | None = None,
        embed_fn: EmbedFn | None = None,
        rerank_fn: RerankFn | None = None,
        generate_fn: GenerateFn | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_label: str = "unknown",
    ) -> dict[str, Any]:
        """Run evaluation sequentially and save redacted JSON report."""
        if mode not in VALID_MODES:
            raise EvaluationError(f"Unsupported evaluation mode '{mode}'.", status_code=400)
        if not isinstance(k, int) or k < 1 or k > 20:
            raise EvaluationError("k must be an integer between 1 and 20.", status_code=400)
        if k > self.retrieval_config.final_top_k:
            raise EvaluationError(
                f"Requested k={k} exceeds effective retrieval limit "
                f"final_top_k={self.retrieval_config.final_top_k}.",
                status_code=400,
            )
        if self.retrieval_service is None:
            raise EvaluationError("Retrieval service is not configured.", status_code=503)
        if mode == "full" and (self.rag_service is None or generate_fn is None):
            raise EvaluationError("Full evaluation mode requires RAG and generation functions.", status_code=503)

        dataset = self.load_dataset(dataset_name)
        cases = list(dataset["cases"])
        if categories:
            allowed_cats = {c.strip().lower() for c in categories if c.strip()}
            cases = [c for c in cases if str(c.get("category", "")).lower() in allowed_cats]
        if case_ids:
            allowed_ids = {cid.strip() for cid in case_ids if cid.strip()}
            cases = [c for c in cases if str(c.get("test_id", "")) in allowed_ids]

        case_reports: list[dict[str, Any]] = []
        recalls: list[float | None] = []
        precisions: list[float | None] = []
        mrrs: list[float | None] = []
        correctnesses: list[float | None] = []
        faithfulnesses: list[float | None] = []
        cite_accuracies: list[float | None] = []

        for case in cases:
            test_id = str(case.get("test_id", ""))
            question = str(case.get("question", ""))
            expected_answer = str(case.get("expected_answer", ""))
            relevant_chunk_ids = [str(x) for x in case.get("relevant_chunk_ids") or []]
            category = str(case.get("category", "general"))
            answerability = str(case.get("answerability", "answerable"))

            ret_result = self.retrieval_service.retrieve(
                query=question,
                embed_fn=embed_fn,
                rerank_fn=rerank_fn,
                config=self.retrieval_config,
            )
            chunks = ret_result.get("results") or []
            retrieved_ids = [str(ch.get("chunk_id", "")) for ch in chunks]
            ret_metrics = compute_retrieval_metrics(retrieved_ids, relevant_chunk_ids, k, answerability)

            recalls.append(ret_metrics["recall_at_k"])
            precisions.append(ret_metrics["precision_at_k"])
            mrrs.append(ret_metrics["mrr"])

            entry: dict[str, Any] = {
                "test_id": test_id,
                "category": category,
                "answerability": answerability,
                "retrieved_chunk_ids": retrieved_ids[:k],
                "retrieval_status": ret_result.get("status", "ok"),
                "metrics": dict(ret_metrics),
            }

            if mode == "full" and self.rag_service is not None:
                # Reuse ret_result so retrieval metrics, generation context, and
                # verification all evaluate the EXACT same retrieval output (V-1).
                gen = self.rag_service.generate(
                    query=question,
                    embed_fn=embed_fn,
                    rerank_fn=rerank_fn,
                    generate_fn=generate_fn,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    retrieval_result=ret_result,
                )
                answer = str(gen.get("answer", ""))
                citations = list(gen.get("citations") or [])
                v_report = self.verifier.verify(
                    query=question,
                    answer=answer,
                    citations=citations,
                    retrieved_chunks=chunks,
                )
                corr = compute_answer_correctness(answer, expected_answer, answerability)
                faith = compute_faithfulness(v_report, answerability)
                cacc = compute_citation_accuracy(answer, v_report, answerability)

                correctnesses.append(corr)
                faithfulnesses.append(faith)
                cite_accuracies.append(cacc)

                entry["verification_status"] = v_report["status"]
                entry["verification_method"] = v_report["verification_method"]
                entry["metrics"]["answer_correctness"] = corr
                entry["metrics"]["faithfulness"] = faith
                entry["metrics"]["citation_accuracy"] = cacc
            else:
                entry["metrics"]["answer_correctness"] = None
                entry["metrics"]["faithfulness"] = None
                entry["metrics"]["citation_accuracy"] = None

            case_reports.append(entry)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"run_{timestamp}_{uuid.uuid4().hex[:6]}"

        report: dict[str, Any] = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset_name": dataset_name,
            "dataset_version": str(dataset.get("dataset_version", "unknown")),
            "mode": mode,
            "k": k,
            "effective_final_top_k": self.retrieval_config.final_top_k,
            "categories": categories or [],
            "case_ids": case_ids or [],
            "case_count": len(case_reports),
            "retrieval_config": {
                "vector_top_k": self.retrieval_config.vector_top_k,
                "bm25_top_k": self.retrieval_config.bm25_top_k,
                "rrf_k": self.retrieval_config.rrf_k,
                "vector_weight": self.retrieval_config.vector_weight,
                "bm25_weight": self.retrieval_config.bm25_weight,
                "rerank_top_n": self.retrieval_config.rerank_top_n,
                "final_top_k": self.retrieval_config.final_top_k,
            },
            "generation_config": {
                "model": model_label,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            "verification_mode": (
                "deterministic+judge" if self.verifier.judge_fn is not None else "deterministic"
            ),
            "summary_metrics": {
                "recall_at_k": _macro_mean(recalls),
                "precision_at_k": _macro_mean(precisions),
                "mrr": _macro_mean(mrrs),
                "answer_correctness": _macro_mean(correctnesses) if mode == "full" else None,
                "faithfulness": _macro_mean(faithfulnesses) if mode == "full" else None,
                "citation_accuracy": _macro_mean(cite_accuracies) if mode == "full" else None,
            },
            "cases": case_reports,
        }

        redacted = _redact_obj(report)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.reports_dir / f"{run_id}.json"
        out_path.write_text(json.dumps(redacted, indent=2, ensure_ascii=False), encoding="utf-8")
        return redacted

    def list_runs(self) -> list[dict[str, Any]]:
        if not self.reports_dir.exists():
            return []
        summaries: list[dict[str, Any]] = []
        for path in sorted(self.reports_dir.glob("*.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                summaries.append(
                    {
                        "run_id": data.get("run_id", path.stem),
                        "timestamp": data.get("timestamp"),
                        "dataset_name": data.get("dataset_name"),
                        "mode": data.get("mode"),
                        "k": data.get("k"),
                        "case_count": data.get("case_count"),
                        "summary_metrics": data.get("summary_metrics"),
                    }
                )
            except (ValueError, OSError):
                continue
        return summaries

    def get_run(self, run_id: str) -> dict[str, Any]:
        safe_id = _validate_safe_name(run_id, "run_id")
        if safe_id.endswith(".json"):
            safe_id = safe_id[:-5]
        path = (self.reports_dir / f"{safe_id}.json").resolve()
        if path.parent != self.reports_dir.resolve() or not path.exists():
            raise EvaluationError("Evaluation run not found.", status_code=404)
        return json.loads(path.read_text(encoding="utf-8"))

    def compare_runs(self, baseline_id: str, candidate_id: str) -> dict[str, Any]:
        base = self.get_run(baseline_id)
        cand = self.get_run(candidate_id)
        b_metrics = base.get("summary_metrics") or {}
        c_metrics = cand.get("summary_metrics") or {}
        deltas: dict[str, dict[str, Any]] = {}
        regressions: list[str] = []
        for key in (
            "recall_at_k",
            "precision_at_k",
            "mrr",
            "answer_correctness",
            "faithfulness",
            "citation_accuracy",
        ):
            bv = b_metrics.get(key)
            cv = c_metrics.get(key)
            if bv is not None and cv is not None:
                delta = round(float(cv) - float(bv), 4)
                regressed = delta < 0.0
                if regressed:
                    regressions.append(key)
                deltas[key] = {"baseline": bv, "candidate": cv, "delta": delta, "regressed": regressed}
            else:
                deltas[key] = {"baseline": bv, "candidate": cv, "delta": None, "regressed": False}
        return {
            "baseline_run_id": base.get("run_id"),
            "candidate_run_id": cand.get("run_id"),
            "deltas": deltas,
            "regressions": regressions,
        }
