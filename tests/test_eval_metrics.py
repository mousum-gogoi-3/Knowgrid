"""Focused tests for Step 11B evaluation engine, metrics, privacy & API (Audit E-3..E-7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.bm25_index import BM25Index
from backend.db import Database
from backend.eval_engine import (
    EvaluationEngine,
    EvaluationError,
    compute_answer_correctness,
    compute_citation_accuracy,
    compute_retrieval_metrics,
    seed_synthetic_corpus,
)
from backend.llama_client import DEFAULT_EMBEDDING_DIM
from backend.main import create_app
from backend.rag import RAGService
from backend.retrieval import RetrievalService
from backend.vector_store import VectorStore
from backend.verification import MISSING_INFO_DISCLAIMER, VerificationService
from config.paths import AppPaths


def _vec(slot: int = 0) -> list[float]:
    v = [0.0] * DEFAULT_EMBEDDING_DIM
    v[slot] = 1.0
    return v


def test_retrieval_metrics_k3_k5_k10_and_unanswerable() -> None:
    retrieved = ["c0", "c1", "c2", "c3", "c4"]
    m3 = compute_retrieval_metrics(retrieved, ["c1"], k=3, answerability="answerable")
    assert m3["recall_at_k"] == 1.0
    assert m3["precision_at_k"] == round(1 / 3, 4)
    assert m3["mrr"] == 0.5

    m5 = compute_retrieval_metrics(retrieved, ["c1"], k=5, answerability="answerable")
    assert m5["precision_at_k"] == 0.2  # Standard IR Precision@K divides by K

    m10 = compute_retrieval_metrics(retrieved, ["c1", "c99"], k=10, answerability="answerable")
    assert m10["recall_at_k"] == 0.5
    assert m10["precision_at_k"] == 0.1

    mu = compute_retrieval_metrics(retrieved, [], k=5, answerability="unanswerable")
    assert mu == {"recall_at_k": None, "precision_at_k": None, "mrr": None}


def test_answer_correctness_and_citation_accuracy_zero_division_safe() -> None:
    assert compute_answer_correctness(
        f"{MISSING_INFO_DISCLAIMER} Unknown.", "ignored", "unanswerable"
    ) == 1.0
    assert compute_answer_correctness("Mars is red.", "ignored", "unanswerable") == 0.0
    assert compute_answer_correctness(
        "The max file size is 100 MB.", "The max file size is 100 MB.", "answerable"
    ) == 1.0
    assert compute_answer_correctness(
        "The max file size is 200 MB.", "The max file size is 100 MB.", "answerable"
    ) < 1.0

    # Zero citations on unanswerable with disclaimer -> 1.0 (no ZeroDivisionError)
    assert compute_citation_accuracy(
        f"{MISSING_INFO_DISCLAIMER} None.", {}, "unanswerable"
    ) == 1.0
    # Zero citations on answerable -> 0.0
    assert compute_citation_accuracy("Some answer.", {}, "answerable") == 0.0
    # Any invalid citation -> 0.0
    assert compute_citation_accuracy(
        "Claim [9].", {"invalid_citations": [9], "valid_citations": []}, "answerable"
    ) == 0.0


def test_synthetic_corpus_full_and_retrieval_only_eval_and_compare(tmp_path: Path) -> None:
    # Load the real starter synthetic dataset from D:\Knowgrid\evaluation\datasets
    dataset_dir = Path(r"D:\Knowgrid\evaluation\datasets")
    reports_dir = tmp_path / "reports"

    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    vs = VectorStore(paths.chroma_dir)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    ret = RetrievalService(db=db, vector_store=vs, bm25_index=bm25)
    rag = RAGService(retrieval_service=ret, verifier=VerificationService())

    engine = EvaluationEngine(
        datasets_dir=dataset_dir,
        reports_dir=reports_dir,
        retrieval_service=ret,
        rag_service=rag,
        verifier=VerificationService(),
    )
    def topic_embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "file size" in low or "100 mb" in low or "chat attachments" in low:
                out.append(_vec(0))
            elif "rrf" in low or "tokenizer" in low or "rerank" in low:
                out.append(_vec(1))
            elif "retained" in low or "retention" in low:
                out.append(_vec(2))
            else:
                out.append(_vec(3))
        return out

    dataset = engine.load_dataset("base_v1_eval.json")
    seeded = seed_synthetic_corpus(dataset, db, vs, bm25, embed_fn=topic_embed)
    assert seeded >= 5

    # 1. Retrieval-only mode (category-filtered)
    r_ret = engine.run(
        dataset_name="base_v1_eval.json",
        mode="retrieval_only",
        k=5,
        categories=["factual", "unanswerable"],
        embed_fn=topic_embed,
        model_label="Qwen3-8B-Q4_K_M",
    )
    assert r_ret["case_count"] == 5
    # Macro-average excludes None retrieval metrics on unanswerable cases
    assert r_ret["summary_metrics"]["recall_at_k"] is not None
    assert r_ret["summary_metrics"]["answer_correctness"] is None
    assert r_ret["summary_metrics"]["faithfulness"] is None
    assert r_ret["summary_metrics"]["citation_accuracy"] is None

    # 2. Full mode on selected cases (1 answerable + 1 unanswerable)
    def fake_gen(msgs, **kw):
        user_msg = msgs[-1]["content"]
        if "Neptune" in user_msg:
            return f"{MISSING_INFO_DISCLAIMER} Neptune orbits the Sun in about 165 years."
        return "Knowgrid Base V1 enforces a maximum individual uploaded file size of 100 MB [1]."

    r_full = engine.run(
        dataset_name="base_v1_eval.json",
        mode="full",
        k=5,
        case_ids=["eval_001", "eval_007"],
        embed_fn=topic_embed,
        generate_fn=fake_gen,
        model_label="Qwen3-8B-Q4_K_M",
    )
    assert r_full["case_count"] == 2
    assert r_full["summary_metrics"]["answer_correctness"] is not None
    assert r_full["summary_metrics"]["faithfulness"] == 1.0
    assert r_full["summary_metrics"]["citation_accuracy"] == 1.0

    # Verify saved report contains no secrets or absolute drive paths (Audit E-6)
    saved_text = (reports_dir / f"{r_full['run_id']}.json").read_text(encoding="utf-8")
    assert "api_key" not in saved_text.lower()
    assert "x-knowgrid-token" not in saved_text.lower()
    assert "D:\\" not in saved_text

    # 3. Baseline comparison detects regression
    comp = engine.compare_runs(r_ret["run_id"], r_full["run_id"])
    assert "deltas" in comp
    assert "recall_at_k" in comp["deltas"]


def test_eval_routes_auth_and_path_traversal_guard(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "evaluation" / "datasets"
    reports_dir = tmp_path / "evaluation" / "reports"
    dataset_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)
    (dataset_dir / "tiny.json").write_text(
        json.dumps({"dataset_version": "0.1", "cases": []}), encoding="utf-8"
    )

    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    vs = VectorStore(paths.chroma_dir)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    ret = RetrievalService(db=db, vector_store=vs, bm25_index=bm25)
    engine = EvaluationEngine(
        datasets_dir=dataset_dir,
        reports_dir=reports_dir,
        retrieval_service=ret,
    )

    token = generate_launch_token()
    app = create_app(
        auth_token=token,
        db_path=paths.sqlite_db,
        paths=paths,
        retrieval_service=ret,
        eval_engine=engine,
    )
    headers = {TOKEN_HEADER_NAME: token}

    with TestClient(app) as client:
        # Unauthenticated -> 401
        assert client.get("/api/v1/evaluation/datasets").status_code == 401

        # Authenticated list
        r_ds = client.get("/api/v1/evaluation/datasets", headers=headers)
        assert r_ds.status_code == 200
        assert r_ds.json()["datasets"] == ["tiny.json"]

        # Path traversal rejected on dataset_name and run_id (Audit E-7)
        r_trav_ds = client.post(
            "/api/v1/evaluation/run",
            headers=headers,
            json={"dataset_name": "../secret.json", "mode": "retrieval_only"},
        )
        assert r_trav_ds.status_code == 400

        r_trav_run = client.get("/api/v1/evaluation/runs/..%5Csecret", headers=headers)
        assert r_trav_run.status_code in (400, 404)

        # Unsupported mode rejected
        r_bad_mode = client.post(
            "/api/v1/evaluation/run",
            headers=headers,
            json={"dataset_name": "tiny.json", "mode": "bogus"},
        )
        assert r_bad_mode.status_code == 400

        # Valid empty run
        r_ok = client.post(
            "/api/v1/evaluation/run",
            headers=headers,
            json={"dataset_name": "tiny.json", "mode": "retrieval_only", "k": 5},
        )
        assert r_ok.status_code == 200
        run_id = r_ok.json()["run_id"]
        assert client.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).status_code == 200

    with pytest.raises(EvaluationError):
        engine.load_dataset("../../windows/system32.json")


def test_v1_single_retrieval_per_full_eval_case_and_v4_k_limit(tmp_path: Path) -> None:
    dataset_dir = Path(r"D:\Knowgrid\evaluation\datasets")
    reports_dir = tmp_path / "reports"
    paths = AppPaths.from_root(tmp_path)
    db = Database(paths.sqlite_db)
    db.init_schema()
    vs = VectorStore(paths.chroma_dir)
    bm25 = BM25Index(paths.bm25_dir / "bm25_index.json", paths.tmp_dir)
    ret = RetrievalService(db=db, vector_store=vs, bm25_index=bm25)
    rag = RAGService(retrieval_service=ret, verifier=VerificationService())
    engine = EvaluationEngine(
        datasets_dir=dataset_dir,
        reports_dir=reports_dir,
        retrieval_service=ret,
        rag_service=rag,
        verifier=VerificationService(),
    )
    dataset = engine.load_dataset("base_v1_eval.json")
    seed_synthetic_corpus(dataset, db, vs, bm25, embed_fn=lambda texts: [_vec(0) for _ in texts])

    # V-4: Requesting k=10 when final_top_k=5 MUST fail explicitly (no silent truncation).
    with pytest.raises(EvaluationError) as exc_info:
        engine.run(
            dataset_name="base_v1_eval.json",
            mode="retrieval_only",
            k=10,
            embed_fn=lambda t: [_vec(0)],
        )
    assert exc_info.value.status_code == 400
    assert "final_top_k=5" in exc_info.value.message

    # V-1: Wrap retrieve() with a spy counter; 2 cases in mode="full" MUST call it exactly 2 times.
    orig_retrieve = ret.retrieve
    call_count = {"n": 0}

    def counted_retrieve(*args, **kwargs):
        call_count["n"] += 1
        return orig_retrieve(*args, **kwargs)

    ret.retrieve = counted_retrieve  # type: ignore[method-assign]
    r_full = engine.run(
        dataset_name="base_v1_eval.json",
        mode="full",
        k=5,
        case_ids=["eval_001", "eval_007"],
        embed_fn=lambda t: [_vec(0)],
        generate_fn=lambda msgs, **kw: f"{MISSING_INFO_DISCLAIMER} Answer.",
    )
    assert call_count["n"] == 2
    assert r_full["effective_final_top_k"] == 5
