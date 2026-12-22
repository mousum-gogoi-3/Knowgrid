"""RAG generation pipeline: Retrieval -> Context -> Grounded Qwen3 8B (Step 10B).

Preserves the approved 4-way answer source classification (PRD §6.4 / §8.2):
1. Document-supported (inline [1], [2] citations)
2. Missing information (exact approved pretrained-knowledge disclaimer)
3. Partial evidence (cite supported parts + label missing/pretrained parts)
4. Conflicting evidence (explain conflict + cite conflicting sources)
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterator

from backend.llama_client import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from backend.retrieval import EmbedFn, RerankFn, RetrievalError, RetrievalService
from backend.verification import VerificationService

_logger = logging.getLogger("knowgrid_backend")

MAX_CONTEXT_CHARS = 12000
MAX_HISTORY_CHARS = 2000
MISSING_INFO_DISCLAIMER = (
    "This information was not found in your Source Library. "
    "The following answer is based on Qwen's pretrained knowledge, not your documents."
)

GenerateFn = Callable[..., str]
GenerateStreamFn = Callable[..., Iterator[str]]

_GROUNDED_SYSTEM_PROMPT = f"""You are Knowgrid, a helpful personal AI knowledge assistant.
Follow these strict grounding rules for every answer:

1. DOCUMENT-SUPPORTED: If the retrieved Source Library context answers the question (including via paraphrased wording or by combining facts across multiple numbered chunks), answer directly using that evidence and cite sources inline using numbered brackets like [1], [2].
2. MISSING INFORMATION: ONLY if none of the provided chunks directly or implicitly contain the answer (do not rely on earlier conversation refusals), start with the EXACT disclaimer:
"{MISSING_INFO_DISCLAIMER}"
Then you may answer using your pretrained knowledge.
3. PARTIAL EVIDENCE: If the context covers only part of the question, answer the supported part with inline [n] citations, clearly state what information is missing from the Source Library, and clearly label any additional pretrained knowledge.
4. CONFLICTING EVIDENCE: If retrieved documents contradict each other, explicitly explain the conflict and cite all conflicting sources ([1], [2], etc.) rather than silently choosing one.

Never invent citation numbers. Only cite [n] entries actually provided in the context. Never present pretrained knowledge as if it came from the user's Source Library."""


class RAGError(Exception):
    """Raised on invalid RAG queries or unconfigured generation runtime."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def build_context(
    retrieved_chunks: list[dict[str, Any]],
    max_context_chars: int = MAX_CONTEXT_CHARS,
) -> tuple[str, list[dict[str, Any]]]:
    """Build numbered [1]..[n] context text & matching citation metadata within budget."""
    blocks: list[str] = []
    citations: list[dict[str, Any]] = []
    used_chars = 0

    for chunk in retrieved_chunks:
        idx = len(citations) + 1
        filename = str(chunk.get("filename", "unknown"))
        page = chunk.get("page_number")
        page_str = str(page) if page is not None else "N/A"
        doc_id = str(chunk.get("document_id", ""))
        chunk_id = str(chunk.get("chunk_id", ""))
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue

        block = (
            f"[{idx}] Source: {filename} | Page: {page_str} | "
            f"Doc: {doc_id} | Chunk: {chunk_id}\n{text}"
        )
        separator_len = 2 if blocks else 0
        if blocks and used_chars + separator_len + len(block) > max_context_chars:
            break
        if not blocks and len(block) > max_context_chars:
            header = (
                f"[{idx}] Source: {filename} | Page: {page_str} | "
                f"Doc: {doc_id} | Chunk: {chunk_id}\n"
            )
            allowed = max(0, max_context_chars - len(header))
            text = text[:allowed]
            block = header + text

        blocks.append(block)
        used_chars += separator_len + len(block)
        citations.append(
            {
                "index": idx,
                "document_id": doc_id,
                "chunk_id": chunk_id,
                "filename": filename,
                "page_number": page,
                "section_title": chunk.get("section_title"),
                "snippet": text[:240],
            }
        )

    return "\n\n".join(blocks), citations


def build_messages(
    query: str,
    context_text: str,
    history: list[dict[str, str]] | None = None,
    max_history_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, str]]:
    """Construct chat messages for grounded Qwen3 8B generation.

    Preserves ``MAX_CONTEXT_CHARS = 12000`` for retrieval context and applies a
    separate defensive ``max_history_chars`` budget (default 2,000) to follow-up
    history while keeping turns in chronological order.
    """
    messages: list[dict[str, str]] = [{"role": "system", "content": _GROUNDED_SYSTEM_PROMPT}]
    if history and max_history_chars > 0:
        valid = [
            {"role": str(turn.get("role", "")), "content": str(turn.get("content", ""))}
            for turn in history
            if turn.get("role") in ("user", "assistant") and str(turn.get("content", "")).strip()
        ]
        kept_reversed: list[dict[str, str]] = []
        used_chars = 0
        for turn in reversed(valid):
            t_len = len(turn["content"])
            if used_chars + t_len <= max_history_chars:
                kept_reversed.append(turn)
                used_chars += t_len
            else:
                if not kept_reversed and max_history_chars > 1:
                    kept_reversed.append(
                        {"role": turn["role"], "content": turn["content"][: max_history_chars - 1] + "…"}
                    )
                break
        messages.extend(reversed(kept_reversed))

    if context_text:
        user_content = (
            f"Source Library Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            "Check all numbered chunks above carefully (including paraphrases and combined facts) "
            "independently of earlier assistant messages, then answer using the grounding rules above."
        )
    else:
        user_content = (
            "Source Library Context: (No matching documents were found in the Source Library.)\n\n"
            f"Question: {query}\n\n"
            f'Start your answer with the exact disclaimer: "{MISSING_INFO_DISCLAIMER}" '
            "Then answer using your pretrained knowledge."
        )
    messages.append({"role": "user", "content": user_content})
    return messages


class RAGService:
    """Orchestrates RetrievalService -> context construction -> Qwen3 8B generation."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        max_context_chars: int = MAX_CONTEXT_CHARS,
        verifier: VerificationService | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.max_context_chars = int(max_context_chars)
        self.verifier = verifier

    def _prepare(
        self,
        query: str,
        embed_fn: EmbedFn | None,
        rerank_fn: RerankFn | None,
        history: list[dict[str, str]] | None = None,
        retrieval_result: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any], list[dict[str, Any]]]:
        cleaned = (query or "").strip()
        if not cleaned:
            raise RAGError("Query must not be empty.", status_code=400)

        if retrieval_result is not None:
            retrieval = retrieval_result
        else:
            try:
                retrieval = self.retrieval_service.retrieve(
                    query=cleaned,
                    embed_fn=embed_fn,
                    rerank_fn=rerank_fn,
                )
            except RetrievalError as exc:
                raise RAGError(exc.message, status_code=exc.status_code) from exc

        chunks = retrieval.get("results") or []
        context_text, citations = build_context(chunks, max_context_chars=self.max_context_chars)
        messages = build_messages(cleaned, context_text, history=history)
        answer_source_hint = "document" if citations else "pretrained"
        history_turns = max(0, len(messages) - 2)
        history_chars = sum(len(m.get("content", "")) for m in messages[1:-1])
        first_chunk_truncated = bool(
            chunks
            and citations
            and len(citations) == 1
            and len(context_text) >= self.max_context_chars
            and str(chunks[0].get("text", "")).strip() not in context_text
        )
        _logger.debug(
            "rag_prepare context_chars=%d citations=%d history_turns=%d history_chars=%d "
            "truncated_hint=%s source_hint=%s degraded=%s verifier=%s",
            len(context_text),
            len(citations),
            history_turns,
            history_chars,
            first_chunk_truncated,
            answer_source_hint,
            bool(retrieval.get("degraded", False)),
            self.verifier is not None,
        )

        meta = {
            "query": cleaned,
            "citations": citations,
            "retrieval_status": retrieval.get("status", "ok"),
            "degraded": bool(retrieval.get("degraded", False)),
            "rerank_applied": bool(retrieval.get("rerank_applied", False)),
            "failed_sources": list(retrieval.get("failed_sources") or []),
            "warnings": list(retrieval.get("warnings") or []),
            "answer_source_hint": answer_source_hint,
            "verification_status": "unverified",
        }
        return messages, meta, chunks

    def generate(
        self,
        query: str,
        embed_fn: EmbedFn | None,
        rerank_fn: RerankFn | None,
        generate_fn: GenerateFn | None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        history: list[dict[str, str]] | None = None,
        retrieval_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Non-streaming RAG generation returning structured JSON."""
        if generate_fn is None:
            raise RAGError("Generation function is not configured.", status_code=503)
        messages, meta, chunks = self._prepare(
            query,
            embed_fn,
            rerank_fn,
            history=history,
            retrieval_result=retrieval_result,
        )
        try:
            answer = generate_fn(messages, temperature=temperature, max_tokens=max_tokens)
        except Exception as exc:
            raise RAGError(
                f"Generation failed ({type(exc).__name__}).",
                status_code=503,
            ) from exc

        result: dict[str, Any] = {
            "answer": answer,
            "citations": meta["citations"],
            "retrieval": {
                "status": meta["retrieval_status"],
                "degraded": meta["degraded"],
                "rerank_applied": meta["rerank_applied"],
                "failed_sources": meta["failed_sources"],
                "warnings": meta["warnings"],
            },
            "answer_source_hint": meta["answer_source_hint"],
            "verification_status": "unverified",
        }
        if self.verifier is not None:
            v_report = self.verifier.verify(
                query=meta["query"],
                answer=answer,
                citations=meta["citations"],
                retrieved_chunks=chunks,
            )
            result["verification"] = v_report
            result["verification_status"] = v_report["status"]
        return result

    def generate_stream_events(
        self,
        query: str,
        embed_fn: EmbedFn | None,
        rerank_fn: RerankFn | None,
        generate_stream_fn: GenerateStreamFn | None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        history: list[dict[str, str]] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ``(event_name, payload_dict)`` pairs: ``meta -> token* [-> verification] -> done``."""
        if generate_stream_fn is None:
            raise RAGError("Generation stream function is not configured.", status_code=503)
        messages, meta, chunks = self._prepare(query, embed_fn, rerank_fn, history=history)
        yield "meta", meta

        buffered_parts: list[str] = []
        try:
            for delta in generate_stream_fn(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                is_cancelled=is_cancelled,
            ):
                if is_cancelled is not None and is_cancelled():
                    yield "done", {
                        "status": "stopped",
                        "verification_status": "incomplete",
                    }
                    return
                if delta:
                    text_delta = str(delta)
                    if self.verifier is not None:
                        buffered_parts.append(text_delta)
                    yield "token", {"delta": text_delta}
        except Exception as exc:
            yield "done", {
                "status": "error",
                "verification_status": "incomplete",
                "message": f"Generation failed ({type(exc).__name__}).",
            }
            return

        if is_cancelled is not None and is_cancelled():
            yield "done", {
                "status": "stopped",
                "verification_status": "incomplete",
            }
            return

        if self.verifier is not None:
            v_report = self.verifier.verify(
                query=meta["query"],
                answer="".join(buffered_parts),
                citations=meta["citations"],
                retrieved_chunks=chunks,
            )
            yield "verification", v_report
            yield "done", {
                "status": "complete",
                "verification_status": v_report["status"],
            }
            return

        yield "done", {
            "status": "complete",
            "verification_status": "unverified",
        }
