"""Knowgrid Base V1 local FastAPI backend entry point.

Security & lifecycle contract:
- Binds exclusively to ``127.0.0.1`` on an OS-selected dynamic port.
- Keeps a cryptographically random ``X-Knowgrid-Token`` in memory only.
- Disables permissive CORS (native desktop client does not need browser CORS).
- Emits a single flushed JSON readiness line on stdout for the desktop launcher.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.auth import TOKEN_HEADER_NAME, generate_launch_token
from backend.bm25_index import BM25Index
from backend.chats import ChatService
from backend.db import Database
from backend.eval_engine import EvaluationEngine
from backend.indexing import EmbedFn, IndexingService
from backend.ingestion import IngestionService
from backend.model_manager import ModelManager
from backend.rag import GenerateFn, GenerateStreamFn, RAGService
from backend.retrieval import RerankFn, RetrievalService
from backend.routes.chats import router as chats_router
from backend.routes.documents import router as documents_router
from backend.routes.evaluation import router as evaluation_router
from backend.routes.health import API_VERSION, APP_NAME, router as health_router
from backend.routes.rag import router as rag_router
from backend.routes.retrieval import router as retrieval_router
from backend.vector_store import VectorStore
from config.logging_setup import setup_logging
from config.paths import AppPaths, configure_local_temp_and_cache
from config.settings import load_settings

LOCAL_HOST = "127.0.0.1"
AUTH_TOKEN_ENV = "KNOWGRID_AUTH_TOKEN"


def create_app(
    auth_token: str | None = None,
    db_path: Path | None = None,
    paths: AppPaths | None = None,
    indexing_service: IndexingService | None = None,
    embed_fn: EmbedFn | None = None,
    retrieval_service: RetrievalService | None = None,
    rerank_fn: RerankFn | None = None,
    rag_service: RAGService | None = None,
    generate_fn: GenerateFn | None = None,
    generate_stream_fn: GenerateStreamFn | None = None,
    model_manager: ModelManager | None = None,
    eval_engine: EvaluationEngine | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance.

    Resolves deferred item L-1 lazily: if ``settings.llama_dir`` is configured
    and runtime services were not injected, creates ``ModelManager`` + stores +
    services WITHOUT launching any ``llama-server`` process at startup.
    """
    if paths is None and db_path is not None:
        default_db = AppPaths.from_root().sqlite_db.resolve()
        if Path(db_path).resolve() != default_db:
            raise ValueError(
                "Refusing to attach production paths when an explicit db_path is "
                "supplied without isolated paths."
            )
    app_paths = paths or AppPaths.from_root()
    configure_local_temp_and_cache(app_paths)
    logger = setup_logging(app_paths.logs_dir, name="knowgrid_backend")
    settings = load_settings(app_paths)

    token = auth_token or generate_launch_token()
    database = Database(
        db_path=db_path or app_paths.sqlite_db,
        embedding_model=settings.embedding_model_file,
        embedding_dim=settings.embedding_dim,
    )

    # Lazy runtime auto-wiring only when settings.llama_dir is explicitly configured.
    active_model_manager = model_manager
    active_indexing = indexing_service
    active_retrieval = retrieval_service
    active_rag = rag_service
    active_embed = embed_fn
    active_rerank = rerank_fn
    active_gen = generate_fn
    active_gen_stream = generate_stream_fn

    if settings.llama_dir and active_model_manager is None and active_embed is None:
        active_model_manager = ModelManager(settings=settings, paths=app_paths, logger=logger)
        active_embed = active_model_manager.embed_fn
        active_rerank = active_model_manager.rerank_fn
        active_gen = active_model_manager.generate_fn
        active_gen_stream = active_model_manager.generate_stream_fn

        vs = VectorStore(
            chroma_dir=app_paths.chroma_dir,
            embedding_model=settings.embedding_model_file,
            embedding_dim=settings.embedding_dim,
        )
        bm25 = BM25Index(
            index_file=app_paths.bm25_dir / "bm25_index.json",
            tmp_dir=app_paths.tmp_dir,
        )
        bm25.load()
        if active_indexing is None:
            active_indexing = IndexingService(
                db=database,
                chunks_dir=app_paths.chunks_dir,
                vector_store=vs,
                bm25_index=bm25,
                expected_dim=settings.embedding_dim,
            )
        if active_retrieval is None:
            active_retrieval = RetrievalService(
                db=database,
                vector_store=vs,
                bm25_index=bm25,
                expected_dim=settings.embedding_dim,
            )
        if active_rag is None:
            active_rag = RAGService(retrieval_service=active_retrieval)

    active_chat_service = ChatService(db=database)
    ingestion_service = IngestionService(
        db=database,
        paths=app_paths,
        logger=logger,
        indexing_service=active_indexing,
        embed_fn=active_embed,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            database.init_schema()
            app.state.db_ready = database.check_ready()
        except Exception as exc:
            app.state.db_ready = False
            logger.error("SQLite initialization failed (%s)", type(exc).__name__)
        if app.state.db_ready:
            try:
                recovered = active_chat_service.recover_unfinished_messages()
                if recovered:
                    logger.info(
                        "Recovered %d unfinished assistant message(s) as incomplete",
                        recovered,
                    )
            except Exception as exc:
                logger.error("Chat startup recovery failed (%s)", type(exc).__name__)
            await ingestion_service.start()
        app.state.ready = True
        logger.info(
            "%s backend started (api_version=%s, db_ready=%s)",
            APP_NAME,
            API_VERSION,
            app.state.db_ready,
        )
        try:
            yield
        finally:
            await ingestion_service.stop()
            if active_model_manager is not None:
                active_model_manager.unload_all()
            app.state.ready = False
            app.state.db_ready = False
            logger.info("%s backend shut down cleanly", APP_NAME)

    app = FastAPI(
        title=f"{APP_NAME} Local Backend",
        version=API_VERSION,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.auth_token = token
    app.state.database = database
    app.state.chat_service = active_chat_service
    app.state.ingestion_service = ingestion_service
    app.state.indexing_service = active_indexing
    app.state.embed_fn = active_embed
    app.state.retrieval_service = active_retrieval
    app.state.rerank_fn = active_rerank
    app.state.rag_service = active_rag
    app.state.generate_fn = active_gen
    active_eval_engine = eval_engine or EvaluationEngine(
        datasets_dir=app_paths.root / "evaluation" / "datasets",
        reports_dir=app_paths.root / "evaluation" / "reports",
        retrieval_service=active_retrieval,
        rag_service=active_rag,
    )

    app.state.generate_stream_fn = active_gen_stream
    app.state.model_manager = active_model_manager
    app.state.eval_engine = active_eval_engine
    app.state.db_ready = False
    app.state.ready = False

    # No wildcard or external origins allowed (native PySide6 HTTP client only).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=[TOKEN_HEADER_NAME, "Content-Type"],
    )

    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(chats_router)
    app.include_router(retrieval_router)
    app.include_router(rag_router)
    app.include_router(evaluation_router)
    return app


def bind_dynamic_loopback_socket(host: str = LOCAL_HOST) -> tuple[socket.socket, int]:
    """Bind a TCP socket to ``127.0.0.1`` on an OS-selected free port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind((host, 0))
    sock.listen(128)
    sock.set_inheritable(True)
    _, port = sock.getsockname()
    return sock, int(port)


def _emit_readiness(host: str, port: int, token: str | None) -> None:
    """Send a single JSON readiness line on stdout for the desktop launcher."""
    payload: dict[str, object] = {
        "event": "ready",
        "host": host,
        "port": port,
        "api_version": API_VERSION,
    }
    if token is not None:
        payload["token"] = token
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


async def _serve() -> None:
    """Start Uvicorn bound exclusively to a dynamic loopback port."""
    env_token = os.environ.pop(AUTH_TOKEN_ENV, None)
    token = env_token if env_token else generate_launch_token()
    app = create_app(auth_token=token)

    sock, port = bind_dynamic_loopback_socket(LOCAL_HOST)
    config = uvicorn.Config(
        app=app,
        host=LOCAL_HOST,
        port=port,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=5,
    )
    server = uvicorn.Server(config)

    def _request_shutdown(*_args: object) -> None:
        server.should_exit = True

    app.state.shutdown_callback = _request_shutdown

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _request_shutdown)
        except (ValueError, OSError):
            pass

    # Only echo generated tokens on the private launcher stdout pipe;
    # if the launcher passed KNOWGRID_AUTH_TOKEN via env, avoid echoing it.
    _emit_readiness(LOCAL_HOST, port, None if env_token else token)
    try:
        await server.serve(sockets=[sock])
    finally:
        sock.close()


def main() -> None:
    """Entry point for ``python -m backend.main``."""
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
