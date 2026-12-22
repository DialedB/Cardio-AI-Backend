"""FastAPI application composition root."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from backend.api import auth, conversations, documents, health, query, users
from backend.config import Settings, get_settings
from backend.db.session import (
    create_database_engine,
    create_session_factory,
)
from backend.integrations.rag_client import (
    RAGClient,
    RAGConfigurationError,
    load_rag_implementation,
)
from shared.contracts.rag import RAGInterface

# Environments that may run without a RAG implementation or with an injected one.
RAG_OPTIONAL_ENVIRONMENTS = frozenset({"local", "test"})


def _build_rag_client(settings: Settings, injected_rag: RAGInterface | None) -> RAGClient | None:
    """Resolve the RAG implementation and pass it directly to a RAGClient."""

    rag_is_optional = settings.app_env in RAG_OPTIONAL_ENVIRONMENTS
    spec = (settings.rag_implementation or "").strip()

    if injected_rag is not None:
        if not rag_is_optional:
            raise RAGConfigurationError(
                "An injected RAG implementation is only allowed when APP_ENV is 'local' or "
                f"'test'; APP_ENV={settings.app_env!r} must use RAG_IMPLEMENTATION."
            )
        rag = injected_rag
    elif spec:
        rag = load_rag_implementation(spec)
    elif rag_is_optional:
        return None
    else:
        raise RAGConfigurationError(
            f"RAG_IMPLEMENTATION must be set when APP_ENV={settings.app_env!r}."
        )

    return RAGClient(rag)


def create_app(
    settings: Settings | None = None,
    *,
    rag: RAGInterface | None = None,
) -> FastAPI:
    """Build the application and register its HTTP routers.

    ``rag`` injects a RAG implementation for tests and local development; it is only
    accepted when APP_ENV is ``local`` or ``test``.
    """

    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Resolve RAG first so a configuration error leaves no engine to dispose.
        app.state.rag_client = _build_rag_client(app_settings, rag)

        engine = create_database_engine(app_settings)

        try:
            app.state.engine = engine
            app.state.session_factory = create_session_factory(engine)
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        debug=app_settings.debug,
        version="0.1.0",
        lifespan=lifespan,
    )

    app.state.settings = app_settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for router in (
        health.router,
        auth.router,
        users.router,
        conversations.router,
        documents.router,
        query.router,
    ):
        app.include_router(router, prefix="/api")

    return app


app = create_app()
