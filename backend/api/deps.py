
"""Shared FastAPI dependencies."""

from collections.abc import Iterator

from fastapi import HTTPException, Request, status
from sqlalchemy.orm import Session, sessionmaker

from backend.db.session import session_scope
from backend.integrations.rag_client import RAGClient


def get_db(request: Request) -> Iterator[Session]:
    """Provide one database session per request."""

    factory: sessionmaker[Session] = request.app.state.session_factory

    yield from session_scope(factory)


def get_rag_client(request: Request) -> RAGClient:
    """Provide the RAG client built at startup, or 503 when none is configured."""

    rag_client: RAGClient | None = getattr(request.app.state, "rag_client", None)

    if rag_client is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "RAG integration is not configured",
        )

    return rag_client
