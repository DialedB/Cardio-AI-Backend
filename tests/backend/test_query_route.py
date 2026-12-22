
"""HTTP tests for the query route and its RAG client dependency."""

from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI

from backend.config import Settings
from backend.main import create_app
from shared.contracts.rag import RAGCriticMetadata, RAGRequest, RAGResponse, RAGSource


class FakeRAG:
    """Protocol-compatible RAG that records the requests it receives."""

    def __init__(self, response: RAGResponse | None = None) -> None:
        self.requests: list[RAGRequest] = []
        self.response = response

    async def query(self, request: RAGRequest) -> RAGResponse:
        """Return the prepared response, or a canned answer with one source."""

        self.requests.append(request)
        if self.response is not None:
            return self.response
        return RAGResponse(
            answer=f"fake answer to {request.query}",
            sources=[RAGSource(reference="fake-source")],
        )


@pytest.fixture(autouse=True)
def mock_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep lifespan startup away from a real database engine."""

    monkeypatch.setattr("backend.main.create_database_engine", MagicMock())
    monkeypatch.setattr("backend.main.create_session_factory", MagicMock())


async def _post_query(app: FastAPI, payload: dict[str, object]) -> httpx.Response:
    """Run the app lifespan and send one query request."""

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/api/query", json=payload)


@pytest.mark.asyncio
async def test_query_route_uses_injected_fake_rag() -> None:
    fake_rag = FakeRAG()
    app = create_app(Settings(APP_ENV="test", RAG_IMPLEMENTATION=None), rag=fake_rag)

    response = await _post_query(app, {"query": "What is CardioSmart?", "conversation_id": "c1"})

    assert response.status_code == 200
    assert RAGResponse.model_validate(response.json()) == RAGResponse(
        answer="fake answer to What is CardioSmart?",
        sources=[RAGSource(reference="fake-source")],
    )
    assert fake_rag.requests == [
        RAGRequest(query="What is CardioSmart?", conversation_id="c1"),
    ]


@pytest.mark.asyncio
async def test_query_route_returns_503_without_rag() -> None:
    app = create_app(Settings(APP_ENV="test", RAG_IMPLEMENTATION=None))

    response = await _post_query(app, {"query": "What is CardioSmart?"})

    assert response.status_code == 503
    assert response.json() == {"detail": "RAG integration is not configured"}


@pytest.mark.asyncio
async def test_query_route_rejects_empty_query() -> None:
    fake_rag = FakeRAG()
    app = create_app(Settings(APP_ENV="test", RAG_IMPLEMENTATION=None), rag=fake_rag)

    response = await _post_query(app, {"query": ""})

    assert response.status_code == 422
    assert fake_rag.requests == []


@pytest.mark.asyncio
async def test_query_route_accepts_minimal_request_and_response() -> None:
    fake_rag = FakeRAG(response=RAGResponse(answer="minimal answer"))
    app = create_app(Settings(APP_ENV="test", RAG_IMPLEMENTATION=None), rag=fake_rag)

    response = await _post_query(app, {"query": "What is CardioSmart?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "minimal answer",
        "sources": [],
        "critic": None,
        "metadata": {},
    }
    assert fake_rag.requests == [
        RAGRequest(query="What is CardioSmart?", conversation_id=None, metadata={}),
    ]


@pytest.mark.asyncio
async def test_query_route_passes_optional_fields_through() -> None:
    full_response = RAGResponse(
        answer="full answer",
        sources=[
            RAGSource(reference="doc-1", excerpt="excerpt text", metadata={"page": 3}),
        ],
        critic=RAGCriticMetadata(accepted=True, reason="grounded", metadata={"score": 0.9}),
        metadata={"model": "fake"},
    )
    fake_rag = FakeRAG(response=full_response)
    app = create_app(Settings(APP_ENV="test", RAG_IMPLEMENTATION=None), rag=fake_rag)

    response = await _post_query(
        app,
        {
            "query": "What is CardioSmart?",
            "conversation_id": "conversation-1",
            "metadata": {"locale": "en"},
        },
    )

    assert response.status_code == 200
    assert RAGResponse.model_validate(response.json()) == full_response
    assert fake_rag.requests == [
        RAGRequest(
            query="What is CardioSmart?",
            conversation_id="conversation-1",
            metadata={"locale": "en"},
        ),
    ]
