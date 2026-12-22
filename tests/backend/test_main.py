
"""Smoke and lifespan tests for the FastAPI application."""

from unittest.mock import MagicMock

import httpx
import pytest

from backend.config import Settings
from backend.integrations.rag_client import RAGClient, RAGConfigurationError
from backend.main import create_app
from shared.contracts.rag import RAGRequest, RAGResponse

REQUIRED_RAG_ENVIRONMENTS = ["development", "staging", "production"]


class FakeRAG:
    """Protocol-compatible RAG used instead of the AI implementation."""

    async def query(self, request: RAGRequest) -> RAGResponse:
        """Return a canned answer for the request."""

        return RAGResponse(answer=f"fake answer to {request.query}")


@pytest.fixture
def create_engine_mock(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace database engine and session factory creation with mocks."""

    create_engine = MagicMock(return_value=MagicMock())
    monkeypatch.setattr("backend.main.create_database_engine", create_engine)
    monkeypatch.setattr("backend.main.create_session_factory", MagicMock())

    return create_engine


def test_application_starts() -> None:
    app = create_app(Settings(APP_ENV="test"))

    assert app.title == "cardiosmart-backend"
    assert app.state.settings.app_env == "test"


@pytest.mark.asyncio
async def test_health_endpoint_returns_service_status() -> None:
    app = create_app(Settings(APP_ENV="test"))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "cardiosmart-backend",
    }


@pytest.mark.asyncio
async def test_lifespan_creates_and_disposes_engine(monkeypatch) -> None:
    engine = MagicMock()
    session_factory = MagicMock()

    create_engine = MagicMock(return_value=engine)
    create_factory = MagicMock(return_value=session_factory)

    monkeypatch.setattr(
        "backend.main.create_database_engine",
        create_engine,
    )
    monkeypatch.setattr(
        "backend.main.create_session_factory",
        create_factory,
    )

    app = create_app(Settings(APP_ENV="test"))

    # Creating the application must not create an engine.
    create_engine.assert_not_called()

    async with app.router.lifespan_context(app):
        create_engine.assert_called_once_with(app.state.settings)
        create_factory.assert_called_once_with(engine)

        assert app.state.engine is engine
        assert app.state.session_factory is session_factory

        engine.dispose.assert_not_called()

    engine.dispose.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_disposes_engine_if_startup_fails(monkeypatch) -> None:
    engine = MagicMock()

    monkeypatch.setattr(
        "backend.main.create_database_engine",
        lambda settings: engine,
    )
    monkeypatch.setattr(
        "backend.main.create_session_factory",
        MagicMock(side_effect=RuntimeError("Factory creation failed")),
    )

    app = create_app(Settings(APP_ENV="test"))

    with pytest.raises(RuntimeError, match="Factory creation failed"):
        async with app.router.lifespan_context(app):
            pass

    engine.dispose.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_passes_injected_rag_directly_to_rag_client(
    monkeypatch: pytest.MonkeyPatch,
    create_engine_mock: MagicMock,
) -> None:
    fake_rag = FakeRAG()
    rag_client_spy = MagicMock(side_effect=RAGClient)
    monkeypatch.setattr("backend.main.RAGClient", rag_client_spy)

    app = create_app(Settings(APP_ENV="test", RAG_IMPLEMENTATION=None), rag=fake_rag)

    async with app.router.lifespan_context(app):
        rag_client_spy.assert_called_once_with(fake_rag)
        assert isinstance(app.state.rag_client, RAGClient)

        response = await app.state.rag_client.query(RAGRequest(query="hello"))

    assert response.answer == "fake answer to hello"


@pytest.mark.asyncio
async def test_lifespan_passes_configured_rag_directly_to_rag_client(
    monkeypatch: pytest.MonkeyPatch,
    create_engine_mock: MagicMock,
) -> None:
    fake_rag = FakeRAG()
    rag_client_spy = MagicMock(side_effect=RAGClient)
    monkeypatch.setattr("backend.main.RAGClient", rag_client_spy)
    monkeypatch.setattr("backend.main.load_rag_implementation", MagicMock(return_value=fake_rag))

    app = create_app(Settings(APP_ENV="production", RAG_IMPLEMENTATION="pkg.module:create"))

    async with app.router.lifespan_context(app):
        rag_client_spy.assert_called_once_with(fake_rag)
        assert isinstance(app.state.rag_client, RAGClient)


@pytest.mark.asyncio
async def test_lifespan_loads_configured_rag_at_startup(
    monkeypatch: pytest.MonkeyPatch,
    create_engine_mock: MagicMock,
) -> None:
    fake_rag = FakeRAG()
    load = MagicMock(return_value=fake_rag)
    monkeypatch.setattr("backend.main.load_rag_implementation", load)

    app = create_app(Settings(APP_ENV="production", RAG_IMPLEMENTATION=" pkg.module:create "))

    # Creating the application must not load the RAG implementation.
    load.assert_not_called()

    async with app.router.lifespan_context(app):
        load.assert_called_once_with("pkg.module:create")
        response = await app.state.rag_client.query(RAGRequest(query="hello"))

    assert response.answer == "fake answer to hello"


@pytest.mark.asyncio
async def test_injected_rag_takes_precedence_over_configuration(
    monkeypatch: pytest.MonkeyPatch,
    create_engine_mock: MagicMock,
) -> None:
    load = MagicMock()
    monkeypatch.setattr("backend.main.load_rag_implementation", load)

    app = create_app(
        Settings(APP_ENV="local", RAG_IMPLEMENTATION="pkg.module:create"),
        rag=FakeRAG(),
    )

    async with app.router.lifespan_context(app):
        assert isinstance(app.state.rag_client, RAGClient)

    load.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("app_env", ["local", "test"])
@pytest.mark.parametrize("rag_implementation", [None, "", "   "])
async def test_local_and_test_start_without_rag(
    create_engine_mock: MagicMock,
    app_env: str,
    rag_implementation: str | None,
) -> None:
    app = create_app(Settings(APP_ENV=app_env, RAG_IMPLEMENTATION=rag_implementation))

    async with app.router.lifespan_context(app):
        assert app.state.rag_client is None


@pytest.mark.asyncio
@pytest.mark.parametrize("app_env", REQUIRED_RAG_ENVIRONMENTS)
@pytest.mark.parametrize("rag_implementation", [None, "", "   "])
async def test_startup_fails_without_rag_outside_local_and_test(
    create_engine_mock: MagicMock,
    app_env: str,
    rag_implementation: str | None,
) -> None:
    app = create_app(Settings(APP_ENV=app_env, RAG_IMPLEMENTATION=rag_implementation))

    with pytest.raises(RAGConfigurationError, match="RAG_IMPLEMENTATION must be set"):
        async with app.router.lifespan_context(app):
            pass

    create_engine_mock.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("app_env", REQUIRED_RAG_ENVIRONMENTS)
async def test_injected_rag_is_rejected_outside_local_and_test(
    create_engine_mock: MagicMock,
    app_env: str,
) -> None:
    app = create_app(
        Settings(APP_ENV=app_env, RAG_IMPLEMENTATION="pkg.module:create"),
        rag=FakeRAG(),
    )

    with pytest.raises(RAGConfigurationError, match="only allowed when APP_ENV"):
        async with app.router.lifespan_context(app):
            pass

    create_engine_mock.assert_not_called()


@pytest.mark.asyncio
async def test_startup_fails_when_configured_rag_cannot_load(
    create_engine_mock: MagicMock,
) -> None:
    app = create_app(
        Settings(APP_ENV="production", RAG_IMPLEMENTATION="kan124_missing_module:create")
    )

    with pytest.raises(RAGConfigurationError, match="Could not import"):
        async with app.router.lifespan_context(app):
            pass

    create_engine_mock.assert_not_called()
