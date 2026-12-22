
"""Tests for the RAG client adapter and the configured implementation loader."""

import sys
from pathlib import Path
from types import ModuleType

import pytest

from backend.integrations.rag_client import (
    RAGClient,
    RAGConfigurationError,
    load_rag_implementation,
)
from shared.contracts.rag import RAGRequest, RAGResponse

FAKE_MODULE = "kan124_fake_rag_module"


class FakeRAG:
    """Protocol-compatible RAG that records requests."""

    def __init__(self) -> None:
        self.requests: list[RAGRequest] = []

    async def query(self, request: RAGRequest) -> RAGResponse:
        """Return a canned answer for the request."""

        self.requests.append(request)
        return RAGResponse(answer=f"fake answer to {request.query}")


class SyncQueryRAG:
    """Object whose query method is not asynchronous."""

    def query(self, request: RAGRequest) -> RAGResponse:
        """Return a canned answer synchronously."""

        return RAGResponse(answer="sync")


def _install_module(monkeypatch: pytest.MonkeyPatch, **attributes: object) -> None:
    module = ModuleType(FAKE_MODULE)
    for name, value in attributes.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, FAKE_MODULE, module)


@pytest.mark.asyncio
async def test_rag_client_forwards_query() -> None:
    rag = FakeRAG()
    client = RAGClient(rag)
    request = RAGRequest(query="hello")

    response = await client.query(request)

    assert response.answer == "fake answer to hello"
    assert rag.requests == [request]
    assert rag.requests[0] is request


@pytest.mark.asyncio
async def test_rag_client_returns_implementation_response_unchanged() -> None:
    expected = RAGResponse(answer="direct answer")

    class FixedRAG:
        """RAG implementation that returns one prepared response."""

        async def query(self, request: RAGRequest) -> RAGResponse:
            """Return the prepared response."""

            return expected

    response = await RAGClient(FixedRAG()).query(RAGRequest(query="hello"))

    assert response is expected


def test_load_returns_factory_result(monkeypatch: pytest.MonkeyPatch) -> None:
    implementation = FakeRAG()
    _install_module(monkeypatch, create=lambda: implementation)

    assert load_rag_implementation(f" {FAKE_MODULE}:create ") is implementation


@pytest.mark.parametrize("spec", ["module_only", "module:", ":factory", "a:b:c"])
def test_load_rejects_malformed_spec(spec: str) -> None:
    with pytest.raises(RAGConfigurationError, match="must have the form"):
        load_rag_implementation(spec)


def test_load_reports_missing_module() -> None:
    with pytest.raises(RAGConfigurationError, match="Could not import") as error:
        load_rag_implementation("kan124_module_that_does_not_exist:create")

    assert isinstance(error.value.__cause__, ModuleNotFoundError)


def test_load_reports_module_import_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module_name = "kan124_crashing_rag_module"
    (tmp_path / f"{module_name}.py").write_text(
        'raise RuntimeError("module crashed on import")\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    with pytest.raises(RAGConfigurationError, match="module crashed on import") as error:
        load_rag_implementation(f"{module_name}:create")

    assert isinstance(error.value.__cause__, RuntimeError)


def test_load_reports_missing_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_module(monkeypatch)

    with pytest.raises(RAGConfigurationError, match="has no attribute 'create'"):
        load_rag_implementation(f"{FAKE_MODULE}:create")


def test_load_rejects_non_callable_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_module(monkeypatch, create="not callable")

    with pytest.raises(RAGConfigurationError, match="is not callable"):
        load_rag_implementation(f"{FAKE_MODULE}:create")


def test_load_reports_factory_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def create() -> FakeRAG:
        raise ValueError("missing AI configuration")

    _install_module(monkeypatch, create=create)

    with pytest.raises(RAGConfigurationError, match="missing AI configuration") as error:
        load_rag_implementation(f"{FAKE_MODULE}:create")

    assert isinstance(error.value.__cause__, ValueError)


@pytest.mark.parametrize("result", [object(), SyncQueryRAG(), None])
def test_load_rejects_incompatible_result(
    monkeypatch: pytest.MonkeyPatch,
    result: object,
) -> None:
    _install_module(monkeypatch, create=lambda: result)

    with pytest.raises(RAGConfigurationError, match="asynchronous query"):
        load_rag_implementation(f"{FAKE_MODULE}:create")
