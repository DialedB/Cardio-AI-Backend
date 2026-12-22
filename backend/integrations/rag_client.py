"""The backend's single doorway into the RAG subsystem.

The adapter receives the runtime-provided RAG implementation directly. Keeping the
dependency protocol-based prevents backend business logic from depending on AI
implementation details.
"""

import importlib
import inspect

from shared.contracts.rag import RAGInterface, RAGRequest, RAGResponse


class RAGConfigurationError(RuntimeError):
    """Raised when the runtime RAG implementation is missing or cannot be loaded."""


class RAGClient:
    """Thin adapter around a runtime-provided, protocol-compatible RAG implementation."""

    def __init__(self, rag: RAGInterface) -> None:
        self._rag = rag

    async def query(self, request: RAGRequest) -> RAGResponse:
        """Forward a query to the configured RAG implementation."""

        return await self._rag.query(request)


def load_rag_implementation(spec: str) -> RAGInterface:
    """Import and call a zero-argument factory named as ``package.module:factory``.

    The factory must return an object implementing ``RAGInterface`` with an asynchronous
    ``query`` method. Every failure is reported as ``RAGConfigurationError`` with the
    original exception chained as its cause.
    """

    module_name, separator, factory_name = spec.strip().partition(":")

    if not separator or not module_name or not factory_name or ":" in factory_name:
        raise RAGConfigurationError(
            f"RAG_IMPLEMENTATION must have the form 'package.module:factory', got {spec!r}."
        )

    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise RAGConfigurationError(
            f"Could not import RAG implementation module {module_name!r}: {exc}"
        ) from exc

    try:
        factory = getattr(module, factory_name)
    except AttributeError as exc:
        raise RAGConfigurationError(
            f"RAG implementation module {module_name!r} has no attribute {factory_name!r}."
        ) from exc

    if not callable(factory):
        raise RAGConfigurationError(f"RAG implementation factory {spec!r} is not callable.")

    try:
        implementation = factory()
    except Exception as exc:
        raise RAGConfigurationError(
            f"RAG implementation factory {spec!r} failed: {exc}"
        ) from exc

    if not isinstance(implementation, RAGInterface) or not inspect.iscoroutinefunction(
        implementation.query
    ):
        raise RAGConfigurationError(
            f"RAG implementation factory {spec!r} did not return an object with an "
            "asynchronous query(RAGRequest) method."
        )

    return implementation
