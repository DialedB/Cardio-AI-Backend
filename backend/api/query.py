"""RAG query API boundary."""

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.api.deps import get_rag_client
from backend.integrations.rag_client import RAGClient
from shared.contracts.rag import RAGRequest, RAGResponse

router = APIRouter(prefix="/query", tags=["query"])


@router.post("")
async def query(
    request: RAGRequest,
    rag_client: Annotated[RAGClient, Depends(get_rag_client)],
) -> RAGResponse:
    """Answer a query through the RAG client provided by get_rag_client."""

    return await rag_client.query(request)
