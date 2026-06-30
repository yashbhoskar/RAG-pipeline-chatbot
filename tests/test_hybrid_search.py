import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.retrieval.hybrid_search import HybridSearcher, SearchResult


def _make_point(chunk_id: str, doc_id: str, page: int, text: str, score: float):
    p = MagicMock()
    p.id = chunk_id
    p.score = score
    p.payload = {
        "doc_id": doc_id,
        "page_num": page,
        "section": "Terms",
        "chunk_text": text,
    }
    return p


@pytest.mark.asyncio
async def test_search_returns_search_results():
    mock_client = MagicMock()
    point = _make_point("c1", "doc-1", 3, "penalty clause text", 0.87)
    mock_response = MagicMock()
    mock_response.points = [point]
    mock_client.query_points = AsyncMock(return_value=mock_response)

    mock_embedder = MagicMock()
    mock_embedder.embed = AsyncMock(return_value=[[0.1] * 3072])

    mock_bm25 = MagicMock()
    mock_bm25.encode_query.return_value = {"indices": [1, 2], "values": [0.6, 0.4]}

    searcher = HybridSearcher(mock_client, mock_embedder, mock_bm25)
    results = await searcher.search("What is the penalty clause?", doc_ids=["doc-1"])

    assert len(results) == 1
    assert isinstance(results[0], SearchResult)
    assert results[0].chunk_text == "penalty clause text"
    assert results[0].score == 0.87
    assert results[0].page_num == 3


@pytest.mark.asyncio
async def test_search_passes_doc_filter():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.points = []
    mock_client.query_points = AsyncMock(return_value=mock_response)

    mock_embedder = MagicMock()
    mock_embedder.embed = AsyncMock(return_value=[[0.0] * 3072])

    mock_bm25 = MagicMock()
    mock_bm25.encode_query.return_value = {"indices": [1], "values": [1.0]}

    searcher = HybridSearcher(mock_client, mock_embedder, mock_bm25)
    await searcher.search("query", doc_ids=["doc-a", "doc-b"])

    call_kwargs = mock_client.query_points.call_args[1]
    # Verify two prefetch entries (dense + bm25)
    assert len(call_kwargs["prefetch"]) == 2
    # Both prefetches carry the same doc_filter
    for prefetch in call_kwargs["prefetch"]:
        assert prefetch.filter is not None


@pytest.mark.asyncio
async def test_search_uses_rrf_fusion():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.points = []
    mock_client.query_points = AsyncMock(return_value=mock_response)

    mock_embedder = MagicMock()
    mock_embedder.embed = AsyncMock(return_value=[[0.0] * 3072])
    mock_bm25 = MagicMock()
    mock_bm25.encode_query.return_value = {"indices": [1], "values": [1.0]}

    searcher = HybridSearcher(mock_client, mock_embedder, mock_bm25)
    await searcher.search("test query", doc_ids=["doc-1"])

    call_kwargs = mock_client.query_points.call_args[1]
    from qdrant_client.models import Fusion
    assert call_kwargs["query"].fusion == Fusion.RRF


@pytest.mark.asyncio
async def test_search_returns_multiple_results():
    mock_client = MagicMock()
    points = [
        _make_point(f"c{i}", "doc-1", i, f"text {i}", 0.9 - i * 0.1)
        for i in range(5)
    ]
    mock_response = MagicMock()
    mock_response.points = points
    mock_client.query_points = AsyncMock(return_value=mock_response)

    mock_embedder = MagicMock()
    mock_embedder.embed = AsyncMock(return_value=[[0.1] * 3072])
    mock_bm25 = MagicMock()
    mock_bm25.encode_query.return_value = {"indices": [1], "values": [1.0]}

    searcher = HybridSearcher(mock_client, mock_embedder, mock_bm25)
    results = await searcher.search("query", doc_ids=["doc-1"])

    assert len(results) == 5
    assert all(isinstance(r, SearchResult) for r in results)
