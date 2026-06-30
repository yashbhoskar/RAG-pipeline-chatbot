import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_openai_embedder_returns_vectors():
    with patch("app.services.embedding.openai_embedder.AsyncOpenAI") as MockOAI:
        mock_item = MagicMock()
        mock_item.embedding = [0.1] * 3072
        mock_response = MagicMock()
        mock_response.data = [mock_item]
        MockOAI.return_value.embeddings.create = AsyncMock(return_value=mock_response)

        from app.services.embedding.openai_embedder import OpenAIEmbedder
        embedder = OpenAIEmbedder()
        result = await embedder.embed(["hello world"])

    assert len(result) == 1
    assert len(result[0]) == 3072


@pytest.mark.asyncio
async def test_openai_embedder_batches_multiple_texts():
    with patch("app.services.embedding.openai_embedder.AsyncOpenAI") as MockOAI:
        items = [MagicMock(embedding=[float(i)] * 3072) for i in range(3)]
        mock_response = MagicMock()
        mock_response.data = items
        MockOAI.return_value.embeddings.create = AsyncMock(return_value=mock_response)

        from app.services.embedding.openai_embedder import OpenAIEmbedder
        embedder = OpenAIEmbedder()
        result = await embedder.embed(["text1", "text2", "text3"])

    assert len(result) == 3


def test_bm25_encoder_returns_sparse_dict():
    with patch("app.services.embedding.openai_embedder.Bm25") as MockBM25:
        sparse = MagicMock()
        sparse.indices.tolist.return_value = [1, 5, 9]
        sparse.values.tolist.return_value = [0.4, 0.6, 0.2]
        MockBM25.return_value.passage_embed.return_value = iter([sparse])

        from app.services.embedding.openai_embedder import BM25Encoder
        encoder = BM25Encoder()
        result = encoder.encode(["contract terms payment penalty"])

    assert result[0]["indices"] == [1, 5, 9]
    assert result[0]["values"] == [0.4, 0.6, 0.2]


def test_bm25_encode_query_returns_sparse_dict():
    with patch("app.services.embedding.openai_embedder.Bm25") as MockBM25:
        sparse = MagicMock()
        sparse.indices.tolist.return_value = [2, 8]
        sparse.values.tolist.return_value = [0.7, 0.3]
        MockBM25.return_value.query_embed.return_value = iter([sparse])

        from app.services.embedding.openai_embedder import BM25Encoder
        encoder = BM25Encoder()
        result = encoder.encode_query("what is the penalty?")

    assert result["indices"] == [2, 8]
    assert result["values"] == [0.7, 0.3]
