from unittest.mock import MagicMock, patch
from app.services.retrieval.hybrid_search import SearchResult
from app.services.retrieval.reranker import CrossEncoderReranker


def _result(chunk_id: str, text: str, score: float = 0.5) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="doc-1",
        page_num=1,
        section="",
        chunk_text=text,
        score=score,
    )


def test_reranker_returns_results_sorted_by_score():
    with patch("app.services.retrieval.reranker.CrossEncoder") as MockCE:
        MockCE.return_value.predict.return_value = [0.3, 0.9, 0.6, 0.1, 0.8]
        reranker = CrossEncoderReranker()

        results = [_result(f"c{i}", f"chunk {i}") for i in range(5)]
        reranked = reranker.rerank("what is payment?", results)

    scores = [r.score for r in reranked]
    assert scores == sorted(scores, reverse=True)


def test_reranker_filters_below_threshold():
    with patch("app.services.retrieval.reranker.CrossEncoder") as MockCE:
        MockCE.return_value.predict.return_value = [0.1, 0.2, 0.3]
        reranker = CrossEncoderReranker()

        results = [_result(f"c{i}", f"text {i}") for i in range(3)]
        reranked = reranker.rerank("unrelated query", results)

    assert reranked == []


def test_reranker_returns_at_most_top_k():
    with patch("app.services.retrieval.reranker.CrossEncoder") as MockCE:
        # All scores above threshold
        MockCE.return_value.predict.return_value = [0.9] * 20
        reranker = CrossEncoderReranker()

        results = [_result(f"c{i}", f"text {i}") for i in range(20)]
        reranked = reranker.rerank("query", results)

    from app.core.config import settings
    assert len(reranked) <= settings.top_k_rerank


def test_reranker_empty_input_returns_empty():
    with patch("app.services.retrieval.reranker.CrossEncoder"):
        reranker = CrossEncoderReranker()
        assert reranker.rerank("query", []) == []


def test_reranker_updates_score_on_result():
    with patch("app.services.retrieval.reranker.CrossEncoder") as MockCE:
        MockCE.return_value.predict.return_value = [0.85]
        reranker = CrossEncoderReranker()

        results = [_result("c1", "payment terms are 30 days")]
        reranked = reranker.rerank("what are payment terms?", results)

    assert len(reranked) == 1
    assert reranked[0].score == 0.85
    assert reranked[0].chunk_id == "c1"
