import logging
import math
from sentence_transformers import CrossEncoder
from app.services.retrieval.hybrid_search import SearchResult
from app.core.config import settings

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
log = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    def __init__(self):
        self.model = CrossEncoder(MODEL_NAME)

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return []

        pairs = [(query, r.chunk_text) for r in results]
        raw_scores = self.model.predict(pairs)

        # Normalize raw logits → [0, 1] so threshold is meaningful
        norm_scores = [_sigmoid(float(s)) for s in raw_scores]
        log.info("[rerank] top raw=%.3f sigmoid=%.3f | threshold=%.2f",
                 max(raw_scores), max(norm_scores), settings.reranker_threshold)

        scored = sorted(
            zip(norm_scores, results),
            key=lambda x: x[0],
            reverse=True,
        )

        reranked = []
        for score, result in scored[: settings.top_k_rerank]:
            if score >= settings.reranker_threshold:
                result.score = score
                reranked.append(result)

        log.info("[rerank] %d/%d results passed threshold %.2f",
                 len(reranked), len(results), settings.reranker_threshold)

        # Fallback: never return empty if search found anything
        if not reranked:
            log.warning("[rerank] all results below threshold — returning top-%d anyway", settings.top_k_rerank)
            for score, result in scored[: settings.top_k_rerank]:
                result.score = score
                reranked.append(result)

        return reranked
