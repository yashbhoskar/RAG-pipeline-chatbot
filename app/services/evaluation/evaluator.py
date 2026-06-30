from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from app.core.config import settings

log = logging.getLogger(__name__)


@dataclass
class EvalInput:
    question: str
    answer: str
    retrieved_contexts: list[str]
    retrieved_scores: list[float] = field(default_factory=list)
    reference_answer: Optional[str] = None
    reference_contexts: Optional[list[str]] = None


@dataclass
class EvalResult:
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_recall: Optional[float] = None
    context_precision: Optional[float] = None
    recall_at_k: Optional[float] = None
    precision_at_k: Optional[float] = None


def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return None if f != f else f  # NaN → None
    except (TypeError, ValueError):
        return None


def _precision_at_k(scores: list[float], threshold: float) -> Optional[float]:
    if not scores:
        return None
    return sum(1 for s in scores if s >= threshold) / len(scores)


def _recall_at_k(retrieved: list[str], reference: list[str]) -> Optional[float]:
    if not reference:
        return None
    retrieved_lower = [r.strip().lower() for r in retrieved]
    hits = sum(
        1 for ref in reference
        if any(ref.strip().lower() in r for r in retrieved_lower)
    )
    return hits / len(reference)


def _sync_evaluate(inp: EvalInput) -> EvalResult:
    """Pure sync function — safe to call from a thread executor."""
    result = EvalResult()

    llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-4o-mini", api_key=settings.openai_api_key, temperature=0)
    )
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small", api_key=settings.openai_api_key)
    )

    contexts = inp.retrieved_contexts or ["No context retrieved."]

    # Faithfulness + AnswerRelevancy (no reference needed)
    try:
        sample = SingleTurnSample(
            user_input=inp.question,
            response=inp.answer,
            retrieved_contexts=contexts,
        )
        res = evaluate(
            dataset=EvaluationDataset(samples=[sample]),
            metrics=[Faithfulness(), AnswerRelevancy()],
            llm=llm,
            embeddings=embeddings,
            show_progress=False,
            raise_exceptions=False,
        )
        df = res.to_pandas()
        if not df.empty:
            result.faithfulness = _safe_float(df.get("faithfulness", [None]).iloc[0])
            result.answer_relevancy = _safe_float(df.get("answer_relevancy", [None]).iloc[0])
            log.info("[eval] faithfulness=%.3f answer_relevancy=%.3f",
                     result.faithfulness or 0, result.answer_relevancy or 0)
    except Exception as e:
        log.warning("[eval] faithfulness/relevancy failed: %s", e)

    # ContextRecall + ContextPrecision (reference answer required)
    if inp.reference_answer:
        try:
            sample_ref = SingleTurnSample(
                user_input=inp.question,
                response=inp.answer,
                retrieved_contexts=contexts,
                reference=inp.reference_answer,
            )
            res_ref = evaluate(
                dataset=EvaluationDataset(samples=[sample_ref]),
                metrics=[ContextRecall(), ContextPrecision()],
                llm=llm,
                embeddings=embeddings,
                show_progress=False,
                raise_exceptions=False,
            )
            df_ref = res_ref.to_pandas()
            if not df_ref.empty:
                result.context_recall = _safe_float(df_ref.get("context_recall", [None]).iloc[0])
                result.context_precision = _safe_float(df_ref.get("context_precision", [None]).iloc[0])
        except Exception as e:
            log.warning("[eval] context_recall/precision failed: %s", e)

    result.precision_at_k = _precision_at_k(inp.retrieved_scores, settings.reranker_threshold)
    result.recall_at_k = _recall_at_k(inp.retrieved_contexts, inp.reference_contexts or [])

    return result


async def run_evaluation(inp: EvalInput) -> EvalResult:
    """Run sync RAGAS evaluate() in a thread so it gets its own event loop."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync_evaluate, inp)
