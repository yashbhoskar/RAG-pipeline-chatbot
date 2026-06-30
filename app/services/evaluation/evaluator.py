"""
Async evaluation pipeline.

RAGAS metrics:
  - faithfulness / answer_relevancy  → no reference needed
  - context_recall / context_precision → require a ground-truth reference answer

Custom metrics:
  - precision_at_k: fraction of top-k retrieved chunks whose reranker score ≥ threshold
  - recall_at_k:    fraction of ground-truth contexts that appear in retrieved chunks
                    (only computed when reference_contexts is supplied)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from app.core.config import settings


@dataclass
class EvalInput:
    question: str
    answer: str
    retrieved_contexts: list[str]           # chunk texts used for the answer
    retrieved_scores: list[float] = field(default_factory=list)  # reranker scores per chunk
    reference_answer: Optional[str] = None  # ground truth (optional)
    reference_contexts: Optional[list[str]] = None  # ground truth chunks (optional)


@dataclass
class EvalResult:
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_recall: Optional[float] = None
    context_precision: Optional[float] = None
    recall_at_k: Optional[float] = None
    precision_at_k: Optional[float] = None


def _build_ragas_llm():
    return LangchainLLMWrapper(
        ChatOpenAI(
            model="gpt-4o-mini",
            api_key=settings.openai_api_key,
            temperature=0,
        )
    )


def _build_ragas_embeddings():
    return LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=settings.openai_api_key,
        )
    )


def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return f if f == f else None  # NaN check
    except (TypeError, ValueError):
        return None


def _precision_at_k(scores: list[float], threshold: float) -> Optional[float]:
    if not scores:
        return None
    relevant = sum(1 for s in scores if s >= threshold)
    return relevant / len(scores)


def _recall_at_k(
    retrieved_contexts: list[str],
    reference_contexts: list[str],
) -> Optional[float]:
    if not reference_contexts:
        return None
    retrieved_set = {c.strip().lower() for c in retrieved_contexts}
    hits = sum(
        1 for ref in reference_contexts
        if any(ref.strip().lower() in r for r in retrieved_set)
    )
    return hits / len(reference_contexts)


async def run_evaluation(inp: EvalInput) -> EvalResult:
    result = EvalResult()

    llm = _build_ragas_llm()
    embeddings = _build_ragas_embeddings()

    # ── metrics that never need a reference ──────────────────────────────────
    sample_no_ref = SingleTurnSample(
        user_input=inp.question,
        response=inp.answer,
        retrieved_contexts=inp.retrieved_contexts,
    )
    dataset_no_ref = EvaluationDataset(samples=[sample_no_ref])

    no_ref_result = evaluate(
        dataset=dataset_no_ref,
        metrics=[Faithfulness(), AnswerRelevancy()],
        llm=llm,
        embeddings=embeddings,
        show_progress=False,
        raise_exceptions=False,
    )
    df = no_ref_result.to_pandas()
    if not df.empty:
        result.faithfulness = _safe_float(df["faithfulness"].iloc[0])
        result.answer_relevancy = _safe_float(df["answer_relevancy"].iloc[0])

    # ── metrics that require a reference answer ───────────────────────────────
    if inp.reference_answer:
        sample_ref = SingleTurnSample(
            user_input=inp.question,
            response=inp.answer,
            retrieved_contexts=inp.retrieved_contexts,
            reference=inp.reference_answer,
        )
        dataset_ref = EvaluationDataset(samples=[sample_ref])

        ref_result = evaluate(
            dataset=dataset_ref,
            metrics=[ContextRecall(), ContextPrecision()],
            llm=llm,
            embeddings=embeddings,
            show_progress=False,
            raise_exceptions=False,
        )
        df_ref = ref_result.to_pandas()
        if not df_ref.empty:
            result.context_recall = _safe_float(df_ref["context_recall"].iloc[0])
            result.context_precision = _safe_float(df_ref["context_precision"].iloc[0])

    # ── custom retrieval metrics ──────────────────────────────────────────────
    result.precision_at_k = _precision_at_k(
        inp.retrieved_scores,
        threshold=settings.reranker_threshold,
    )
    result.recall_at_k = _recall_at_k(
        inp.retrieved_contexts,
        inp.reference_contexts or [],
    )

    return result
