import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import pandas as pd
from app.services.evaluation.evaluator import (
    EvalInput,
    EvalResult,
    run_evaluation,
    _precision_at_k,
    _recall_at_k,
    _safe_float,
)


# ── unit tests for helper functions ──────────────────────────────────────────

def test_precision_at_k_all_relevant():
    scores = [0.8, 0.9, 0.7]
    # threshold=0.5 (default from settings mock)
    p = _precision_at_k(scores, threshold=0.5)
    assert p == 1.0


def test_precision_at_k_some_below_threshold():
    scores = [0.8, 0.3, 0.7]
    p = _precision_at_k(scores, threshold=0.5)
    assert abs(p - 2 / 3) < 1e-6


def test_precision_at_k_empty():
    assert _precision_at_k([], threshold=0.5) is None


def test_recall_at_k_exact_match():
    retrieved = ["The penalty is 10%.", "Clause 5 defines the rate."]
    reference = ["The penalty is 10%."]
    r = _recall_at_k(retrieved, reference)
    assert r == 1.0


def test_recall_at_k_no_match():
    retrieved = ["Something unrelated."]
    reference = ["The penalty is 10%."]
    r = _recall_at_k(retrieved, reference)
    assert r == 0.0


def test_recall_at_k_empty_reference():
    assert _recall_at_k(["chunk"], []) is None


def test_safe_float_nan():
    import math
    assert _safe_float(float("nan")) is None


def test_safe_float_normal():
    assert _safe_float(0.85) == 0.85


def test_safe_float_none():
    assert _safe_float(None) is None


# ── integration: mock RAGAS evaluate call ────────────────────────────────────

def _mock_eval_result(faithfulness=0.9, answer_relevancy=0.85):
    df = pd.DataFrame([{
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
    }])
    mock = MagicMock()
    mock.to_pandas.return_value = df
    return mock


@pytest.mark.asyncio
async def test_run_evaluation_no_reference():
    inp = EvalInput(
        question="What is the penalty?",
        answer="10% per annum.",
        retrieved_contexts=["Clause 5: penalty is 10%."],
        retrieved_scores=[0.88],
    )

    mock_result = _mock_eval_result()

    with (
        patch("app.services.evaluation.evaluator._build_ragas_llm", return_value=MagicMock()),
        patch("app.services.evaluation.evaluator._build_ragas_embeddings", return_value=MagicMock()),
        patch("app.services.evaluation.evaluator.evaluate", return_value=mock_result),
    ):
        result = await run_evaluation(inp)

    assert result.faithfulness == 0.9
    assert result.answer_relevancy == 0.85
    assert result.context_recall is None  # no reference provided
    assert result.context_precision is None
    assert result.precision_at_k == 1.0  # 0.88 > 0.5 threshold
    assert result.recall_at_k is None  # no reference_contexts


@pytest.mark.asyncio
async def test_run_evaluation_with_reference():
    inp = EvalInput(
        question="What is the penalty?",
        answer="10% per annum.",
        retrieved_contexts=["Clause 5: penalty is 10%."],
        retrieved_scores=[0.88],
        reference_answer="The penalty is 10% per annum as per clause 5.",
        reference_contexts=["Clause 5: penalty is 10%."],
    )

    mock_no_ref = MagicMock()
    mock_no_ref.to_pandas.return_value = pd.DataFrame([{
        "faithfulness": 0.9,
        "answer_relevancy": 0.85,
    }])

    mock_ref = MagicMock()
    mock_ref.to_pandas.return_value = pd.DataFrame([{
        "context_recall": 0.8,
        "context_precision": 0.75,
    }])

    call_count = 0

    def _fake_evaluate(*a, **kw):
        nonlocal call_count
        call_count += 1
        return mock_no_ref if call_count == 1 else mock_ref

    with (
        patch("app.services.evaluation.evaluator._build_ragas_llm", return_value=MagicMock()),
        patch("app.services.evaluation.evaluator._build_ragas_embeddings", return_value=MagicMock()),
        patch("app.services.evaluation.evaluator.evaluate", side_effect=_fake_evaluate),
    ):
        result = await run_evaluation(inp)

    assert result.context_recall == 0.8
    assert result.context_precision == 0.75
    assert result.recall_at_k == 1.0  # reference context appears in retrieved


@pytest.mark.asyncio
async def test_run_evaluation_ragas_exception_handled():
    inp = EvalInput(
        question="Q",
        answer="A",
        retrieved_contexts=["ctx"],
        retrieved_scores=[0.6],
    )

    with (
        patch("app.services.evaluation.evaluator._build_ragas_llm", return_value=MagicMock()),
        patch("app.services.evaluation.evaluator._build_ragas_embeddings", return_value=MagicMock()),
        patch("app.services.evaluation.evaluator.evaluate", side_effect=RuntimeError("OpenAI down")),
    ):
        with pytest.raises(RuntimeError):
            await run_evaluation(inp)
