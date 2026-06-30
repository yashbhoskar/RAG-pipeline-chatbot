import uuid
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.dependencies import get_db
from app.models.db import ChatHistory, EvaluationLog
from app.models.schemas import EvalMetrics
from app.services.evaluation.evaluator import EvalInput, run_evaluation, EvalResult
from app.core.dependencies import AsyncSessionLocal

router = APIRouter()


@router.get("/{turn_id}", response_model=EvalMetrics)
async def get_eval(
    turn_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(EvaluationLog).where(EvaluationLog.turn_id == turn_id)
    )
    log = result.scalar_one_or_none()
    if not log:
        raise HTTPException(status_code=404, detail="Evaluation not found for this turn")

    return EvalMetrics(
        faithfulness=log.faithfulness,
        answer_relevancy=log.answer_relevancy,
        context_recall=log.context_recall,
        context_precision=log.context_precision,
        recall_at_k=log.recall_at_k,
        precision_at_k=log.precision_at_k,
    )


@router.post("/{turn_id}/trigger", response_model=EvalMetrics, status_code=202)
async def trigger_eval(
    turn_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    reference_answer: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Manually trigger (or re-trigger) evaluation for a turn.
    Optionally supply a reference_answer to compute context_recall/precision."""
    result = await db.execute(
        select(ChatHistory).where(ChatHistory.turn_id == turn_id)
    )
    turn = result.scalar_one_or_none()
    if not turn:
        raise HTTPException(status_code=404, detail="Turn not found")

    async def _run_and_persist():
        from app.models.db import EvaluationLog
        eval_input = EvalInput(
            question=turn.question,
            answer=turn.answer,
            retrieved_contexts=[],  # will be populated from DB if chunks available
            reference_answer=reference_answer,
        )
        eval_result: EvalResult = await run_evaluation(eval_input)
        async with AsyncSessionLocal() as sess:
            # Upsert: delete old log if exists, insert new one
            old = await sess.execute(
                select(EvaluationLog).where(EvaluationLog.turn_id == turn_id)
            )
            old_log = old.scalar_one_or_none()
            if old_log:
                await sess.delete(old_log)
                await sess.flush()

            log = EvaluationLog(
                turn_id=turn_id,
                faithfulness=eval_result.faithfulness,
                answer_relevancy=eval_result.answer_relevancy,
                context_recall=eval_result.context_recall,
                context_precision=eval_result.context_precision,
                recall_at_k=eval_result.recall_at_k,
                precision_at_k=eval_result.precision_at_k,
            )
            sess.add(log)
            await sess.commit()

    background_tasks.add_task(_run_and_persist)
    return EvalMetrics()
