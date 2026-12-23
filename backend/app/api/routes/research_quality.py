from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.schemas.research import ResearchQualityResult
from app.services.research_jobs import get_research_job
from app.services.research_sources import get_research_sources
from app.services.research_claims import get_research_claims
from app.services.research_fact_checks import get_research_fact_checks
from app.services.research_quality import (
    save_quality_evaluation,
    get_quality_evaluation,
    get_quality_evaluation_history,
)
from app.services.llm import LLMError


router = APIRouter(tags=["Research Quality"])


@router.post(
    "/research/jobs/{job_id}/evaluate",
    response_model=ResearchQualityResult,
)
async def evaluate_research_job(
    job_id: str,
    request: Request,
):

    pool = request.app.state.db_pool

    quality_service = getattr(
        request.app.state,
        "quality_service",
        None,
    )

    if quality_service is None:
        raise HTTPException(
            status_code=503,
            detail="Research quality evaluator service is unavailable.",
        )

    job = await run_in_threadpool(
        get_research_job,
        pool,
        job_id,
    )

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Research job not found.",
        )

    if job["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail="Research job must be completed before quality evaluation.",
        )

    sources = await run_in_threadpool(
        get_research_sources,
        pool,
        job_id,
    )

    claims = await run_in_threadpool(
        get_research_claims,
        pool,
        job_id,
    )

    fact_checks = await run_in_threadpool(
        get_research_fact_checks,
        pool,
        job_id,
    )

    if not sources:
        raise HTTPException(
            status_code=400,
            detail="No research sources are available.",
        )

    if not claims:
        raise HTTPException(
            status_code=400,
            detail="No extracted claims are available.",
        )

    if not fact_checks:
        raise HTTPException(
            status_code=400,
            detail="Fact checking must be completed before quality evaluation.",
        )

    try:

        result = await quality_service.evaluate(
            job=job,
            sources=sources,
            claims=claims,
            fact_checks=fact_checks,
        )

        extraction = result["extraction"]

        evaluation_data = extraction.model_dump()

        saved_evaluation = await run_in_threadpool(
            save_quality_evaluation,
            pool,
            job_id,
            job.get("iteration", 0),
            evaluation_data,
        )

        return ResearchQualityResult(
            job_id=job["id"],
            iteration=saved_evaluation["iteration"],
            overall_score=saved_evaluation["overall_score"],
            source_coverage_score=saved_evaluation["source_coverage_score"],
            evidence_sufficiency_score=saved_evaluation[
                "evidence_sufficiency_score"
            ],
            question_coverage_score=saved_evaluation[
                "question_coverage_score"
            ],
            unresolved_contradictions=saved_evaluation[
                "unresolved_contradictions"
            ],
            decision=saved_evaluation["decision"],
            summary=saved_evaluation["summary"],
            unanswered_questions=saved_evaluation["unanswered_questions"],
            research_gaps=saved_evaluation["research_gaps"],
            recommended_queries=saved_evaluation["recommended_queries"],
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            total_tokens=result["total_tokens"],
        )

    except LLMError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc


@router.get(
    "/research/jobs/{job_id}/quality",
)
async def get_research_quality(
    job_id: str,
    request: Request,
):

    pool = request.app.state.db_pool

    job = await run_in_threadpool(
        get_research_job,
        pool,
        job_id,
    )

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Research job not found.",
        )

    evaluation = await run_in_threadpool(
        get_quality_evaluation,
        pool,
        job_id,
    )

    if not evaluation:
        raise HTTPException(
            status_code=404,
            detail="Quality evaluation not found.",
        )

    return evaluation


@router.get(
    "/research/jobs/{job_id}/quality/history",
)
async def get_research_quality_history(
    job_id: str,
    request: Request,
):

    pool = request.app.state.db_pool

    job = await run_in_threadpool(
        get_research_job,
        pool,
        job_id,
    )

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Research job not found.",
        )

    return await run_in_threadpool(
        get_quality_evaluation_history,
        pool,
        job_id,
    )