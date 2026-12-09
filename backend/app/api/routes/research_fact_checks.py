from uuid import UUID

from fastapi import APIRouter, HTTPException, Request

from starlette.concurrency import run_in_threadpool

from app.schemas.research import ResearchFactCheckResult

from app.services.research_jobs import get_research_job

from app.services.research_claims import get_research_claims

from app.services.research_fact_checks import (
    save_fact_check_results,
    get_research_fact_checks,
)

from app.services.llm import LLMError, LLMTimeoutError


router = APIRouter(
    prefix="/research/jobs",
    tags=["Research Fact Checks"],
)


@router.post(
    "/{job_id}/fact-check",
    response_model=ResearchFactCheckResult,
)
async def fact_check_research(
    job_id: UUID,
    request: Request,
):

    db_pool = request.app.state.db_pool

    fact_checker = getattr(
        request.app.state,
        "fact_checker_service",
        None,
    )

    if fact_checker is None:

        raise HTTPException(
            status_code=503,
            detail="Fact checker service is unavailable.",
        )

    # 1. Retrieve research job.

    job = await run_in_threadpool(
        get_research_job,
        db_pool,
        job_id,
    )

    if job is None:

        raise HTTPException(
            status_code=404,
            detail="Research job not found.",
        )

    if job["status"] != "completed":

        raise HTTPException(
            status_code=409,
            detail="Research job must be completed before fact checking.",
        )

    # 2. Retrieve extracted claims.

    claims = await run_in_threadpool(
        get_research_claims,
        db_pool,
        job_id,
    )

    if not claims:

        raise HTTPException(
            status_code=404,
            detail="No extracted claims found for this job.",
        )

    try:

        # 3. Match claims and evaluate evidence.

        result = await fact_checker.check_claims(
            claims
        )

        # 4. Save groups, memberships and verdicts.

        saved_checks = await run_in_threadpool(
            save_fact_check_results,
            db_pool,
            job_id,
            result["groups"],
            result["checks"],
        )

        # 5. Calculate verdict totals.

        supported = sum(
            1
            for check in saved_checks
            if check["verdict"] == "supported"
        )

        contradicted = sum(
            1
            for check in saved_checks
            if check["verdict"] == "contradicted"
        )

        insufficient = sum(
            1
            for check in saved_checks
            if check["verdict"] == "insufficient_evidence"
        )

        return ResearchFactCheckResult(
            job_id=job_id,
            total_claim_groups=len(saved_checks),
            supported_claims=supported,
            contradicted_claims=contradicted,
            insufficient_evidence_claims=insufficient,
            fact_checks=saved_checks,
        )

    except LLMTimeoutError as exc:

        raise HTTPException(
            status_code=504,
            detail=str(exc),
        ) from exc

    except LLMError as exc:

        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Fact checking failed.",
        ) from exc


@router.get(
    "/{job_id}/fact-checks",
)
async def read_research_fact_checks(
    job_id: UUID,
    request: Request,
):

    db_pool = request.app.state.db_pool

    job = await run_in_threadpool(
        get_research_job,
        db_pool,
        job_id,
    )

    if job is None:

        raise HTTPException(
            status_code=404,
            detail="Research job not found.",
        )

    checks = await run_in_threadpool(
        get_research_fact_checks,
        db_pool,
        job_id,
    )

    return {
        "job_id": job_id,
        "total_fact_checks": len(checks),
        "fact_checks": checks,
    }