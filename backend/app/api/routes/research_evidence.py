from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool

from app.schemas.research import ResearchEvidenceResult
from app.services.research_jobs import get_research_job
from app.services.research_sources import get_research_sources
from app.services.research_claims import (
    save_research_claims,
    get_research_claims,
)
from app.services.llm import LLMError


router = APIRouter(
    prefix="/research/jobs",
    tags=["Research Evidence"],
)


@router.post(
    "/{job_id}/analyze",
    response_model=ResearchEvidenceResult,
)
async def analyze_research_evidence(
    job_id: UUID,
    request: Request,
):

    db_pool = request.app.state.db_pool

    evidence_service = getattr(
        request.app.state,
        "evidence_service",
        None,
    )

    if evidence_service is None:
        raise HTTPException(
            status_code=503,
            detail="Evidence analyst service is unavailable.",
        )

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
            detail="Research sources must be extracted before evidence analysis.",
        )

    sources = await run_in_threadpool(
        get_research_sources,
        db_pool,
        job_id,
    )

    if not sources:
        raise HTTPException(
            status_code=404,
            detail="No research sources found for this job.",
        )

    try:

        analysis_results = await evidence_service.analyze_sources(
            sources
        )

        saved_claims = []

        for result in analysis_results:

            source_id = result["source_id"]

            claims = result["claims"]

            if not claims:
                continue

            saved = await run_in_threadpool(
                save_research_claims,
                db_pool,
                job_id,
                source_id,
                claims,
            )

            saved_claims.extend(saved)

        total_sources_analyzed = sum(
            1
            for result in analysis_results
            if any(
                source["id"] == result["source_id"]
                and source["extraction_status"] == "success"
                and bool((source.get("content") or "").strip())
                for source in sources
            )
        )

        total_claims_extracted = sum(
            len(result["claims"])
            for result in analysis_results
        )

        return ResearchEvidenceResult(
            job_id=job_id,
            total_sources_analyzed=total_sources_analyzed,
            total_claims_extracted=total_claims_extracted,
            total_claims_saved=len(saved_claims),
            claims=saved_claims,
        )

    except LLMError as exc:

        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Evidence analysis failed.",
        ) from exc


@router.get(
    "/{job_id}/claims",
)
async def read_research_claims(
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

    claims = await run_in_threadpool(
        get_research_claims,
        db_pool,
        job_id,
    )

    return {
        "job_id": job_id,
        "total_claims": len(claims),
        "claims": claims,
    }