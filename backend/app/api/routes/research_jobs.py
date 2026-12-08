from uuid import UUID

from fastapi import APIRouter, Request, HTTPException, status

from starlette.concurrency import run_in_threadpool

from app.api.dependencies import get_research_service

from app.schemas.research import (
    ResearchJobCreateRequest,
    ResearchJobResponse,
    PersistedResearchSourcesResult,
)

from app.services.research_jobs import (
    create_research_job,
    get_research_job,
    update_research_job_status,
)

from app.services.research_sources import (
    save_research_sources,
    get_research_sources,
)

from app.services.tavily import TavilyError

from app.services.llm import (
    LLMError,
)


router = APIRouter(
    prefix="/research/jobs",
    tags=["Research Jobs"],
)


@router.post(
    "",
    response_model=ResearchJobResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_job(
    request: ResearchJobCreateRequest,
    app_request: Request,
):

    db_pool = app_request.app.state.db_pool

    job = await run_in_threadpool(
        create_research_job,
        db_pool,
        request.user_id,
        request.query,
        request.depth,
        request.max_sources,
    )

    return job


@router.post(
    "/{job_id}/extract",
    response_model=PersistedResearchSourcesResult,
)
async def extract_job_sources(
    job_id: UUID,
    app_request: Request,
):

    db_pool = app_request.app.state.db_pool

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

    if job["status"] == "running":

        raise HTTPException(
            status_code=409,
            detail="Research job is already running.",
        )

    if job["status"] == "completed":

        raise HTTPException(
            status_code=409,
            detail="Research job has already completed.",
        )

    await run_in_threadpool(
        update_research_job_status,
        db_pool,
        job_id,
        "running",
    )

    research_service = get_research_service(app_request)

    try:

        result = await research_service.extract_research_sources(
            query=job["query"],
            depth=job["depth"],
            max_results=5,
            max_sources=job["max_sources"],
            extract_depth="basic",
        )

        saved_sources = await run_in_threadpool(
            save_research_sources,
            db_pool,
            job_id,
            result.sources,
        )

        await run_in_threadpool(
            update_research_job_status,
            db_pool,
            job_id,
            "completed",
        )

        return PersistedResearchSourcesResult(
            job_id=job_id,
            brief=result.brief,
            model=result.model,
            search_queries=result.search_queries,
            sources=result.sources,
            total_sources=len(saved_sources),
            successful_extractions=result.successful_extractions,
            failed_extractions=result.failed_extractions,
        )

    except Exception as exc:

        await run_in_threadpool(
            update_research_job_status,
            db_pool,
            job_id,
            "failed",
        )

        if isinstance(exc, TavilyError):

            raise HTTPException(
                status_code=502,
                detail=str(exc),
            ) from exc

        if isinstance(exc, LLMError):

            raise HTTPException(
                status_code=502,
                detail=str(exc),
            ) from exc

        if isinstance(exc, HTTPException):
            raise

        raise HTTPException(
            status_code=500,
            detail="Research job processing failed.",
        ) from exc


@router.get(
    "/{job_id}/sources",
)
async def list_job_sources(
    job_id: UUID,
    app_request: Request,
):

    db_pool = app_request.app.state.db_pool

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

    sources = await run_in_threadpool(
        get_research_sources,
        db_pool,
        job_id,
    )

    return {
        "job_id": job_id,
        "total_sources": len(sources),
        "sources": sources,
    }