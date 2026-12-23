from fastapi import APIRouter, HTTPException, Query, Request

from app.core.logging import get_logger
from app.schemas.research import ResearchIterationResult
from app.services.llm import LLMError, LLMRateLimitError, LLMTimeoutError
from app.services.research_iterations import ResearchIterationError
from app.services.tavily import TavilyError


logger = get_logger(__name__)
router = APIRouter(tags=["Research Iterations"])


@router.post(
    "/research/jobs/{job_id}/run-iterations",
    response_model=ResearchIterationResult,
)
async def run_research_iterations(
    job_id: str,
    request: Request,
    max_additional_iterations: int = Query(
        default=2,
        ge=0,
        le=2,
    ),
):

    iteration_service = getattr(
        request.app.state,
        "iteration_service",
        None,
    )

    if iteration_service is None:
        raise HTTPException(
            status_code=503,
            detail="Research iteration service is unavailable.",
        )

    try:

        result = await iteration_service.run(
            job_id=job_id,
            max_additional_iterations=max_additional_iterations,
        )

        return result

    except ResearchIterationError as exc:

        message = str(exc)

        if message == "Research job not found.":
            status_code = 404
        elif "already running" in message:
            status_code = 409
        else:
            status_code = 400

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except LLMTimeoutError as exc:
        logger.exception(
            "Research iteration timed out for job_id=%s.",
            job_id,
        )
        raise HTTPException(
            status_code=504,
            detail=str(exc),
        ) from exc

    except LLMRateLimitError as exc:
        logger.exception(
            "LLM rate limit reached during research iteration for job_id=%s.",
            job_id,
        )
        raise HTTPException(
            status_code=429,
            detail=str(exc),
        ) from exc

    except (LLMError, TavilyError) as exc:
        logger.exception(
            "External service error during research iteration for job_id=%s.",
            job_id,
        )
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "The automatic research iteration failed for job_id=%s.",
            job_id,
        )
        raise HTTPException(
            status_code=500,
            detail="The automatic research iteration failed.",
        ) from exc