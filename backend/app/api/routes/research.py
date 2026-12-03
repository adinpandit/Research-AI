from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_research_service
from app.schemas.research import (
    ResearchBriefRequest,
    ResearchBriefResult
)

from app.services.research import ResearchService

from app.services.llm import (
    LLMConfigurationError,
    LLMTimeoutError,
    LLMRateLimitError,
    LLMConnectionError,
    LLMProviderError,
    LLMRefusalError,
    LLMIncompleteError,
)


router = APIRouter(
    prefix="/research",
    tags=["Research"]
)


@router.post(
    "/brief",
    response_model=ResearchBriefResult
)
async def generate_research_brief(
    request: ResearchBriefRequest,
    service: ResearchService = Depends(get_research_service)
):

    try:

        result = await service.create_research_brief(
            query=request.query,
            depth=request.depth
        )

        return result

    except LLMConfigurationError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except LLMTimeoutError as exc:

        raise HTTPException(
            status_code=504,
            detail=str(exc)
        )

    except LLMRateLimitError as exc:

        raise HTTPException(
            status_code=429,
            detail=str(exc)
        )

    except LLMConnectionError as exc:

        raise HTTPException(
            status_code=502,
            detail=str(exc)
        )

    except LLMRefusalError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    except LLMIncompleteError as exc:

        raise HTTPException(
            status_code=502,
            detail=str(exc)
        )

    except LLMProviderError as exc:

        raise HTTPException(
            status_code=502,
            detail=str(exc)
        )
