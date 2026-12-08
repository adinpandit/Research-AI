from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_research_service

from app.schemas.research import (
    ResearchBriefRequest,
    ResearchBriefResult,
    ResearchSearchRequest,
    ResearchSearchResult,
    SourceExtractionRequest,
    ResearchSourcesResult,
)

from app.services.llm import (
    LLMTimeoutError,
    LLMRateLimitError,
    LLMConnectionError,
    LLMProviderError,
    LLMRefusalError,
    LLMIncompleteError,
    LLMConfigurationError,
)

from app.services.tavily import (
    TavilyError,
    TavilyConfigurationError,
    TavilyRequestError,
)

router = APIRouter(
    prefix="/research",
    tags=["Research"],
)

def handle_llm_error(exc):

    if isinstance(exc, LLMTimeoutError):
        raise HTTPException(504, str(exc)) from exc

    if isinstance(exc, LLMRateLimitError):
        raise HTTPException(429, str(exc)) from exc

    if isinstance(exc, LLMConnectionError):
        raise HTTPException(502, str(exc)) from exc

    if isinstance(exc, LLMRefusalError):
        raise HTTPException(422, str(exc)) from exc

    if isinstance(exc, LLMIncompleteError):
        raise HTTPException(502, str(exc)) from exc

    if isinstance(exc, LLMConfigurationError):
        raise HTTPException(503, str(exc)) from exc

    if isinstance(exc, LLMProviderError):
        raise HTTPException(502, str(exc)) from exc


def handle_tavily_error(exc):

    if isinstance(exc, TavilyConfigurationError):
        raise HTTPException(503, str(exc)) from exc

    if isinstance(exc, TavilyRequestError):
        raise HTTPException(502, str(exc)) from exc

    raise HTTPException(502, str(exc)) from exc


@router.post(
    "/brief",
    response_model=ResearchBriefResult,
)
async def generate_research_brief(
    request: ResearchBriefRequest,
    research_service=Depends(get_research_service),
):

    try:

        return await research_service.create_research_brief(
            query=request.query,
            depth=request.depth,
        )

    except LLMTimeoutError as exc:
        raise HTTPException(504, str(exc)) from exc

    except LLMRateLimitError as exc:
        raise HTTPException(429, str(exc)) from exc

    except LLMConnectionError as exc:
        raise HTTPException(502, str(exc)) from exc

    except LLMRefusalError as exc:
        raise HTTPException(422, str(exc)) from exc

    except LLMIncompleteError as exc:
        raise HTTPException(502, str(exc)) from exc

    except LLMConfigurationError as exc:
        raise HTTPException(503, str(exc)) from exc

    except LLMProviderError as exc:
        raise HTTPException(502, str(exc)) from exc

@router.post(
    "/brief",
    response_model=ResearchBriefResult,
)
async def generate_research_brief(
    request: ResearchBriefRequest,
    research_service=Depends(get_research_service),
):
    try:

        return await research_service.create_research_brief(
            query=request.query,
            depth=request.depth,
        )

    except (
        LLMTimeoutError,
        LLMRateLimitError,
        LLMConnectionError,
        LLMProviderError,
        LLMRefusalError,
        LLMIncompleteError,
        LLMConfigurationError,
    ) as exc:

        handle_llm_error(exc)

@router.post(
    "/search",
    response_model=ResearchSearchResult,
)
async def search_research(
    request: ResearchSearchRequest,
    research_service=Depends(get_research_service),
):

    try:

        return await research_service.search_research(
            query=request.query,
            depth=request.depth,
            max_results=request.max_results,
        )

    except (
        LLMTimeoutError,
        LLMRateLimitError,
        LLMConnectionError,
        LLMProviderError,
        LLMRefusalError,
        LLMIncompleteError,
        LLMConfigurationError,
    ) as exc:

        handle_llm_error(exc)

    except TavilyError as exc:

        handle_tavily_error(exc)

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

@router.post(
    "/extract",
    response_model=ResearchSourcesResult,
)
async def extract_research_sources(
    request: SourceExtractionRequest,
    research_service=Depends(get_research_service),
):

    try:

        return await research_service.extract_research_sources(
            query=request.query,
            depth=request.depth,
            max_results=request.max_results,
            max_sources=request.max_sources,
            extract_depth=request.extract_depth,
        )

    except (
        LLMTimeoutError,
        LLMRateLimitError,
        LLMConnectionError,
        LLMProviderError,
        LLMRefusalError,
        LLMIncompleteError,
        LLMConfigurationError,
    ) as exc:

        handle_llm_error(exc)

    except TavilyError as exc:

        handle_tavily_error(exc)

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc