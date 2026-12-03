from fastapi import HTTPException, Request

from app.services.research import ResearchService


def get_research_service(request: Request) -> ResearchService:

    service = getattr(
        request.app.state,
        "research_service",
        None
    )

    if service is None:

        raise HTTPException(
            status_code=503,
            detail="LLM service is not configured."
        )

    return service
