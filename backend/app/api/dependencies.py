from fastapi import Request, HTTPException, status

def get_research_service(request: Request):

    research_service = getattr(
        request.app.state,
        "research_service",
        None,
    )

    if research_service is None:

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Research service is not configured.",
        )

    return research_service