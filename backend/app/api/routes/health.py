from fastapi import APIRouter
from app.config import settings

router = APIRouter(
    prefix="/health",
    tags=["Health"]
)


@router.get("/")
def health_check():
    return {
        "status": "healthy",
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT
    }


@router.get("/ready")
def readiness_check():
    return {
        "status": "ready",
        "checks": {
            "application": "available"
        }
    }
