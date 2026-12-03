from fastapi import APIRouter, Request
from app.config import settings
from fastapi.responses import JSONResponse

router = APIRouter(
    prefix="/health",
    tags=["Health"]
)


@router.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT
    }


@router.get("/ready")
async def readiness_check(request: Request):
    postgres_status = "healthy"
    redis_status = "healthy"

    try:

        pool = request.app.state.db_pool

        with pool.connection(timeout=3) as conn:

            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()

    except Exception:

        postgres_status = "unhealthy"

    try:

        redis_client = request.app.state.redis

        await redis_client.ping()

    except Exception:

        redis_status = "unhealthy"

    is_ready = (
        postgres_status == "healthy"
        and redis_status == "healthy"
    )

    response = {
        "status": "ready" if is_ready else "not_ready",
        "services": {
            "postgresql": postgres_status,
            "redis": redis_status
        }
    }

    return JSONResponse(
        content=response,
        status_code=200 if is_ready else 503
    )
