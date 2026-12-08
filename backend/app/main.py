from fastapi import FastAPI

from app.config import settings
from app.core.logging import setup_logging
from app.core.lifespan import lifespan

from app.api.routes.health import router as health_router
from app.api.routes.research import router as research_router
from app.api.routes.research_jobs import router as research_jobs_router

setup_logging()

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.ENVIRONMENT == "development",
    lifespan=lifespan,
)

app.include_router(health_router)

app.include_router(
    research_router,
    prefix=settings.API_V1_PREFIX,
)

app.include_router(
    research_jobs_router,
    prefix=settings.API_V1_PREFIX,
)

@app.get("/")
def root():

    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
    }
