from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import settings
from app.core.logging import setup_logging, get_logger
from app.api.routes.health import router as health_router

setup_logging()

logger = get_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting DeepResearch AI backend")

    yield

    logger.info("Shutting down DeepResearch AI backend")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "An autonomous multi-agent research platform "
        "powered by LangChain and LangGraph."
    ),
    lifespan=lifespan
)

app.include_router(
    health_router,
    prefix=settings.API_V1_PREFIX
)


@app.get("/", tags=["Root"])
def root():

    return {
        "message": "Welcome to Research AI",
        "version": settings.APP_VERSION,
        "docs": "/docs"
    }
