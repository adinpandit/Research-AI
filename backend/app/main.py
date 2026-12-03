from app.core.logging import setup_logging, get_logger
from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from app.config import settings
from app.db.connection import create_db_pool
from app.api.routes.health import router as health_router

setup_logging()

logger = get_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting Research AI application")

    try:
        logger.info("Initializing database connection pool")

        db_pool = create_db_pool()
        db_pool.open(wait=False)

        app.state.db_pool = db_pool

        logger.info("Database connection pool initialized")

        # Initialize Redis
        logger.info("Initializing Redis connection")

        redis_client = Redis.from_url(
            settings.REDIS_URL,
            decode_responses=True
        )

        app.state.redis = redis_client

        logger.info("Redis client initialized")

        yield

    except Exception:
        logger.exception("Application startup or runtime error")
        raise

    finally:
        logger.info("Shutting down Research AI application")

        if "redis_client" in locals():
            await redis_client.aclose()
            logger.info("Redis connection closed")

        if "db_pool" in locals():
            db_pool.close()
            logger.info("Database connection pool closed")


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
    prefix=settings.API_PREFIX
)


@app.get("/", tags=["Root"])
def root():

    return {
        "message": "Welcome to Research AI",
        "version": settings.APP_VERSION,
        "docs": "/docs"
    }
