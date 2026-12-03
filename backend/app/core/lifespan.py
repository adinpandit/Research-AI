from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from app.config import settings
from app.db.connection import create_db_pool
from app.services.llm import OpenAIService
from app.services.research import ResearchService


@asynccontextmanager
async def lifespan(app: FastAPI):

    # PostgreSQL
    db_pool = create_db_pool()
    db_pool.open(wait=False)

    app.state.db_pool = db_pool

    # Redis
    redis_client = Redis.from_url(
        settings.REDIS_URL,
        decode_responses=True,
    )

    app.state.redis = redis_client

    # OpenAI
    llm_service = None

    if settings.OPENAI_API_KEY:

        llm_service = OpenAIService()

        app.state.research_service = ResearchService(
            llm_service=llm_service
        )

    else:

        app.state.research_service = None

    yield

    # Shutdown
    await redis_client.aclose()

    if llm_service:
        await llm_service.close()

    db_pool.close()
