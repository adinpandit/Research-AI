from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from app.config import settings

from app.db.connection import create_db_pool

from app.services.llm import OpenAIService
from app.services.research import ResearchService
from app.services.tavily import TavilyService


@asynccontextmanager
async def lifespan(app: FastAPI):

    db_pool = create_db_pool()
    redis_client = None

    llm_service = None
    tavily_service = None

    try:

        # PostgreSQL

        db_pool.open(wait=False)

        app.state.db_pool = db_pool

        # Redis

        redis_client = Redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
        )

        app.state.redis = redis_client

        # OpenAI

        if settings.OPENAI_API_KEY:

            llm_service = OpenAIService()

        # Tavily

        if settings.TAVILY_API_KEY:

            tavily_service = TavilyService()

        # Research service

        if llm_service:

            app.state.research_service = ResearchService(
                llm_service=llm_service,
                tavily_service=tavily_service,
            )

        else:

            app.state.research_service = None

        yield

    finally:

        if redis_client:

            await redis_client.aclose()

        if tavily_service:

            await tavily_service.close()

        if llm_service:

            await llm_service.close()

        db_pool.close()