from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from app.config import settings
from app.db.connection import create_db_pool

from app.services.llm import OpenAIService
from app.services.tavily import TavilyService
from app.services.research import ResearchService
from app.services.evidence import EvidenceAnalystService
from app.services.fact_checker import FactCheckerService

from app.services.research_quality_eval import ResearchQualityEvaluatorService

from app.services.research_iterations import ResearchIterationService

@asynccontextmanager
async def lifespan(app: FastAPI):

    # --------------------------------------------------
    # 1. Initialize PostgreSQL connection pool
    # --------------------------------------------------

    db_pool = create_db_pool()

    db_pool.open(wait=False)

    app.state.db_pool = db_pool

    # --------------------------------------------------
    # 2. Initialize Redis
    # --------------------------------------------------

    redis_client = Redis.from_url(
        settings.REDIS_URL,
        decode_responses=True,
    )

    app.state.redis = redis_client

    # --------------------------------------------------
    # 3. Initialize external services
    # --------------------------------------------------

    llm_service = None
    tavily_service = None

    research_service = None
    evidence_service = None
    fact_checker_service = None
    quality_service = None
    iteration_service = None

    if settings.OPENAI_API_KEY:

        llm_service = OpenAIService()

    if settings.TAVILY_API_KEY:

        tavily_service = TavilyService()

    # --------------------------------------------------
    # 4. Initialize Research Service
    # --------------------------------------------------

    if llm_service:

        research_service = ResearchService(
            llm_service=llm_service,
            tavily_service=tavily_service,
        )

    # --------------------------------------------------
    # 5. Initialize Evidence Analyst
    # --------------------------------------------------

    if llm_service:

        evidence_service = EvidenceAnalystService(
            llm_service=llm_service,
        )

    # --------------------------------------------------
    # 6. Initialize Fact Checker
    # --------------------------------------------------

    if llm_service:

        fact_checker_service = FactCheckerService(
            llm_service=llm_service,
        )

    if llm_service:
        quality_service = ResearchQualityEvaluatorService(
            llm_service=llm_service
        )

    if (
    research_service
    and evidence_service
    and fact_checker_service
    and quality_service
    ):
        iteration_service = ResearchIterationService(
            db_pool=db_pool,
            research_service=research_service,
            evidence_service=evidence_service,
            fact_checker_service=fact_checker_service,
            quality_service=quality_service,
        )
    # --------------------------------------------------
    # 7. Store services in application state
    # --------------------------------------------------

    app.state.llm_service = llm_service

    app.state.tavily_service = tavily_service

    app.state.research_service = research_service

    app.state.evidence_service = evidence_service

    app.state.fact_checker_service = fact_checker_service

    app.state.quality_service = quality_service

    app.state.iteration_service = iteration_service
    # --------------------------------------------------
    # 8. Start application
    # --------------------------------------------------

    try:

        yield

    # --------------------------------------------------
    # 9. Cleanup resources during shutdown
    # --------------------------------------------------

    finally:

        try:

            if tavily_service:

                await tavily_service.close()

        finally:

            try:

                if llm_service:

                    await llm_service.close()

            finally:

                try:

                    await redis_client.aclose()

                finally:

                    db_pool.close()