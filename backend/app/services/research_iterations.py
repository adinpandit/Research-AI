from starlette.concurrency import run_in_threadpool

from app.core.logging import get_logger

from app.services.research_jobs import (
    get_research_job,
    update_research_job_iteration,
    update_research_job_status,
)

from app.services.research_sources import (
    get_research_sources,
    save_research_sources,
)

from app.services.research_claims import (
    get_research_claims,
    save_research_claims,
)

from app.services.research_fact_checks import (
    get_research_fact_checks,
    save_fact_check_results,
)

from app.services.research_quality import (
    get_quality_evaluation,
    save_quality_evaluation,
)


MAX_ADDITIONAL_ITERATIONS = 2
MAX_QUERIES_PER_ITERATION = 5
MAX_SOURCES_PER_QUERY = 3
MAX_RESULTS_PER_QUERY = 5
EXTRACT_DEPTH = "basic"

logger = get_logger(__name__)


class ResearchIterationError(Exception):
    pass


class ResearchIterationService:

    def __init__(
        self,
        db_pool,
        research_service,
        evidence_service,
        fact_checker_service,
        quality_service,
    ):
        self.db_pool = db_pool
        self.research_service = research_service
        self.evidence_service = evidence_service
        self.fact_checker_service = fact_checker_service
        self.quality_service = quality_service

    async def _db(self, function, *args, **kwargs):
        return await run_in_threadpool(
            lambda: function(*args, **kwargs)
        )

    async def run(
        self,
        job_id,
        max_additional_iterations: int = MAX_ADDITIONAL_ITERATIONS,
    ) -> dict:

        if not 0 <= max_additional_iterations <= MAX_ADDITIONAL_ITERATIONS:
            raise ValueError(
                "max_additional_iterations must be between 0 and 2."
            )

        pool = self.db_pool

        job = await self._db(get_research_job, pool, job_id)

        if not job:
            raise ResearchIterationError("Research job not found.")

        if job["status"] == "running":
            raise ResearchIterationError(
                "This research job is already running."
            )

        if job["status"] not in {"completed", "failed"}:
            raise ResearchIterationError(
                "The initial research pipeline must be completed first."
            )

        current_evaluation = await self._db(
            get_quality_evaluation,
            pool,
            job_id,
        )

        if job["status"] == "failed":
            has_completed_initial_pipeline = bool(
                current_evaluation
                and await self._db(get_research_sources, pool, job_id)
                and await self._db(get_research_claims, pool, job_id)
                and await self._db(get_research_fact_checks, pool, job_id)
            )
            if not has_completed_initial_pipeline:
                raise ResearchIterationError(
                    "The initial research pipeline must be completed first."
                )

        if not current_evaluation:
            raise ResearchIterationError(
                "Run the initial quality evaluation before starting "
                "additional research."
            )

        initial_decision = current_evaluation["decision"]
        quality_evaluations = [current_evaluation]

        total_input_tokens = 0
        total_output_tokens = 0

        current_iteration = current_evaluation["iteration"]
        iterations_completed = 0
        stopped_reason = ""

        if initial_decision == "ready_for_report":
            return self._build_result(
                job_id,
                initial_decision,
                initial_decision,
                0,
                max_additional_iterations,
                "Research is already ready for reporting.",
                quality_evaluations,
                0,
                0,
            )

        if max_additional_iterations == 0:
            return self._build_result(
                job_id,
                initial_decision,
                initial_decision,
                0,
                0,
                "No additional iterations were allowed.",
                quality_evaluations,
                0,
                0,
            )

        await self._db(
            update_research_job_status,
            pool,
            job_id,
            "running",
        )

        try:

            for _ in range(max_additional_iterations):

                current_evaluation = await self._db(
                    get_quality_evaluation,
                    pool,
                    job_id,
                )

                if current_evaluation["decision"] == "ready_for_report":
                    stopped_reason = (
                        "Research passed the quality evaluation."
                    )
                    break

                recommended_queries = (
                    current_evaluation.get("recommended_queries") or []
                )

                if not recommended_queries:
                    stopped_reason = (
                        "The evaluator did not provide additional search queries."
                    )
                    break

                next_iteration = current_iteration + 1

                new_sources = await self._collect_additional_sources(
                    job,
                    job_id,
                    recommended_queries,
                )

                if not new_sources:
                    stopped_reason = (
                        "No new sources were found for the recommended queries."
                    )
                    break

                evidence_result = await self._analyze_new_sources(
                    job_id,
                    new_sources,
                )

                total_input_tokens += evidence_result["input_tokens"]
                total_output_tokens += evidence_result["output_tokens"]

                refreshed_claims = await self._db(
                    get_research_claims,
                    pool,
                    job_id,
                )

                if not refreshed_claims:
                    stopped_reason = (
                        "No claims were available after evidence analysis."
                    )
                    break

                fact_check_result = await self._run_fact_checker(
                    job_id,
                    refreshed_claims,
                )

                total_input_tokens += fact_check_result["input_tokens"]
                total_output_tokens += fact_check_result["output_tokens"]

                refreshed_sources = await self._db(
                    get_research_sources,
                    pool,
                    job_id,
                )

                refreshed_fact_checks = await self._db(
                    get_research_fact_checks,
                    pool,
                    job_id,
                )

                quality_result = await self.quality_service.evaluate(
                    job=job,
                    sources=refreshed_sources,
                    claims=refreshed_claims,
                    fact_checks=refreshed_fact_checks,
                )

                extraction = quality_result["extraction"]

                total_input_tokens += quality_result["input_tokens"]
                total_output_tokens += quality_result["output_tokens"]

                saved_evaluation = await self._db(
                    save_quality_evaluation,
                    pool,
                    job_id,
                    next_iteration,
                    extraction.model_dump(),
                )

                await self._db(
                    update_research_job_iteration,
                    pool,
                    job_id,
                    next_iteration,
                )

                current_iteration = next_iteration
                iterations_completed += 1

                quality_evaluations.append(saved_evaluation)

                if saved_evaluation["decision"] == "ready_for_report":
                    stopped_reason = (
                        "Research passed the quality evaluation."
                    )
                    break

            else:
                stopped_reason = (
                    "Maximum additional research iterations reached."
                )

            final_evaluation = await self._db(
                get_quality_evaluation,
                pool,
                job_id,
            )

            await self._db(
                update_research_job_status,
                pool,
                job_id,
                "completed",
            )

            return self._build_result(
                job_id,
                initial_decision,
                final_evaluation["decision"],
                iterations_completed,
                max_additional_iterations,
                stopped_reason,
                quality_evaluations,
                total_input_tokens,
                total_output_tokens,
            )

        except Exception:
            try:
                await self._db(
                    update_research_job_status,
                    pool,
                    job_id,
                    "failed",
                )
            except Exception:
                logger.exception(
                    "Failed to mark research job %s as failed.",
                    job_id,
                )
            raise

    async def _collect_additional_sources(
        self,
        job: dict,
        job_id,
        queries: list[str],
    ) -> list[dict]:

        existing_sources = await self._db(
            get_research_sources,
            self.db_pool,
            job_id,
        )

        existing_urls = {
            source["url"]
            for source in existing_sources
        }

        new_sources = []

        for query in queries[:MAX_QUERIES_PER_ITERATION]:

            result = await self.research_service.extract_research_sources(
                query=query,
                depth=job.get("depth", 2),
                max_results=MAX_RESULTS_PER_QUERY,
                max_sources=MAX_SOURCES_PER_QUERY,
                extract_depth=EXTRACT_DEPTH,
            )

            unseen_sources = [
                source
                for source in result.sources
                if source.url not in existing_urls
            ]

            if not unseen_sources:
                continue

            saved_sources = await self._db(
                save_research_sources,
                self.db_pool,
                job_id,
                unseen_sources,
            )

            for source in saved_sources:

                if source["url"] in existing_urls:
                    continue

                existing_urls.add(source["url"])

                if source["extraction_status"] == "success":
                    new_sources.append(source)

        return new_sources

    async def _analyze_new_sources(
        self,
        job_id,
        sources: list[dict],
    ) -> dict:

        try:
            results = await self.evidence_service.analyze_sources(sources)
        except Exception:
            logger.exception(
                "Evidence extraction stage failed for job_id=%s (sources=%d).",
                job_id,
                len(sources),
            )
            raise

        total_input_tokens = 0
        total_output_tokens = 0

        for result in results:

            total_input_tokens += result["input_tokens"]
            total_output_tokens += result["output_tokens"]

            if not result["claims"]:
                continue

            await self._db(
                save_research_claims,
                self.db_pool,
                job_id,
                result["source_id"],
                result["claims"],
            )

        return {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
        }

    async def _run_fact_checker(
        self,
        job_id,
        claims: list[dict],
    ) -> dict:

        result = await self.fact_checker_service.check_claims(claims)

        await self._db(
            save_fact_check_results,
            self.db_pool,
            job_id,
            result["groups"],
            result["checks"],
        )

        return {
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
        }

    @staticmethod
    def _build_result(
        job_id,
        initial_decision,
        final_decision,
        iterations_completed,
        max_additional_iterations,
        stopped_reason,
        quality_evaluations,
        input_tokens,
        output_tokens,
    ) -> dict:

        return {
            "job_id": job_id,
            "initial_decision": initial_decision,
            "final_decision": final_decision,
            "iterations_completed": iterations_completed,
            "max_additional_iterations": max_additional_iterations,
            "stopped_reason": stopped_reason,
            "quality_evaluations": quality_evaluations,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }