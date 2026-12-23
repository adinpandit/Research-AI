from app.services.llm import OpenAIService

class ResearchQualityEvaluatorService:
    def __init__(self, llm_service: OpenAIService):
        self.llm_service = llm_service

    async def evaluate(
        self,
        job: dict,
        sources: list[dict],
        claims: list[dict],
        fact_checks: list[dict],
    ) -> dict:
        brief = job.get("research_plan") or {}
        if hasattr(brief, "model_dump"):
            brief = brief.model_dump()
        elif not isinstance(brief, dict):
            brief = {}

        result = await self.llm_service.evaluate_research_quality(
            query=job["query"],
            research_brief=brief,
            sources=sources,
            claims=claims,
            fact_checks=fact_checks,
        )
        return {
            "extraction": result["extraction"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
        }
