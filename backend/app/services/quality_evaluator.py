from app.services.llm import LLMError


class ResearchQualityEvaluatorService:

    def __init__(self, llm_service):
        self.llm_service = llm_service

    async def evaluate(
        self,
        job: dict,
        sources: list[dict],
        claims: list[dict],
        fact_checks: list[dict],
    ) -> dict:

        research_brief = job.get("research_plan") or {}

        if not isinstance(research_brief, dict):
            research_brief = {}

        prepared_sources = []

        for source in sources:
            prepared_sources.append({
                "id": str(source.get("id")),
                "title": source.get("title"),
                "url": source.get("url"),
                "extraction_status": source.get("extraction_status"),
                "word_count": source.get("word_count", 0),
                "score": source.get("score"),
            })

        prepared_claims = []

        for claim in claims:
            prepared_claims.append({
                "id": str(claim.get("id")),
                "claim": claim.get("claim"),
                "category": claim.get("category"),
                "confidence": claim.get("confidence"),
                "importance": claim.get("importance"),
                "source_title": claim.get("source_title"),
                "source_url": claim.get("source_url"),
                "evidence": claim.get("evidence", []),
            })

        prepared_fact_checks = []

        for check in fact_checks:
            prepared_fact_checks.append({
                "group_id": str(check.get("group_id")),
                "canonical_claim": check.get("canonical_claim"),
                "verdict": check.get("verdict"),
                "explanation": check.get("explanation"),
                "confidence": check.get("confidence"),
                "supporting_source_ids": check.get(
                    "supporting_source_ids", []
                ),
                "contradicting_source_ids": check.get(
                    "contradicting_source_ids", []
                ),
                "missing_information": check.get(
                    "missing_information", []
                ),
            })

        result = await self.llm_service.evaluate_research_quality(
            query=job["query"],
            research_brief=research_brief,
            sources=prepared_sources,
            claims=prepared_claims,
            fact_checks=prepared_fact_checks,
        )

        extraction = result["extraction"]

        return {
            "extraction": extraction,
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
        }