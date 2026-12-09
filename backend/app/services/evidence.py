import asyncio

from app.services.llm import OpenAIService


def normalize_evidence_text(text: str) -> str:

    return " ".join(text.split()).casefold()


def validate_evidence_quote(
    content: str,
    quote: str,
) -> bool:

    normalized_content = normalize_evidence_text(
        content
    )

    normalized_quote = normalize_evidence_text(
        quote
    )

    if not normalized_quote:
        return False

    return normalized_quote in normalized_content


class EvidenceAnalystService:

    def __init__(
        self,
        llm_service: OpenAIService,
    ):

        self.llm_service = llm_service

    async def analyze_source(
        self,
        source: dict,
    ) -> dict:

        if source["extraction_status"] != "success":

            return {
                "source_id": source["id"],
                "claims": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }

        content = source.get("content") or ""

        if not content.strip():

            return {
                "source_id": source["id"],
                "claims": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }

        result = await self.llm_service.extract_evidence(
            title=source["title"],
            url=source["url"],
            content=content,
        )

        extraction = result["extraction"]

        validated_claims = []

        for claim in extraction.claims:

            if not validate_evidence_quote(
                content,
                claim.evidence_quote,
            ):
                continue

            validated_claims.append(
                claim.model_dump()
            )

        return {
            "source_id": source["id"],
            "claims": validated_claims,
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
        }

    async def analyze_sources(
        self,
        sources: list[dict],
    ) -> list[dict]:

        semaphore = asyncio.Semaphore(5)

        async def analyze_with_limit(source):

            async with semaphore:

                return await self.analyze_source(
                    source
                )

        results = await asyncio.gather(
            *[
                analyze_with_limit(source)
                for source in sources
            ]
        )

        return results