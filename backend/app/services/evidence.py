import asyncio
from app.services.llm import OpenAIService

def normalize_evidence_text(text: str) -> str:
    return " ".join((text or "").split()).casefold()

def validate_evidence_quote(content: str, quote: str) -> bool:
    normalized_content = normalize_evidence_text(content)
    normalized_quote = normalize_evidence_text(quote)
    return bool(normalized_quote) and normalized_quote in normalized_content

class EvidenceAnalystService:
    def __init__(self, llm_service: OpenAIService):
        self.llm_service = llm_service

    async def analyze_source(self, source: dict) -> dict:
        if source.get("extraction_status") != "success":
            return {"source_id": source["id"], "claims": [],
                    "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        content = source.get("content") or ""
        if not content.strip():
            return {"source_id": source["id"], "claims": [],
                    "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        result = await self.llm_service.extract_evidence(
            title=source.get("title") or "", url=source["url"], content=content
        )
        claims = [
            claim.model_dump()
            for claim in result["extraction"].claims
            if validate_evidence_quote(content, claim.evidence_quote)
        ]
        return {
            "source_id": source["id"], "claims": claims,
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
        }

    async def analyze_sources(self, sources: list[dict]) -> list[dict]:
        semaphore = asyncio.Semaphore(3)
        async def limited(source):
            async with semaphore:
                return await self.analyze_source(source)
        return await asyncio.gather(*(limited(source) for source in sources))
