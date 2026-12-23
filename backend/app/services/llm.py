from pydantic import ValidationError
from openai import AsyncOpenAI, APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from app.config import settings
from app.core.logging import get_logger
from app.schemas.research import (
    ResearchBrief, EvidenceExtraction, ClaimGroupingExtraction,
    FactCheckExtraction, QualityEvaluationExtraction,
)
from app.prompts.research import RESEARCH_SYSTEM_PROMPT, build_research_prompt
from app.prompts.evidence import EVIDENCE_SYSTEM_PROMPT, build_evidence_prompt
from app.prompts.fact_check import (
    CLAIM_MATCHING_SYSTEM_PROMPT, FACT_CHECK_SYSTEM_PROMPT,
    build_claim_matching_prompt, build_fact_check_prompt,
)
from app.prompts.quality import (
    QUALITY_EVALUATION_SYSTEM_PROMPT, build_quality_evaluation_prompt,
)

logger = get_logger(__name__)

EVIDENCE_MAX_OUTPUT_TOKENS = 4000
CLAIM_MATCHING_MAX_OUTPUT_TOKENS = 3000
FACT_CHECK_MAX_OUTPUT_TOKENS = 5000
QUALITY_MAX_OUTPUT_TOKENS = 2000


class LLMError(Exception):
    """Base exception for LLM-related errors."""

class LLMConfigurationError(LLMError): pass
class LLMTimeoutError(LLMError): pass
class LLMRateLimitError(LLMError): pass
class LLMConnectionError(LLMError): pass
class LLMProviderError(LLMError): pass
class LLMRefusalError(LLMError): pass
class LLMIncompleteError(LLMError): pass


class OpenAIService:
    def __init__(self):
        if not settings.OPENAI_API_KEY:
            raise LLMConfigurationError("OPENAI_API_KEY is not configured.")
        self.client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY,
            timeout=settings.OPENAI_TIMEOUT,
            max_retries=2,
        )
        self.model = settings.OPENAI_MODEL

    @staticmethod
    def _usage(response):
        usage = getattr(response, "usage", None)
        input_tokens = (getattr(usage, "input_tokens", 0) or 0) if usage else 0
        output_tokens = (getattr(usage, "output_tokens", 0) or 0) if usage else 0
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }

    @staticmethod
    def _validate_response(response, operation):
        status = getattr(response, "status", "completed")
        if status == "incomplete":
            raise LLMIncompleteError(f"{operation} returned an incomplete response.")
        if status != "completed":
            raise LLMProviderError(f"{operation} did not complete successfully.")
        if response.output_parsed is None:
            raise LLMRefusalError(f"{operation} returned no structured output.")

    async def _parse(self, *, instructions, prompt, schema, max_output_tokens, operation):
        try:
            response = await self.client.responses.parse(
                model=getattr(self, "model", None) or settings.OPENAI_MODEL,
                instructions=instructions,
                input=prompt,
                text_format=schema,
                max_output_tokens=max_output_tokens,
                temperature=settings.OPENAI_TEMPERATURE,
            )
            self._validate_response(response, operation)
            return {"extraction": response.output_parsed, **self._usage(response)}
        except APITimeoutError as exc:
            logger.warning("%s timed out.", operation)
            raise LLMTimeoutError(f"{operation} timed out.") from exc
        except RateLimitError as exc:
            logger.warning("%s hit the provider rate limit.", operation)
            raise LLMRateLimitError("The LLM provider rate limit was reached.") from exc
        except APIConnectionError as exc:
            logger.warning("%s could not connect to the provider.", operation)
            raise LLMConnectionError("Could not connect to the LLM provider.") from exc
        except APIStatusError as exc:
            logger.exception("%s returned an API status error.", operation)
            raise LLMProviderError(f"{operation} returned an API error.") from exc
        except ValidationError as exc:
            logger.exception("%s returned malformed structured output.", operation)
            raise LLMIncompleteError(f"{operation} returned malformed structured output.") from exc
        except LLMError:
            raise
        except Exception as exc:
            logger.exception("%s failed.", operation)
            raise LLMProviderError(f"{operation} failed.") from exc

    async def generate_research_brief(self, query: str, depth: int) -> dict:
        result = await self._parse(
            instructions=RESEARCH_SYSTEM_PROMPT,
            prompt=build_research_prompt(query=query, depth=depth),
            schema=ResearchBrief,
            max_output_tokens=settings.OPENAI_MAX_OUTPUT_TOKENS,
            operation="Research brief generation",
        )
        return {"brief": result.pop("extraction"), **result}

    async def extract_evidence(self, title: str, url: str, content: str) -> dict:
        # Keep the prompt bounded; the complete source remains stored in PostgreSQL.
        bounded_content = (content or "")[:25000]
        result = await self._parse(
            instructions=EVIDENCE_SYSTEM_PROMPT,
            prompt=build_evidence_prompt(title=title, url=url, content=bounded_content),
            schema=EvidenceExtraction,
            max_output_tokens=EVIDENCE_MAX_OUTPUT_TOKENS,
            operation=f"Evidence extraction for {url}",
        )
        return {"extraction": result.pop("extraction"), **result}

    async def group_claims(self, claims: list[dict]) -> dict:
        result = await self._parse(
            instructions=CLAIM_MATCHING_SYSTEM_PROMPT,
            prompt=build_claim_matching_prompt(claims=claims),
            schema=ClaimGroupingExtraction,
            max_output_tokens=CLAIM_MATCHING_MAX_OUTPUT_TOKENS,
            operation="Cross-source claim matching",
        )
        return {"extraction": result.pop("extraction"), **result}

    async def check_facts(self, groups: list[dict]) -> dict:
        result = await self._parse(
            instructions=FACT_CHECK_SYSTEM_PROMPT,
            prompt=build_fact_check_prompt(groups=groups),
            schema=FactCheckExtraction,
            max_output_tokens=FACT_CHECK_MAX_OUTPUT_TOKENS,
            operation="Fact checking",
        )
        return {"extraction": result.pop("extraction"), **result}

    async def evaluate_research_quality(
        self, query: str, research_brief: dict, sources: list[dict],
        claims: list[dict], fact_checks: list[dict],
    ) -> dict:
        result = await self._parse(
            instructions=QUALITY_EVALUATION_SYSTEM_PROMPT,
            prompt=build_quality_evaluation_prompt(
                query=query, research_brief=research_brief, sources=sources,
                claims=claims, fact_checks=fact_checks,
            ),
            schema=QualityEvaluationExtraction,
            max_output_tokens=QUALITY_MAX_OUTPUT_TOKENS,
            operation="Research quality evaluation",
        )
        return {"extraction": result.pop("extraction"), **result}

    async def close(self):
        await self.client.close()
