from pydantic import ValidationError

from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

from app.config import settings
from app.core.logging import get_logger
from app.schemas.research import ResearchBrief
from app.prompts.research import (
    RESEARCH_SYSTEM_PROMPT,
    build_research_prompt,
)

from app.schemas.research import EvidenceExtraction
from app.prompts.evidence import (
    EVIDENCE_SYSTEM_PROMPT,
    build_evidence_prompt,
)

from app.schemas.research import (
    ClaimGroupingExtraction,
    FactCheckExtraction,
)

from app.prompts.fact_check import (
    CLAIM_MATCHING_SYSTEM_PROMPT,
    FACT_CHECK_SYSTEM_PROMPT,
    build_claim_matching_prompt,
    build_fact_check_prompt,
)

from app.prompts.quality import (
    QUALITY_EVALUATION_SYSTEM_PROMPT,
    build_quality_evaluation_prompt,
)

from app.schemas.research import QualityEvaluationExtraction

logger = get_logger(__name__)

class LLMError(Exception):
    """Base exception for LLM-related errors."""


class LLMConfigurationError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMConnectionError(LLMError):
    pass


class LLMProviderError(LLMError):
    pass


class LLMRefusalError(LLMError):
    pass


class LLMIncompleteError(LLMError):
    pass


class OpenAIService:

    def __init__(self):

        if not settings.OPENAI_API_KEY:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not configured."
            )

        self.client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY,
            timeout=settings.OPENAI_TIMEOUT,
            max_retries=2,
        )

        self.model = settings.OPENAI_MODEL

    async def generate_research_brief(
        self,
        query: str,
        depth: int
    ) -> dict:

        prompt = build_research_prompt(
            query=query,
            depth=depth
        )

        try:

            response = await self.client.responses.parse(
                model=self.model,
                instructions=RESEARCH_SYSTEM_PROMPT,
                input=prompt,
                text_format=ResearchBrief,
                max_output_tokens=settings.OPENAI_MAX_OUTPUT_TOKENS,
                temperature=settings.OPENAI_TEMPERATURE,
            )

        except APITimeoutError as exc:

            raise LLMTimeoutError(
                "The LLM request timed out."
            ) from exc

        except RateLimitError as exc:

            raise LLMRateLimitError(
                "The LLM provider rate limit was reached."
            ) from exc

        except APIConnectionError as exc:

            raise LLMConnectionError(
                "Could not connect to the LLM provider."
            ) from exc

        except APIStatusError as exc:

            raise LLMProviderError(
                "The LLM provider returned an API error."
            ) from exc

        if response.status == "incomplete":

            raise LLMIncompleteError(
                "The model response was incomplete."
            )

        if response.status != "completed":

            raise LLMProviderError(
                "The model did not complete the request."
            )

        brief = response.output_parsed

        if brief is None:

            raise LLMRefusalError(
                "The model did not return a usable structured response."
            )

        usage = response.usage

        return {
            "brief": brief,
            "input_tokens": (
                usage.input_tokens if usage else None
            ),
            "output_tokens": (
                usage.output_tokens if usage else None
            ),
            "total_tokens": (
                usage.total_tokens if usage else None
            ),
        }

    async def close(self):
        await self.client.close()


    async def extract_evidence(
        self,
        title: str,
        url: str,
        content: str,
    ) -> dict:

        prompt = build_evidence_prompt(
            title=title,
            url=url,
            content=content,
        )

        try:

            response = await self.client.responses.parse(
                model=settings.OPENAI_MODEL,
                instructions=EVIDENCE_SYSTEM_PROMPT,
                input=prompt,
                text_format=EvidenceExtraction,
                max_output_tokens=max(
                    settings.OPENAI_MAX_OUTPUT_TOKENS,
                    16384,
                ),
                temperature=settings.OPENAI_TEMPERATURE,
            )

            extraction = response.output_parsed

            if extraction is None:
                raise LLMIncompleteError(
                    "The model did not return structured evidence."
                )

            usage = response.usage

            return {
                "extraction": extraction,
                "input_tokens": usage.input_tokens if usage else 0,
                "output_tokens": usage.output_tokens if usage else 0,
                "total_tokens": (
                    usage.total_tokens if usage else 0
                ),
            }

        except APITimeoutError as exc:

            logger.warning(
                "Evidence extraction timed out (%s) for url=%s.",
                type(exc).__name__,
                url,
            )

            raise LLMTimeoutError(
                "Evidence extraction timed out."
            ) from exc

        except RateLimitError as exc:

            logger.warning(
                "Evidence extraction hit rate limit (%s) for url=%s.",
                type(exc).__name__,
                url,
            )

            raise LLMRateLimitError(
                "The LLM provider rate limit was reached."
            ) from exc

        except APIConnectionError as exc:

            logger.warning(
                "Evidence extraction connection failed (%s) for url=%s.",
                type(exc).__name__,
                url,
            )

            raise LLMConnectionError(
                "Could not connect to the LLM provider."
            ) from exc

        except ValidationError as exc:

            logger.exception(
                "Evidence extraction returned malformed structured output (%s) for url=%s.",
                type(exc).__name__,
                url,
            )

            raise LLMIncompleteError(
                "The model returned malformed structured evidence."
            ) from exc

        except LLMError:
            raise

        except Exception as exc:

            logger.exception(
                "Evidence extraction failed (%s) for url=%s.",
                type(exc).__name__,
                url,
            )

            raise LLMProviderError(
                "Evidence extraction failed."
            ) from exc

        async def close(self):
            await self.client.close()


    async def group_claims(
    self,
    claims: list[dict],
    )  -> dict:

        prompt = build_claim_matching_prompt(
            claims=claims,
        )

        try:

            response = await self.client.responses.parse(
                model=settings.OPENAI_MODEL,
                instructions=CLAIM_MATCHING_SYSTEM_PROMPT,
                input=prompt,
                text_format=ClaimGroupingExtraction,
                max_output_tokens=max(
                    settings.OPENAI_MAX_OUTPUT_TOKENS,
                    16384,
                ),
                temperature=settings.OPENAI_TEMPERATURE,
            )

            extraction = response.output_parsed

            if extraction is None:

                raise LLMIncompleteError(
                    "The model did not return claim groups."
                )

            usage = response.usage

            return {
                "extraction": extraction,
                "input_tokens": usage.input_tokens if usage else 0,
                "output_tokens": usage.output_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
            }

        except APITimeoutError as exc:

            logger.warning(
                "Cross-source claim matching timed out (%s).",
                type(exc).__name__,
            )

            raise LLMTimeoutError(
                "Cross-source claim matching timed out."
            ) from exc

        except LLMError:
            raise

        except Exception as exc:

            logger.exception(
                "Cross-source claim matching failed (%s).",
                type(exc).__name__,
            )

            raise LLMProviderError(
                "Cross-source claim matching failed."
            ) from exc

        async def close(self):
            await self.client.close()


    async def check_facts(
    self,
    groups: list[dict],
    ) -> dict:

        prompt = build_fact_check_prompt(
            groups=groups,
        )

        try:

            response = await self.client.responses.parse(
                model=settings.OPENAI_MODEL,
                instructions=FACT_CHECK_SYSTEM_PROMPT,
                input=prompt,
                text_format=FactCheckExtraction,
                max_output_tokens=max(
                    settings.OPENAI_MAX_OUTPUT_TOKENS,
                    16384,
                ),
                temperature=settings.OPENAI_TEMPERATURE,
            )

            extraction = response.output_parsed

            if extraction is None:

                raise LLMIncompleteError(
                    "The model did not return fact-check results."
                )

            usage = response.usage

            return {
                "extraction": extraction,
                "input_tokens": usage.input_tokens if usage else 0,
                "output_tokens": usage.output_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
            }

        except APITimeoutError as exc:

            logger.warning(
                "Fact checking timed out (%s).",
                type(exc).__name__,
            )

            raise LLMTimeoutError(
                "Fact checking timed out."
            ) from exc

        except LLMError:
            raise

        except Exception as exc:

            logger.exception(
                "Fact checking failed (%s).",
                type(exc).__name__,
            )

            raise LLMProviderError(
                "Fact checking failed."
            ) from exc

        async def close(self):
            await self.client.close()

    async def evaluate_research_quality(
    self,
    query: str,
    research_brief: dict,
    sources: list[dict],
    claims: list[dict],
    fact_checks: list[dict],
    ) -> dict:

        prompt = build_quality_evaluation_prompt(
            query=query,
            research_brief=research_brief,
            sources=sources,
            claims=claims,
            fact_checks=fact_checks,
        )

        try:
            response = await self.client.responses.parse(
                model=settings.OPENAI_MODEL,
                instructions=QUALITY_EVALUATION_SYSTEM_PROMPT,
                input=prompt,
                text_format=QualityEvaluationExtraction,
                max_output_tokens=settings.OPENAI_MAX_OUTPUT_TOKENS,
                temperature=settings.OPENAI_TEMPERATURE,
            )

            extraction = response.output_parsed

            if extraction is None:
                raise LLMIncompleteError(
                    "The model did not return a quality evaluation."
                )

            usage = response.usage

            input_tokens = usage.input_tokens if usage else 0
            output_tokens = usage.output_tokens if usage else 0

            return {
                "extraction": extraction,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }

        except LLMError:
            raise

        except Exception as exc:
            raise LLMProviderError(
                "Research quality evaluation failed."
            ) from exc

        async def close(self):
            await self.client.close()