from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

from app.config import settings
from app.schemas.research import ResearchBrief
from app.prompts.research import (
    RESEARCH_SYSTEM_PROMPT,
    build_research_prompt,
)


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
    ) -> tuple[ResearchBrief, dict]:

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

        token_usage = {
            "input_tokens": (
                usage.input_tokens if usage else None
            ),
            "output_tokens": (
                usage.output_tokens if usage else None
            ),
            "total_tokens": (
                usage.total_tokens if usage else None
            )
        }

        return brief, token_usage

    async def close(self):

        await self.client.close()
