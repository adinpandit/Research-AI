from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIConnectionError, RateLimitError

from app.schemas.research import EvidenceExtraction
from app.services.evidence import (
    EvidenceAnalystService,
    normalize_evidence_text,
    validate_evidence_quote,
)
from app.services.llm import (
    LLMConnectionError,
    LLMIncompleteError,
    LLMProviderError,
    LLMRateLimitError,
    OpenAIService,
)


def test_normalize_evidence_text():

    result = normalize_evidence_text(
        "Research   AI\nis useful."
    )

    assert result == "research ai is useful."


def test_validate_evidence_quote():

    content = (
        "The global AI market reached "
        "$184 billion in 2024."
    )

    quote = (
        "The global AI market reached "
        "$184 billion in 2024."
    )

    assert validate_evidence_quote(
        content,
        quote,
    )


def test_reject_invalid_evidence_quote():

    content = "The AI market grew significantly."

    quote = "The AI market grew by 40%."

    assert not validate_evidence_quote(
        content,
        quote,
    )


def test_validate_quote_ignores_whitespace_and_case():

    content = "Research AI\nhelps developers."

    quote = "research ai helps developers."

    assert validate_evidence_quote(
        content,
        quote,
    )


@pytest.mark.asyncio
async def test_analyze_source():

    llm_service = SimpleNamespace(
        extract_evidence=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    claims=[
                        SimpleNamespace(
                            claim="Research AI helps developers.",
                            category="fact",
                            evidence_quote=(
                                "Research AI helps developers."
                            ),
                            evidence_type="direct_quote",
                            confidence=0.95,
                            importance=4,
                            model_dump=lambda: {
                                "claim": "Research AI helps developers.",
                                "category": "fact",
                                "evidence_quote": (
                                    "Research AI helps developers."
                                ),
                                "evidence_type": "direct_quote",
                                "confidence": 0.95,
                                "importance": 4,
                            },
                        ),
                    ]
                ),
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        )
    )

    service = EvidenceAnalystService(
        llm_service
    )

    source = {
        "id": "source-1",
        "title": "Research AI",
        "url": "https://example.com",
        "content": "Research AI helps developers.",
        "extraction_status": "success",
    }

    result = await service.analyze_source(
        source
    )

    assert result["source_id"] == "source-1"

    assert len(result["claims"]) == 1

    assert result["total_tokens"] == 150


@pytest.mark.asyncio
async def test_analyze_source_rejects_invalid_quote():

    llm_service = SimpleNamespace(
        extract_evidence=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    claims=[
                        SimpleNamespace(
                            claim="The AI market grew by 40%.",
                            category="statistic",
                            evidence_quote="The AI market grew by 40%.",
                            evidence_type="statistic",
                            confidence=0.95,
                            importance=4,
                            model_dump=lambda: {
                                "claim": "The AI market grew by 40%.",
                                "category": "statistic",
                                "evidence_quote": (
                                    "The AI market grew by 40%."
                                ),
                                "evidence_type": "statistic",
                                "confidence": 0.95,
                                "importance": 4,
                            },
                        )
                    ]
                ),
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        )
    )

    service = EvidenceAnalystService(
        llm_service
    )

    source = {
        "id": "source-1",
        "title": "AI research",
        "url": "https://example.com",
        "content": "The AI market is growing.",
        "extraction_status": "success",
    }

    result = await service.analyze_source(
        source
    )

    assert result["claims"] == []


@pytest.mark.asyncio
async def test_analyze_failed_source():

    llm_service = SimpleNamespace(
        extract_evidence=AsyncMock()
    )

    service = EvidenceAnalystService(
        llm_service
    )

    source = {
        "id": "source-1",
        "title": "Failed source",
        "url": "https://example.com",
        "content": "",
        "extraction_status": "failed",
    }

    result = await service.analyze_source(
        source
    )

    assert result["claims"] == []

    llm_service.extract_evidence.assert_not_called()


@pytest.mark.asyncio
async def test_extract_evidence_uses_extended_output_tokens():

    service = OpenAIService.__new__(OpenAIService)
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            output_parsed=EvidenceExtraction(claims=[]),
            usage=SimpleNamespace(
                input_tokens=120,
                output_tokens=20,
                total_tokens=140,
            ),
        )
    )
    service.client = SimpleNamespace(
        responses=SimpleNamespace(parse=parse_mock)
    )

    result = await service.extract_evidence(
        title="Long Report",
        url="https://example.com/long-report",
        content="AI improves software testing accuracy.",
    )

    assert result["total_tokens"] == 140
    assert parse_mock.await_args.kwargs["max_output_tokens"] >= 16384


@pytest.mark.asyncio
async def test_extract_evidence_logs_and_raises_on_malformed_json(caplog):

    service = OpenAIService.__new__(OpenAIService)

    def raise_validation_error(*args, **kwargs):
        EvidenceExtraction.model_validate_json('{"claims":[{"claim":"truncated')

    service.client = SimpleNamespace(
        responses=SimpleNamespace(
            parse=AsyncMock(side_effect=raise_validation_error)
        )
    )

    with pytest.raises(
        LLMIncompleteError,
        match="The model returned malformed structured evidence.",
    ):
        await service.extract_evidence(
            title="Long Report",
            url="https://example.com/truncated",
            content="Some content",
        )

    assert "https://example.com/truncated" in caplog.text
    assert "ValidationError" in caplog.text


@pytest.mark.asyncio
async def test_extract_evidence_handles_rate_limit_connection_and_provider_errors(
    caplog,
):

    service = OpenAIService.__new__(OpenAIService)
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(429, request=request)

    service.client = SimpleNamespace(
        responses=SimpleNamespace(
            parse=AsyncMock(
                side_effect=RateLimitError(
                    "Rate limit exceeded",
                    response=response,
                    body=None,
                )
            )
        )
    )
    with pytest.raises(LLMRateLimitError):
        await service.extract_evidence(
            title="Report",
            url="https://example.com/rate-limited",
            content="Content",
        )

    service.client = SimpleNamespace(
        responses=SimpleNamespace(
            parse=AsyncMock(side_effect=APIConnectionError(request=request))
        )
    )
    with pytest.raises(LLMConnectionError):
        await service.extract_evidence(
            title="Report",
            url="https://example.com/conn-error",
            content="Content",
        )

    service.client = SimpleNamespace(
        responses=SimpleNamespace(
            parse=AsyncMock(side_effect=RuntimeError("unexpected parse error"))
        )
    )
    with pytest.raises(LLMProviderError, match="Evidence extraction failed."):
        await service.extract_evidence(
            title="Report",
            url="https://example.com/unexpected",
            content="Content",
        )

    assert "https://example.com/unexpected" in caplog.text
    assert "unexpected parse error" in caplog.text


@pytest.mark.asyncio
async def test_analyze_sources_propagates_llm_error():

    llm_service = SimpleNamespace(
        extract_evidence=AsyncMock(
            side_effect=LLMIncompleteError(
                "The model returned malformed structured evidence."
            )
        )
    )
    service = EvidenceAnalystService(llm_service)

    with pytest.raises(LLMIncompleteError):
        await service.analyze_sources(
            [
                {
                    "id": "source-1",
                    "title": "Report",
                    "url": "https://example.com",
                    "content": "Valid content.",
                    "extraction_status": "success",
                }
            ]
        )