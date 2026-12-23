import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIConnectionError, RateLimitError

from app.schemas.research import EvidenceExtraction, ExtractedClaim
from app.services.evidence import (
    EvidenceAnalystService,
    normalize_evidence_text,
    validate_evidence_quote,
)
from app.services.llm import (
    EVIDENCE_MAX_OUTPUT_TOKENS,
    LLMConnectionError,
    LLMIncompleteError,
    LLMProviderError,
    LLMRateLimitError,
    OpenAIService,
)


def test_normalize_evidence_text():
    result = normalize_evidence_text("Research   AI\nis useful.")
    assert result == "research ai is useful."


def test_validate_evidence_quote():
    content = "The global AI market reached $184 billion in 2024."
    quote = "The global AI market reached $184 billion in 2024."
    assert validate_evidence_quote(content, quote)


def test_reject_invalid_evidence_quote():
    content = "The AI market grew significantly."
    quote = "The AI market grew by 40%."
    assert not validate_evidence_quote(content, quote)
    assert not validate_evidence_quote(content, "   ")


def test_validate_quote_ignores_whitespace_and_case():
    content = "Research AI\nhelps developers."
    quote = "research ai helps developers."
    assert validate_evidence_quote(content, quote)


@pytest.mark.asyncio
async def test_analyze_source():
    extracted_claim = ExtractedClaim(
        claim="Research AI helps developers build reliable systems.",
        category="fact",
        evidence_quote="Research AI helps developers.",
        evidence_type="direct_quote",
        confidence=0.95,
        importance=4,
    )
    llm_service = SimpleNamespace(
        extract_evidence=AsyncMock(
            return_value={
                "extraction": EvidenceExtraction(claims=[extracted_claim]),
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        )
    )

    service = EvidenceAnalystService(llm_service)
    source = {
        "id": "source-1",
        "title": "Research AI",
        "url": "https://example.com",
        "content": "Research AI helps developers.",
        "extraction_status": "success",
    }

    result = await service.analyze_source(source)

    assert result["source_id"] == "source-1"
    assert len(result["claims"]) == 1
    assert result["claims"][0]["claim"] == extracted_claim.claim
    assert result["input_tokens"] == 100
    assert result["output_tokens"] == 50
    assert result["total_tokens"] == 150


@pytest.mark.asyncio
async def test_analyze_source_rejects_invalid_quote():
    invalid_claim = ExtractedClaim(
        claim="The AI market grew by 40% year over year.",
        category="statistic",
        evidence_quote="The AI market grew by 40%.",
        evidence_type="statistic",
        confidence=0.95,
        importance=4,
    )
    valid_claim = ExtractedClaim(
        claim="The AI market is growing rapidly across sectors.",
        category="fact",
        evidence_quote="The AI market is growing.",
        evidence_type="direct_quote",
        confidence=0.9,
        importance=3,
    )
    llm_service = SimpleNamespace(
        extract_evidence=AsyncMock(
            return_value={
                "extraction": EvidenceExtraction(
                    claims=[invalid_claim, valid_claim]
                ),
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        )
    )

    service = EvidenceAnalystService(llm_service)
    source = {
        "id": "source-1",
        "title": "AI research",
        "url": "https://example.com",
        "content": "The AI market is growing.",
        "extraction_status": "success",
    }

    result = await service.analyze_source(source)

    assert len(result["claims"]) == 1
    assert result["claims"][0]["evidence_quote"] == "The AI market is growing."
    assert result["total_tokens"] == 150


@pytest.mark.asyncio
async def test_analyze_failed_source():
    llm_service = SimpleNamespace(extract_evidence=AsyncMock())
    service = EvidenceAnalystService(llm_service)

    source = {
        "id": "source-1",
        "title": "Failed source",
        "url": "https://example.com",
        "content": "Some content that should not be analyzed",
        "extraction_status": "failed",
    }

    result = await service.analyze_source(source)

    assert result == {
        "source_id": "source-1",
        "claims": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    llm_service.extract_evidence.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_empty_source_content():
    llm_service = SimpleNamespace(extract_evidence=AsyncMock())
    service = EvidenceAnalystService(llm_service)

    for empty_content in ("", "   \n\t  ", None):
        source = {
            "id": "source-empty",
            "title": "Empty source",
            "url": "https://example.com/empty",
            "content": empty_content,
            "extraction_status": "success",
        }
        result = await service.analyze_source(source)
        assert result == {
            "source_id": "source-empty",
            "claims": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }

    llm_service.extract_evidence.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_multiple_sources_with_concurrency_and_tokens():
    active = 0
    max_active = 0

    async def fake_extract_evidence(title, url, content):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return {
            "extraction": EvidenceExtraction(
                claims=[
                    ExtractedClaim(
                        claim=f"Verified claim extracted from {title}.",
                        category="fact",
                        evidence_quote=content,
                        evidence_type="direct_quote",
                        confidence=0.9,
                        importance=3,
                    )
                ]
            ),
            "input_tokens": 80,
            "output_tokens": 20,
            "total_tokens": 100,
        }

    llm_service = SimpleNamespace(
        extract_evidence=AsyncMock(side_effect=fake_extract_evidence)
    )
    service = EvidenceAnalystService(llm_service)

    sources = [
        {
            "id": f"source-{i}",
            "title": f"Source Title {i}",
            "url": f"https://example.com/{i}",
            "content": f"Valid source content number {i}.",
            "extraction_status": "success",
        }
        for i in range(5)
    ] + [
        {
            "id": "source-failed",
            "title": "Failed",
            "url": "https://example.com/failed",
            "content": "Ignored",
            "extraction_status": "failed",
        },
        {
            "id": "source-empty",
            "title": "Empty",
            "url": "https://example.com/empty",
            "content": "   ",
            "extraction_status": "success",
        },
    ]

    results = await service.analyze_sources(sources)

    assert len(results) == 7
    assert max_active <= 3
    assert llm_service.extract_evidence.await_count == 5
    assert sum(len(r["claims"]) for r in results) == 5
    assert sum(r["input_tokens"] for r in results) == 400
    assert sum(r["output_tokens"] for r in results) == 100
    assert sum(r["total_tokens"] for r in results) == 500


@pytest.mark.asyncio
async def test_extract_evidence_uses_configured_output_tokens_and_bounds_content():
    service = OpenAIService.__new__(OpenAIService)
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            status="completed",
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

    long_content = "A" * 30000
    result = await service.extract_evidence(
        title="Long Report",
        url="https://example.com/long-report",
        content=long_content,
    )

    assert result["total_tokens"] == 140
    assert parse_mock.await_args.kwargs["max_output_tokens"] == EVIDENCE_MAX_OUTPUT_TOKENS
    assert "A" * 25000 in parse_mock.await_args.kwargs["input"]
    assert "A" * 25001 not in parse_mock.await_args.kwargs["input"]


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
        match="Evidence extraction for https://example.com/truncated returned malformed structured output.",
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
    with pytest.raises(
        LLMProviderError,
        match="Evidence extraction for https://example.com/unexpected failed.",
    ):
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
                "Evidence extraction returned malformed structured output."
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
