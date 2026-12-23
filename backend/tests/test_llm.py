from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

from app.config import settings
from app.schemas.research import (
    ClaimGroupItem,
    ClaimGroupingExtraction,
    EvidenceExtraction,
    ExtractedClaim,
    FactCheckExtraction,
    FactCheckItem,
    QualityEvaluationExtraction,
    ResearchBrief,
)
from app.services.llm import (
    CLAIM_MATCHING_MAX_OUTPUT_TOKENS,
    EVIDENCE_MAX_OUTPUT_TOKENS,
    FACT_CHECK_MAX_OUTPUT_TOKENS,
    LLMConfigurationError,
    LLMConnectionError,
    LLMIncompleteError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMTimeoutError,
    OpenAIService,
    QUALITY_MAX_OUTPUT_TOKENS,
)


def make_mock_service(parse_mock: AsyncMock) -> OpenAIService:
    service = OpenAIService.__new__(OpenAIService)
    service.model = "gpt-4.1-mini"
    service.client = SimpleNamespace(
        responses=SimpleNamespace(parse=parse_mock),
        close=AsyncMock(),
    )
    return service


def test_openai_service_requires_api_key(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")
    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        OpenAIService()


@pytest.mark.asyncio
async def test_openai_service_init_and_close(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-test-key")
    service = OpenAIService()
    assert service.model == settings.OPENAI_MODEL
    await service.close()


@pytest.mark.asyncio
async def test_generate_research_brief_parses_response_and_usage():
    brief = ResearchBrief(
        title="Autonomous AI Agents",
        executive_summary="Assessment of autonomous AI engineering systems.",
        research_objectives=["Evaluate reliability"],
        key_questions=["How accurate are current benchmarks?"],
        scope_inclusions=["Coding agents"],
        scope_exclusions=["Robotics"],
        suggested_search_queries=["autonomous coding agents benchmark"],
    )
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            status="completed",
            output_parsed=brief,
            usage=SimpleNamespace(input_tokens=210, output_tokens=140),
        )
    )
    service = make_mock_service(parse_mock)

    result = await service.generate_research_brief(
        query="How reliable are autonomous AI coding agents?",
        depth=2,
    )

    assert result == {
        "brief": brief,
        "input_tokens": 210,
        "output_tokens": 140,
        "total_tokens": 350,
    }
    kwargs = parse_mock.await_args.kwargs
    assert kwargs["text_format"] is ResearchBrief
    assert kwargs["max_output_tokens"] == settings.OPENAI_MAX_OUTPUT_TOKENS


@pytest.mark.asyncio
async def test_extract_evidence_parses_response_and_handles_missing_usage():
    extraction = EvidenceExtraction(
        claims=[
            ExtractedClaim(
                claim="AI tools reduced pull request review latency by 30%.",
                category="statistic",
                evidence_quote="reduced pull request review latency by 30%",
                evidence_type="statistic",
                confidence=0.92,
                importance=4,
            )
        ]
    )
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            status="completed",
            output_parsed=extraction,
            usage=None,
        )
    )
    service = make_mock_service(parse_mock)

    result = await service.extract_evidence(
        title="PR Study",
        url="https://example.com/pr-study",
        content="Teams reduced pull request review latency by 30%.",
    )

    assert result == {
        "extraction": extraction,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    assert parse_mock.await_args.kwargs["text_format"] is EvidenceExtraction
    assert parse_mock.await_args.kwargs["max_output_tokens"] == EVIDENCE_MAX_OUTPUT_TOKENS


@pytest.mark.asyncio
async def test_group_claims_parses_structured_output():
    c1, c2 = uuid4(), uuid4()
    s1, s2 = uuid4(), uuid4()
    extraction = ClaimGroupingExtraction(
        groups=[
            ClaimGroupItem(
                canonical_claim="Global AI market size reached $184B in 2024.",
                claim_ids=[c1, c2],
            )
        ]
    )
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            status="completed",
            output_parsed=extraction,
            usage=SimpleNamespace(input_tokens=150, output_tokens=60),
        )
    )
    service = make_mock_service(parse_mock)

    result = await service.group_claims(
        [
            {
                "claim_id": str(c1),
                "claim": "Global AI market reached $184B in 2024.",
                "category": "statistic",
                "source_id": str(s1),
            },
            {
                "id": str(c2),
                "claim": "AI market size was $184 billion in 2024.",
                "category": "statistic",
                "source_id": str(s2),
            },
        ]
    )

    assert result["extraction"] == extraction
    assert result["total_tokens"] == 210
    assert parse_mock.await_args.kwargs["text_format"] is ClaimGroupingExtraction
    assert (
        parse_mock.await_args.kwargs["max_output_tokens"]
        == CLAIM_MATCHING_MAX_OUTPUT_TOKENS
    )


@pytest.mark.asyncio
async def test_check_facts_parses_structured_output():
    group_id = uuid4()
    s1, s2 = uuid4(), uuid4()
    extraction = FactCheckExtraction(
        checks=[
            FactCheckItem(
                group_id=group_id,
                verdict="supported",
                explanation="Corroborated by two independent market reports.",
                confidence=0.9,
                supporting_source_ids=[s1, s2],
                contradicting_source_ids=[],
                missing_information=[],
            )
        ]
    )
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            status="completed",
            output_parsed=extraction,
            usage=SimpleNamespace(input_tokens=300, output_tokens=90),
        )
    )
    service = make_mock_service(parse_mock)

    result = await service.check_facts(
        [
            {
                "group_id": str(group_id),
                "canonical_claim": "Global AI market size reached $184B in 2024.",
                "claims": [
                    {
                        "claim_id": str(uuid4()),
                        "claim": "Global AI market reached $184B in 2024.",
                        "category": "statistic",
                        "source_id": str(s1),
                        "source_title": "Report A",
                        "source_url": "https://example.com/a",
                        "evidence": [{"quote": "$184B in 2024", "evidence_type": "statistic"}],
                    }
                ],
            }
        ]
    )

    assert result["extraction"] == extraction
    assert result["total_tokens"] == 390
    assert parse_mock.await_args.kwargs["text_format"] is FactCheckExtraction
    assert (
        parse_mock.await_args.kwargs["max_output_tokens"]
        == FACT_CHECK_MAX_OUTPUT_TOKENS
    )


@pytest.mark.asyncio
async def test_evaluate_research_quality_parses_structured_output():
    extraction = QualityEvaluationExtraction(
        overall_score=82,
        source_coverage_score=85,
        evidence_sufficiency_score=80,
        question_coverage_score=82,
        unresolved_contradictions=0,
        decision="ready_for_report",
        summary="The collected evidence answers all primary research questions.",
        unanswered_questions=[],
        research_gaps=[],
        recommended_queries=[],
    )
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            status="completed",
            output_parsed=extraction,
            usage=SimpleNamespace(input_tokens=500, output_tokens=110),
        )
    )
    service = make_mock_service(parse_mock)

    result = await service.evaluate_research_quality(
        query="AI market size 2024",
        research_brief={"title": "AI Market"},
        sources=[],
        claims=[],
        fact_checks=[],
    )

    assert result["extraction"] == extraction
    assert result["total_tokens"] == 610
    assert parse_mock.await_args.kwargs["text_format"] is QualityEvaluationExtraction
    assert (
        parse_mock.await_args.kwargs["max_output_tokens"]
        == QUALITY_MAX_OUTPUT_TOKENS
    )


@pytest.mark.asyncio
async def test_llm_error_mapping_and_incomplete_responses():
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")

    # 1. Timeout
    service = make_mock_service(
        AsyncMock(side_effect=APITimeoutError(request=request))
    )
    with pytest.raises(LLMTimeoutError, match="Fact checking timed out."):
        await service.check_facts([])

    # 2. Rate limit
    rate_resp = httpx.Response(429, request=request)
    service = make_mock_service(
        AsyncMock(
            side_effect=RateLimitError(
                "Rate limited", response=rate_resp, body=None
            )
        )
    )
    with pytest.raises(LLMRateLimitError):
        await service.generate_research_brief("Quantum computing trends", 2)

    # 3. Connection error
    service = make_mock_service(
        AsyncMock(side_effect=APIConnectionError(request=request))
    )
    with pytest.raises(LLMConnectionError):
        await service.evaluate_research_quality("Query", {}, [], [], [])

    # 4. API status error (e.g., 500)
    status_resp = httpx.Response(500, request=request)
    service = make_mock_service(
        AsyncMock(
            side_effect=APIStatusError(
                "Internal server error", response=status_resp, body=None
            )
        )
    )
    with pytest.raises(
        LLMProviderError,
        match="Research brief generation returned an API error.",
    ):
        await service.generate_research_brief("Quantum computing trends", 2)

    # 5. Incomplete response status
    service = make_mock_service(
        AsyncMock(
            return_value=SimpleNamespace(
                status="incomplete",
                output_parsed=None,
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )
        )
    )
    with pytest.raises(
        LLMIncompleteError,
        match="Fact checking returned an incomplete response.",
    ):
        await service.check_facts([])

    # 6. Non-completed response status
    service = make_mock_service(
        AsyncMock(
            return_value=SimpleNamespace(
                status="failed",
                output_parsed=None,
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )
        )
    )
    with pytest.raises(
        LLMProviderError,
        match="Fact checking did not complete successfully.",
    ):
        await service.check_facts([])

    # 7. Refusal / missing output_parsed
    service = make_mock_service(
        AsyncMock(
            return_value=SimpleNamespace(
                status="completed",
                output_parsed=None,
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )
        )
    )
    with pytest.raises(
        LLMRefusalError,
        match="Research brief generation returned no structured output.",
    ):
        await service.generate_research_brief("Quantum computing trends", 2)

    # 8. Pydantic ValidationError during parse
    def raise_validation_error(**kwargs):
        ResearchBrief.model_validate_json('{"title":')

    service = make_mock_service(AsyncMock(side_effect=raise_validation_error))
    with pytest.raises(
        LLMIncompleteError,
        match="Research brief generation returned malformed structured output.",
    ):
        await service.generate_research_brief("Quantum computing trends", 2)
