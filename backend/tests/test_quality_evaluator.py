import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.prompts.quality import (
    QUALITY_EVALUATION_SYSTEM_PROMPT,
    build_quality_evaluation_prompt,
)
from app.schemas.research import QualityEvaluationExtraction, ResearchBrief
from app.services.llm import (
    LLMIncompleteError,
    LLMProviderError,
    OpenAIService,
    QUALITY_MAX_OUTPUT_TOKENS,
)
from app.services.research_quality_eval import ResearchQualityEvaluatorService


@pytest.mark.asyncio
async def test_quality_evaluator_returns_evaluation():
    extraction = QualityEvaluationExtraction(
        overall_score=85,
        source_coverage_score=90,
        evidence_sufficiency_score=80,
        question_coverage_score=85,
        unresolved_contradictions=1,
        decision="ready_for_report",
        summary="The research has sufficient coverage and evidence.",
        unanswered_questions=[],
        research_gaps=[],
        recommended_queries=[],
    )

    llm_service = AsyncMock()
    llm_service.evaluate_research_quality.return_value = {
        "extraction": extraction,
        "input_tokens": 1000,
        "output_tokens": 300,
        "total_tokens": 1300,
    }

    service = ResearchQualityEvaluatorService(llm_service=llm_service)

    sources = [
        {
            "id": "source-1",
            "title": "AI in Healthcare",
            "url": "https://example.com",
            "extraction_status": "success",
            "word_count": 500,
            "score": 0.9,
        }
    ]
    claims = [
        {
            "id": "claim-1",
            "claim": "AI is being used in medical imaging.",
            "category": "fact",
            "confidence": 0.9,
            "importance": 5,
            "source_id": "source-1",
            "source_title": "AI in Healthcare",
            "source_url": "https://example.com",
            "evidence": [],
        }
    ]
    fact_checks = [
        {
            "group_id": "group-1",
            "canonical_claim": "AI is being used in medical imaging.",
            "verdict": "supported",
            "explanation": "The evidence supports the claim.",
            "confidence": 0.9,
            "supporting_source_ids": ["source-1"],
            "contradicting_source_ids": [],
            "missing_information": [],
        }
    ]

    result = await service.evaluate(
        job={
            "query": "How is artificial intelligence changing healthcare?",
            "research_plan": {"key_questions": ["Imaging impact?"]},
        },
        sources=sources,
        claims=claims,
        fact_checks=fact_checks,
    )

    assert result["extraction"].overall_score == 85
    assert result["extraction"].source_coverage_score == 90
    assert result["extraction"].evidence_sufficiency_score == 80
    assert result["extraction"].question_coverage_score == 85
    assert result["extraction"].unresolved_contradictions == 1
    assert result["extraction"].decision == "ready_for_report"
    assert result["input_tokens"] == 1000
    assert result["output_tokens"] == 300
    assert result["total_tokens"] == 1300

    llm_service.evaluate_research_quality.assert_awaited_once_with(
        query="How is artificial intelligence changing healthcare?",
        research_brief={"key_questions": ["Imaging impact?"]},
        sources=sources,
        claims=claims,
        fact_checks=fact_checks,
    )


@pytest.mark.asyncio
async def test_quality_evaluator_recommends_more_research_and_serializes_brief_model():
    brief = ResearchBrief(
        title="AI in Healthcare",
        executive_summary="Overview of clinical AI adoption.",
        research_objectives=["Assess clinical outcomes"],
        key_questions=["What are the long-term effects?"],
        scope_inclusions=["Clinical trials"],
        scope_exclusions=["Consumer wearables"],
        suggested_search_queries=["clinical AI outcomes"],
    )

    extraction = QualityEvaluationExtraction(
        overall_score=45,
        source_coverage_score=40,
        evidence_sufficiency_score=50,
        question_coverage_score=35,
        unresolved_contradictions=3,
        decision="needs_more_research",
        summary="Several important research questions remain unanswered.",
        unanswered_questions=["What are the long-term effects?"],
        research_gaps=["Insufficient long-term studies."],
        recommended_queries=[
            "Long-term studies on artificial intelligence in healthcare",
            "Randomized clinical trials AI diagnostics 2024 2025",
        ],
    )

    llm_service = AsyncMock()
    llm_service.evaluate_research_quality.return_value = {
        "extraction": extraction,
        "input_tokens": 800,
        "output_tokens": 200,
        "total_tokens": 1000,
    }

    service = ResearchQualityEvaluatorService(llm_service=llm_service)

    result = await service.evaluate(
        job={
            "query": "How is artificial intelligence changing healthcare?",
            "research_plan": brief,
        },
        sources=[],
        claims=[],
        fact_checks=[],
    )

    assert result["extraction"].decision == "needs_more_research"
    assert result["extraction"].overall_score == 45
    assert result["extraction"].recommended_queries == [
        "Long-term studies on artificial intelligence in healthcare",
        "Randomized clinical trials AI diagnostics 2024 2025",
    ]
    assert (
        llm_service.evaluate_research_quality.await_args.kwargs["research_brief"]
        == brief.model_dump()
    )


def test_build_quality_evaluation_prompt_summarizes_and_ranks_context():
    prompt = build_quality_evaluation_prompt(
        query="How reliable is AI in radiology?",
        research_brief={"key_questions": ["Accuracy vs radiologists?"]},
        sources=[
            {
                "title": "Radiology Study",
                "url": "https://example.com/rad",
                "extraction_status": "success",
                "score": 0.92,
                "word_count": 1200,
            }
        ],
        claims=[
            {
                "id": "c-low",
                "claim": "Low importance claim.",
                "category": "opinion",
                "confidence": None,
                "importance": 1,
                "source_id": "s-1",
                "source_title": "Radiology Study",
                "evidence": {"quote": "Single dict quote", "evidence_type": "direct_quote"},
            },
            {
                "id": "c-high",
                "claim": "High importance claim.",
                "category": "statistic",
                "confidence": 0.95,
                "importance": 5,
                "source_id": "s-1",
                "source_title": "Radiology Study",
                "evidence": [{"quote": "94% sensitivity", "evidence_type": "statistic"}],
            },
        ],
        fact_checks=[
            {
                "canonical_claim": "Sensitivity reached 94%.",
                "verdict": "supported",
                "explanation": "Supported by two trials.",
                "confidence": 0.9,
                "supporting_source_ids": ["s-1", "s-2"],
                "contradicting_source_ids": [],
                "missing_information": [],
            },
            {
                "canonical_claim": "False positive rate decreased.",
                "verdict": "contradicted",
                "explanation": "Conflicting trial outcomes.",
                "confidence": 0.8,
                "supporting_source_ids": ["s-1"],
                "contradicting_source_ids": ["s-3"],
                "missing_information": ["Subgroup breakdown"],
            },
        ],
    )

    header, payload_json = prompt.split("\n", 1)
    assert "Evaluate this research job" in header
    payload = json.loads(payload_json)

    assert payload["original_question"] == "How reliable is AI in radiology?"
    assert payload["source_summary"]["total_sources"] == 1
    assert payload["claim_summary"]["claims"][0]["id"] == "c-high"
    assert payload["claim_summary"]["claims"][1]["evidence"][0]["quote"] == "Single dict quote"
    assert payload["fact_check_summary"]["verdict_counts"] == {
        "supported": 1,
        "contradicted": 1,
        "insufficient_evidence": 0,
    }


@pytest.mark.asyncio
async def test_quality_evaluator_integrates_with_openai_service():
    extraction = QualityEvaluationExtraction(
        overall_score=78,
        source_coverage_score=80,
        evidence_sufficiency_score=75,
        question_coverage_score=80,
        unresolved_contradictions=0,
        decision="ready_for_report",
        summary="Research covers all primary questions with corroborated claims.",
        unanswered_questions=[],
        research_gaps=[],
        recommended_queries=[],
    )

    llm_service = OpenAIService.__new__(OpenAIService)
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            status="completed",
            output_parsed=extraction,
            usage=SimpleNamespace(input_tokens=600, output_tokens=150),
        )
    )
    llm_service.client = SimpleNamespace(
        responses=SimpleNamespace(parse=parse_mock)
    )

    evaluator = ResearchQualityEvaluatorService(llm_service=llm_service)
    result = await evaluator.evaluate(
        job={"query": "AI in radiology", "research_plan": None},
        sources=[],
        claims=[],
        fact_checks=[],
    )

    assert result["extraction"] == extraction
    assert result["total_tokens"] == 750
    kwargs = parse_mock.await_args.kwargs
    assert kwargs["instructions"] == QUALITY_EVALUATION_SYSTEM_PROMPT
    assert kwargs["text_format"] is QualityEvaluationExtraction
    assert kwargs["max_output_tokens"] == QUALITY_MAX_OUTPUT_TOKENS


@pytest.mark.asyncio
async def test_quality_evaluator_propagates_invalid_or_failed_llm_responses():
    llm_service = OpenAIService.__new__(OpenAIService)
    llm_service.client = SimpleNamespace(
        responses=SimpleNamespace(
            parse=AsyncMock(
                return_value=SimpleNamespace(
                    status="incomplete",
                    output_parsed=None,
                    usage=SimpleNamespace(input_tokens=100, output_tokens=50),
                )
            )
        )
    )
    evaluator = ResearchQualityEvaluatorService(llm_service=llm_service)

    with pytest.raises(
        LLMIncompleteError,
        match="Research quality evaluation returned an incomplete response.",
    ):
        await evaluator.evaluate(
            job={"query": "AI safety benchmarks"},
            sources=[],
            claims=[],
            fact_checks=[],
        )

    llm_service.client.responses.parse = AsyncMock(
        side_effect=RuntimeError("provider failure")
    )
    with pytest.raises(
        LLMProviderError,
        match="Research quality evaluation failed.",
    ):
        await evaluator.evaluate(
            job={"query": "AI safety benchmarks"},
            sources=[],
            claims=[],
            fact_checks=[],
        )


def test_quality_routes_persist_and_retrieve_recommended_queries_and_handle_errors(
    monkeypatch,
):
    from app.api.routes import research_quality as route_module

    job_id = uuid4()
    extraction = QualityEvaluationExtraction(
        overall_score=58,
        source_coverage_score=60,
        evidence_sufficiency_score=55,
        question_coverage_score=60,
        unresolved_contradictions=1,
        decision="needs_more_research",
        summary="Additional independent clinical trial evidence is required.",
        unanswered_questions=["What is the 5-year survival impact?"],
        research_gaps=["Longitudinal oncology data"],
        recommended_queries=["AI oncology 5-year survival clinical trial"],
    )
    saved_record = {
        "id": uuid4(),
        "research_job_id": job_id,
        "iteration": 0,
        **extraction.model_dump(),
    }

    monkeypatch.setattr(
        route_module,
        "get_research_job",
        lambda pool, jid: {
            "id": job_id,
            "query": "AI oncology outcomes",
            "status": "completed",
            "iteration": 0,
            "research_plan": {},
        },
    )
    monkeypatch.setattr(
        route_module,
        "get_research_sources",
        lambda pool, jid: [{"id": "s1", "title": "Src", "url": "https://example.com"}],
    )
    monkeypatch.setattr(
        route_module,
        "get_research_claims",
        lambda pool, jid: [{"id": "c1", "claim": "Claim text", "source_id": "s1"}],
    )
    monkeypatch.setattr(
        route_module,
        "get_research_fact_checks",
        lambda pool, jid: [{"id": "fc1", "verdict": "insufficient_evidence"}],
    )
    monkeypatch.setattr(
        route_module,
        "save_quality_evaluation",
        lambda pool, jid, iteration, data: saved_record,
    )
    monkeypatch.setattr(
        route_module,
        "get_quality_evaluation",
        lambda pool, jid: saved_record,
    )

    with TestClient(app) as client:
        original_service = getattr(app.state, "quality_service", None)
        try:
            app.state.quality_service = SimpleNamespace(
                evaluate=AsyncMock(
                    return_value={
                        "extraction": extraction,
                        "input_tokens": 300,
                        "output_tokens": 120,
                        "total_tokens": 420,
                    }
                )
            )
            eval_resp = client.post(f"/api/research/jobs/{job_id}/evaluate")
            assert eval_resp.status_code == 200
            body = eval_resp.json()
            assert body["decision"] == "needs_more_research"
            assert body["recommended_queries"] == [
                "AI oncology 5-year survival clinical trial"
            ]
            assert body["total_tokens"] == 420

            get_resp = client.get(f"/api/research/jobs/{job_id}/quality")
            assert get_resp.status_code == 200
            assert get_resp.json()["recommended_queries"] == [
                "AI oncology 5-year survival clinical trial"
            ]

            app.state.quality_service = SimpleNamespace(
                evaluate=AsyncMock(
                    side_effect=LLMProviderError("Research quality evaluation failed.")
                )
            )
            err_resp = client.post(f"/api/research/jobs/{job_id}/evaluate")
            assert err_resp.status_code == 502

            app.state.quality_service = None
            unavail_resp = client.post(f"/api/research/jobs/{job_id}/evaluate")
            assert unavail_resp.status_code == 503
        finally:
            app.state.quality_service = original_service
