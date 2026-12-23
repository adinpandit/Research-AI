from unittest.mock import AsyncMock

import pytest

from app.services.quality_evaluator import (
    ResearchQualityEvaluatorService,
)
from app.schemas.research import QualityEvaluationExtraction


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

    service = ResearchQualityEvaluatorService(
        llm_service=llm_service
    )

    result = await service.evaluate(
        job={
            "query": "How is artificial intelligence changing healthcare?",
            "research_plan": {},
        },
        sources=[
            {
                "id": "source-1",
                "title": "AI in Healthcare",
                "url": "https://example.com",
                "extraction_status": "success",
                "word_count": 500,
                "score": 0.9,
            }
        ],
        claims=[
            {
                "id": "claim-1",
                "claim": "AI is being used in medical imaging.",
                "category": "fact",
                "confidence": 0.9,
                "importance": 5,
                "source_title": "AI in Healthcare",
                "source_url": "https://example.com",
                "evidence": [],
            }
        ],
        fact_checks=[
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
        ],
    )

    assert result["extraction"].overall_score == 85
    assert result["extraction"].decision == "ready_for_report"
    assert result["total_tokens"] == 1300

    llm_service.evaluate_research_quality.assert_awaited_once()


@pytest.mark.asyncio
async def test_quality_evaluator_recommends_more_research():

    extraction = QualityEvaluationExtraction(
        overall_score=45,
        source_coverage_score=40,
        evidence_sufficiency_score=50,
        question_coverage_score=35,
        unresolved_contradictions=3,
        decision="needs_more_research",
        summary="Several important research questions remain unanswered.",
        unanswered_questions=[
            "What are the long-term effects?"
        ],
        research_gaps=[
            "Insufficient long-term studies."
        ],
        recommended_queries=[
            "Long-term studies on artificial intelligence in healthcare"
        ],
    )

    llm_service = AsyncMock()

    llm_service.evaluate_research_quality.return_value = {
        "extraction": extraction,
        "input_tokens": 800,
        "output_tokens": 200,
        "total_tokens": 1000,
    }

    service = ResearchQualityEvaluatorService(
        llm_service=llm_service
    )

    result = await service.evaluate(
        job={
            "query": "How is artificial intelligence changing healthcare?",
            "research_plan": {},
        },
        sources=[],
        claims=[],
        fact_checks=[],
    )

    assert result["extraction"].decision == "needs_more_research"
    assert result["extraction"].overall_score == 45
    assert len(result["extraction"].recommended_queries) == 1