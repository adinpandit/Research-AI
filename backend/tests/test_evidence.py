from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.evidence import (
    EvidenceAnalystService,
    normalize_evidence_text,
    validate_evidence_quote,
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