from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APITimeoutError

from app.main import app
from app.services.fact_checker import FactCheckerService
from app.services.llm import LLMProviderError, LLMTimeoutError, OpenAIService


def make_claim(source_id):

    return {
        "id": uuid4(),
        "source_id": source_id,
        "claim": "The global AI market reached $184 billion in 2024.",
        "category": "statistic",
        "confidence": 0.95,
        "source_title": "AI Market Report",
        "source_url": "https://example.com/report",
        "evidence": [
            {
                "quote": "The global AI market reached $184 billion in 2024.",
                "evidence_type": "statistic",
            }
        ],
    }


@pytest.mark.asyncio
async def test_match_claims_across_sources():

    source_a = uuid4()
    source_b = uuid4()

    claim_a = make_claim(source_a)
    claim_b = make_claim(source_b)

    async def mock_check_facts(groups):

        group_id = groups[0]["group_id"]

        return {
            "extraction": SimpleNamespace(
                checks=[
                    SimpleNamespace(
                        group_id=group_id,
                        verdict="supported",
                        explanation=(
                            "Both sources provide consistent "
                            "evidence for the statistic."
                        ),
                        confidence=0.95,
                        supporting_source_ids=[
                            source_a,
                            source_b,
                        ],
                        contradicting_source_ids=[],
                        missing_information=[],
                    )
                ]
            ),
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    groups=[
                        SimpleNamespace(
                            canonical_claim=(
                                "Global AI market value in 2024."
                            ),
                            claim_ids=[
                                claim_a["id"],
                                claim_b["id"],
                            ],
                        )
                    ]
                ),
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        ),
        check_facts=AsyncMock(
            side_effect=mock_check_facts
        ),
    )

    service = FactCheckerService(llm_service)

    result = await service.check_claims(
        [claim_a, claim_b]
    )

    assert len(result["groups"]) == 1

    assert len(result["groups"][0]["claim_ids"]) == 2

    assert len(result["checks"]) == 1

    assert result["checks"][0]["verdict"] == "supported"

    assert result["total_tokens"] == 300


@pytest.mark.asyncio
async def test_unmatched_claim_becomes_singleton_group():

    source_id = uuid4()

    claim = make_claim(source_id)

    async def mock_check_facts(groups):

        return {
            "extraction": SimpleNamespace(
                checks=[
                    SimpleNamespace(
                        group_id=groups[0]["group_id"],
                        verdict="insufficient_evidence",
                        explanation=(
                            "Only one source is available "
                            "for this claim."
                        ),
                        confidence=0.6,
                        supporting_source_ids=[],
                        contradicting_source_ids=[],
                        missing_information=[
                            "Independent corroboration."
                        ],
                    )
                ]
            ),
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    groups=[]
                ),
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        ),
        check_facts=AsyncMock(
            side_effect=mock_check_facts
        ),
    )

    service = FactCheckerService(llm_service)

    result = await service.check_claims(
        [claim]
    )

    assert len(result["groups"]) == 1

    assert len(result["groups"][0]["claim_ids"]) == 1

    assert (
        result["checks"][0]["verdict"]
        == "insufficient_evidence"
    )


@pytest.mark.asyncio
async def test_reject_unknown_claim_ids():

    source_a = uuid4()
    source_b = uuid4()

    claim_a = make_claim(source_a)
    claim_b = make_claim(source_b)

    unknown_claim_id = uuid4()

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    groups=[
                        SimpleNamespace(
                            canonical_claim="Unknown claim group.",
                            claim_ids=[
                                claim_a["id"],
                                unknown_claim_id,
                            ],
                        )
                    ]
                )
            }
        ),
        check_facts=AsyncMock(
            side_effect=lambda groups: {
                "extraction": SimpleNamespace(
                    checks=[
                        SimpleNamespace(
                            group_id=group["group_id"],
                            verdict="insufficient_evidence",
                            explanation="Insufficient evidence.",
                            confidence=0.2,
                            supporting_source_ids=[],
                            contradicting_source_ids=[],
                            missing_information=[],
                        )
                        for group in groups
                    ]
                ),
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }
        ),
    )

    service = FactCheckerService(llm_service)

    result = await service.check_claims(
        [claim_a, claim_b]
    )

    # The invalid group is rejected.
    # Both claims become individual groups.

    assert len(result["groups"]) == 2


@pytest.mark.asyncio
async def test_reject_unknown_source_ids():

    source_a = uuid4()
    source_b = uuid4()
    unknown_source = uuid4()

    claim_a = make_claim(source_a)
    claim_b = make_claim(source_b)

    async def mock_check_facts(groups):

        return {
            "extraction": SimpleNamespace(
                checks=[
                    SimpleNamespace(
                        group_id=group["group_id"],
                        verdict="supported",
                        explanation=(
                            "The supplied sources support the claim."
                        ),
                        confidence=0.9,
                        supporting_source_ids=[
                            source_a,
                            source_b,
                            unknown_source,
                        ],
                        contradicting_source_ids=[],
                        missing_information=[],
                    )
                    for group in groups
                ]
            ),
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    groups=[
                        SimpleNamespace(
                            canonical_claim="Global AI market value in 2024.",
                            claim_ids=[
                                claim_a["id"],
                                claim_b["id"],
                            ],
                        )
                    ]
                )
            }
        ),
        check_facts=AsyncMock(
            side_effect=mock_check_facts
        ),
    )

    service = FactCheckerService(llm_service)

    result = await service.check_claims(
        [claim_a, claim_b]
    )

    supporting_ids = result["checks"][0][
        "supporting_source_ids"
    ]

    assert unknown_source not in supporting_ids

    assert len(supporting_ids) == 2


@pytest.mark.asyncio
async def test_empty_claims():

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(),
        check_facts=AsyncMock(),
    )

    service = FactCheckerService(llm_service)

    result = await service.check_claims([])

    assert result["groups"] == []

    assert result["checks"] == []

    llm_service.group_claims.assert_not_called()

    llm_service.check_facts.assert_not_called()


@pytest.mark.asyncio
async def test_group_claims_uses_extended_output_tokens_and_logs_errors(caplog):

    service = OpenAIService.__new__(OpenAIService)
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            output_parsed=SimpleNamespace(groups=[]),
            usage=SimpleNamespace(
                input_tokens=50,
                output_tokens=10,
                total_tokens=60,
            ),
        )
    )
    service.client = SimpleNamespace(
        responses=SimpleNamespace(parse=parse_mock)
    )

    result = await service.group_claims([make_claim(uuid4())])

    assert result["total_tokens"] == 60
    assert parse_mock.await_args.kwargs["max_output_tokens"] >= 16384

    parse_mock.side_effect = RuntimeError("parse boom")
    with pytest.raises(LLMProviderError, match="Cross-source claim matching failed."):
        await service.group_claims([make_claim(uuid4())])

    assert "Cross-source claim matching failed (RuntimeError)." in caplog.text


@pytest.mark.asyncio
async def test_check_claims_batches_large_group_sets():

    claims = [make_claim(uuid4()) for _ in range(30)]

    async def mock_check_facts(groups):
        return {
            "extraction": SimpleNamespace(
                checks=[
                    SimpleNamespace(
                        group_id=group["group_id"],
                        verdict="insufficient_evidence",
                        explanation="Single source claim.",
                        confidence=0.5,
                        supporting_source_ids=[],
                        contradicting_source_ids=[],
                        missing_information=[],
                    )
                    for group in groups
                ]
            ),
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        }

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(groups=[]),
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
            }
        ),
        check_facts=AsyncMock(side_effect=mock_check_facts),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims(claims)

    assert llm_service.check_facts.await_count == 2
    assert len(result["groups"]) == 30
    assert len(result["checks"]) == 30
    assert result["total_tokens"] == 60


@pytest.mark.asyncio
async def test_group_claims_handles_api_timeout():

    service = OpenAIService.__new__(OpenAIService)
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    service.client = SimpleNamespace(
        responses=SimpleNamespace(
            parse=AsyncMock(side_effect=APITimeoutError(request=request))
        )
    )

    with pytest.raises(
        LLMTimeoutError,
        match="Cross-source claim matching timed out.",
    ):
        await service.group_claims([make_claim(uuid4())])


@pytest.mark.asyncio
async def test_check_claims_omits_evidence_from_group_claims_payload():

    claim = make_claim(uuid4())

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(groups=[]),
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            }
        ),
        check_facts=AsyncMock(
            side_effect=lambda groups: {
                "extraction": SimpleNamespace(
                    checks=[
                        SimpleNamespace(
                            group_id=groups[0]["group_id"],
                            verdict="insufficient_evidence",
                            explanation="Single source.",
                            confidence=0.5,
                            supporting_source_ids=[],
                            contradicting_source_ids=[],
                            missing_information=[],
                        )
                    ]
                ),
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            }
        ),
    )

    service = FactCheckerService(llm_service)
    await service.check_claims([claim])

    sent_to_grouping = llm_service.group_claims.await_args.args[0]
    assert sent_to_grouping == [
        {
            "claim_id": str(claim["id"]),
            "claim": claim["claim"],
            "category": claim["category"],
            "source_id": str(claim["source_id"]),
        }
    ]

    sent_to_checking = llm_service.check_facts.await_args.args[0]
    assert sent_to_checking[0]["claims"][0]["evidence"] == claim["evidence"]


def test_fact_check_endpoint_returns_504_on_timeout(monkeypatch):

    from app.api.routes import research_fact_checks

    job_id = uuid4()

    monkeypatch.setattr(
        research_fact_checks,
        "get_research_job",
        lambda db_pool, jid: {"id": jid, "status": "completed"},
    )
    monkeypatch.setattr(
        research_fact_checks,
        "get_research_claims",
        lambda db_pool, jid: [make_claim(uuid4())],
    )

    with TestClient(app) as client:
        original_service = getattr(app.state, "fact_checker_service", None)
        app.state.fact_checker_service = SimpleNamespace(
            check_claims=AsyncMock(
                side_effect=LLMTimeoutError(
                    "Cross-source claim matching timed out."
                )
            )
        )
        try:
            response = client.post(
                f"/api/research/jobs/{job_id}/fact-check"
            )
        finally:
            app.state.fact_checker_service = original_service

    assert response.status_code == 504
    assert response.json()["detail"] == (
        "Cross-source claim matching timed out."
    )


@pytest.mark.asyncio
async def test_deduplicate_claim_ids_within_matched_group():

    source_a = uuid4()
    source_b = uuid4()

    claim_a = make_claim(source_a)
    claim_b = make_claim(source_b)

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    groups=[
                        SimpleNamespace(
                            canonical_claim="Global AI market value in 2024.",
                            claim_ids=[
                                claim_a["id"],
                                claim_b["id"],
                                claim_a["id"],
                            ],
                        )
                    ]
                ),
                "input_tokens": 50,
                "output_tokens": 25,
                "total_tokens": 75,
            }
        ),
        check_facts=AsyncMock(
            side_effect=lambda groups: {
                "extraction": SimpleNamespace(
                    checks=[
                        SimpleNamespace(
                            group_id=group["group_id"],
                            verdict="supported",
                            explanation="Both sources support the claim.",
                            confidence=0.9,
                            supporting_source_ids=[source_a, source_b],
                            contradicting_source_ids=[],
                            missing_information=[],
                        )
                        for group in groups
                    ]
                ),
                "input_tokens": 50,
                "output_tokens": 25,
                "total_tokens": 75,
            }
        ),
    )

    service = FactCheckerService(llm_service)

    result = await service.check_claims([claim_a, claim_b])

    assert len(result["groups"]) == 1
    assert result["groups"][0]["claim_ids"] == [claim_a["id"], claim_b["id"]]
    assert len(result["groups"][0]["claims"]) == 2