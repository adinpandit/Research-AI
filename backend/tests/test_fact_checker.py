from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APITimeoutError

from app.main import app
from app.services.fact_checker import FACT_CHECK_BATCH_SIZE, FactCheckerService
from app.services.llm import (
    CLAIM_MATCHING_MAX_OUTPUT_TOKENS,
    LLMProviderError,
    LLMTimeoutError,
    OpenAIService,
)


def make_claim(source_id, claim_text="The global AI market reached $184 billion in 2024."):
    return {
        "id": uuid4(),
        "source_id": source_id,
        "claim": claim_text,
        "category": "statistic",
        "confidence": 0.95,
        "source_title": "AI Market Report",
        "source_url": "https://example.com/report",
        "evidence": [
            {
                "quote": claim_text,
                "evidence_type": "statistic",
            }
        ],
    }


@pytest.mark.asyncio
async def test_empty_claims():
    llm_service = SimpleNamespace(
        group_claims=AsyncMock(),
        check_facts=AsyncMock(),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims([])

    assert result == {
        "groups": [],
        "checks": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    llm_service.group_claims.assert_not_called()
    llm_service.check_facts.assert_not_called()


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
                        supporting_source_ids=[source_a, source_b],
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
                            canonical_claim="Global AI market value in 2024.",
                            claim_ids=[claim_a["id"], claim_b["id"]],
                        )
                    ]
                ),
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        ),
        check_facts=AsyncMock(side_effect=mock_check_facts),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims([claim_a, claim_b])

    assert len(result["groups"]) == 1
    assert len(result["groups"][0]["claim_ids"]) == 2
    assert len(result["checks"]) == 1
    assert result["checks"][0]["verdict"] == "supported"
    assert result["checks"][0]["supporting_source_ids"] == [
        str(source_a),
        str(source_b),
    ]
    assert result["input_tokens"] == 200
    assert result["output_tokens"] == 100
    assert result["total_tokens"] == 300


@pytest.mark.asyncio
async def test_unmatched_single_source_claim_gets_default_insufficient_evidence():
    source_id = uuid4()
    claim = make_claim(source_id)

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(groups=[]),
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        ),
        check_facts=AsyncMock(),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims([claim])

    assert len(result["groups"]) == 1
    assert result["groups"][0]["claim_ids"] == [claim["id"]]
    assert len(result["checks"]) == 1
    assert result["checks"][0]["group_id"] == result["groups"][0]["id"]
    assert result["checks"][0]["verdict"] == "insufficient_evidence"
    assert result["checks"][0]["confidence"] == 0.0
    assert result["checks"][0]["supporting_source_ids"] == []
    assert result["checks"][0]["contradicting_source_ids"] == []
    assert len(result["checks"][0]["missing_information"]) == 1
    assert result["total_tokens"] == 150
    llm_service.check_facts.assert_not_called()


@pytest.mark.asyncio
async def test_rejects_same_source_group_and_falls_back_to_single_source_verdicts():
    shared_source = uuid4()
    claim_a = make_claim(shared_source, "Claim A from source 1.")
    claim_b = make_claim(shared_source, "Claim B from source 1.")

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    groups=[
                        SimpleNamespace(
                            canonical_claim="Same-source claims improperly grouped.",
                            claim_ids=[claim_a["id"], claim_b["id"]],
                        )
                    ]
                ),
                "input_tokens": 40,
                "output_tokens": 20,
                "total_tokens": 60,
            }
        ),
        check_facts=AsyncMock(),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims([claim_a, claim_b])

    assert len(result["groups"]) == 2
    assert len(result["checks"]) == 2
    assert all(c["verdict"] == "insufficient_evidence" for c in result["checks"])
    llm_service.check_facts.assert_not_called()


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
                            claim_ids=[claim_a["id"], unknown_claim_id],
                        )
                    ]
                ),
                "input_tokens": 30,
                "output_tokens": 10,
                "total_tokens": 40,
            }
        ),
        check_facts=AsyncMock(),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims([claim_a, claim_b])

    assert len(result["groups"]) == 2
    assert len(result["checks"]) == 2
    assert all(c["verdict"] == "insufficient_evidence" for c in result["checks"])
    llm_service.check_facts.assert_not_called()


@pytest.mark.asyncio
async def test_reject_duplicate_claim_assignments_across_groups():
    source_a = uuid4()
    source_b = uuid4()
    source_c = uuid4()

    claim_a = make_claim(source_a)
    claim_b = make_claim(source_b)
    claim_c = make_claim(source_c)

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    groups=[
                        SimpleNamespace(
                            canonical_claim="Valid first group.",
                            claim_ids=[claim_a["id"], claim_b["id"]],
                        ),
                        SimpleNamespace(
                            canonical_claim="Overlapping second group reusing claim_a.",
                            claim_ids=[claim_a["id"], claim_c["id"]],
                        ),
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
                            explanation="Supported by both sources.",
                            confidence=0.9,
                            supporting_source_ids=[source_a, source_b],
                            contradicting_source_ids=[],
                            missing_information=[],
                        )
                        for group in groups
                    ]
                ),
                "input_tokens": 60,
                "output_tokens": 30,
                "total_tokens": 90,
            }
        ),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims([claim_a, claim_b, claim_c])

    # Group 1 has [claim_a, claim_b], overlapping Group 2 is rejected so claim_c becomes singleton.
    assert len(result["groups"]) == 2
    assert result["groups"][0]["claim_ids"] == [claim_a["id"], claim_b["id"]]
    assert result["groups"][1]["claim_ids"] == [claim_c["id"]]
    assert len(result["checks"]) == 2
    verdicts_by_group = {c["group_id"]: c["verdict"] for c in result["checks"]}
    assert verdicts_by_group[result["groups"][0]["id"]] == "supported"
    assert verdicts_by_group[result["groups"][1]["id"]] == "insufficient_evidence"
    assert llm_service.check_facts.await_count == 1


@pytest.mark.asyncio
async def test_reject_unknown_and_conflicting_source_ids_in_model_response():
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
                        verdict="contradicted",
                        explanation="Sources report conflicting numbers.",
                        confidence=0.85,
                        supporting_source_ids=[
                            source_a,
                            source_a,
                            unknown_source,
                        ],
                        contradicting_source_ids=[
                            source_a,
                            source_b,
                            unknown_source,
                        ],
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
                            claim_ids=[claim_a["id"], claim_b["id"]],
                        )
                    ]
                ),
                "input_tokens": 40,
                "output_tokens": 20,
                "total_tokens": 60,
            }
        ),
        check_facts=AsyncMock(side_effect=mock_check_facts),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims([claim_a, claim_b])

    check = result["checks"][0]
    assert check["supporting_source_ids"] == [str(source_a)]
    assert check["contradicting_source_ids"] == [str(source_b)]
    assert str(unknown_source) not in check["supporting_source_ids"]
    assert str(unknown_source) not in check["contradicting_source_ids"]


@pytest.mark.asyncio
async def test_missing_verdicts_receive_default_insufficient_evidence():
    source_a, source_b = uuid4(), uuid4()
    source_c, source_d = uuid4(), uuid4()

    claim_a, claim_b = make_claim(source_a), make_claim(source_b)
    claim_c, claim_d = make_claim(source_c), make_claim(source_d)

    async def mock_check_facts(groups):
        # Return a verdict only for the first group plus an unknown group ID.
        first_group_id = groups[0]["group_id"]
        return {
            "extraction": SimpleNamespace(
                checks=[
                    SimpleNamespace(
                        group_id=first_group_id,
                        verdict="supported",
                        explanation="Supported by sources A and B.",
                        confidence=0.9,
                        supporting_source_ids=[source_a, source_b],
                        contradicting_source_ids=[],
                        missing_information=[],
                    ),
                    SimpleNamespace(
                        group_id=first_group_id,
                        verdict="contradicted",
                        explanation="Duplicate verdict for first group should be ignored.",
                        confidence=0.5,
                        supporting_source_ids=[],
                        contradicting_source_ids=[],
                        missing_information=[],
                    ),
                    SimpleNamespace(
                        group_id=uuid4(),
                        verdict="supported",
                        explanation="Unknown group ID should be ignored.",
                        confidence=0.8,
                        supporting_source_ids=[],
                        contradicting_source_ids=[],
                        missing_information=[],
                    ),
                ]
            ),
            "input_tokens": 90,
            "output_tokens": 45,
            "total_tokens": 135,
        }

    llm_service = SimpleNamespace(
        group_claims=AsyncMock(
            return_value={
                "extraction": SimpleNamespace(
                    groups=[
                        SimpleNamespace(
                            canonical_claim="First cross-source proposition.",
                            claim_ids=[claim_a["id"], claim_b["id"]],
                        ),
                        SimpleNamespace(
                            canonical_claim="Second cross-source proposition.",
                            claim_ids=[claim_c["id"], claim_d["id"]],
                        ),
                    ]
                ),
                "input_tokens": 60,
                "output_tokens": 30,
                "total_tokens": 90,
            }
        ),
        check_facts=AsyncMock(side_effect=mock_check_facts),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims([claim_a, claim_b, claim_c, claim_d])

    assert len(result["groups"]) == 2
    assert len(result["checks"]) == 2
    checks_by_group = {c["group_id"]: c for c in result["checks"]}
    assert set(checks_by_group.keys()) == {g["id"] for g in result["groups"]}

    first_check = checks_by_group[result["groups"][0]["id"]]
    second_check = checks_by_group[result["groups"][1]["id"]]
    assert first_check["verdict"] == "supported"
    assert second_check["verdict"] == "insufficient_evidence"
    assert second_check["confidence"] == 0.0
    assert "did not return a valid verdict" in second_check["explanation"]


@pytest.mark.asyncio
async def test_group_claims_uses_configured_output_tokens_and_logs_errors(caplog):
    service = OpenAIService.__new__(OpenAIService)
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            status="completed",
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
    assert (
        parse_mock.await_args.kwargs["max_output_tokens"]
        == CLAIM_MATCHING_MAX_OUTPUT_TOKENS
    )

    parse_mock.side_effect = RuntimeError("parse boom")
    with pytest.raises(LLMProviderError, match="Cross-source claim matching failed."):
        await service.group_claims([make_claim(uuid4())])

    assert "Cross-source claim matching failed." in caplog.text
    assert "parse boom" in caplog.text


@pytest.mark.asyncio
async def test_check_claims_batches_large_cross_source_group_sets():
    total_groups = 25
    claims = []
    matched_groups = []
    for idx in range(total_groups):
        c1 = make_claim(uuid4(), f"Cross-source proposition {idx} report A.")
        c2 = make_claim(uuid4(), f"Cross-source proposition {idx} report B.")
        claims.extend([c1, c2])
        matched_groups.append(
            SimpleNamespace(
                canonical_claim=f"Canonical proposition {idx}.",
                claim_ids=[c1["id"], c2["id"]],
            )
        )

    async def mock_check_facts(groups):
        assert len(groups) <= FACT_CHECK_BATCH_SIZE
        return {
            "extraction": SimpleNamespace(
                checks=[
                    SimpleNamespace(
                        group_id=group["group_id"],
                        verdict="supported",
                        explanation="Corroborated across both sources.",
                        confidence=0.85,
                        supporting_source_ids=[
                            group["claims"][0]["source_id"],
                            group["claims"][1]["source_id"],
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
                "extraction": SimpleNamespace(groups=matched_groups),
                "input_tokens": 200,
                "output_tokens": 100,
                "total_tokens": 300,
            }
        ),
        check_facts=AsyncMock(side_effect=mock_check_facts),
    )

    service = FactCheckerService(llm_service)
    result = await service.check_claims(claims)

    # 25 cross-source groups with FACT_CHECK_BATCH_SIZE == 10 -> 3 batches (10, 10, 5)
    assert llm_service.check_facts.await_count == 3
    assert len(result["groups"]) == 25
    assert len(result["checks"]) == 25
    assert result["input_tokens"] == 200 + 3 * 100
    assert result["output_tokens"] == 100 + 3 * 50
    assert result["total_tokens"] == 750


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
async def test_check_claims_omits_evidence_from_grouping_and_includes_in_checking():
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
                            claim_ids=[claim_a["id"], claim_b["id"]],
                        )
                    ]
                ),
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
                            verdict="supported",
                            explanation="Corroborated across sources.",
                            confidence=0.9,
                            supporting_source_ids=[source_a, source_b],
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
    await service.check_claims([claim_a, claim_b])

    sent_to_grouping = llm_service.group_claims.await_args.args[0]
    assert sent_to_grouping == [
        {
            "claim_id": str(claim_a["id"]),
            "claim": claim_a["claim"],
            "category": claim_a["category"],
            "source_id": str(claim_a["source_id"]),
        },
        {
            "claim_id": str(claim_b["id"]),
            "claim": claim_b["claim"],
            "category": claim_b["category"],
            "source_id": str(claim_b["source_id"]),
        },
    ]

    sent_to_checking = llm_service.check_facts.await_args.args[0]
    assert sent_to_checking[0]["claims"][0]["evidence"] == claim_a["evidence"]
    assert sent_to_checking[0]["claims"][1]["evidence"] == claim_b["evidence"]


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
