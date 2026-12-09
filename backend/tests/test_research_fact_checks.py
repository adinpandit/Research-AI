from uuid import uuid4

import pytest

from app.db.connection import create_db_pool

from app.schemas.research import ProcessedSource

from app.services.users import create_user

from app.services.research_jobs import create_research_job

from app.services.research_sources import save_research_sources

from app.services.research_claims import save_research_claims

from app.services.research_fact_checks import (
    save_fact_check_results,
    get_research_fact_checks,
    delete_research_fact_checks,
)


@pytest.fixture
def pool():

    db_pool = create_db_pool()

    db_pool.open(wait=True)

    yield db_pool

    db_pool.close()


@pytest.fixture
def job_and_claims(pool):

    user = create_user(
        pool,
        f"fact-check-{uuid4()}@example.com",
    )

    job = create_research_job(
        pool,
        user["id"],
        "How is artificial intelligence changing research?",
    )

    content_a = (
        "The global AI market reached $184 billion in 2024."
    )

    content_b = (
        "The global AI market was valued at $184 billion during 2024."
    )

    source_a = ProcessedSource(
        query="AI market",
        title="AI Market Report A",
        url=f"https://example.com/a-{uuid4()}",
        content=content_a,
        score=0.95,
        published_date=None,
        favicon=None,
        word_count=len(content_a.split()),
        character_count=len(content_a),
        extraction_status="success",
        extraction_error=None,
    )

    source_b = ProcessedSource(
        query="AI market",
        title="AI Market Report B",
        url=f"https://example.com/b-{uuid4()}",
        content=content_b,
        score=0.90,
        published_date=None,
        favicon=None,
        word_count=len(content_b.split()),
        character_count=len(content_b),
        extraction_status="success",
        extraction_error=None,
    )

    saved_sources = save_research_sources(
        pool,
        job["id"],
        [source_a, source_b],
    )

    saved_claims = []

    for source in saved_sources:

        saved = save_research_claims(
            pool,
            job["id"],
            source["id"],
            [
                {
                    "claim": (
                        "The global AI market reached "
                        "$184 billion in 2024."
                    ),
                    "category": "statistic",
                    "evidence_quote": source["content"],
                    "evidence_type": "statistic",
                    "confidence": 0.95,
                    "importance": 5,
                }
            ],
        )

        saved_claims.extend(saved)

    return job, saved_sources, saved_claims


def sample_group(saved_claims):

    return {
        "id": uuid4(),
        "canonical_claim": (
            "Global AI market value in 2024."
        ),
        "claim_ids": [
            claim["id"]
            for claim in saved_claims
        ],
        "source_ids": [
            claim["source_id"]
            for claim in saved_claims
        ],
    }


def sample_check(group):

    return {
        "group_id": group["id"],
        "verdict": "supported",
        "explanation": (
            "Both sources provide consistent "
            "evidence for the statistic."
        ),
        "confidence": 0.95,
        "supporting_source_ids": group["source_ids"],
        "contradicting_source_ids": [],
        "missing_information": [],
    }


def test_save_fact_check_results(pool, job_and_claims):

    job, sources, claims = job_and_claims

    group = sample_group(claims)

    saved = save_fact_check_results(
        pool,
        job["id"],
        [group],
        [sample_check(group)],
    )

    assert len(saved) == 1

    assert saved[0]["verdict"] == "supported"


def test_get_fact_check_results(pool, job_and_claims):

    job, sources, claims = job_and_claims

    group = sample_group(claims)

    save_fact_check_results(
        pool,
        job["id"],
        [group],
        [sample_check(group)],
    )

    results = get_research_fact_checks(
        pool,
        job["id"],
    )

    assert len(results) == 1

    assert results[0]["verdict"] == "supported"

    assert len(results[0]["claims"]) == 2


def test_fact_check_rerun_replaces_previous_results(
    pool,
    job_and_claims,
):

    job, sources, claims = job_and_claims

    first_group = sample_group(claims)

    save_fact_check_results(
        pool,
        job["id"],
        [first_group],
        [sample_check(first_group)],
    )

    second_group = sample_group(claims)

    second_check = sample_check(second_group)

    second_check["verdict"] = "insufficient_evidence"

    save_fact_check_results(
        pool,
        job["id"],
        [second_group],
        [second_check],
    )

    results = get_research_fact_checks(
        pool,
        job["id"],
    )

    assert len(results) == 1

    assert results[0]["verdict"] == "insufficient_evidence"


def test_delete_fact_check_results(pool, job_and_claims):

    job, sources, claims = job_and_claims

    group = sample_group(claims)

    save_fact_check_results(
        pool,
        job["id"],
        [group],
        [sample_check(group)],
    )

    deleted = delete_research_fact_checks(
        pool,
        job["id"],
    )

    assert deleted == 1

    results = get_research_fact_checks(
        pool,
        job["id"],
    )

    assert results == []