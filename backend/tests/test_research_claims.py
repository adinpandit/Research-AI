from uuid import uuid4

import pytest

from app.db.connection import create_db_pool
from app.schemas.research import ProcessedSource
from app.services.users import create_user
from app.services.research_jobs import create_research_job
from app.services.research_sources import (
    save_research_sources,
)
from app.services.research_claims import (
    save_research_claims,
    get_research_claims,
    delete_research_claims,
)


@pytest.fixture
def pool():

    db_pool = create_db_pool()

    db_pool.open(wait=True)

    yield db_pool

    db_pool.close()


@pytest.fixture
def job_and_source(pool):

    user = create_user(
        pool,
        f"evidence-{uuid4()}@example.com",
    )

    job = create_research_job(
        pool,
        user["id"],
        "How is artificial intelligence changing research?",
    )

    source = ProcessedSource(
        query="AI research",
        title="AI Research Article",
        url=f"https://example.com/{uuid4()}",
        content=(
            "Artificial intelligence is transforming "
            "research workflows."
        ),
        score=0.95,
        published_date=None,
        favicon=None,
        word_count=7,
        character_count=65,
        extraction_status="success",
        extraction_error=None,
    )

    saved_sources = save_research_sources(
        pool,
        job["id"],
        [source],
    )

    return job, saved_sources[0]


def sample_claim():

    return {
        "claim": (
            "Artificial intelligence is transforming "
            "research workflows."
        ),
        "category": "fact",
        "evidence_quote": (
            "Artificial intelligence is transforming "
            "research workflows."
        ),
        "evidence_type": "direct_quote",
        "confidence": 0.95,
        "importance": 4,
    }


def test_save_research_claim(pool, job_and_source):

    job, source = job_and_source

    saved = save_research_claims(
        pool,
        job["id"],
        source["id"],
        [sample_claim()],
    )

    assert len(saved) == 1

    assert saved[0]["claim"] == sample_claim()["claim"]

    assert saved[0]["evidence"]["quote"] == (
        sample_claim()["evidence_quote"]
    )


def test_get_research_claims(pool, job_and_source):

    job, source = job_and_source

    save_research_claims(
        pool,
        job["id"],
        source["id"],
        [sample_claim()],
    )

    claims = get_research_claims(
        pool,
        job["id"],
    )

    assert len(claims) == 1

    assert claims[0]["source_title"] == (
        "AI Research Article"
    )

    assert len(claims[0]["evidence"]) == 1


def test_save_claim_is_idempotent(pool, job_and_source):

    job, source = job_and_source

    first_save = save_research_claims(
        pool,
        job["id"],
        source["id"],
        [sample_claim()],
    )

    second_save = save_research_claims(
        pool,
        job["id"],
        source["id"],
        [sample_claim()],
    )

    assert first_save[0]["id"] == second_save[0]["id"]

    claims = get_research_claims(
        pool,
        job["id"],
    )

    assert len(claims) == 1

    assert len(claims[0]["evidence"]) == 1


def test_delete_research_claims(pool, job_and_source):

    job, source = job_and_source

    save_research_claims(
        pool,
        job["id"],
        source["id"],
        [sample_claim()],
    )

    deleted = delete_research_claims(
        pool,
        job["id"],
    )

    assert deleted == 1

    claims = get_research_claims(
        pool,
        job["id"],
    )

    assert claims == []