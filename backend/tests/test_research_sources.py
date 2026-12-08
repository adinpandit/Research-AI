from uuid import uuid4

import pytest

from app.db.connection import create_db_pool

from app.services.users import create_user

from app.services.research_jobs import (
    create_research_job,
)

from app.services.research_sources import (
    save_research_sources,
    get_research_sources,
    get_research_source,
    delete_research_sources,
)

from app.schemas.research import ProcessedSource


@pytest.fixture
def pool():

    db_pool = create_db_pool()

    db_pool.open(wait=True)

    try:

        yield db_pool

    finally:

        db_pool.close()


@pytest.fixture
def research_job(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(
        pool,
        email,
    )

    job = create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research autonomous AI agents",
        depth=3,
        max_sources=10,
    )

    return job


@pytest.fixture
def sample_source():

    return ProcessedSource(
        query="AI agents in software engineering",
        title="AI Agents Research",
        url="https://example.com/ai-agents",
        content="Research content about autonomous AI agents.",
        score=0.95,
        published_date=None,
        favicon=None,
        word_count=7,
        character_count=47,
        extraction_status="success",
        extraction_error=None,
    )


def test_save_research_source(
    pool,
    research_job,
    sample_source,
):

    saved = save_research_sources(
        pool,
        research_job["id"],
        [sample_source],
    )

    assert len(saved) == 1

    assert saved[0]["research_job_id"] == research_job["id"]

    assert saved[0]["title"] == "AI Agents Research"

    assert saved[0]["url"] == "https://example.com/ai-agents"


def test_get_research_sources(
    pool,
    research_job,
    sample_source,
):

    save_research_sources(
        pool,
        research_job["id"],
        [sample_source],
    )

    sources = get_research_sources(
        pool,
        research_job["id"],
    )

    assert len(sources) == 1

    assert sources[0]["title"] == "AI Agents Research"


def test_get_research_source(
    pool,
    research_job,
    sample_source,
):

    saved = save_research_sources(
        pool,
        research_job["id"],
        [sample_source],
    )

    source = get_research_source(
        pool,
        saved[0]["id"],
    )

    assert source is not None

    assert source["url"] == sample_source.url


def test_save_source_is_idempotent(
    pool,
    research_job,
    sample_source,
):

    first_save = save_research_sources(
        pool,
        research_job["id"],
        [sample_source],
    )

    second_save = save_research_sources(
        pool,
        research_job["id"],
        [sample_source],
    )

    sources = get_research_sources(
        pool,
        research_job["id"],
    )

    assert len(first_save) == 1

    assert len(second_save) == 1

    assert len(sources) == 1

    assert first_save[0]["id"] == second_save[0]["id"]


def test_delete_research_sources(
    pool,
    research_job,
    sample_source,
):

    save_research_sources(
        pool,
        research_job["id"],
        [sample_source],
    )

    deleted_count = delete_research_sources(
        pool,
        research_job["id"],
    )

    sources = get_research_sources(
        pool,
        research_job["id"],
    )

    assert deleted_count == 1

    assert sources == []