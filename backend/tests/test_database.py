
from uuid import uuid4

import pytest

from app.db.connection import create_db_pool
from app.services.users import (
    create_user,
    get_user_by_email,
    get_user_by_id
)
from app.services.research_jobs import (
    create_research_job,
    get_research_job,
    get_user_research_jobs
)


@pytest.fixture
def pool():

    db_pool = create_db_pool()
    db_pool.open(wait=True)

    yield db_pool

    db_pool.close()


def test_create_user(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(pool, email)

    assert user is not None
    assert user["email"] == email
    assert user["id"] is not None


def test_get_user_by_email(pool):

    email = f"{uuid4()}@example.com"

    created_user = create_user(pool, email)

    user = get_user_by_email(pool, email)

    assert user is not None
    assert user["id"] == created_user["id"]


def test_create_research_job(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(pool, email)

    job = create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research autonomous AI agents",
        depth=3,
        max_sources=15
    )

    assert job is not None
    assert job["query"] == "Research autonomous AI agents"
    assert job["status"] == "pending"
    assert job["depth"] == 3


def test_get_research_job(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(pool, email)

    created_job = create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research multi-agent systems"
    )

    job = get_research_job(
        pool,
        created_job["id"]
    )

    assert job is not None
    assert job["id"] == created_job["id"]

    user_jobs = get_user_research_jobs(
        pool,
        user["id"]
    )

    assert len(user_jobs) >= 1
