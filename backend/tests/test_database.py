
from uuid import uuid4

import pytest

from app.db.connection import create_db_pool

from app.services.users import (
    create_user,
    get_user_by_email,
    get_user_by_id,
)

from app.services.research_jobs import (
    create_research_job,
    get_research_job,
    get_user_research_jobs,
)

from app.services.research_jobs import (
    create_research_job,
    get_research_job,
    get_user_research_jobs,
    update_research_job_iteration,
    update_research_job_status,
)

@pytest.fixture
def pool():

    db_pool = create_db_pool()

    db_pool.open(wait=True)

    try:
        yield db_pool

    finally:
        db_pool.close()


def test_create_user(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(
        pool=pool,
        email=email,
    )

    assert user is not None
    assert user["id"] is not None
    assert user["email"] == email
    assert user["created_at"] is not None
    assert user["updated_at"] is not None


def test_get_user_by_email(pool):

    email = f"{uuid4()}@example.com"

    created_user = create_user(
        pool=pool,
        email=email,
    )

    user = get_user_by_email(
        pool=pool,
        email=email,
    )

    assert user is not None
    assert user["id"] == created_user["id"]
    assert user["email"] == email


def test_get_user_by_id(pool):

    email = f"{uuid4()}@example.com"

    created_user = create_user(
        pool=pool,
        email=email,
    )

    user = get_user_by_id(
        pool=pool,
        user_id=created_user["id"],
    )

    assert user is not None
    assert user["id"] == created_user["id"]
    assert user["email"] == email


def test_get_user_by_email_not_found(pool):

    user = get_user_by_email(
        pool=pool,
        email=f"{uuid4()}@example.com",
    )

    assert user is None


def test_create_research_job(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(
        pool=pool,
        email=email,
    )

    job = create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research autonomous AI agents",
        depth=3,
        max_sources=15,
    )

    assert job is not None
    assert job["id"] is not None
    assert job["user_id"] == user["id"]
    assert job["query"] == "Research autonomous AI agents"
    assert job["status"] == "pending"
    assert job["depth"] == 3
    assert job["max_sources"] == 15
    assert job["iteration"] == 0
    assert job["created_at"] is not None


def test_create_research_job_default_values(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(
        pool=pool,
        email=email,
    )

    job = create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research multi-agent systems",
    )

    assert job["status"] == "pending"
    assert job["depth"] == 2
    assert job["max_sources"] == 10
    assert job["iteration"] == 0


def test_get_research_job(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(
        pool=pool,
        email=email,
    )

    created_job = create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research multi-agent systems",
    )

    job = get_research_job(
        pool=pool,
        job_id=created_job["id"],
    )

    assert job is not None
    assert job["id"] == created_job["id"]
    assert job["user_id"] == user["id"]
    assert job["query"] == "Research multi-agent systems"


def test_get_user_research_jobs(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(
        pool=pool,
        email=email,
    )

    create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research AI agents",
    )

    create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research RAG architectures",
    )

    jobs = get_user_research_jobs(
        pool=pool,
        user_id=user["id"],
    )

    assert len(jobs) == 2

    queries = {job["query"] for job in jobs}

    assert queries == {
        "Research AI agents",
        "Research RAG architectures",
    }


def test_get_research_job_not_found(pool):

    job = get_research_job(
        pool=pool,
        job_id=uuid4(),
    )

    assert job is None

def test_update_research_job_status(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(
        pool,
        email,
    )

    job = create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research autonomous AI agents",
    )

    updated_job = update_research_job_status(
        pool,
        job["id"],
        "running",
    )

    assert updated_job is not None

    assert updated_job["status"] == "running"

    assert updated_job["id"] == job["id"]


def test_update_research_job_iteration(pool):

    email = f"{uuid4()}@example.com"

    user = create_user(
        pool,
        email,
    )

    job = create_research_job(
        pool=pool,
        user_id=user["id"],
        query="Research autonomous AI agents",
    )

    updated_job = update_research_job_iteration(
        pool,
        job["id"],
        2,
    )

    assert updated_job is not None
    assert updated_job["id"] == job["id"]
    assert updated_job["iteration"] == 2

    with pytest.raises(ValueError):
        update_research_job_iteration(pool, job["id"], -1)