from uuid import UUID
from psycopg_pool import ConnectionPool

def create_research_job(
    pool: ConnectionPool,
    user_id: UUID,
    query: str,
    depth: int = 2,
    max_sources: int = 10
) -> dict:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                INSERT INTO research_jobs (
                    user_id,
                    query,
                    depth,
                    max_sources
                )
                VALUES (%s, %s, %s, %s)
                RETURNING *
                """,
                (
                    user_id,
                    query,
                    depth,
                    max_sources
                )
            )

            return cur.fetchone()


def get_research_job(
    pool: ConnectionPool,
    job_id: UUID
) -> dict | None:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT *
                FROM research_jobs
                WHERE id = %s
                """,
                (job_id,)
            )

            return cur.fetchone()


def get_user_research_jobs(
    pool: ConnectionPool,
    user_id: UUID
) -> list[dict]:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT *
                FROM research_jobs
                WHERE user_id = %s
                ORDER BY created_at DESC
                """,
                (user_id,)
            )

            return cur.fetchall()


def update_research_job_status(
    pool: ConnectionPool,
    job_id,
    status: str,
):

    allowed_statuses = {
        "pending",
        "running",
        "completed",
        "failed",
    }

    if status not in allowed_statuses:

        raise ValueError(
            f"Invalid research job status: {status}"
        )

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                UPDATE research_jobs
                SET
                    status = %s,
                    updated_at = NOW()
                WHERE id = %s
                RETURNING *
                """,
                (
                    status,
                    job_id,
                ),
            )

            return cur.fetchone()


def update_research_job_iteration(
    pool: ConnectionPool,
    job_id,
    iteration: int,
) -> dict | None:

    if iteration < 0:
        raise ValueError(
            f"Invalid research job iteration: {iteration}"
        )

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE research_jobs
                SET iteration = %s,
                    updated_at = NOW()
                WHERE id = %s
                RETURNING *
                """,
                (iteration, job_id),
            )

            return cur.fetchone()