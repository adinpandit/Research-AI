from uuid import UUID
from psycopg_pool import ConnectionPool

def create_user(
    pool: ConnectionPool,
    email: str
) -> dict:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                INSERT INTO users (email)
                VALUES (%s)
                RETURNING id, email, created_at, updated_at
                """,
                (email,)
            )

            return cur.fetchone()


def get_user_by_email(
    pool: ConnectionPool,
    email: str
) -> dict | None:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT id, email, created_at, updated_at
                FROM users
                WHERE email = %s
                """,
                (email,)
            )

            return cur.fetchone()


def get_user_by_id(
    pool: ConnectionPool,
    user_id: UUID
) -> dict | None:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT id, email, created_at, updated_at
                FROM users
                WHERE id = %s
                """,
                (user_id,)
            )

            return cur.fetchone()
