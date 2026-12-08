from psycopg_pool import ConnectionPool

from app.schemas.research import ProcessedSource

def save_research_sources(
    pool: ConnectionPool,
    job_id,
    sources: list[ProcessedSource],
) -> list[dict]:

    saved_sources = []

    with pool.connection() as conn:

        with conn.cursor() as cur:

            for source in sources:

                cur.execute(
                    """
                    INSERT INTO research_sources (
                        research_job_id,
                        query,
                        title,
                        url,
                        content,
                        score,
                        published_date,
                        favicon,
                        word_count,
                        character_count,
                        extraction_status,
                        extraction_error
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (research_job_id, url)
                    DO UPDATE SET
                        query = EXCLUDED.query,
                        title = EXCLUDED.title,
                        content = EXCLUDED.content,
                        score = EXCLUDED.score,
                        published_date = EXCLUDED.published_date,
                        favicon = EXCLUDED.favicon,
                        word_count = EXCLUDED.word_count,
                        character_count = EXCLUDED.character_count,
                        extraction_status = EXCLUDED.extraction_status,
                        extraction_error = EXCLUDED.extraction_error
                    RETURNING *
                    """,
                    (
                        job_id,
                        source.query,
                        source.title,
                        source.url,
                        source.content,
                        source.score,
                        source.published_date,
                        source.favicon,
                        source.word_count,
                        source.character_count,
                        source.extraction_status,
                        source.extraction_error,
                    ),
                )

                saved_sources.append(cur.fetchone())

    return saved_sources


def get_research_sources(
    pool: ConnectionPool,
    job_id,
) -> list[dict]:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT *
                FROM research_sources
                WHERE research_job_id = %s
                ORDER BY score DESC NULLS LAST, created_at DESC
                """,
                (job_id,),
            )

            return cur.fetchall()


def get_research_source(
    pool: ConnectionPool,
    source_id,
):

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT *
                FROM research_sources
                WHERE id = %s
                """,
                (source_id,),
            )

            return cur.fetchone()


def delete_research_sources(
    pool: ConnectionPool,
    job_id,
) -> int:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                DELETE FROM research_sources
                WHERE research_job_id = %s
                """,
                (job_id,),
            )

            return cur.rowcount