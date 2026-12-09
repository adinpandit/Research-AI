from uuid import UUID

from psycopg_pool import ConnectionPool


def save_research_claims(
    pool: ConnectionPool,
    job_id: UUID,
    source_id: UUID,
    claims: list[dict],
) -> list[dict]:

    saved_claims = []

    with pool.connection() as conn:

        with conn.cursor() as cur:

            for claim in claims:

                cur.execute(
                    """
                    INSERT INTO research_claims (
                        research_job_id,
                        source_id,
                        claim,
                        category,
                        confidence,
                        importance
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (source_id, claim)
                    DO UPDATE SET
                        category = EXCLUDED.category,
                        confidence = EXCLUDED.confidence,
                        importance = EXCLUDED.importance
                    RETURNING *
                    """,
                    (
                        job_id,
                        source_id,
                        claim["claim"],
                        claim["category"],
                        claim["confidence"],
                        claim["importance"],
                    ),
                )

                saved_claim = cur.fetchone()

                cur.execute(
                    """
                    INSERT INTO research_evidence (
                        claim_id,
                        quote,
                        evidence_type
                    )
                    VALUES (%s, %s, %s)
                    ON CONFLICT (claim_id, quote)
                    DO UPDATE SET
                        evidence_type = EXCLUDED.evidence_type
                    RETURNING *
                    """,
                    (
                        saved_claim["id"],
                        claim["evidence_quote"],
                        claim["evidence_type"],
                    ),
                )

                saved_evidence = cur.fetchone()

                saved_claims.append(
                    {
                        "id": saved_claim["id"],
                        "research_job_id": saved_claim["research_job_id"],
                        "source_id": saved_claim["source_id"],
                        "claim": saved_claim["claim"],
                        "category": saved_claim["category"],
                        "confidence": saved_claim["confidence"],
                        "importance": saved_claim["importance"],
                        "evidence": {
                            "id": saved_evidence["id"],
                            "quote": saved_evidence["quote"],
                            "evidence_type": saved_evidence["evidence_type"],
                        },
                    }
                )

    return saved_claims


def get_research_claims(
    pool: ConnectionPool,
    job_id: UUID,
) -> list[dict]:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT
                    c.id,
                    c.research_job_id,
                    c.source_id,
                    c.claim,
                    c.category,
                    c.confidence,
                    c.importance,
                    c.created_at,

                    s.title AS source_title,
                    s.url AS source_url,

                    COALESCE(
                        json_agg(
                            json_build_object(
                                'id', e.id,
                                'quote', e.quote,
                                'evidence_type', e.evidence_type
                            )
                        ) FILTER (
                            WHERE e.id IS NOT NULL
                        ),
                        '[]'::json
                    ) AS evidence

                FROM research_claims c

                JOIN research_sources s
                    ON s.id = c.source_id

                LEFT JOIN research_evidence e
                    ON e.claim_id = c.id

                WHERE c.research_job_id = %s

                GROUP BY
                    c.id,
                    s.title,
                    s.url

                ORDER BY
                    c.importance DESC,
                    c.confidence DESC,
                    c.created_at DESC
                """,
                (job_id,),
            )

            return cur.fetchall()


def delete_research_claims(
    pool: ConnectionPool,
    job_id: UUID,
) -> int:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                DELETE FROM research_claims
                WHERE research_job_id = %s
                """,
                (job_id,),
            )

            return cur.rowcount