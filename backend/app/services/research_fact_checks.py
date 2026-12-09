from uuid import UUID

from psycopg_pool import ConnectionPool


def save_fact_check_results(
    pool: ConnectionPool,
    job_id: UUID,
    groups: list[dict],
    checks: list[dict],
) -> list[dict]:

    saved_checks = []

    with pool.connection() as conn:

        with conn.cursor() as cur:

            # Replace the previous derived results for this job.
            # Foreign keys cascade to group members and verdicts.

            cur.execute(
                """
                DELETE FROM research_claim_groups
                WHERE research_job_id = %s
                """,
                (job_id,),
            )

            # Save groups and original claim memberships.

            for group in groups:

                cur.execute(
                    """
                    INSERT INTO research_claim_groups (
                        id,
                        research_job_id,
                        canonical_claim
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (
                        group["id"],
                        job_id,
                        group["canonical_claim"],
                    ),
                )

                for claim_id in group["claim_ids"]:

                    cur.execute(
                        """
                        INSERT INTO research_claim_group_members (
                            group_id,
                            claim_id
                        )
                        VALUES (%s, %s)
                        """,
                        (
                            group["id"],
                            claim_id,
                        ),
                    )

            # Save verdicts.

            for check in checks:

                supporting_ids = [
                    UUID(str(source_id))
                    for source_id in check["supporting_source_ids"]
                ]

                contradicting_ids = [
                    UUID(str(source_id))
                    for source_id in check["contradicting_source_ids"]
                ]

                cur.execute(
                    """
                    INSERT INTO research_fact_checks (
                        research_job_id,
                        group_id,
                        verdict,
                        explanation,
                        confidence,
                        supporting_source_ids,
                        contradicting_source_ids,
                        missing_information
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    RETURNING *
                    """,
                    (
                        job_id,
                        check["group_id"],
                        check["verdict"],
                        check["explanation"],
                        check["confidence"],
                        supporting_ids,
                        contradicting_ids,
                        check["missing_information"],
                    ),
                )

                saved_checks.append(
                    cur.fetchone()
                )

    return saved_checks


def get_research_fact_checks(
    pool: ConnectionPool,
    job_id: UUID,
) -> list[dict]:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT
                    fc.id,
                    fc.research_job_id,
                    fc.group_id,
                    fc.verdict,
                    fc.explanation,
                    fc.confidence,
                    fc.supporting_source_ids,
                    fc.contradicting_source_ids,
                    fc.missing_information,
                    fc.created_at,
                    fc.updated_at,

                    cg.canonical_claim,

                    COALESCE(
                        (
                            SELECT json_agg(
                                json_build_object(
                                    'id', c.id,
                                    'claim', c.claim,
                                    'category', c.category,
                                    'source_id', c.source_id,
                                    'source_title', s.title,
                                    'source_url', s.url,
                                    'evidence',
                                    COALESCE(
                                        (
                                            SELECT json_agg(
                                                json_build_object(
                                                    'id', e.id,
                                                    'quote', e.quote,
                                                    'evidence_type',
                                                    e.evidence_type
                                                )
                                            )
                                            FROM research_evidence e
                                            WHERE e.claim_id = c.id
                                        ),
                                        '[]'::json
                                    )
                                )
                            )
                            FROM research_claim_group_members gm

                            JOIN research_claims c
                                ON c.id = gm.claim_id

                            JOIN research_sources s
                                ON s.id = c.source_id

                            WHERE gm.group_id = cg.id
                        ),
                        '[]'::json
                    ) AS claims

                FROM research_fact_checks fc

                JOIN research_claim_groups cg
                    ON cg.id = fc.group_id

                WHERE fc.research_job_id = %s

                ORDER BY
                    CASE fc.verdict
                        WHEN 'contradicted' THEN 1
                        WHEN 'insufficient_evidence' THEN 2
                        WHEN 'supported' THEN 3
                    END,
                    fc.confidence DESC,
                    fc.created_at DESC
                """,
                (job_id,),
            )

            return cur.fetchall()


def delete_research_fact_checks(
    pool: ConnectionPool,
    job_id: UUID,
) -> int:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                DELETE FROM research_claim_groups
                WHERE research_job_id = %s
                """,
                (job_id,),
            )

            return cur.rowcount