from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool


def save_quality_evaluation(
    pool: ConnectionPool,
    job_id,
    iteration: int,
    evaluation: dict,
) -> dict:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                INSERT INTO research_quality_evaluations (
                    research_job_id,
                    iteration,
                    overall_score,
                    source_coverage_score,
                    evidence_sufficiency_score,
                    question_coverage_score,
                    unresolved_contradictions,
                    decision,
                    summary,
                    unanswered_questions,
                    research_gaps,
                    recommended_queries
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s
                )
                ON CONFLICT (research_job_id, iteration)
                DO UPDATE SET
                    overall_score = EXCLUDED.overall_score,
                    source_coverage_score = EXCLUDED.source_coverage_score,
                    evidence_sufficiency_score = EXCLUDED.evidence_sufficiency_score,
                    question_coverage_score = EXCLUDED.question_coverage_score,
                    unresolved_contradictions = EXCLUDED.unresolved_contradictions,
                    decision = EXCLUDED.decision,
                    summary = EXCLUDED.summary,
                    unanswered_questions = EXCLUDED.unanswered_questions,
                    research_gaps = EXCLUDED.research_gaps,
                    recommended_queries = EXCLUDED.recommended_queries,
                    created_at = NOW()
                RETURNING *
                """,
                (
                    job_id,
                    iteration,
                    evaluation["overall_score"],
                    evaluation["source_coverage_score"],
                    evaluation["evidence_sufficiency_score"],
                    evaluation["question_coverage_score"],
                    evaluation["unresolved_contradictions"],
                    evaluation["decision"],
                    evaluation["summary"],
                    Jsonb(evaluation["unanswered_questions"]),
                    Jsonb(evaluation["research_gaps"]),
                    Jsonb(evaluation["recommended_queries"]),
                ),
            )

            return cur.fetchone()


def get_quality_evaluation(
    pool: ConnectionPool,
    job_id,
    iteration: int | None = None,
) -> dict | None:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            if iteration is not None:
                cur.execute(
                    """
                    SELECT *
                    FROM research_quality_evaluations
                    WHERE research_job_id = %s
                      AND iteration = %s
                    """,
                    (job_id, iteration),
                )
            else:
                cur.execute(
                    """
                    SELECT *
                    FROM research_quality_evaluations
                    WHERE research_job_id = %s
                    ORDER BY iteration DESC
                    LIMIT 1
                    """,
                    (job_id,),
                )

            return cur.fetchone()


def get_quality_evaluation_history(
    pool: ConnectionPool,
    job_id,
) -> list[dict]:

    with pool.connection() as conn:

        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT *
                FROM research_quality_evaluations
                WHERE research_job_id = %s
                ORDER BY iteration ASC
                """,
                (job_id,),
            )

            return cur.fetchall()