import json
from unittest.mock import MagicMock

from psycopg.adapt import PyFormat, Transformer
from psycopg.types.json import Jsonb

from app.services.research_quality import (
    save_quality_evaluation,
    get_quality_evaluation,
    get_quality_evaluation_history,
)


def test_save_quality_evaluation():

    pool = MagicMock()
    conn = MagicMock()
    cur = MagicMock()

    pool.connection.return_value.__enter__.return_value = conn
    conn.cursor.return_value.__enter__.return_value = cur

    expected = {
        "research_job_id": "job-1",
        "iteration": 0,
        "overall_score": 85,
        "source_coverage_score": 90,
        "evidence_sufficiency_score": 80,
        "question_coverage_score": 85,
        "unresolved_contradictions": 1,
        "decision": "ready_for_report",
        "summary": "Research is sufficiently complete.",
        "unanswered_questions": [],
        "research_gaps": [],
        "recommended_queries": [],
    }

    cur.fetchone.return_value = expected

    result = save_quality_evaluation(
        pool=pool,
        job_id="job-1",
        iteration=0,
        evaluation=expected,
    )

    assert result["overall_score"] == 85
    assert result["decision"] == "ready_for_report"

    cur.execute.assert_called_once()
    params = cur.execute.call_args.args[1]
    assert isinstance(params[9], Jsonb)
    assert isinstance(params[10], Jsonb)
    assert isinstance(params[11], Jsonb)
    assert params[9].obj == []
    assert params[10].obj == []
    assert params[11].obj == []


def test_save_quality_evaluation_serializes_jsonb_fields():

    pool = MagicMock()
    conn = MagicMock()
    cur = MagicMock()

    pool.connection.return_value.__enter__.return_value = conn
    conn.cursor.return_value.__enter__.return_value = cur

    evaluation = {
        "overall_score": 60,
        "source_coverage_score": 55,
        "evidence_sufficiency_score": 65,
        "question_coverage_score": 60,
        "unresolved_contradictions": 2,
        "decision": "needs_more_research",
        "summary": "Needs more sources on edge cases.",
        "unanswered_questions": [
            'What is "long-term" impact, and why: does it vary?',
            "Line 1\nLine 2 \\ café",
        ],
        "research_gaps": [
            {"topic": "benchmarks", "details": ["2025: Q1, Q2", {"nested": True}]},
        ],
        "recommended_queries": [
            "AI healthcare: longitudinal studies, 2024-2026",
            "clinical trials \"efficacy\" & safety",
        ],
    }

    cur.fetchone.return_value = {
        "research_job_id": "job-1",
        "iteration": 1,
        **evaluation,
    }

    save_quality_evaluation(
        pool=pool,
        job_id="job-1",
        iteration=1,
        evaluation=evaluation,
    )

    params = cur.execute.call_args.args[1]
    transformer = Transformer()

    for idx, key in (
        (9, "unanswered_questions"),
        (10, "research_gaps"),
        (11, "recommended_queries"),
    ):
        param = params[idx]
        assert isinstance(param, Jsonb)
        assert param.obj == evaluation[key]

        dumper = transformer.get_dumper(param, PyFormat.TEXT)
        raw_json = dumper.dump(param).decode("utf-8")
        assert json.loads(raw_json) == evaluation[key]


def test_get_quality_evaluation():

    pool = MagicMock()
    conn = MagicMock()
    cur = MagicMock()

    pool.connection.return_value.__enter__.return_value = conn
    conn.cursor.return_value.__enter__.return_value = cur

    expected = {
        "research_job_id": "job-1",
        "iteration": 0,
        "overall_score": 85,
    }

    cur.fetchone.return_value = expected

    result = get_quality_evaluation(
        pool=pool,
        job_id="job-1",
    )

    assert result["overall_score"] == 85


def test_get_quality_evaluation_history():

    pool = MagicMock()
    conn = MagicMock()
    cur = MagicMock()

    pool.connection.return_value.__enter__.return_value = conn
    conn.cursor.return_value.__enter__.return_value = cur

    expected = [
        {"iteration": 0, "overall_score": 65},
        {"iteration": 1, "overall_score": 85},
    ]

    cur.fetchall.return_value = expected

    result = get_quality_evaluation_history(
        pool=pool,
        job_id="job-1",
    )

    assert len(result) == 2
    assert result[0]["overall_score"] == 65
    assert result[1]["overall_score"] == 85