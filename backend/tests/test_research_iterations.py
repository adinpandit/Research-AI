from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas.research import ProcessedSource, QualityEvaluationExtraction
from app.services.llm import LLMTimeoutError
from app.services.research_iterations import (
    ResearchIterationService,
    ResearchIterationError,
)
from app.services.tavily import TavilyRequestError


@pytest.mark.asyncio
async def test_stops_when_research_is_already_ready(monkeypatch):

    import app.services.research_iterations as module

    job = {
        "id": "job-1",
        "query": "Research artificial intelligence in healthcare",
        "status": "completed",
        "iteration": 0,
        "depth": 2,
        "max_sources": 10,
        "research_plan": {},
    }

    evaluation = {
        "iteration": 0,
        "decision": "ready_for_report",
        "recommended_queries": [],
        "overall_score": 90,
    }

    monkeypatch.setattr(
        module,
        "get_research_job",
        MagicMock(return_value=job),
    )

    monkeypatch.setattr(
        module,
        "get_quality_evaluation",
        MagicMock(return_value=evaluation),
    )

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=AsyncMock(),
        evidence_service=AsyncMock(),
        fact_checker_service=AsyncMock(),
        quality_service=AsyncMock(),
    )

    result = await service.run("job-1")

    assert result["initial_decision"] == "ready_for_report"
    assert result["final_decision"] == "ready_for_report"
    assert result["iterations_completed"] == 0

    service.research_service.extract_research_sources.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_job_that_is_already_running(monkeypatch):

    import app.services.research_iterations as module

    job = {
        "id": "job-1",
        "status": "running",
    }

    monkeypatch.setattr(
        module,
        "get_research_job",
        MagicMock(return_value=job),
    )

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=AsyncMock(),
        evidence_service=AsyncMock(),
        fact_checker_service=AsyncMock(),
        quality_service=AsyncMock(),
    )

    with pytest.raises(ResearchIterationError):
        await service.run("job-1")


@pytest.mark.asyncio
async def test_rejects_job_without_initial_quality_evaluation(monkeypatch):

    import app.services.research_iterations as module

    job = {
        "id": "job-1",
        "status": "completed",
    }

    monkeypatch.setattr(
        module,
        "get_research_job",
        MagicMock(return_value=job),
    )

    monkeypatch.setattr(
        module,
        "get_quality_evaluation",
        MagicMock(return_value=None),
    )

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=AsyncMock(),
        evidence_service=AsyncMock(),
        fact_checker_service=AsyncMock(),
        quality_service=AsyncMock(),
    )

    with pytest.raises(ResearchIterationError):
        await service.run("job-1")


@pytest.mark.asyncio
async def test_runs_additional_iteration_until_ready(monkeypatch):

    import app.services.research_iterations as module

    job_id = uuid4()
    source_id = uuid4()
    claim_id = uuid4()
    group_id = uuid4()

    job = {
        "id": job_id,
        "query": "Impact of AI on software engineering",
        "status": "completed",
        "iteration": 0,
        "depth": 2,
        "max_sources": 10,
        "research_plan": {},
    }

    initial_eval = {
        "iteration": 0,
        "decision": "needs_more_research",
        "recommended_queries": ["AI developer productivity studies"],
        "overall_score": 65,
    }

    next_eval_extraction = QualityEvaluationExtraction(
        overall_score=88,
        source_coverage_score=90,
        evidence_sufficiency_score=85,
        question_coverage_score=88,
        unresolved_contradictions=0,
        decision="ready_for_report",
        summary="Sufficient evidence collected.",
        unanswered_questions=[],
        research_gaps=[],
        recommended_queries=[],
    )

    saved_next_eval = {
        "iteration": 1,
        **next_eval_extraction.model_dump(),
    }

    eval_sequence = iter([initial_eval, initial_eval, saved_next_eval])
    status_updates = []
    iteration_updates = []

    monkeypatch.setattr(
        module,
        "get_research_job",
        MagicMock(return_value=job),
    )
    monkeypatch.setattr(
        module,
        "get_quality_evaluation",
        MagicMock(side_effect=lambda pool, jid: next(eval_sequence)),
    )
    monkeypatch.setattr(
        module,
        "update_research_job_status",
        MagicMock(side_effect=lambda pool, jid, st: status_updates.append(st)),
    )
    monkeypatch.setattr(
        module,
        "update_research_job_iteration",
        MagicMock(side_effect=lambda pool, jid, it: iteration_updates.append(it)),
    )
    monkeypatch.setattr(
        module,
        "get_research_sources",
        MagicMock(return_value=[]),
    )
    monkeypatch.setattr(
        module,
        "save_research_sources",
        MagicMock(
            return_value=[
                {
                    "id": source_id,
                    "url": "https://example.com/new-study",
                    "title": "New AI Study",
                    "content": "AI tools improved coding speed by 25%.",
                    "extraction_status": "success",
                }
            ]
        ),
    )
    monkeypatch.setattr(
        module,
        "save_research_claims",
        MagicMock(return_value=[]),
    )
    monkeypatch.setattr(
        module,
        "get_research_claims",
        MagicMock(
            return_value=[
                {
                    "id": claim_id,
                    "source_id": source_id,
                    "claim": "AI tools improved coding speed by 25%.",
                    "category": "statistic",
                    "confidence": 0.9,
                    "importance": 4,
                    "source_title": "New AI Study",
                    "source_url": "https://example.com/new-study",
                    "evidence": [],
                }
            ]
        ),
    )
    save_fact_checks_mock = MagicMock(return_value=[])
    monkeypatch.setattr(
        module,
        "save_fact_check_results",
        save_fact_checks_mock,
    )
    monkeypatch.setattr(
        module,
        "get_research_fact_checks",
        MagicMock(return_value=[]),
    )
    save_quality_mock = MagicMock(return_value=saved_next_eval)
    monkeypatch.setattr(
        module,
        "save_quality_evaluation",
        save_quality_mock,
    )

    new_processed_source = ProcessedSource(
        query="AI developer productivity studies",
        title="New AI Study",
        url="https://example.com/new-study",
        content="AI tools improved coding speed by 25%.",
        score=0.9,
        published_date=None,
        favicon=None,
        word_count=7,
        character_count=38,
        extraction_status="success",
        extraction_error=None,
    )

    research_service = AsyncMock()
    research_service.extract_research_sources.return_value = SimpleNamespace(
        sources=[new_processed_source]
    )

    evidence_service = AsyncMock()
    evidence_service.analyze_sources.return_value = [
        {
            "source_id": source_id,
            "claims": [{"claim": "AI tools improved coding speed by 25%."}],
            "input_tokens": 100,
            "output_tokens": 40,
            "total_tokens": 140,
        }
    ]

    fact_checker_service = AsyncMock()
    fact_checker_service.check_claims.return_value = {
        "groups": [{"id": group_id, "claim_ids": [claim_id]}],
        "checks": [{"group_id": group_id, "verdict": "supported"}],
        "input_tokens": 200,
        "output_tokens": 80,
        "total_tokens": 280,
    }

    quality_service = AsyncMock()
    quality_service.evaluate.return_value = {
        "extraction": next_eval_extraction,
        "input_tokens": 150,
        "output_tokens": 60,
        "total_tokens": 210,
    }

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=research_service,
        evidence_service=evidence_service,
        fact_checker_service=fact_checker_service,
        quality_service=quality_service,
    )

    result = await service.run(job_id, max_additional_iterations=2)

    assert result["initial_decision"] == "needs_more_research"
    assert result["final_decision"] == "ready_for_report"
    assert result["iterations_completed"] == 1
    assert result["stopped_reason"] == "Research passed the quality evaluation."
    assert len(result["quality_evaluations"]) == 2
    assert result["input_tokens"] == 450
    assert result["output_tokens"] == 180
    assert result["total_tokens"] == 630
    assert status_updates == ["running", "completed"]
    assert iteration_updates == [1]
    save_fact_checks_mock.assert_called_once()
    save_quality_mock.assert_called_once()


@pytest.mark.asyncio
async def test_stops_cleanly_when_no_new_sources_found(monkeypatch):

    import app.services.research_iterations as module

    job_id = uuid4()
    job = {
        "id": job_id,
        "query": "Impact of AI",
        "status": "completed",
        "iteration": 0,
        "depth": 2,
    }
    initial_eval = {
        "iteration": 0,
        "decision": "needs_more_research",
        "recommended_queries": ["query with no results"],
        "overall_score": 50,
    }
    status_updates = []

    monkeypatch.setattr(module, "get_research_job", MagicMock(return_value=job))
    monkeypatch.setattr(
        module, "get_quality_evaluation", MagicMock(return_value=initial_eval)
    )
    monkeypatch.setattr(
        module,
        "update_research_job_status",
        MagicMock(side_effect=lambda pool, jid, st: status_updates.append(st)),
    )
    monkeypatch.setattr(module, "get_research_sources", MagicMock(return_value=[]))

    research_service = AsyncMock()
    research_service.extract_research_sources.return_value = SimpleNamespace(
        sources=[]
    )

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=research_service,
        evidence_service=AsyncMock(),
        fact_checker_service=AsyncMock(),
        quality_service=AsyncMock(),
    )

    result = await service.run(job_id)

    assert result["iterations_completed"] == 0
    assert result["final_decision"] == "needs_more_research"
    assert (
        result["stopped_reason"]
        == "No new sources were found for the recommended queries."
    )
    assert status_updates == ["running", "completed"]


@pytest.mark.asyncio
async def test_marks_job_failed_when_iteration_raises(monkeypatch):

    import app.services.research_iterations as module

    job_id = uuid4()
    job = {
        "id": job_id,
        "query": "Impact of AI",
        "status": "completed",
        "iteration": 0,
        "depth": 2,
    }
    initial_eval = {
        "iteration": 0,
        "decision": "needs_more_research",
        "recommended_queries": ["failing query"],
        "overall_score": 50,
    }
    status_updates = []

    monkeypatch.setattr(module, "get_research_job", MagicMock(return_value=job))
    monkeypatch.setattr(
        module, "get_quality_evaluation", MagicMock(return_value=initial_eval)
    )
    monkeypatch.setattr(
        module,
        "update_research_job_status",
        MagicMock(side_effect=lambda pool, jid, st: status_updates.append(st)),
    )
    monkeypatch.setattr(module, "get_research_sources", MagicMock(return_value=[]))

    research_service = AsyncMock()
    research_service.extract_research_sources.side_effect = RuntimeError(
        "boom"
    )

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=research_service,
        evidence_service=AsyncMock(),
        fact_checker_service=AsyncMock(),
        quality_service=AsyncMock(),
    )

    with pytest.raises(RuntimeError, match="boom"):
        await service.run(job_id)

    assert status_updates == ["running", "failed"]


def test_run_iterations_route_logs_unexpected_error_and_hides_internals(caplog):

    job_id = uuid4()

    with TestClient(app) as client:
        original_service = getattr(app.state, "iteration_service", None)
        app.state.iteration_service = SimpleNamespace(
            run=AsyncMock(side_effect=RuntimeError("sensitive db detail"))
        )
        try:
            response = client.post(
                f"/api/research/jobs/{job_id}/run-iterations"
            )
        finally:
            app.state.iteration_service = original_service

    assert response.status_code == 500
    assert response.json() == {
        "detail": "The automatic research iteration failed."
    }
    assert f"The automatic research iteration failed for job_id={job_id}." in caplog.text
    assert "sensitive db detail" in caplog.text


def test_run_iterations_route_maps_timeout_and_external_errors():

    job_id = uuid4()

    with TestClient(app) as client:
        original_service = getattr(app.state, "iteration_service", None)
        try:
            app.state.iteration_service = SimpleNamespace(
                run=AsyncMock(
                    side_effect=LLMTimeoutError("Fact checking timed out.")
                )
            )
            timeout_resp = client.post(
                f"/api/research/jobs/{job_id}/run-iterations"
            )
            assert timeout_resp.status_code == 504
            assert timeout_resp.json()["detail"] == "Fact checking timed out."

            app.state.iteration_service = SimpleNamespace(
                run=AsyncMock(
                    side_effect=TavilyRequestError("Tavily search request failed.")
                )
            )
            tavily_resp = client.post(
                f"/api/research/jobs/{job_id}/run-iterations"
            )
            assert tavily_resp.status_code == 502
            assert (
                tavily_resp.json()["detail"] == "Tavily search request failed."
            )

            app.state.iteration_service = None
            unavail_resp = client.post(
                f"/api/research/jobs/{job_id}/run-iterations"
            )
            assert unavail_resp.status_code == 503
        finally:
            app.state.iteration_service = original_service


@pytest.mark.asyncio
async def test_rejects_pending_job(monkeypatch):

    import app.services.research_iterations as module

    monkeypatch.setattr(
        module,
        "get_research_job",
        MagicMock(return_value={"id": "job-1", "status": "pending"}),
    )

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=AsyncMock(),
        evidence_service=AsyncMock(),
        fact_checker_service=AsyncMock(),
        quality_service=AsyncMock(),
    )

    with pytest.raises(
        ResearchIterationError,
        match="The initial research pipeline must be completed first.",
    ):
        await service.run("job-1")


@pytest.mark.asyncio
async def test_rejects_failed_job_when_initial_pipeline_incomplete(monkeypatch):

    import app.services.research_iterations as module

    monkeypatch.setattr(
        module,
        "get_research_job",
        MagicMock(return_value={"id": "job-1", "status": "failed"}),
    )
    monkeypatch.setattr(
        module,
        "get_quality_evaluation",
        MagicMock(return_value=None),
    )

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=AsyncMock(),
        evidence_service=AsyncMock(),
        fact_checker_service=AsyncMock(),
        quality_service=AsyncMock(),
    )

    with pytest.raises(
        ResearchIterationError,
        match="The initial research pipeline must be completed first.",
    ):
        await service.run("job-1")


@pytest.mark.asyncio
async def test_allows_retry_when_failed_job_completed_initial_pipeline(monkeypatch):

    import app.services.research_iterations as module

    job_id = uuid4()
    source_id = uuid4()
    claim_id = uuid4()
    group_id = uuid4()

    job = {
        "id": job_id,
        "query": "Impact of AI on software engineering",
        "status": "failed",
        "iteration": 0,
        "depth": 2,
        "max_sources": 10,
        "research_plan": {},
    }
    initial_eval = {
        "iteration": 0,
        "decision": "needs_more_research",
        "recommended_queries": ["AI engineering studies"],
        "overall_score": 70,
    }
    next_eval_extraction = QualityEvaluationExtraction(
        overall_score=90,
        source_coverage_score=90,
        evidence_sufficiency_score=90,
        question_coverage_score=90,
        unresolved_contradictions=0,
        decision="ready_for_report",
        summary="Sufficient evidence after retry.",
        unanswered_questions=[],
        research_gaps=[],
        recommended_queries=[],
    )
    saved_next_eval = {
        "iteration": 1,
        **next_eval_extraction.model_dump(),
    }

    eval_sequence = iter([initial_eval, initial_eval, saved_next_eval])
    status_updates = []
    iteration_updates = []

    monkeypatch.setattr(module, "get_research_job", MagicMock(return_value=job))
    monkeypatch.setattr(
        module,
        "get_quality_evaluation",
        MagicMock(side_effect=lambda pool, jid: next(eval_sequence)),
    )
    monkeypatch.setattr(
        module,
        "get_research_sources",
        MagicMock(return_value=[{"id": source_id, "url": "https://example.com/old"}]),
    )
    monkeypatch.setattr(
        module,
        "get_research_claims",
        MagicMock(return_value=[{"id": claim_id, "source_id": source_id}]),
    )
    monkeypatch.setattr(
        module,
        "get_research_fact_checks",
        MagicMock(return_value=[{"id": uuid4(), "group_id": group_id}]),
    )
    monkeypatch.setattr(
        module,
        "update_research_job_status",
        MagicMock(side_effect=lambda pool, jid, st: status_updates.append(st)),
    )
    monkeypatch.setattr(
        module,
        "update_research_job_iteration",
        MagicMock(side_effect=lambda pool, jid, it: iteration_updates.append(it)),
    )
    monkeypatch.setattr(
        module,
        "save_research_sources",
        MagicMock(
            return_value=[
                {
                    "id": uuid4(),
                    "url": "https://example.com/new",
                    "title": "New Source",
                    "content": "Additional evidence.",
                    "extraction_status": "success",
                }
            ]
        ),
    )
    monkeypatch.setattr(module, "save_research_claims", MagicMock(return_value=[]))
    monkeypatch.setattr(module, "save_fact_check_results", MagicMock(return_value=[]))
    monkeypatch.setattr(
        module, "save_quality_evaluation", MagicMock(return_value=saved_next_eval)
    )

    research_service = AsyncMock()
    research_service.extract_research_sources.return_value = SimpleNamespace(
        sources=[
            ProcessedSource(
                query="AI engineering studies",
                title="New Source",
                url="https://example.com/new",
                content="Additional evidence.",
                score=0.9,
                published_date=None,
                favicon=None,
                word_count=2,
                character_count=20,
                extraction_status="success",
                extraction_error=None,
            )
        ]
    )

    evidence_service = AsyncMock()
    evidence_service.analyze_sources.return_value = [
        {
            "source_id": source_id,
            "claims": [{"claim": "Additional evidence claim."}],
            "input_tokens": 50,
            "output_tokens": 20,
            "total_tokens": 70,
        }
    ]

    fact_checker_service = AsyncMock()
    fact_checker_service.check_claims.return_value = {
        "groups": [{"id": group_id, "claim_ids": [claim_id]}],
        "checks": [{"group_id": group_id, "verdict": "supported"}],
        "input_tokens": 60,
        "output_tokens": 25,
        "total_tokens": 85,
    }

    quality_service = AsyncMock()
    quality_service.evaluate.return_value = {
        "extraction": next_eval_extraction,
        "input_tokens": 70,
        "output_tokens": 30,
        "total_tokens": 100,
    }

    service = ResearchIterationService(
        db_pool=MagicMock(),
        research_service=research_service,
        evidence_service=evidence_service,
        fact_checker_service=fact_checker_service,
        quality_service=quality_service,
    )

    result = await service.run(job_id, max_additional_iterations=2)

    assert result["initial_decision"] == "needs_more_research"
    assert result["final_decision"] == "ready_for_report"
    assert result["iterations_completed"] == 1
    assert status_updates == ["running", "completed"]
    assert iteration_updates == [1]