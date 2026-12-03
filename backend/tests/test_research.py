
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException

from app.main import app
from app.api.dependencies import get_research_service

from app.schemas.research import (
    ResearchBrief,
    ResearchBriefResult,
)


@pytest.fixture
def fake_research_service():

    brief = ResearchBrief(
        title="Artificial Intelligence in Healthcare",

        executive_summary=(
            "An overview of AI applications "
            "and challenges in healthcare."
        ),

        research_objectives=[
            "Understand current AI applications",
            "Evaluate clinical benefits and risks",
        ],

        key_questions=[
            "How is AI used in medical diagnosis?",
            "What are the major implementation challenges?",
        ],

        scope_inclusions=[
            "Medical imaging",
            "Clinical decision support",
        ],

        scope_exclusions=[
            "Unrelated consumer applications",
        ],

        suggested_search_queries=[
            "AI healthcare applications",
            "AI medical diagnosis research",
        ],
    )

    service = AsyncMock()

    service.create_research_brief.return_value = (
        ResearchBriefResult(
            brief=brief,
            model="gpt-4.1-mini",
            input_tokens=500,
            output_tokens=300,
            total_tokens=800,
        )
    )

    return service


def test_generate_research_brief(fake_research_service):

    app.dependency_overrides[get_research_service] = (
        lambda: fake_research_service
    )

    try:

        with TestClient(app) as client:

            response = client.post(
                "/api/v1/research/brief",
                json={
                    "query": (
                        "Research AI applications "
                        "in healthcare"
                    ),
                    "depth": 2,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert (
            data["brief"]["title"]
            == "Artificial Intelligence in Healthcare"
        )

        assert data["model"] == "gpt-4.1-mini"

        assert data["input_tokens"] == 500
        assert data["output_tokens"] == 300
        assert data["total_tokens"] == 800

        fake_research_service.create_research_brief.assert_awaited_once_with(
            query="Research AI applications in healthcare",
            depth=2,
        )

    finally:

        app.dependency_overrides.clear()


def test_research_query_too_short():

    with TestClient(app) as client:

        response = client.post(
            "/api/v1/research/brief",
            json={
                "query": "AI",
                "depth": 2,
            },
        )

    assert response.status_code == 422


def test_research_invalid_depth():

    with TestClient(app) as client:

        response = client.post(
            "/api/v1/research/brief",
            json={
                "query": "Research AI applications in healthcare",
                "depth": 10,
            },
        )

    assert response.status_code == 422


def test_research_missing_query():

    with TestClient(app) as client:

        response = client.post(
            "/api/v1/research/brief",
            json={
                "depth": 2,
            },
        )

    assert response.status_code == 422


def test_research_service_unavailable():

    def unavailable_service():

        raise HTTPException(
            status_code=503,
            detail="LLM service is not configured.",
        )

    app.dependency_overrides[get_research_service] = (
        unavailable_service
    )

    try:

        with TestClient(app) as client:

            response = client.post(
                "/api/v1/research/brief",
                json={
                    "query": "Research AI applications in healthcare",
                    "depth": 2,
                },
            )

        assert response.status_code == 503

        assert response.json()["detail"] == (
            "LLM service is not configured."
        )

    finally:

        app.dependency_overrides.clear()
