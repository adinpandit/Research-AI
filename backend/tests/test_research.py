from unittest.mock import AsyncMock

import pytest

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.main import app

from app.api.dependencies import get_research_service

from app.schemas.research import (
    ResearchBrief,
    ResearchBriefResult,
    ResearchSearchResult,
    ResearchSourcesResult,
    SearchSource,
    ProcessedSource,
)


@pytest.fixture
def fake_research_service():

    brief = ResearchBrief(
        title="AI Agents in Software Engineering",
        executive_summary=(
            "Research about autonomous AI agents."
        ),
        research_objectives=[
            "Understand AI agents",
            "Evaluate their impact",
        ],
        key_questions=[
            "How do AI agents affect software development?"
        ],
        scope_inclusions=[
            "AI coding agents",
            "Autonomous development",
        ],
        scope_exclusions=[
            "General AI history",
        ],
        suggested_search_queries=[
            "AI agents in software engineering",
            "AI coding agents productivity",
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

    service.search_research.return_value = (
        ResearchSearchResult(
            brief=brief,
            model="gpt-4.1-mini",
            search_queries=[
                "AI agents in software engineering",
            ],
            sources=[
                SearchSource(
                    query="AI agents in software engineering",
                    title="AI Agents Research",
                    url="https://example.com/ai-agents",
                    content="Research about AI agents.",
                    score=0.95,
                ),
            ],
            total_sources=1,
        )
    )

    service.extract_research_sources.return_value = (
        ResearchSourcesResult(
            brief=brief,
            model="gpt-4.1-mini",
            search_queries=[
                "AI agents in software engineering",
            ],
            sources=[
                ProcessedSource(
                    query="AI agents in software engineering",
                    title="AI Agents Research",
                    url="https://example.com/ai-agents",
                    content=(
                        "AI agents can automate certain "
                        "software development tasks."
                    ),
                    score=0.95,
                    word_count=10,
                    character_count=79,
                    extraction_status="success",
                ),
            ],
            total_sources=1,
            successful_extractions=1,
            failed_extractions=0,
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
                    "query": "Research AI agents in software engineering",
                    "depth": 2,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert data["brief"]["title"] == (
            "AI Agents in Software Engineering"
        )

        assert data["model"] == "gpt-4.1-mini"

        fake_research_service.create_research_brief.assert_awaited_once()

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
                "query": "Research AI agents in software engineering",
                "depth": 10,
            },
        )

    assert response.status_code == 422


def test_research_service_unavailable():

    def unavailable_service():

        raise HTTPException(
            status_code=503,
            detail="Research service is not configured.",
        )

    app.dependency_overrides[get_research_service] = (
        unavailable_service
    )

    try:

        with TestClient(app) as client:

            response = client.post(
                "/api/v1/research/brief",
                json={
                    "query": "Research AI agents in software engineering",
                    "depth": 2,
                },
            )

        assert response.status_code == 503

    finally:

        app.dependency_overrides.clear()


def test_search_research(fake_research_service):

    app.dependency_overrides[get_research_service] = (
        lambda: fake_research_service
    )

    try:

        with TestClient(app) as client:

            response = client.post(
                "/api/v1/research/search",
                json={
                    "query": "Research AI agents in software engineering",
                    "depth": 3,
                    "max_results": 5,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert data["total_sources"] == 1

        assert len(data["sources"]) == 1

        fake_research_service.search_research.assert_awaited_once()

    finally:

        app.dependency_overrides.clear()


def test_extract_research_sources(fake_research_service):

    app.dependency_overrides[get_research_service] = (
        lambda: fake_research_service
    )

    try:

        with TestClient(app) as client:

            response = client.post(
                "/api/v1/research/extract",
                json={
                    "query": "Research AI agents in software engineering",
                    "depth": 3,
                    "max_results": 5,
                    "max_sources": 10,
                    "extract_depth": "basic",
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert data["total_sources"] == 1

        assert data["successful_extractions"] == 1

        assert data["failed_extractions"] == 0

        assert data["sources"][0]["extraction_status"] == "success"

        assert data["sources"][0]["word_count"] == 10

        fake_research_service.extract_research_sources.assert_awaited_once_with(
            query="Research AI agents in software engineering",
            depth=3,
            max_results=5,
            max_sources=10,
            extract_depth="basic",
        )

    finally:

        app.dependency_overrides.clear()


def test_extract_invalid_max_sources():

    with TestClient(app) as client:

        response = client.post(
            "/api/v1/research/extract",
            json={
                "query": "Research AI agents in software engineering",
                "depth": 3,
                "max_results": 5,
                "max_sources": 25,
                "extract_depth": "basic",
            },
        )

    assert response.status_code == 422


def test_extract_invalid_depth():

    with TestClient(app) as client:

        response = client.post(
            "/api/v1/research/extract",
            json={
                "query": "Research AI agents in software engineering",
                "depth": 3,
                "max_results": 5,
                "max_sources": 10,
                "extract_depth": "invalid",
            },
        )

    assert response.status_code == 422