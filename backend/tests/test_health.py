from fastapi.testclient import TestClient

from app.main import app


def test_root_endpoint():

    with TestClient(app) as client:

        response = client.get("/")

        assert response.status_code == 200

        data = response.json()

        assert data["name"] == "Research AI"
        assert data["status"] == "running"


def test_health_endpoint():

    with TestClient(app) as client:

        response = client.get("/health/")

        assert response.status_code == 200


def test_readiness_endpoint():

    with TestClient(app) as client:

        response = client.get("/health/ready")

        assert response.status_code == 200

        assert response.json()["status"] == "ready"