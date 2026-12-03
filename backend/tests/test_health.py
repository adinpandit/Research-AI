
from fastapi.testclient import TestClient

from app.main import app


def test_root_endpoint():

    with TestClient(app) as client:

        response = client.get("/")

        assert response.status_code == 200

        assert response.json()["message"] == "Welcome to Research AI"


def test_health_endpoint():

    with TestClient(app) as client:

        response = client.get("/api/health/")

        assert response.status_code == 200

        assert response.json()["status"] == "healthy"


def test_readiness_endpoint():

    with TestClient(app) as client:

        response = client.get("api/health/ready")

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "ready"


def test_health_service_name():

    with TestClient(app) as client:

        response = client.get("api/health/")

        assert response.json()["service"] == "Research AI"
