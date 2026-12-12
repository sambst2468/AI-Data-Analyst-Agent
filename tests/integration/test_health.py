from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_endpoint_returns_ok_without_auth() -> None:
    settings = Settings(_env_file=None, api_key="required-secret-key")
    app = create_app(settings=settings)
    client = TestClient(app)

    response = client.get("/api/v1/health", headers={"X-Request-ID": "health-check-1"})
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["X-Request-ID"] == "health-check-1"


def test_health_only_mounted_under_api_v1() -> None:
    app = create_app(settings=Settings(_env_file=None))
    client = TestClient(app)

    root_health = client.get("/health")
    assert root_health.status_code == 404
    assert root_health.json()["error"]["code"] == "HTTP_404"


def test_health_generates_request_id_for_invalid_header() -> None:
    app = create_app(settings=Settings(_env_file=None))
    client = TestClient(app)

    response = client.get("/api/v1/health", headers={"X-Request-ID": "bad header!"})
    assert response.status_code == 200
    generated_id = response.headers["X-Request-ID"]
    assert generated_id != "bad header!"
    assert len(generated_id) == 32
