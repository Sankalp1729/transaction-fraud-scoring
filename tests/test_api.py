from fastapi.testclient import TestClient

from api import app


def test_root_reaches_browser_tester():
    client = TestClient(app)
    assert client.get("/", follow_redirects=False).headers["location"] == "/docs"
    assert client.get("/docs").status_code == 200


def test_api_rejects_missing_scoring_features():
    assert TestClient(app).post("/score", json={}).status_code == 422
