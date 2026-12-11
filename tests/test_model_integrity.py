import joblib
from fastapi.testclient import TestClient

from api import app
from model_artifact import write_manifest


def test_health_rejects_missing_and_mismatched_model_receipts(tmp_path, monkeypatch):
    path = tmp_path / "fixture.joblib"
    monkeypatch.setenv("FRAUD_MODEL_ARTIFACT", str(path))
    joblib.dump({"fixture": True}, path)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        write_manifest(path)
        assert client.get("/health").status_code == 200
        path.write_bytes(b"modified bytes")
        assert client.get("/health").status_code == 503
