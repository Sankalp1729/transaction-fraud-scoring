"""Train and score the Stage A synthetic fraud fixture locally."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
from fastapi.testclient import TestClient

from api import FEATURES, app
from model_artifact import write_manifest
from train import choose_threshold, make_model

SEED = 42
ROWS = 1200


def smoke(output):
    rng = np.random.default_rng(SEED)
    inputs = rng.normal(size=(ROWS, len(FEATURES))).astype(np.float32)
    inputs[:, -1] = rng.lognormal(3, 1, ROWS)
    labels = (inputs[:, 0] + .5 * inputs[:, 1] + rng.normal(size=ROWS) > 1.6).astype(int)
    model = make_model().set_params(n_estimators=24, n_jobs=1)
    model.fit(inputs[:960], labels[:960])
    cutoff = choose_threshold(labels[960:], model.predict_proba(inputs[960:])[:, 1])
    output.mkdir(parents=True)
    path = output / "fraud_model.joblib"
    joblib.dump({"model": model, "cutoff": cutoff, "model_basis": "synthetic_fixture"}, path)
    checksum = write_manifest(path)
    os.environ["FRAUD_MODEL_ARTIFACT"] = str(path.resolve())
    with TestClient(app) as client:
        client.get("/health").raise_for_status()
        result = client.post("/score", json={"components": inputs[960, :-1].tolist(),
                                            "amount": float(inputs[960, -1])})
        result.raise_for_status()
        assert 0 <= result.json()["fraud_score"] <= 1
    print(json.dumps({"data_basis": "synthetic smoke fixture", "seed": SEED, "rows": len(inputs),
                      "train_rows": 960, "api_score": "pass", "model_sha256": checksum}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    smoke(parser.parse_args().output)
