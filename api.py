from os import environ
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from model_artifact import ModelIntegrityError, load_model

ROOT = Path(__file__).resolve().parent
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
app = FastAPI(title="Transaction Fraud Scoring", version="1.0")


class Transaction(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={"examples": [{"components": [0.0] * 28, "amount": 50.0}]},
    )
    components: Annotated[list[float], Field(min_length=28, max_length=28)]
    amount: float = Field(ge=0)


def bundle():
    path = Path(environ.get("FRAUD_MODEL_ARTIFACT", "artifacts/fraud_model.joblib"))
    try:
        return load_model(ROOT / path)
    except ModelIntegrityError as error:
        raise HTTPException(503, "The fraud model failed integrity verification.") from error


@app.get("/health")
def health():
    bundle()
    return {"status": "ok"}


@app.post("/score")
def score(transaction: Transaction):
    artifact = bundle()
    row = np.asarray([transaction.components + [transaction.amount]], dtype=np.float32)
    risk = float(artifact["model"].predict_proba(row)[0, 1])
    return {"fraud_score": risk, "review": risk >= artifact["cutoff"]}


@app.get("/", include_in_schema=False)
def browser_tester():
    from fastapi.responses import RedirectResponse

    return RedirectResponse("/docs")
