import json
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
import xgboost
from fastapi.testclient import TestClient
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from xgboost import XGBClassifier

from api import FEATURES, ROOT, app
from model_artifact import write_manifest

ARTIFACTS = ROOT / "artifacts"
MISS_COST = 100
FALSE_ALARM_COST = 5


def make_model():
    return XGBClassifier(n_estimators=320, max_depth=4, learning_rate=.05, subsample=.85,
                         colsample_bytree=.85, min_child_weight=5, scale_pos_weight=8,
                         random_state=42, n_jobs=3, tree_method="hist")


def rates(target, predicted):
    tn, fp, fn, tp = map(int, confusion_matrix(target, predicted, labels=[0, 1]).ravel())
    return {"true_negatives": tn, "false_positives": fp, "false_negatives": fn, "true_positives": tp,
            "threshold_cost_units": int(MISS_COST * fn + FALSE_ALARM_COST * fp),
            "precision": tp / (tp + fp) if tp + fp else 0.,
            "recall": tp / (tp + fn) if tp + fn else 0.}


def choose_threshold(y, scores):
    ordered = np.argsort(-scores, kind="stable")
    labels = y[ordered]
    probabilities = scores[ordered]
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    cost = (labels.sum() - tp) * MISS_COST + fp * FALSE_ALARM_COST
    last_at_score = np.r_[np.diff(probabilities) != 0., True]
    candidates = np.flatnonzero(last_at_score)
    best = candidates[cost[candidates].argmin()]
    if cost[best] >= MISS_COST * labels.sum():
        return float(np.nextafter(probabilities.max(), np.float32(np.inf)))
    return float(probabilities[best])


def latency(X):
    pool = np.random.default_rng(42).choice(len(X), size=350, replace=False)
    bodies = [{"components": X[i, :-1].astype(float).tolist(), "amount": float(X[i, -1])} for i in pool]
    times = []
    with TestClient(app) as client:
        client.get("/health").raise_for_status()
        for i, body in enumerate(bodies):
            start = time.perf_counter_ns()
            response = client.post("/score", json=body)
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
            response.raise_for_status()
            if i >= 50:
                times.append(elapsed_ms)
        invalid = client.post("/score", json={"components": [], "amount": -1})
        assert invalid.status_code == 422
    return {"warmup_requests": 50, "measured_requests": len(times), "p50_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)), "transport": "local FastAPI ASGI TestClient"}


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT / "data" / "creditcard.zip") as archive:
        csv = next(name for name in archive.namelist() if name.endswith(".csv"))
        with archive.open(csv) as stream:
            data = pd.read_csv(stream)
    data = data.sort_values("Time", kind="stable").reset_index(drop=True)
    val_start, test_start = data.Time.iloc[[int(len(data)*.6), int(len(data)*.8)]]
    first, later = data.Time < val_start, data.Time >= test_start
    X = data[FEATURES].to_numpy(dtype=np.float32)
    y = data.Class.to_numpy(dtype=int)
    model = make_model()
    model.fit(X[first], y[first])
    validation = ~first & ~later
    val_probability = model.predict_proba(X[validation])[:, 1]
    cutoff = choose_threshold(y[validation], val_probability)
    target = y[later]
    predicted = model.predict_proba(X[later])[:, 1]
    cost_flag, standard_flag = predicted >= cutoff, predicted >= .5
    only_cost_correct = int(((cost_flag == target) & (standard_flag != target)).sum())
    only_default_correct = int(((standard_flag == target) & (cost_flag != target)).sum())
    discordant = only_cost_correct + only_default_correct
    p_value = binomtest(only_cost_correct, discordant, p=.5).pvalue if discordant else 1.
    joblib.dump({"model": model, "cutoff": cutoff, "xgboost_version": xgboost.__version__},
                ARTIFACTS / "fraud_model.joblib")
    write_manifest(ARTIFACTS / "fraud_model.joblib")
    precision, recall, _ = precision_recall_curve(target, predicted)
    pd.DataFrame({"precision": precision, "recall": recall}).to_csv(ARTIFACTS / "precision_recall.csv", index=False)
    results = {"dataset": "Worldline and ULB Credit Card Fraud Detection", "transactions": len(data),
               "frauds": int(y.sum()), "fraud_rate": float(y.mean()), "training_rows": int(first.sum()),
               "validation_rows": int(validation.sum()), "holdout_rows": int(later.sum()),
               "holdout_frauds": int(target.sum()), "holdout_pr_auc_average_precision": average_precision_score(target, predicted),
               "false_positive_cost": FALSE_ALARM_COST, "false_negative_cost": MISS_COST,
               "threshold": cutoff, "holdout_cost_threshold": rates(target, cost_flag),
               "holdout_default_threshold": rates(target, standard_flag), "default_threshold": .5,
               "mcnemar": {"only_cost_threshold_correct": only_cost_correct,
                           "only_default_threshold_correct": only_default_correct,
                           "exact_two_sided_p_value": p_value},
               "api_latency": latency(X[later])}
    sample = {"components": X[later][0, :-1].tolist(), "amount": float(X[later][0, -1])}
    (ARTIFACTS / "example.json").write_text(json.dumps(sample, indent=2), encoding="utf-8")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
