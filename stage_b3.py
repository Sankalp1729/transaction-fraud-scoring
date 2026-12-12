"""Retrospective fraud thresholds, calibrated alerts and held-out operating budgets."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from api import FEATURES, ROOT
from model_artifact import write_manifest
from phase3_cv import oof_scores, save, sha256
from train import make_model

PROTOCOL = "protocols/stage-b3.json"
PHASE3 = ROOT / "artifacts/phase3-fraud-2026-12-10.json"


def unix_bytes(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    if git("status", "--porcelain"):
        raise ValueError("Use a clean checkout with the frozen Stage B3 protocol.")
    commit = git("log", "-1", "--format=%H", "--", PROTOCOL).decode().strip()
    protocol = unix_bytes(ROOT / PROTOCOL)
    if protocol != git("show", f"{commit}:{PROTOCOL}"):
        raise ValueError("Protocol differs from the frozen commit.")
    return {"command": [Path(sys.executable).name, *sys.orig_argv[1:]], "source_commit": git("rev-parse", "HEAD").decode().strip(),
            "protocol_commit": commit, "protocol_sha256": hashlib.sha256(protocol).hexdigest(), "started_at_utc": utc(),
            "python": sys.version, "os": platform.platform(),
            "packages": {name: metadata.version(name) for name in
                         ("numpy", "pandas", "scikit-learn", "xgboost", "scipy", "joblib")}}


def operating_budget(y, scores, share):
    count = int(len(y) * share)
    chosen = np.argsort(-scores, kind="stable")[:count]
    found = int(y[chosen].sum())
    return {"share": share, "alerts": count, "fraud_found": found, "precision": found / count if count else 0.,
            "recall": found / int(y.sum()) if y.sum() else 0.}


def policy(y, scores, times, cutoff, config):
    selected, default = scores >= cutoff, scores >= .5
    difference = selected.astype(int) - default
    counts = pd.DataFrame({"false_alarms": difference * (1 - y), "misses": -difference * y})
    hours = counts.groupby(np.floor(times / 3600).astype(int)).sum().to_numpy()
    false_alarms, misses = hours.sum(axis=0).tolist()
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    samples = hours[rng.integers(len(hours), size=(config["bootstrap"]["draws"], len(hours)))].sum(axis=1)
    ratio = -false_alarms / misses if misses and -false_alarms / misses > 0 else None
    sweep = [{"miss_to_false_alarm_ratio": r, "chosen_minus_default_in_false_alarm_units": false_alarms + r * misses}
             for r in config["cost"]["miss_to_false_alarm_ratios"]]
    miss_cost, alarm_cost = (config["cost"][key] for key in ("primary_miss", "primary_false_alarm"))
    return {"cutoff": cutoff, "default": .5, "relative_break_even_ratio": ratio, "hours": len(hours),
            "chosen_minus_default_false_alarms": false_alarms, "chosen_minus_default_misses": misses,
            "assumed_miss_cost": miss_cost, "assumed_false_alarm_cost": alarm_cost,
            "primary_cost_delta": alarm_cost * false_alarms + miss_cost * misses,
            "primary_cost_delta_ci95": np.quantile(samples @ [alarm_cost, miss_cost], [.025, .975]).tolist(),
            "false_alarm_delta_ci95": np.quantile(samples[:, 0], [.025, .975]).tolist(), "cost_ratio_sweep": sweep}, samples


def load_data():
    path = ROOT / "data/creditcard.zip"
    expected = json.loads((ROOT / "data-sources.json").read_bytes())[path.name]
    if sha256(path) != expected["sha256"]:
        raise ValueError("Fraud dataset differs from the pin")
    with zipfile.ZipFile(path) as archive:
        with archive.open(next(name for name in archive.namelist() if name.endswith(".csv"))) as stream:
            data = pd.read_csv(stream, usecols=["Time", "Class", *FEATURES])
    return data.sort_values("Time", kind="stable", ignore_index=True), expected


def source_predictions(prior, development, holdout, boundary, output):
    previous = ROOT / prior["phase3_model"]
    raw = previous.parent / "holdout-scores.npz"
    oof_path = previous.parent / "development-oof.csv"
    if previous.exists() and raw.exists() and oof_path.exists():
        for path in (raw, oof_path):
            if sha256(path) != prior["evidence_sha256"][path.name]:
                raise ValueError(f"Saved Phase 3 scores differ from the receipt: {path.name}")
        with np.load(raw, allow_pickle=False) as scores:
            if not (np.array_equal(scores["times"], holdout.Time) and np.array_equal(scores["labels"], holdout.Class)):
                raise ValueError("Saved Phase 3 holdout alignment differs from the pinned source")
            held = scores["probability"]
        return pd.read_csv(oof_path), held, previous, "checksummed Phase 3 scores"
    oof, _ = oof_scores(development, boundary)
    estimator = make_model().fit(development[FEATURES].to_numpy(dtype=np.float32), development.Class.to_numpy(dtype=int))
    held = estimator.predict_proba(holdout[FEATURES].to_numpy(dtype=np.float32))[:, 1]
    model_path = output / "fraud_model_cv.joblib"
    joblib.dump({"model": estimator, "cutoff": prior["development"]["chosen_threshold"]}, model_path)
    write_manifest(model_path)
    return oof, held, model_path, "refit Phase 3 architecture from pinned data"


def reliability(y, scores):
    bins = np.minimum((scores * 10).astype(int), 9)
    return [{"lower_pd": i / 10, "upper_pd": (i + 1) / 10, "count": int((bins == i).sum()),
             "mean_pd": float(scores[bins == i].mean()) if (bins == i).any() else None,
             "fraud_rate": float(y[bins == i].mean()) if (bins == i).any() else None} for i in range(10)]


def run(output):
    config = json.loads((ROOT / PROTOCOL).read_bytes())
    record = provenance()
    output.mkdir(parents=True, exist_ok=False)
    data, source = load_data()
    prior = json.loads(PHASE3.read_bytes())
    boundary = prior["development"]["holdout_start"]
    cutoff = prior["development"]["chosen_threshold"]
    development, holdout = data.loc[data.Time < boundary], data.loc[data.Time >= boundary]
    y = holdout.Class.to_numpy(dtype=int)
    with threadpool_limits(limits=3):
        oof, raw, model_path, basis = source_predictions(prior, development, holdout, boundary, output)
        if not (oof.time < boundary).all():
            raise ValueError("Calibrator inputs include a holdout timestamp")
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof.score, oof.fraud)
        logistics = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=config["seed"]))
        logistics.fit(development[FEATURES], development.Class)
        forest = IsolationForest(n_estimators=120, max_samples=1024, n_jobs=3, random_state=config["seed"])
        forest.fit(development.loc[development.Class == 0, FEATURES])
        predictions = {"xgboost": raw, "logistic": logistics.predict_proba(holdout[FEATURES])[:, 1],
                       "isolation_forest": -forest.score_samples(holdout[FEATURES])}
    calibrated = calibrator.predict(raw)
    policy_result, samples = policy(y, raw, holdout.Time.to_numpy(), cutoff, config)
    pd.DataFrame(samples, columns=["false_alarms_delta", "misses_delta"]).to_csv(output / "hour-bootstrap.csv", index=False)
    curves = []
    operating = {}
    for name, prediction in predictions.items():
        precision, recall, _ = precision_recall_curve(y, prediction)
        curves.append(pd.DataFrame({"model": name, "precision": precision, "recall": recall}))
        operating[name] = {"ap": float(average_precision_score(y, prediction)),
                           "budgets": [operating_budget(y, prediction, share) for share in config["alert_shares"]]}
    pd.concat(curves).to_csv(output / "pr-curves.csv", index=False)
    result = {"status": "retrospective", "holdout_rows": len(y), "holdout_fraud": int(y.sum()),
              "phase3_basis": basis, "phase3_report_sha256": sha256(PHASE3), "data": source,
              "model_path": model_path.relative_to(ROOT).as_posix(), "model_sha256": sha256(model_path),
              "policy": policy_result, "operating": operating,
              "calibration": {"oof_rows": len(oof), "raw_brier": float(brier_score_loss(y, raw)),
                              "isotonic_brier": float(brier_score_loss(y, calibrated)),
                              "raw_reliability": reliability(y, raw), "isotonic_reliability": reliability(y, calibrated)},
              "evidence_sha256": {name: sha256(output / name) for name in ("hour-bootstrap.csv", "pr-curves.csv")},
              "provenance": {**record, "seed": config["seed"], "bootstrap_seed": config["bootstrap"]["seed"],
                             "finished_at_utc": utc()}}
    save(output / "metrics.json", result)
    print(json.dumps({"output": output.relative_to(ROOT).as_posix(), "policy": policy_result,
                      "ap": {name: arm["ap"] for name, arm in operating.items()}}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.output.resolve())
