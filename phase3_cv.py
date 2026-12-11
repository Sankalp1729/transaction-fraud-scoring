"""Select the fraud alert threshold using expanding-window out-of-fold scores."""

import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, precision_recall_curve

from api import FEATURES, ROOT
from model_artifact import write_manifest
from train import ARTIFACTS, FALSE_ALARM_COST, MISS_COST, choose_threshold, make_model, rates

FROZEN = "def51f65b4391e25d6e0fbaf0390bad394a72b3f"
FRACTIONS = (.40, .55, .70, .85)
DEFAULT = .5


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def time_folds(times, holdout_start):
    boundaries = [times[int(len(times) * f)] for f in FRACTIONS]
    bounds = [*boundaries, holdout_start]
    if not np.all(np.diff(bounds) > 0):
        raise ValueError("Development boundaries must have distinct increasing timestamps.")
    return [(np.flatnonzero(times < start), np.flatnonzero((times >= start) & (times < end)))
            for start, end in zip(bounds[:-1], bounds[1:])]


def oof_scores(development, holdout_start):
    times = development["Time"].to_numpy()
    features = development[FEATURES].to_numpy(dtype=np.float32)
    labels = development["Class"].to_numpy(dtype=int)
    blocks, summaries = [], []
    for fold, (train, validation) in enumerate(time_folds(times, holdout_start), 1):
        if np.unique(labels[train]).size != 2 or np.unique(labels[validation]).size != 2:
            raise ValueError(f"Both classes are needed in the training and validation portions of fold {fold}.")
        model = make_model().fit(features[train], labels[train])
        scores = model.predict_proba(features[validation])[:, 1]
        blocks.append(pd.DataFrame({"fold": fold, "time": times[validation], "score": scores, "fraud": labels[validation]},
                                   index=validation))
        summaries.append({"fold": fold, "training_rows": len(train), "training_fraud": int(labels[train].sum()),
                          "latest_training_time": float(times[train[-1]]),
                          "first_validation_time": float(times[validation[0]]),
                          "last_validation_time": float(times[validation[-1]]), "validation_rows": len(validation),
                          "validation_fraud": int(labels[validation].sum())})
        print(f"Completed development fold {fold}.", flush=True)
    return pd.concat(blocks, verify_integrity=True), summaries


def paired_threshold_results(labels, probability, cutoff):
    selected, default = probability >= cutoff, probability >= DEFAULT
    only_selected = int(((selected == labels) & (default != labels)).sum())
    only_default = int(((default == labels) & (selected != labels)).sum())
    discordance = only_selected + only_default
    return {"chosen_threshold": rates(labels, selected), "default_threshold": rates(labels, default),
            "mcnemar": {"only_chosen_correct": only_selected, "only_default_correct": only_default,
                        "exact_two_sided_p_value": float(binomtest(only_selected, discordance).pvalue) if discordance else 1.0}}


def main():
    final = ARTIFACTS / f"phase3-fraud-{datetime.now().astimezone().date()}.json"
    if final.exists():
        raise FileExistsError(final)
    protocol = git("show", f"{FROZEN}:PHASE3_PROTOCOL.md")
    if git("status", "--porcelain") or git("show", "HEAD:PHASE3_PROTOCOL.md") != protocol:
        raise ValueError("Run from a clean checkout with the frozen fraud protocol.")
    archive = ROOT / "data" / "creditcard.zip"
    input_pin = json.loads((ROOT / "data-sources.json").read_bytes())[archive.name]
    if sha256(archive) != input_pin["sha256"]:
        raise ValueError("Fraud archive does not match the input pin.")
    prior_path = ARTIFACTS / "metrics.json"
    prior = json.loads(prior_path.read_bytes())
    digest = hashlib.sha256(protocol).hexdigest()
    study = hashlib.sha256(f"{digest}:{input_pin['sha256']}".encode()).hexdigest()
    guard = ROOT / "runtime" / f"phase3-fraud-{study}-holdout-opened.json"
    if guard.exists():
        raise FileExistsError("This threshold protocol and input snapshot already opened the holdout.")
    guard.parent.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc)
    run = ARTIFACTS / now.strftime("phase3-fraud-run-%Y%m%dT%H%M%S.%fZ")
    run.mkdir()
    provenance = {"command": ["python.exe", *sys.orig_argv[1:]], "git_commit": git("rev-parse", "HEAD").decode().strip(),
                  "protocol_commit": FROZEN, "protocol_sha256": digest, "model_seed": 42, "started_at_utc": now.isoformat(),
                  "python": sys.version, "os": platform.platform(), "input": {"file": archive.name, **input_pin},
                  "packages": {name: metadata.version(name) for name in
                               ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "joblib", "fastapi", "httpx")},
                  "run_directory": run.relative_to(ROOT).as_posix(), "prior_result_sha256": sha256(prior_path)}
    save(run / "run-start.json", provenance)
    print(f"Run evidence {provenance['run_directory']}", flush=True)
    with zipfile.ZipFile(archive) as source:
        with source.open(next(name for name in source.namelist() if name.endswith(".csv"))) as stream:
            timeline = pd.read_csv(stream, usecols=["Time", *FEATURES, "Class"])
    timeline = timeline.sort_values("Time", kind="stable", ignore_index=True)
    boundary = float(timeline["Time"].iloc[int(len(timeline) * .8)])
    development = timeline.loc[timeline["Time"] < boundary]
    if len(timeline) - len(development) != prior["holdout_rows"]:
        raise ValueError("Holdout row count differs from the original chronological split.")
    oof, folds = oof_scores(development, boundary)
    cutoff = choose_threshold(oof["fraud"].to_numpy(), oof["score"].to_numpy())
    for fold, (_, block) in zip(folds, oof.groupby("fold", sort=True), strict=True):
        fold["cv_threshold"] = rates(block["fraud"], block["score"] >= cutoff)
        fold["default_threshold"] = rates(block["fraud"], block["score"] >= DEFAULT)
    overview = {"development_rows": len(development), "holdout_start": boundary, "out_of_fold_rows": len(oof),
                "out_of_fold_fraud": int(oof["fraud"].sum()), "folds": folds, "chosen_threshold": cutoff,
                "assumed_miss_cost": MISS_COST, "assumed_false_alarm_cost": FALSE_ALARM_COST,
                "out_of_fold_cost_threshold": rates(oof["fraud"], oof["score"] >= cutoff),
                "out_of_fold_default_threshold": rates(oof["fraud"], oof["score"] >= DEFAULT)}
    oof.to_csv(run / "development-oof.csv", index=False, mode="x", lineterminator="\n")
    save(run / "threshold-freeze.json", {"provenance": provenance, "development": overview,
                                         "selection_completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                         "development_oof_sha256": sha256(run / "development-oof.csv")})
    print(f"Development cutoff frozen at {cutoff:.8f}. Fitting final development model.", flush=True)
    model = make_model().fit(development[FEATURES].to_numpy(dtype=np.float32), development["Class"].to_numpy(dtype=int))
    fitted = run / "fraud_model_cv.joblib"
    with fitted.open("xb") as stream:
        joblib.dump({"model": model, "cutoff": cutoff, "xgboost_version": metadata.version("xgboost")}, stream)
    write_manifest(fitted)
    receipt = {"opened_at_utc": datetime.now(timezone.utc).isoformat(), "provenance": provenance,
               "threshold_freeze_sha256": sha256(run / "threshold-freeze.json"), "model_sha256": sha256(fitted)}
    save(guard, receipt)
    save(run / "holdout-opened.json", receipt)
    holdout = timeline.loc[timeline["Time"] >= boundary]
    print("Scoring the holdout once with the frozen cutoff.", flush=True)
    probability = model.predict_proba(holdout[FEATURES].to_numpy(dtype=np.float32))[:, 1]
    labels = holdout["Class"].to_numpy(dtype=int)
    with (run / "holdout-scores.npz").open("xb") as stream:
        np.savez_compressed(stream, probability=probability, labels=labels, times=holdout["Time"].to_numpy())
    precision, recall, _ = precision_recall_curve(labels, probability)
    pd.DataFrame({"precision": precision, "recall": recall}).to_csv(run / "holdout-pr-curve.csv", index=False,
                                                                    mode="x", lineterminator="\n")
    holdout_result = {"rows": len(holdout), "fraud": int(labels.sum()), "average_precision": float(average_precision_score(labels, probability)),
                      **paired_threshold_results(labels, probability, cutoff)}
    result = {"provenance": provenance, "development": overview, "holdout": holdout_result,
              "default_threshold": DEFAULT, "phase3_model": fitted.relative_to(ROOT).as_posix(),
              "prior_single_validation": {k: prior[k] for k in ("training_rows", "validation_rows", "holdout_rows",
                   "threshold", "holdout_pr_auc_average_precision", "holdout_cost_threshold", "holdout_default_threshold", "mcnemar")},
              "evidence_sha256": {name: sha256(run / name) for name in ("threshold-freeze.json", "holdout-opened.json",
                                  "development-oof.csv", "holdout-scores.npz", "holdout-pr-curve.csv")}}
    save(final, result)
    save(run / "run.json", {**provenance, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                            "report": final.relative_to(ROOT).as_posix(), "report_sha256": sha256(final),
                            "holdout_prediction_calls": 1, "threshold_freeze_sha256": receipt["threshold_freeze_sha256"]})
    print(f"Saved {final.relative_to(ROOT)}.", flush=True)


if __name__ == "__main__":
    main()
