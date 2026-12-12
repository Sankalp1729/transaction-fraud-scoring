# Transaction Fraud Scoring

## Stage B3 retrospective operating review

The frozen time-CV threshold caught two more frauds and raised false alarms by 25. The point estimates break even at 12.5:1 missed-fraud to false-alarm cost. At assumed costs 100 and 5, the cost change was -75 units, with a paired elapsed-hour 95% interval of [-490, 160]. The saving is smaller than the assumed cost of one missed fraud. The false-alarm increase interval was [17, 34]. The uncertainty calculation uses eight holdout hours.

| Model | Holdout AP |
|---|---:|
| xgboost | 0.7952 |
| logistic | 0.7373 |
| isolation forest | 0.0413 |

| Queue share | XGBoost precision / recall | Logistic precision / recall | Isolation forest precision / recall |
|---|---:|---:|---:|
| 0.05% | 100.0% / 37.3% | 96.4% / 36.0% | 0.0% / 0.0% |
| 0.10% | 96.4% / 72.0% | 80.4% / 60.0% | 0.0% / 0.0% |
| 0.20% | 52.2% / 78.7% | 53.1% / 80.0% | 0.9% / 1.3% |
| 0.50% | 22.2% / 84.0% | 21.8% / 82.7% | 4.9% / 18.7% |

Isotonic calibration fitted on expanding-window out-of-fold scores changed Brier from 0.000427 to 0.000400. [Reliability bins and cost sweep](reports/stage-b3-2026-12-12.json) · [Precision–recall chart](reports/stage-b3-pr-2026-12-12.png)

### Loopback HTTP

| Concurrency | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| 1 | 9.24 | 12.14 | 13.20 |
| 8 | 30.71 | 51.79 | 77.90 |

Each run used 1,000 requests after warm-up against one Uvicorn worker with the verified fitted model on 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz. The earlier in-process latency is historical. [HTTP receipt](reports/stage-b3-http-2026-12-12.json) · [Frozen protocol](protocols/stage-b3.json)

Reproduce from a clean checkout with the locked environment using `python fetch_data.py`, `python stage_b3.py --output runtime/stage-b3-reproduction`, and `python benchmark_http.py --run runtime/stage-b3-reproduction`. [Stage B3 learning notes](docs/LEARN/stage-b3.md)

## Problem

A class-weighted XGBoost model, cost-based alert threshold and single-request FastAPI scoring API.

## Decision

Choose which scores to send to manual review. The current comparison charges 100 units per missed fraud and 5 per false alarm. The 75-unit difference is below one missed fraud, so the cost result is inconclusive. A 5:1 to 500:1 ratio sweep is planned.

## Results

The [Worldline and ULB credit card dataset](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) contains 284,807 transactions and 492 frauds (0.173%). The model uses anonymised components and amount. Four expanding chronological folds produced 136,710 out-of-fold scores on development. The threshold minimized assumed cost on those scores. The final model used all pre-holdout data and scored the 56,962 later transactions and 75 frauds in one pass. [Frozen protocol](PHASE3_PROTOCOL.md)

Holdout average precision was 0.7952. The cross-validation threshold caught two additional frauds and generated 25 additional false alarms against the default. The comparison priced a missed fraud at 100 units and a false alarm at 5 units.

| Holdout threshold on the same final fit | False alarms | Missed frauds | Precision | Recall | Assumed cost units |
| --- | ---: | ---: | ---: | ---: | ---: |
| Time-CV 0.1131 | 34 | 16 | 63.4% | 78.7% | 1,770 |
| Default 0.5000 | 9 | 18 | 86.4% | 76.0% | 1,845 |

The default made fewer classification errors overall. McNemar's paired test favoured it on 25 of 27 disagreements. The assumed cost can still favour the time-CV threshold because a missed fraud carries greater weight. The earlier single-validation study cost 1,910 units at its tuned threshold and 1,845 at default. Its 4.44 ms p95 came from the original local ASGI benchmark. [Historical results](artifacts/metrics.json)

## What did not work

The earlier tuned threshold cost more than default. In Phase 3 the default made fewer classification errors and the cost advantage of the tuned threshold depended on the missed-fraud price.

## Limitations

The dataset covers two days and uses anonymised inputs. The historical latency was measured in process. The cost comparison has no confidence interval yet.

## Reproduce in three commands

```powershell
python -m pip install --require-hashes -r requirements-lock.txt
python fetch_data.py
python phase3_cv.py
```

Set `FRAUD_MODEL_ARTIFACT` to the new run's model, start `python -m uvicorn api:app --host 127.0.0.1 --port 8001`, and open [FastAPI Swagger UI](http://127.0.0.1:8001/docs) or post the sample.

```powershell
$body = @{components = @(0.0) * 28; amount = 50.0} | ConvertTo-Json -Compress
Invoke-RestMethod http://127.0.0.1:8001/score -Method Post -ContentType application/json -Body $body
```

The API expects the benchmark's 28 ordered components and transaction amount. The environment setting above selects the new local bundle. The Docker recipe builds a synthetic fixture model and verifies it at runtime on port 8105. Build it with `docker build -t transaction-fraud .`.

## Evidence index

- [Phase 3 folds, selected threshold and holdout result](artifacts/phase3-fraud-2026-12-10.json)
- [Expanding-window cross-validation script](phase3_cv.py)
- The dated run directory contains the threshold freeze, holdout receipt, precision–recall coordinates and fitted model.
- [Historical threshold and latency evidence](artifacts/metrics.json) and [historical chart](artifacts/results.png)

## Standalone checkout

The data fetcher restores the pinned benchmark archive. For independent reproduction, run `python fetch_data.py` followed by `python phase3_cv.py` from a clean checkout of the executable commit in the Phase 3 report. Use the report generated by that run to find its model path. The phase command opens the holdout once per frozen protocol and input snapshot.

## Data licences

Worldline and ULB publisher metadata states “Database: Open Database, Contents: Database Contents”. MIT applies to project code. [Publisher metadata](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) · [ODbL](https://opendatacommons.org/licenses/odbl/1-0/) · [Database Contents Licence](https://opendatacommons.org/licenses/dbcl/1-0/)

## Model artifact integrity

Joblib deserializes pickle. Use artifacts and manifests from a trusted local training run. For a known older artifact, `python -m model_artifact path/to/model.joblib` creates its adjacent SHA-256 manifest. The digest verifies the bytes read from disk before the API deserializes them.

## AI assistance

Codex assisted with code, documentation and local tests. Saved reports record the commands and measured results. Codex also assisted with the synthetic smoke checks and Stage A packaging.

[Stage A smoke protocol](docs/STAGE-A-SMOKE.md) · [Learning notes](docs/LEARN/stage-a.md).
