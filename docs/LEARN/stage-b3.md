# Stage B3 learning notes

Frozen time-CV thresholds, paired hourly resampling and real loopback HTTP make the cost and delivery claims inspectable. Alert queues hold capacity fixed, while isotonic calibration uses development out-of-fold scores.

## Interview questions

1. Why is the break-even ratio 12.5? Two fewer misses pay for 25 extra alerts at 25/2 units per false alarm.
2. What stays fixed in the bootstrap? The fitted model and thresholds. Hours are drawn in pairs so both policies face the same transactions.
3. Why can p95 rise with concurrency? Queueing and contention add waiting in the single-worker server even when the model is unchanged.

## Break-it exercises

Set equal scores in the alert-queue test and predict the selected rows. Swap the assumed costs and verify the sign of the cost delta. Run HTTP concurrency 1 and 8 and compare the distributions.

## Whiteboard sketch

```text
Pinned transactions → development folds → frozen thresholds
Held-out scores → identical hourly blocks → cost and alert intervals
Validation OOF predictions → isotonic mapping → reliability on holdout
Fixed review capacity → compare XGBoost, logistic and isolation forest
Saved fitted model → Uvicorn loopback → request latency
```
