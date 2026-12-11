# Stage A smoke protocol

This fixture covers 1200 generated transaction rows. Seed 42. Fit a small 24-tree configuration of the existing classifier on the first 960 rows. Use the last 240 to exercise the threshold selector. Score a fixture transaction through the verified artifact.

The run checks the production-shaped entry points on fixture inputs. Historical benchmark JSON stays archived and available for comparison. This smoke command uses no external training dataset.

```sh
python smoke_train.py --output runtime/stage-a-smoke
```
