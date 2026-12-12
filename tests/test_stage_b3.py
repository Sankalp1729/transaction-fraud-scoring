import numpy as np

from stage_b3 import operating_budget, policy, reliability


def test_budget_preserves_exact_capacity_and_chronological_ties():
    result = operating_budget(np.array([1, 0, 1, 0]), np.array([.5, .5, .1, 0]), .25)
    assert result["alerts"] == result["fraud_found"] == 1
    assert result["recall"] == .5


def test_cost_break_even_and_paired_hour_deltas():
    y = np.array([1, 0, 1, 0])
    scores = np.array([.2, .2, .7, .1])
    cfg = {"bootstrap": {"seed": 42, "draws": 20},
           "cost": {"primary_miss": 100, "primary_false_alarm": 5, "miss_to_false_alarm_ratios": [1]}}
    result, draws = policy(y, scores, np.array([0, 0, 4000, 4000]), .2, cfg)
    assert result["relative_break_even_ratio"] == 1
    assert result["primary_cost_delta"] == -95
    np.testing.assert_array_equal(draws[:, 0], -draws[:, 1])
    assert reliability(y, np.array([0., 1., .7, .1]))[-1]["count"] == 1
