import numpy as np

from phase3_cv import paired_threshold_results, time_folds
from train import choose_threshold


def test_time_folds_keep_tied_timestamps_out_of_the_training_side():
    times = np.repeat(np.arange(20), 10)
    times[76:85] = 8
    times.sort()
    folds = time_folds(times, 20)
    validation_rows = []
    for train, validation in folds:
        assert times[train[-1]] < times[validation[0]]
        assert times[validation[-1]] < 20
        validation_rows.extend(validation)
    assert validation_rows == list(range(folds[0][1][0], len(times)))


def test_threshold_equal_scores_are_one_decision_and_no_alerts_can_win():
    bad = np.r_[np.zeros(21, dtype=int), 1]
    equal = np.full(len(bad), .9, dtype=np.float32)
    assert choose_threshold(bad, equal) > equal.max()
    labels = np.array([1, 1, 0, 0])
    scores = np.array([.6, .4, .4, .3], dtype=np.float32)
    cutoff = choose_threshold(labels, scores)
    result = paired_threshold_results(labels, scores, cutoff)
    assert cutoff == scores[1]
    assert result["chosen_threshold"]["threshold_cost_units"] == 5
    assert result["default_threshold"]["threshold_cost_units"] == 100
