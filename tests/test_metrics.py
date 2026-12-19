"""Unit tests for the official PhysioNet 2019 Clinical Utility Score and evaluation metrics."""

import numpy as np

from sepsis_icu.metrics import (
    compute_ece,
    compute_normalized_utility,
    compute_prediction_utility,
    evaluate_cohort_predictions,
)


def test_utility_peak_and_miss_penalties():
    # Patient has 20 hours; SepsisLabel transitions 0 -> 1 at index 10 => t_sepsis = 16
    labels = np.zeros(20, dtype=np.int64)
    labels[10:] = 1

    # Predicting 1 at optimal hour t=10 (t - t_sepsis = -6) yields +1.0
    preds_opt = np.zeros(20, dtype=np.int64)
    preds_opt[10] = 1
    u_opt = compute_prediction_utility(labels, preds_opt)
    assert np.isclose(u_opt[10], 1.0)
    # Missing at t=19 (t - t_sepsis = +3 = dt_late) yields -2.0
    assert np.isclose(u_opt[19], -2.0)

    # Predicting 1 too early on non-sepsis hour or t < t_sepsis - 12 incurs -0.05
    preds_early = np.zeros(20, dtype=np.int64)
    preds_early[1] = 1  # t - t_sepsis = -15 < -12
    u_early = compute_prediction_utility(labels, preds_early)
    assert np.isclose(u_early[1], -0.05)


def test_normalized_utility_bounds():
    labels1 = np.zeros(25, dtype=np.int64)
    labels1[12:] = 1  # t_sepsis = 18 -> optimal window [6..21]
    labels2 = np.zeros(25, dtype=np.int64)

    opt1 = np.zeros(25, dtype=np.int64)
    opt1[6:22] = 1
    opt2 = np.zeros(25, dtype=np.int64)

    res_best = compute_normalized_utility([labels1, labels2], [opt1, opt2])
    assert np.isclose(res_best["normalized_utility"], 1.0)

    res_zero = compute_normalized_utility([labels1, labels2], [np.zeros(25), np.zeros(25)])
    assert np.isclose(res_zero["normalized_utility"], 0.0)


def test_evaluate_cohort_predictions_end_to_end():
    stay_ids = np.array(["s1"] * 20 + ["s2"] * 20)
    y_true = np.zeros(40, dtype=np.int64)
    y_true[10:20] = 1
    y_prob = np.full(40, 0.05)
    y_prob[8:20] = 0.85

    res = evaluate_cohort_predictions(stay_ids, y_true, y_prob, threshold=0.5)
    assert res["normalized_utility"] > 0.7
    assert res["auroc"] > 0.9
    assert res["patient_sensitivity"] == 1.0
    assert res["false_alarms_per_24h"] == 0.0

    ece, _ = compute_ece(y_true, y_prob)
    assert 0.0 <= ece <= 1.0
