import numpy as np

from src.metrics import expected_calibration_error, subject_bootstrap_metrics


def test_expected_calibration_error_is_zero_for_perfect_predictions():
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == 0.0


def test_subject_bootstrap_resamples_subjects():
    result = subject_bootstrap_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        ["a", "a", "b", "b"],
        repetitions=100,
    )
    assert set(result) >= {"accuracy", "sensitivity", "specificity", "roc_auc"}
    assert all(np.isfinite(row["lower"]) for row in result.values())
