from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)


def binary_metrics(
    labels: list[int],
    probabilities: list[float],
    threshold: float = 0.5,
) -> dict[str, float | list[list[int]]]:
    y_true = np.asarray(labels)
    y_prob = np.asarray(probabilities)
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    y_pred = (y_prob >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    result: dict[str, float | list[list[int]]] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "balanced_accuracy": float(
            ((tp / (tp + fn) if tp + fn else 0.0) + (tn / (tn + fp) if tn + fp else 0.0)) / 2
        ),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
    }
    result["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    result["pr_auc"] = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    result["threshold"] = float(threshold)
    return result


def expected_calibration_error(
    labels: list[int],
    probabilities: list[float],
    bins: int = 10,
) -> float:
    """Calculate equal-width expected calibration error."""
    if bins < 2:
        raise ValueError("bins must be at least 2")
    y_true = np.asarray(labels, dtype=int)
    y_prob = np.asarray(probabilities, dtype=float)
    if y_true.shape != y_prob.shape or y_true.size == 0:
        raise ValueError("labels and probabilities must be non-empty and equal in size")
    if not np.isfinite(y_prob).all() or not np.isin(y_true, [0, 1]).all():
        raise ValueError("labels must be binary and probabilities must be finite")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        in_bin = (y_prob >= edges[index]) & (
            (y_prob < edges[index + 1]) if index < bins - 1 else (y_prob <= edges[index + 1])
        )
        if in_bin.any():
            total += in_bin.mean() * abs(y_prob[in_bin].mean() - y_true[in_bin].mean())
    return float(total)


def subject_bootstrap_metrics(
    labels: list[int],
    probabilities: list[float],
    subject_ids: list[str],
    threshold: float = 0.5,
    repetitions: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Percentile CIs from resampling subjects (never cells), stratified by class.

    Subjects are resampled separately within each class, so every replicate
    keeps the original number of normal and ALL subjects and both classes are
    always present.  ``estimate`` is the metric on the full sample.
    """
    y_true = np.asarray(labels, dtype=int)
    y_prob = np.asarray(probabilities, dtype=float)
    subjects = np.asarray(subject_ids, dtype=str)
    if not (y_true.size == y_prob.size == subjects.size) or y_true.size == 0:
        raise ValueError("labels, probabilities, and subject_ids must be non-empty and equal in size")
    if repetitions < 100:
        raise ValueError("repetitions must be at least 100")
    names = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "roc_auc", "pr_auc")
    full = binary_metrics(y_true.tolist(), y_prob.tolist(), threshold)
    index_of = {s: np.flatnonzero(subjects == s) for s in np.unique(subjects)}
    by_class = {
        c: np.asarray([s for s, idx in index_of.items() if y_true[idx[0]] == c]) for c in (0, 1)
    }
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(repetitions):
        drawn = [
            rng.choice(pool, size=pool.size, replace=True) for pool in by_class.values() if pool.size
        ]
        selected = np.concatenate([index_of[s] for s in np.concatenate(drawn)])
        result = binary_metrics(y_true[selected].tolist(), y_prob[selected].tolist(), threshold)
        for name in names:
            value = float(result[name])
            if np.isfinite(value):
                samples[name].append(value)
    return {
        name: {
            "lower": float(np.percentile(values, 2.5)),
            "estimate": float(full[name]),
            "upper": float(np.percentile(values, 97.5)),
        }
        for name, values in samples.items()
        if values
    }


def patient_level_metrics(
    labels: list[int],
    probabilities: list[float],
    subject_ids: list[str],
    threshold: float = 0.5,
) -> dict[str, float | list[list[int]]]:
    """Aggregate cells to one score per subject (mean probability) and score subjects."""
    y_true = np.asarray(labels, dtype=int)
    y_prob = np.asarray(probabilities, dtype=float)
    subjects = np.asarray(subject_ids, dtype=str)
    unique = np.unique(subjects)
    subject_label = [int(y_true[subjects == s][0]) for s in unique]
    subject_score = [float(y_prob[subjects == s].mean()) for s in unique]
    result = binary_metrics(subject_label, subject_score, threshold)
    result["n_subjects"] = int(unique.size)
    return result
