from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

from .metrics import binary_metrics


def predict_probabilities(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return labels and positive-class probabilities for a loader."""
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device))
            labels.extend(targets.tolist())
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    return np.asarray(labels), np.asarray(probabilities)


def select_threshold(
    labels: Iterable[int],
    probabilities: Iterable[float],
    minimum_sensitivity: float | None = None,
) -> float:
    """Select a threshold on validation data without touching the test set."""
    y_true = np.asarray(list(labels), dtype=int)
    y_prob = np.asarray(list(probabilities), dtype=float)
    if y_true.shape != y_prob.shape or y_true.size == 0:
        raise ValueError("labels and probabilities must be non-empty and have equal length")
    if not np.isfinite(y_prob).all() or not np.isin(y_true, [0, 1]).all():
        raise ValueError("labels must be binary and probabilities must be finite")
    candidates = np.linspace(0.05, 0.95, 181)
    if minimum_sensitivity is None:
        scores = np.asarray([balanced_accuracy_score(y_true, y_prob >= t) for t in candidates])
        best = np.flatnonzero(np.isclose(scores, scores.max()))
        # A deterministic tie-break avoids reporting an arbitrary threshold.
        return float(candidates[best[np.argmin(np.abs(candidates[best] - 0.5))]])
    if not 0.0 <= minimum_sensitivity <= 1.0:
        raise ValueError("minimum_sensitivity must be between 0 and 1")
    valid: list[tuple[float, float, float]] = []
    for threshold in candidates:
        metrics = binary_metrics(y_true.tolist(), y_prob.tolist(), float(threshold))
        if metrics["sensitivity"] >= minimum_sensitivity:
            valid.append(
                (
                    float(metrics["specificity"]),
                    float(metrics["f1"]),
                    float(threshold),
                )
            )
    if not valid:
        raise ValueError("No validation threshold meets the requested sensitivity")
    # Meet the sensitivity constraint using validation data only. Prefer
    # specificity, then F1, and finally the threshold closest to 0.5.
    best_specificity = max(row[0] for row in valid)
    specificity_rows = [row for row in valid if np.isclose(row[0], best_specificity)]
    best_f1 = max(row[1] for row in specificity_rows)
    f1_rows = [row for row in specificity_rows if np.isclose(row[1], best_f1)]
    return float(min(f1_rows, key=lambda row: abs(row[2] - 0.5))[2])


def evaluate_probabilities(
    labels: Iterable[int],
    probabilities: Iterable[float],
    threshold: float,
) -> dict[str, float | list[list[int]]]:
    return binary_metrics(list(labels), list(probabilities), threshold)


def evaluate_model(
    model: torch.nn.Module,
    validation_loader,
    test_loader,
    device: torch.device,
    minimum_sensitivity: float | None = None,
) -> dict[str, object]:
    """Evaluate one model with a threshold fitted on validation data only."""
    validation_labels, validation_probabilities = predict_probabilities(
        model, validation_loader, device
    )
    threshold = select_threshold(
        validation_labels,
        validation_probabilities,
        minimum_sensitivity=minimum_sensitivity,
    )
    test_labels, test_probabilities = predict_probabilities(model, test_loader, device)
    return {
        "threshold": threshold,
        "validation": evaluate_probabilities(
            validation_labels, validation_probabilities, threshold
        ),
        "test": evaluate_probabilities(test_labels, test_probabilities, threshold),
        "validation_labels": validation_labels,
        "validation_probabilities": validation_probabilities,
        "labels": test_labels,
        "probabilities": test_probabilities,
    }


def compare_models(
    models: Mapping[str, torch.nn.Module],
    validation_loader,
    test_loader,
    device: torch.device,
    minimum_sensitivity: float | None = None,
) -> dict[str, dict[str, object]]:
    """Evaluate named models using independent validation-only thresholds."""
    return {
        name: evaluate_model(
            model,
            validation_loader,
            test_loader,
            device,
            minimum_sensitivity=minimum_sensitivity,
        )
        for name, model in models.items()
    }


def classification_indices(
    labels: Iterable[int],
    probabilities: Iterable[float],
    threshold: float,
) -> dict[str, np.ndarray]:
    """Return indices for correct, incorrect, and each predicted class."""
    y_true = np.asarray(list(labels), dtype=int)
    y_prob = np.asarray(list(probabilities), dtype=float)
    if y_true.shape != y_prob.shape:
        raise ValueError("labels and probabilities must have equal length")
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "predictions": y_pred,
        "correct": np.flatnonzero(y_pred == y_true),
        "incorrect": np.flatnonzero(y_pred != y_true),
        "normal": np.flatnonzero(y_pred == 0),
        "leukemia": np.flatnonzero(y_pred == 1),
    }
