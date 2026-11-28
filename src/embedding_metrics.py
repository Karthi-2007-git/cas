"""Quantify *contrastive differentiation* of learned embeddings.

A good leukemia embedding separates cells by class and does NOT separate them
by patient.  These measures are computed on held-out (test-fold) subjects only:

* ``class_silhouette``   - silhouette score with class labels (higher = classes
  are compact and apart).
* ``subject_silhouette`` - silhouette score with subject labels, computed
  within each class (lower = less patient-specific clustering).
* ``differentiation_index`` = class_silhouette - subject_silhouette.
* ``cross_subject_knn``  - k-NN accuracy where a test cell may only vote with
  cells from *other* subjects (leave-one-subject-out k-NN).  Directly measures
  whether neighbours of the same class exist across patients.
* ``subject_probe_accuracy`` / ``subject_probe_chance`` - how well a linear
  probe identifies the patient from the embedding (within class, 3-fold over
  cells).  Lower relative to chance = fewer patient shortcuts.
* ``fisher_ratio`` - between-class over within-class scatter (trace ratio).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score


def _subsample(n: int, max_points: int, seed: int) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=max_points, replace=False))


def cross_subject_knn(embeddings, labels, subjects, k: int = 11) -> float:
    x = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    s = np.asarray(subjects, dtype=str)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sims = x @ x.T
    sims[s[:, None] == s[None, :]] = -np.inf  # only other subjects may vote
    k = min(k, max(1, int(np.isfinite(sims).sum(1).min())))
    k -= (k % 2 == 0)  # odd k: no ties
    nn_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    votes = y[nn_idx].mean(1)
    return float(((votes >= 0.5).astype(int) == y).mean())


def subject_probe(embeddings, labels, subjects, seed: int = 42) -> tuple[float, float]:
    """Mean within-class subject-identification accuracy and its chance level."""
    x = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    s = np.asarray(subjects, dtype=str)
    accs, chances = [], []
    for c in (0, 1):
        mask = y == c
        subj, counts = np.unique(s[mask], return_counts=True)
        keep = np.isin(s[mask], subj[counts >= 3])
        xs, ss = x[mask][keep], s[mask][keep]
        if len(np.unique(ss)) < 2:
            continue
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        probe = LogisticRegression(max_iter=2000, C=1.0)
        accs.append(cross_val_score(probe, xs, ss, cv=cv).mean())
        _, cnt = np.unique(ss, return_counts=True)
        chances.append(cnt.max() / cnt.sum())
    if not accs:
        return float("nan"), float("nan")
    return float(np.mean(accs)), float(np.mean(chances))


def fisher_ratio(embeddings, labels) -> float:
    x = np.asarray(embeddings, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    mu = x.mean(0)
    between = within = 0.0
    for c in np.unique(y):
        xc = x[y == c]
        between += len(xc) * np.sum((xc.mean(0) - mu) ** 2)
        within += np.sum((xc - xc.mean(0)) ** 2)
    return float(between / max(within, 1e-12))


def differentiation_report(
    embeddings, labels, subjects, max_points: int = 3000, seed: int = 42
) -> dict[str, float]:
    x = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    s = np.asarray(subjects, dtype=str)
    idx = _subsample(len(y), max_points, seed)
    x, y, s = x[idx], y[idx], s[idx]
    report: dict[str, float] = {}
    report["class_silhouette"] = (
        float(silhouette_score(x, y, metric="cosine")) if len(np.unique(y)) == 2 else float("nan")
    )
    within = []
    for c in (0, 1):
        m = y == c
        if len(np.unique(s[m])) >= 2:
            within.append(silhouette_score(x[m], s[m], metric="cosine"))
    report["subject_silhouette"] = float(np.mean(within)) if within else float("nan")
    report["differentiation_index"] = report["class_silhouette"] - report["subject_silhouette"]
    report["cross_subject_knn"] = cross_subject_knn(x, y, s)
    acc, chance = subject_probe(x, y, s, seed)
    report["subject_probe_accuracy"] = acc
    report["subject_probe_chance"] = chance
    report["fisher_ratio"] = fisher_ratio(x, y)
    return report
