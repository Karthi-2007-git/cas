"""Contrastive components for the Contrastive Alpha Segregator (CAS).

Two pieces live here:

* ``SupConLoss`` - supervised contrastive loss (Khosla et al., 2020) with an
  optional *cross-subject* positive rule.  With ``positive_rule="cross_subject"``
  two embeddings are positives only when they share the class label AND come
  from different subjects.  Same-subject pairs are removed from the
  denominator as well, so the loss cannot be lowered by clustering a
  patient's own cells together.  This targets the patient-shortcut failure
  seen in the subject-disjoint benchmark (high validation AUC, low test AUC).
* ``SubjectBalancedBatchSampler`` - builds batches of P subjects x K cells,
  half ALL and half normal subjects, so every batch contains cross-subject
  positives for every anchor.
"""
from __future__ import annotations

import math
from typing import Iterator, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Sampler


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, positive_rule: str = "cross_subject"):
        super().__init__()
        if positive_rule not in {"cross_subject", "same_class"}:
            raise ValueError("positive_rule must be 'cross_subject' or 'same_class'")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.positive_rule = positive_rule

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        subjects: torch.Tensor,
    ) -> torch.Tensor:
        """embeddings: (N, D) L2-normalised; labels, subjects: (N,) integer tensors.

        Several augmented views of one image are passed as separate rows that
        share label and subject id.
        """
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be (N, D)")
        n = embeddings.shape[0]
        device = embeddings.device
        logits = embeddings @ embeddings.T / self.temperature
        self_mask = torch.eye(n, dtype=torch.bool, device=device)
        same_class = labels.view(-1, 1) == labels.view(1, -1)
        same_subject = subjects.view(-1, 1) == subjects.view(1, -1)

        if self.positive_rule == "cross_subject":
            positives = same_class & ~same_subject
            # Same-subject pairs are neither positives nor negatives.
            valid = ~same_subject
        else:
            positives = same_class & ~self_mask
            valid = ~self_mask

        logits = logits.masked_fill(~valid, float("-inf"))
        # Numerical stability; rows that are entirely -inf are dropped below.
        row_max = logits.max(dim=1, keepdim=True).values
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        log_prob = logits - row_max - torch.logsumexp(logits - row_max, dim=1, keepdim=True)

        positive_counts = positives.sum(dim=1)
        has_positive = positive_counts > 0
        if not has_positive.any():
            return embeddings.sum() * 0.0
        safe_log_prob = torch.where(positives, log_prob, torch.zeros_like(log_prob))
        mean_log_prob_pos = safe_log_prob.sum(dim=1)[has_positive] / positive_counts[has_positive]
        return -mean_log_prob_pos.mean()


class SubjectBalancedBatchSampler(Sampler[list[int]]):
    """Yield index batches of ``subjects_per_batch`` subjects x ``cells_per_subject`` cells.

    Subjects are drawn half from each class so that cross-subject positives
    and negatives exist for every anchor.  One epoch draws about as many
    cells as the dataset holds.
    """

    def __init__(
        self,
        labels: Sequence[int],
        subjects: Sequence[str],
        subjects_per_batch: int = 8,
        cells_per_subject: int = 4,
        seed: int = 42,
    ):
        if subjects_per_batch < 2 or subjects_per_batch % 2:
            raise ValueError("subjects_per_batch must be an even number >= 2")
        if cells_per_subject < 1:
            raise ValueError("cells_per_subject must be >= 1")
        labels = np.asarray(labels, dtype=int)
        subjects = np.asarray(subjects, dtype=str)
        self.by_subject: dict[str, np.ndarray] = {
            s: np.flatnonzero(subjects == s) for s in np.unique(subjects)
        }
        self.subject_label = {s: int(labels[idx[0]]) for s, idx in self.by_subject.items()}
        self.class_subjects = {
            c: [s for s, lab in self.subject_label.items() if lab == c] for c in (0, 1)
        }
        if min(len(v) for v in self.class_subjects.values()) < 2:
            raise ValueError("need at least two subjects per class for cross-subject positives")
        self.p = subjects_per_batch
        self.k = cells_per_subject
        self.batch_size = self.p * self.k
        self.num_batches = max(1, math.ceil(len(labels) / self.batch_size))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng([self.seed, self.epoch])
        half = self.p // 2
        for _ in range(self.num_batches):
            batch: list[int] = []
            for c in (0, 1):
                pool = self.class_subjects[c]
                chosen = rng.choice(pool, size=half, replace=len(pool) < half)
                for s in chosen:
                    idx = self.by_subject[s]
                    batch.extend(rng.choice(idx, size=self.k, replace=len(idx) < self.k).tolist())
            rng.shuffle(batch)
            yield batch
