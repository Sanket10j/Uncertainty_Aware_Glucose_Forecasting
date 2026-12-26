"""Adaptive conformal calibration on chronological validation windows only."""

import math

import torch
from torch import Tensor

from .data import LEADS
from .losses import ALPHA

MIN_WINDOWS = 24


def adaptive_offset(scores: Tensor, lead: int, step: float = 0.02) -> float:
    """Fit one expansion from one person's validation scores at one horizon."""
    if len(scores) < MIN_WINDOWS:
        raise ValueError("Adaptive calibration requires 24 validation windows per person")
    n = len(scores) // 2
    reference = sorted(scores[:n].tolist())
    level = ALPHA

    def expansion():
        rank = min(n, math.ceil((n + 1) * (1 - level)))
        return max(0.0, reference[rank - 1])

    # Wait for the last reference target. Space subsequent forecasts by the
    # lead so their outcomes are known before issuing the next interval.
    for score in scores[n - 1 + lead::lead].tolist():
        missed = float(score > expansion())
        level += step * (ALPHA - missed)
        level = min(0.5, max(1 / (n + 1), level))
    return expansion()


def adaptive_offsets(bands: Tensor, target: Tensor, person: Tensor) -> dict[int, Tensor]:
    """Return frozen adjustments by local person index and horizon."""
    lower, _, upper = bands.unbind(-1)
    scores = torch.maximum(lower - target, target - upper)
    offsets = {}
    for pid in person.unique().tolist():
        rows = scores[person == pid]
        offsets[pid] = scores.new_tensor([
            adaptive_offset(rows[:, j], lead) for j, lead in enumerate(LEADS)
        ])
    return offsets
