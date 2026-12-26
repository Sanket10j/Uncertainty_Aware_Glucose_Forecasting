"""Interval calibration, interval scores and fixed-cutoff endpoint flags."""

import math

import torch
from torch import Tensor

from .data import LEADS, MINUTES, Windows

ALPHA = 0.10
CUTOFF = 0.30


def correction(bands: Tensor, target: Tensor) -> Tensor:
    """A single validation order statistic for each horizon, in mg/dL."""
    lower, _, upper = bands.unbind(-1)
    scores = torch.maximum(lower - target, target - upper)
    k = math.ceil((len(scores) + 1) * (1 - ALPHA))
    if k > len(scores):
        raise ValueError("Too few calibration windows for this coverage level")
    # Only expand. A negative correction could invert a narrow interval.
    return scores.kthvalue(k, dim=0).values.clamp_min(0)


def widen(bands: Tensor, offset: Tensor) -> Tensor:
    return bands + offset[None, :, None] * bands.new_tensor([-1, 0, 1])


def groups(data: Windows):
    yield "pooled", torch.ones_like(data.person, dtype=torch.bool)
    for person in data.person.unique().tolist():
        yield f"S{person + 1}", data.person == person


def intervals(data: Windows, bands: Tensor):
    lower, median, upper = bands.unbind(-1)
    y = data.target
    width = upper - lower
    penalty = (lower - y).relu() + (y - upper).relu()
    values = {
        "mae": (y - median).abs(),
        "picp": ((lower <= y) & (y <= upper)).float(),
        "mpiw": width,
        "interval_score": width + 2 / ALPHA * penalty,
    }
    for who, mask in groups(data):
        for j, lead in enumerate(LEADS):
            yield dict(person=who, minutes=lead * MINUTES, n=int(mask.sum()),
                       **{k: float(v[mask, j].mean()) for k, v in values.items()})


def flags(data: Windows, tails: tuple[Tensor, Tensor]):
    for who, mask in groups(data):
        for event, prob, truth in (("low", tails[0], data.target < 70),
                                   ("high", tails[1], data.target > 180)):
            for j, lead in enumerate(LEADS):
                p = prob[mask, j]
                y = truth[mask, j]
                flagged = p >= CUTOFF
                hits = int((flagged & y).sum())
                positives = int(y.sum())
                total = int(flagged.sum())
                yield dict(person=who, minutes=lead * MINUTES, event=event, n=len(y),
                           positives=positives, hits=hits, false_flags=total - hits,
                           missed=positives - hits, recall=hits / positives if positives else None,
                           precision=hits / total if total else None,
                           brier=float((p - y.float()).square().mean()))
