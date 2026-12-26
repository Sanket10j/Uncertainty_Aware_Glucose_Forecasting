"""Compare coverage with width, and false flags with missed readings."""

from torch import Tensor

from .data import HORIZONS, Windows
from .losses import ALPHA
from .uncertainty import HIGH, LOW, Prediction


def interval_metrics(y: Tensor, bands: Tensor) -> dict:
    lower, center, upper = bands.unbind(-1)
    width = upper - lower
    outside = (lower - y).relu() + (y - upper).relu()
    return {
        "mae": (y - center).abs().mean().item(),
        "picp": ((lower <= y) & (y <= upper)).float().mean().item(),
        "mpiw": width.mean().item(),
        "interval_score": (width + 2 / ALPHA * outside).mean().item(),
    }


def flag_metrics(probability: Tensor, event: Tensor, cutoff: float) -> dict:
    flagged = probability >= cutoff
    hits = int((flagged & event).sum())
    positives = int(event.sum())
    total = int(flagged.sum())
    return {
        "hits": hits,
        "missed": positives - hits,
        "false_flags": total - hits,
        "recall": hits / positives if positives else None,
        "precision": hits / total if total else None,
        "brier": (probability - event.float()).square().mean().item(),
    }


def evaluate(test: Windows, prediction: Prediction, *, cutoff: float = 0.30) -> dict:
    """Return pooled and per-person summaries, keeping both horizons and tails separate."""
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be a probability")
    if prediction.raw.shape[:2] != test.target.shape:
        raise ValueError("Forecasts and targets must have matching rows and horizons")

    intervals, flags = [], []
    groups = ["pooled", *test.person.unique().tolist()]
    for person in groups:
        mask = slice(None) if person == "pooled" else test.person == person
        for j, minutes in enumerate(HORIZONS):
            y = test.target[mask, j]
            key = dict(person=person, minutes=minutes, n=len(y))
            for stage in ("raw", "calibrated"):
                bands = getattr(prediction, stage)[mask, j]
                intervals.append(dict(**key, stage=stage, **interval_metrics(y, bands)))
            for event, p, truth in (("low", prediction.low_risk, y < LOW),
                                    ("high", prediction.high_risk, y > HIGH)):
                if p is not None:
                    metrics = flag_metrics(p[mask, j], truth, cutoff)
                    flags.append(dict(**key, event=event, **metrics))
    return {"intervals": intervals, "flags": flags}
