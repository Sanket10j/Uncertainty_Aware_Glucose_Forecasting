"""Fit on training windows, calibrate on validation windows, then predict."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .adaptive import MIN_WINDOWS, adaptive_offsets
from .data import HISTORY, Windows
from .model import Forecaster, train_model
from .uncertainty import Prediction, correction, raw_forecast, widen

METHODS = ("quantile", "gaussian", "mixture", "dropout", "ensemble", "evidential", "tube")


@torch.inference_mode()
def predict_batches(models, history, method, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        chunks = [raw_forecast(models, x, method) for x in history.split(256)]
    bands, low, high, variance = zip(*chunks)
    return (
        torch.cat(bands),
        None if low[0] is None else torch.cat(low),
        None if high[0] is None else torch.cat(high),
        None if variance[0] is None else torch.cat(variance),
    )


@dataclass
class ForecastModel:
    method: str
    models: list[Forecaster]
    offset: Tensor | dict[int, Tensor]
    seed: int

    @torch.inference_mode()
    def predict(self, history: Tensor, *, person: Tensor | None = None) -> Prediction:
        """Pass local person indices alongside histories for adaptive calibration."""
        if history.ndim != 2 or history.shape[1] != HISTORY or not len(history):
            raise ValueError(f"Expected a nonempty tensor with {HISTORY} columns")
        history = history.to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(history).all() or (history <= 0).any():
            raise ValueError("Glucose values must be finite and positive")
        offset = self.offset
        if isinstance(offset, dict):
            if person is None or person.shape != (len(history),):
                raise ValueError("Adaptive calibration needs one person index per history")
            try:
                offset = torch.stack([offset[pid] for pid in person.tolist()])
            except KeyError as error:
                raise ValueError("No validation offset for this person") from error
        raw, low, high, variance = predict_batches(self.models, history, self.method, self.seed)
        return Prediction(raw, widen(raw, offset), low, high, variance)


def fit(
    train: Windows, calibration: Windows, *, method="quantile",
    calibrator="split", epochs=8, seed=42,
) -> ForecastModel:
    """Fit the selected method without accepting test windows."""
    if method not in METHODS:
        raise ValueError(f"Choose one of {METHODS}")
    if calibrator not in ("split", "adaptive"):
        raise ValueError("Choose 'split' or 'adaptive' for calibrator")
    if calibrator == "adaptive":
        _, counts = calibration.person.unique(return_counts=True)
        if (counts < MIN_WINDOWS).any():
            raise ValueError("Adaptive calibration requires 24 validation windows per person")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if len(calibration.history) < 9:
        raise ValueError("At least nine complete calibration windows are required")

    count = 3 if method == "ensemble" else 1
    head = "gaussian" if method in ("dropout", "ensemble") else method
    models = [train_model(train, head, seed + i, epochs) for i in range(count)]
    bands, _, _, _ = predict_batches(models, calibration.history, method, seed + 10)
    if calibrator == "adaptive":
        offset = adaptive_offsets(bands, calibration.target, calibration.person)
    else:
        offset = correction(bands, calibration.target)
    return ForecastModel(method, models, offset, seed + 11)
