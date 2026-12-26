"""Fit on training windows, calibrate on validation windows, then predict."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .data import HISTORY, Windows
from .model import Forecaster, train_model
from .uncertainty import Prediction, correction, raw_forecast, widen

METHODS = ("quantile", "gaussian", "dropout", "ensemble")


@torch.inference_mode()
def predict_batches(models, history, method, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        chunks = [raw_forecast(models, x, method) for x in history.split(256)]
    bands, low, high = zip(*chunks)
    return (
        torch.cat(bands),
        None if low[0] is None else torch.cat(low),
        None if high[0] is None else torch.cat(high),
    )


@dataclass
class ForecastModel:
    method: str
    models: list[Forecaster]
    offset: Tensor
    seed: int

    @torch.inference_mode()
    def predict(self, history: Tensor) -> Prediction:
        """Accept only observed readings in mg/dL, ordered from oldest to newest."""
        if history.ndim != 2 or history.shape[1] != HISTORY or not len(history):
            raise ValueError(f"Expected a nonempty tensor with {HISTORY} columns")
        history = history.to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(history).all() or (history <= 0).any():
            raise ValueError("Glucose values must be finite and positive")
        raw, low, high = predict_batches(self.models, history, self.method, self.seed)
        return Prediction(raw, widen(raw, self.offset), low, high)


def fit(train: Windows, calibration: Windows, *, method="quantile", epochs=8, seed=42):
    """Fit the selected method without accepting test windows."""
    if method not in METHODS:
        raise ValueError(f"Choose one of {METHODS}")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if len(calibration.history) < 9:
        raise ValueError("At least nine complete calibration windows are required")

    count = 3 if method == "ensemble" else 1
    models = [
        train_model(train, method == "quantile", seed + i, epochs)
        for i in range(count)
    ]
    bands, _, _ = predict_batches(models, calibration.history, method, seed + 10)
    offset = correction(bands, calibration.target)
    return ForecastModel(method, models, offset, seed + 11)
