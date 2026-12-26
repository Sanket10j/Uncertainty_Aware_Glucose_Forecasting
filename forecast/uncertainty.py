"""Turn model outputs into intervals and, where available, tail probabilities."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .model import UNIT, Forecaster

LOW, HIGH = 70.0, 180.0
ALPHA = 0.10


@dataclass
class Prediction:
    raw: Tensor       # [windows, horizons, 3] for lower, median and upper
    calibrated: Tensor
    low_risk: Tensor | None
    high_risk: Tensor | None


def mixture_cdf(value: Tensor | float, mu: Tensor, sigma: Tensor) -> Tensor:
    """Average Gaussian probabilities across models or dropout passes."""
    z = (value - mu) / (math.sqrt(2) * sigma)
    return (0.5 + 0.5 * z.erf()).mean(dim=0)


def mixture_quantile(q: float, mu: Tensor, sigma: Tensor) -> Tensor:
    """Find the value where the mixture CDF reaches the requested probability."""
    left = (mu - 6 * sigma).amin(dim=0)
    right = (mu + 6 * sigma).amax(dim=0)
    for _ in range(24):
        mid = (left + right) / 2
        below = mixture_cdf(mid, mu, sigma) < q
        left = torch.where(below, mid, left)
        right = torch.where(below, right, mid)
    return (left + right) / 2


def components(models: list[Forecaster], history: Tensor, method: str) -> Tensor:
    if method != "dropout":
        return torch.stack([model(history) for model in models])

    # This encoder uses LayerNorm and dropout, with no running batch statistics.
    model = models[0]
    model.train()
    try:
        return torch.stack([model(history) for _ in range(12)])
    finally:
        model.eval()


def raw_forecast(models: list[Forecaster], history: Tensor, method: str):
    last = history[:, -1:]
    if method == "quantile":
        bands = last.unsqueeze(-1) + UNIT * models[0](history)
        return bands, None, None

    outputs = components(models, history, method)
    mu = last + UNIT * outputs[..., 0]
    sigma = UNIT * outputs[..., 1]
    bands = torch.stack(
        [mixture_quantile(q, mu, sigma) for q in (0.05, 0.5, 0.95)], dim=-1
    )
    low_risk = mixture_cdf(LOW, mu, sigma)
    high_risk = 1 - mixture_cdf(HIGH, mu, sigma)
    return bands, low_risk, high_risk


def correction(bands: Tensor, target: Tensor) -> Tensor:
    """Fit one expansion per horizon from validation residuals only."""
    lower, _, upper = bands.unbind(-1)
    scores = torch.maximum(lower - target, target - upper)
    k = math.ceil((len(scores) + 1) * (1 - ALPHA))
    if k > len(scores):
        raise ValueError("At least nine complete calibration windows are required")
    return scores.kthvalue(k, dim=0).values.clamp_min(0)


def widen(bands: Tensor, offset: Tensor) -> Tensor:
    return bands + offset[None, :, None] * bands.new_tensor([-1, 0, 1])
