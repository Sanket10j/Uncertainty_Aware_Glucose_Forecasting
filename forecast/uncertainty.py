"""Turn model outputs into intervals and, where available, tail probabilities."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from scipy.stats import t as student_t

from .losses import ALPHA, predictive_t
from .mixture import mixture_variance
from .model import UNIT, Forecaster

LOW, HIGH = 70.0, 180.0


@dataclass
class Prediction:
    raw: Tensor       # [windows, horizons, 3] for lower, center and upper
    calibrated: Tensor
    low_risk: Tensor | None
    high_risk: Tensor | None
    variance: Tensor | None = None  # predictive variance by horizon, in (mg/dL)^2

    def alerts(self, cutoff: float = 0.30) -> dict[str, Tensor]:
        """Return separate low and high flags without using future observations."""
        if not 0 <= cutoff <= 1:
            raise ValueError("cutoff must be a probability")
        if self.low_risk is None or self.high_risk is None:
            raise ValueError("Alerts require a predictive distribution")
        return {"low": self.low_risk >= cutoff, "high": self.high_risk >= cutoff}


def mixture_cdf(value, mu: Tensor, sigma: Tensor, weights: Tensor | None = None) -> Tensor:
    """Use learned weights for the mixture head and equal weights for repeated fits."""
    z = (mu - value) / (math.sqrt(2) * sigma)
    cdf = 0.5 * torch.erfc(z)
    result = cdf.mean(0) if weights is None else (weights * cdf).sum(0)
    return result.clamp(0, 1)


def mixture_quantile(q: float, mu: Tensor, sigma: Tensor, weights=None) -> Tensor:
    """Find the value where the mixture CDF reaches the requested probability."""
    left = (mu - 6 * sigma).amin(dim=0)
    right = (mu + 6 * sigma).amax(dim=0)
    for _ in range(24):
        mid = (left + right) / 2
        below = mixture_cdf(mid, mu, sigma, weights) < q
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


@torch.inference_mode()
def evidential_forecast(params: Tensor, last: Tensor):
    """Evaluate the Student-t distribution in mg/dL on the CPU."""
    dist = predictive_t(params)
    location = last + UNIT * dist.loc
    scale = UNIT * dist.scale
    predictive = student_t(df=dist.df.numpy(), loc=location.numpy(), scale=scale.numpy())
    lower = location.new_tensor(predictive.ppf(ALPHA / 2))
    upper = location.new_tensor(predictive.ppf(1 - ALPHA / 2))
    low_risk = location.new_tensor(predictive.cdf(LOW))
    high_risk = location.new_tensor(predictive.sf(HIGH))
    return torch.stack((lower, location, upper), dim=-1), low_risk, high_risk


def raw_forecast(models: list[Forecaster], history: Tensor, method: str):
    last = history[:, -1:]
    if method == "evidential":
        params = models[0](history)
        bands, low, high = evidential_forecast(params, last)
        return bands, low, high, UNIT**2 * predictive_t(params).variance
    if method in ("quantile", "tube"):
        bands = last.unsqueeze(-1) + UNIT * models[0](history)
        return bands, None, None, None

    if method == "mixture":
        # Align the component axis with the model/pass axis used below.
        params = models[0](history).movedim(2, 0)
        log_weight, mean, std = params.unbind(-1)
        weights = log_weight.exp()
    else:
        mean, std = components(models, history, method).unbind(-1)
        weights = torch.full_like(mean, 1 / len(mean))

    mu = last + UNIT * mean
    sigma = UNIT * std
    bands = torch.stack(
        [mixture_quantile(q, mu, sigma, weights) for q in (0.05, 0.5, 0.95)], dim=-1
    )
    low_risk = mixture_cdf(LOW, mu, sigma, weights)
    # Symmetry avoids subtracting a CDF close to one from one.
    high_risk = mixture_cdf(-HIGH, -mu, sigma, weights)
    return bands, low_risk, high_risk, mixture_variance(weights, mu, sigma)


def correction(bands: Tensor, target: Tensor) -> Tensor:
    """Fit one expansion per horizon from validation residuals only."""
    lower, _, upper = bands.unbind(-1)
    scores = torch.maximum(lower - target, target - upper)
    k = math.ceil((len(scores) + 1) * (1 - ALPHA))
    if k > len(scores):
        raise ValueError("At least nine complete calibration windows are required")
    return scores.kthvalue(k, dim=0).values.clamp_min(0)


def widen(bands: Tensor, offset: Tensor) -> Tensor:
    return bands + offset.unsqueeze(-1) * bands.new_tensor([-1, 0, 1])
