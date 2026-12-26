"""Two independent alternatives for learning uncertainty from forecast errors."""

import torch
from torch import Tensor
from torch.distributions import StudentT

ALPHA = 0.10  # target miscoverage for prediction intervals


def tube_loss(lower: Tensor, upper: Tensor, target: Tensor) -> Tensor:
    """Symmetric Tube Loss with the split at the midpoint and no width penalty."""
    midpoint = (lower + upper) / 2
    inside = torch.where(target < midpoint, target - lower, upper - target)
    loss = torch.where(
        target < lower,
        (1 - ALPHA) * (lower - target),
        torch.where(target > upper, (1 - ALPHA) * (target - upper), ALPHA * inside),
    )
    return loss.mean()


def predictive_t(params: Tensor) -> StudentT:
    """Marginalize a Normal-Inverse-Gamma model in units of glucose change."""
    location, strength, shape, rate = params.unbind(-1)
    scale = torch.sqrt(rate * (1 + strength) / (strength * shape))
    return StudentT(df=2 * shape, loc=location, scale=scale)


def evidential_loss(params: Tensor, target: Tensor, weight: float = 0.01) -> Tensor:
    """Penalize confident errors in addition to the predictive negative log likelihood."""
    location, strength, shape, _ = params.unbind(-1)
    nll = -predictive_t(params).log_prob(target)
    penalty = (target - location).abs() * (2 * strength + shape)
    return (nll + weight * penalty).mean()
