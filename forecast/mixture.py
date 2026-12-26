"""A two-component Gaussian mixture for each forecast horizon."""

import torch
from torch import Tensor
from torch.distributions import Normal
from torch.nn import functional as F

COMPONENTS = 2


def mixture_parameters(raw: Tensor) -> Tensor:
    """Return [batch, horizon, component, parameter] in scaled change units."""
    logits, mean, spread = raw.unflatten(-1, (COMPONENTS, 3)).unbind(-1)
    log_weight = logits.log_softmax(dim=-1)
    std = F.softplus(spread) + 0.02
    return torch.stack((log_weight, mean, std), dim=-1)


def mixture_nll(params: Tensor, target: Tensor) -> Tensor:
    """Score the observed change under each horizon's mixture density."""
    log_weight, mean, std = params.unbind(-1)
    log_density = Normal(mean, std).log_prob(target.unsqueeze(-1))
    return -torch.logsumexp(log_weight + log_density, dim=-1).mean()


def mixture_variance(weight: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Total variance with components on the first axis, in the input units squared."""
    center = (weight * mean).sum(dim=0)
    return (weight * (std.square() + (mean - center).square())).sum(dim=0)
