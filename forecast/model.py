"""Direct forecasts of changes from the last reading, in units of 20 mg/dL."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import HISTORY, LEADS, Windows

UNIT = 20.0
BATCH = 128
DRAWS = 12


class Forecaster(nn.Module):
    def __init__(self, quantiles: bool = False):
        super().__init__()
        self.quantiles = quantiles
        self.embed = nn.Linear(2, 24)
        self.position = nn.Parameter(torch.randn(HISTORY, 24) * 0.05)
        self.block = nn.TransformerEncoderLayer(
            d_model=24, nhead=3, dim_feedforward=48, dropout=0.1, batch_first=True
        )
        self.head = nn.Linear(24, len(LEADS) * (3 if quantiles else 2))

    def forward(self, x: Tensor) -> Tensor:
        # Attention only sees the observed prefix. All leads share this encoding.
        state = self.block(self.embed(x) + self.position)[:, -1]
        raw = self.head(state).reshape(len(x), len(LEADS), -1)
        center = raw[..., 0]
        sizes = F.softplus(raw[..., 1:]) + 0.02
        if self.quantiles:
            return torch.stack((center - sizes[..., 0], center, center + sizes[..., 1]), -1)
        return torch.stack((center, sizes[..., 0]), -1)

    def loss(self, x: Tensor, y: Tensor) -> Tensor:
        out = self(x)
        if self.quantiles:
            error = y.unsqueeze(-1) - out
            q = out.new_tensor([0.05, 0.5, 0.95])
            return torch.maximum(q * error, (q - 1) * error).mean()
        mu, sigma = out.unbind(-1)
        return (sigma.log() + 0.5 * ((y - mu) / sigma).square()).mean()


def fit(data: Windows, seed: int, epochs: int, quantiles: bool = False) -> Forecaster:
    torch.manual_seed(seed)
    model = Forecaster(quantiles)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    change = (data.target - data.last[:, None]) / UNIT
    for _ in range(epochs):
        for idx in torch.randperm(len(data.x)).split(BATCH):
            loss = model.loss(data.x[idx], change[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def mixture_cdf(value: Tensor | float, mu: Tensor, sigma: Tensor) -> Tensor:
    """Each member or dropout pass contributes one equally weighted Gaussian."""
    z = (value - mu) / (math.sqrt(2) * sigma)
    return (0.5 + 0.5 * z.erf()).mean(0)


def mixture_quantile(q: float, mu: Tensor, sigma: Tensor) -> Tensor:
    # Only the 5th, 50th and 95th percentiles are needed here.
    left = (mu - 6 * sigma).amin(0)
    right = (mu + 6 * sigma).amax(0)
    for _ in range(24):
        mid = (left + right) / 2
        below = mixture_cdf(mid, mu, sigma) < q
        left = torch.where(below, mid, left)
        right = torch.where(below, right, mid)
    return (left + right) / 2


@torch.inference_mode()
def predict(models: list[Forecaster], data: Windows, seed: int):
    """Yield method, three quantiles and optional lower/upper tail probabilities."""
    last = data.last[:, None, None]
    yield "persistence", last.expand(-1, len(LEADS), 3), None
    yield "quantile", last + UNIT * models[-1](data.x), None

    members = torch.stack([net(data.x) for net in models[:-1]])
    torch.manual_seed(seed)
    first = models[0]
    first.train()  # enable stochastic dropout, no gradients or batch normalization
    try:
        passes = torch.stack([first(data.x) for _ in range(DRAWS)])
    finally:
        first.eval()

    for name, outputs in [("gaussian", members[:1]), ("dropout", passes), ("ensemble", members)]:
        mu = data.last[:, None] + UNIT * outputs[..., 0]
        sigma = UNIT * outputs[..., 1]
        bands = torch.stack([mixture_quantile(q, mu, sigma) for q in (0.05, 0.5, 0.95)], -1)
        tails = (mixture_cdf(70, mu, sigma), 1 - mixture_cdf(180, mu, sigma))
        yield name, bands, tails
