"""A shared Transformer encoder with interchangeable output heads."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import HISTORY, HORIZONS, Windows
from .losses import evidential_loss, tube_loss
from .mixture import COMPONENTS, mixture_nll, mixture_parameters

UNIT = 20.0  # one model unit of glucose change, in mg/dL


class Forecaster(nn.Module):
    def __init__(self, head: str):
        super().__init__()
        self.kind = head
        outputs = {"quantile": 3, "gaussian": 2, "evidential": 4, "tube": 2,
                   "mixture": 3 * COMPONENTS}
        self.embed = nn.Linear(2, 24)
        self.position = nn.Parameter(torch.randn(HISTORY, 24) * 0.05)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=24, nhead=3, dim_feedforward=48, dropout=0.1, batch_first=True
        )
        self.head = nn.Linear(24, len(HORIZONS) * outputs[head])

    def forward(self, history: Tensor) -> Tensor:
        # Fixed units avoid estimating any statistics from future readings.
        change = history.diff(prepend=history[:, :1])
        features = torch.stack((history / 100 - 1, change / 5), dim=-1)
        state = self.encoder(self.embed(features) + self.position)[:, -1]
        raw = self.head(state).reshape(len(history), len(HORIZONS), -1)
        if self.kind == "mixture":
            return mixture_parameters(raw)
        center = raw[..., 0]
        sizes = F.softplus(raw[..., 1:]) + 0.02
        if self.kind == "evidential":
            strength, shape, rate = sizes.unbind(-1)
            return torch.stack((center, strength, 1 + shape, rate), dim=-1)
        if self.kind == "tube":
            radius = sizes[..., 0]
            return torch.stack((center - radius, center, center + radius), dim=-1)
        if self.kind == "quantile":
            lower = center - sizes[..., 0]
            upper = center + sizes[..., 1]
            return torch.stack((lower, center, upper), dim=-1)
        return torch.stack((center, sizes[..., 0]), dim=-1)

    def loss(self, history: Tensor, target: Tensor) -> Tensor:
        change = (target - history[:, -1:]) / UNIT
        out = self(history)
        if self.kind == "mixture":
            return mixture_nll(out, change)
        if self.kind == "evidential":
            return evidential_loss(out, change)
        if self.kind == "tube":
            return tube_loss(out[..., 0], out[..., 2], change)
        if self.kind == "quantile":
            error = change.unsqueeze(-1) - out
            q = out.new_tensor([0.05, 0.5, 0.95])
            return torch.maximum(q * error, (q - 1) * error).mean()
        mu, sigma = out.unbind(-1)
        return F.gaussian_nll_loss(mu, change, sigma.square())


def train_model(train: Windows, head: str, seed: int, epochs: int) -> Forecaster:
    torch.manual_seed(seed)
    model = Forecaster(head)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(epochs):
        for idx in torch.randperm(len(train.history)).split(128):
            loss = model.loss(train.history[idx], train.target[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()
