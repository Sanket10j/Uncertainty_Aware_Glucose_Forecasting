"""Keep the time axis of each simulated person intact until after windowing."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

MINUTES = 5
HISTORY = 18
LEADS = (3, 6, 12)
STRIDE = 3
PEOPLE = 6


def simulate(seed: int) -> list[Tensor]:
    """Oscillations, short pulses and correlated noise. No physiological model."""
    rng = np.random.default_rng(seed)
    traces = []
    for person in range(PEOPLE):
        t = np.arange(2400 + 144 * person)
        wave = 26 * np.sin(2 * np.pi * t / (86 + 5 * person) + person)
        slow = 19 * np.cos(2 * np.pi * t / 288 + person / 2)
        pulse = np.exp(-0.5 * ((np.arange(41) - 20) / 6) ** 2)
        impulses = rng.choice([0, -39, 50], size=len(t), p=[0.972, 0.012, 0.016])
        noise = rng.normal(0, 2.6 + 0.45 * person, size=len(t))
        for i in range(1, len(t)):
            noise[i] += 0.88 * noise[i - 1]
        values = 115 + 4 * person + wave + slow + np.convolve(impulses, pulse, "same") + noise
        traces.append(torch.tensor(values, dtype=torch.float32))
    return traces


@dataclass
class Windows:
    x: Tensor         # [window, history, feature]
    last: Tensor      # most recent reading, in original units
    target: Tensor    # [window, horizon]
    person: Tensor
    origin: Tensor    # zero-based index in this person's trace


def boundaries(n: int) -> tuple[int, int, int, int]:
    return 0, 3 * n // 5, 4 * n // 5, n


def make_windows(traces: list[Tensor], part: int) -> Windows:
    """Part 0 fits the network, 1 calibrates intervals, 2 evaluates frozen forecasts."""
    rows = []
    for person, trace in enumerate(traces):
        edges = boundaries(len(trace))
        start, stop = edges[part:part + 2]
        fit = trace[:edges[1]]
        if stop - start < HISTORY + max(LEADS):
            raise ValueError("Split too short for a complete history and all targets")
        origin = torch.arange(start + HISTORY - 1, stop - max(LEADS), STRIDE)
        history = trace[origin[:, None] + torch.arange(1 - HISTORY, 1)]
        level = (history - fit.mean()) / fit.std().clamp_min(1e-6)
        change = history.diff(prepend=history[:, :1]) / 5
        x = torch.stack([level, change], dim=-1)
        target = trace[origin[:, None] + torch.tensor(LEADS)]
        rows.append((x, history[:, -1], target, torch.full_like(origin, person), origin))
    return Windows(*(torch.cat(column) for column in zip(*rows)))
