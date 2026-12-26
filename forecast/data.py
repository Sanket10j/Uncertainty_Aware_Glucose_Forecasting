"""Load five-minute CGM readings and construct windows within each split."""

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
from torch import Tensor

HISTORY = 18
HORIZONS = (15, 30, 60)
STEP = 5
LEADS = tuple(minutes // STEP for minutes in HORIZONS)


@dataclass
class Windows:
    history: Tensor  # [windows, 18], oldest reading first
    target: Tensor   # [windows, 3], one column per horizon
    person: Tensor   # local integer index, never a model feature


def read_csv(path: str | Path):
    records = defaultdict(dict)
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"patient_id", "timestamp", "glucose"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected patient_id, timestamp and glucose columns")
        for line, row in enumerate(reader, start=2):
            person = (row["patient_id"] or "").strip()
            try:
                time = datetime.fromisoformat(row["timestamp"])
                value = float(row["glucose"])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid timestamp or glucose at line {line}") from None
            if not person or time.tzinfo is None or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Check ID, UTC offset and positive glucose at line {line}")
            time = time.astimezone(timezone.utc)
            if time in records[person]:
                raise ValueError(f"Duplicate timestamp for the same person at line {line}")
            records[person][time] = value
    if not records:
        raise ValueError("No readings found")
    return records


def windows_in_segment(rows, person: int) -> Windows:
    """Reject every window that crosses a missing or irregular time step."""
    size = HISTORY + max(LEADS)
    if len(rows) < size:
        raise ValueError(f"Person {person} needs at least {size} rows in each split")
    times, values = zip(*rows)
    step = timedelta(minutes=STEP)
    regular = torch.tensor([b - a == step for a, b in zip(times, times[1:])])
    valid = regular.unfold(0, size - 1, 1).all(dim=1)
    if not valid.any():
        raise ValueError(f"No complete window for person {person} in this split")
    blocks = torch.tensor(values, dtype=torch.float32).unfold(0, size, 1)[valid]
    columns = [HISTORY - 1 + lead for lead in LEADS]
    return Windows(blocks[:, :HISTORY], blocks[:, columns], torch.full((len(blocks),), person))


def load_windows(path: str | Path) -> tuple[Windows, Windows, Windows]:
    """Return chronological training, calibration and test windows, in that order."""
    train, calibration, test = [], [], []
    for person, readings in enumerate(read_csv(path).values(), start=1):
        rows = sorted(readings.items())
        a, b = 3 * len(rows) // 5, 4 * len(rows) // 5
        train.append(windows_in_segment(rows[:a], person))
        calibration.append(windows_in_segment(rows[a:b], person))
        test.append(windows_in_segment(rows[b:], person))

    def combine(parts):
        return Windows(
            torch.cat([p.history for p in parts]),
            torch.cat([p.target for p in parts]),
            torch.cat([p.person for p in parts]),
        )

    return combine(train), combine(calibration), combine(test)
