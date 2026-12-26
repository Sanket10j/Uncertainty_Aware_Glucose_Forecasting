"""Run with python -m forecast from the repository root."""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch

from .data import HISTORY, LEADS, MINUTES, STRIDE, boundaries, make_windows, simulate
from .evaluate import ALPHA, CUTOFF, correction, flags, intervals, widen
from .model import BATCH, DRAWS, fit, predict


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(destination: Path, seed: int, epochs: int):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    traces = simulate(seed)
    train = make_windows(traces, 0)
    val = make_windows(traces, 1)
    seeds = [seed + i for i in range(4)]
    models = [fit(train, s, epochs) for s in seeds[:3]]
    models.append(fit(train, seeds[3], epochs, quantiles=True))

    offsets = {name: correction(bands, val.target)
               for name, bands, _ in predict(models, val, seed + 10)}

    test = make_windows(traces, 2)
    scores, alerts, example = [], [], []
    for name, bands, tails in predict(models, test, seed + 11):
        adjusted = widen(bands, offsets[name])
        if name == "ensemble":
            for i in range(len(test.x)):
                for j, lead in enumerate(LEADS):
                    low, center, high = adjusted[i, j].tolist()
                    example.append(dict(person=f"S{int(test.person[i]) + 1}",
                                        origin=int(test.origin[i]), minutes=lead * MINUTES,
                                        last=float(test.last[i]), observed=float(test.target[i, j]),
                                        lower=low, median=center, upper=high))
        for stage, values in [("raw", bands), ("calibrated", adjusted)]:
            if name == "persistence" and stage == "raw":
                continue  # the unadjusted baseline is a point
            scores.extend(dict(model=name, stage=stage, **row) for row in intervals(test, values))
        if tails is not None:
            alerts.extend(dict(model=name, **row) for row in flags(test, tails))

    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "intervals.csv", scores)
    write_csv(destination / "flags.csv", alerts)
    write_csv(destination / "ensemble.csv", example)
    settings = dict(seed=seed, fit_seeds=seeds, epochs=epochs, batch=BATCH, dropout_passes=DRAWS,
                    alpha=ALPHA, cutoff=CUTOFF, step_minutes=MINUTES, history_steps=HISTORY,
                    stride=STRIDE, lead_steps=LEADS, split_edges=[boundaries(len(t)) for t in traces],
                    windows=[len(d.x) for d in (train, val, test)],
                    offsets={k: v.tolist() for k, v in offsets.items()},
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    (destination / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print("Synthetic data     lead     MAE    PICP    MPIW   interval score")
    for r in scores:
        if r["person"] == "pooled" and r["stage"] == "calibrated":
            print(f"{r['model']:16} {r['minutes']:>3}m  {r['mae']:6.2f}  {r['picp']:6.1%}  "
                  f"{r['mpiw']:6.2f}   {r['interval_score']:7.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args.out, args.seed, args.epochs)
