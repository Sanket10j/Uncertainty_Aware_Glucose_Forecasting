"""Rebuild the README figure from the default run."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forecast.data import MINUTES


def read(name):
    with (Path("results") / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = [r for r in read("ensemble.csv") if r["person"] == "S1" and r["minutes"] == "60"][:33]
    flags = [r for r in read("flags.csv") if r["model"] == "ensemble"
             and r["person"] == "pooled" and r["event"] == "low"]

    def series(key):
        return np.array([float(r[key]) for r in rows])

    navy, teal, rust, gray = "#172E45", "#00766E", "#B54922", "#485E71"
    plt.rcParams.update({"text.color": navy, "axes.labelcolor": gray, "font.size": 11,
                         "xtick.color": gray, "ytick.color": gray, "axes.titleweight": "bold"})
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=[2.05, 1])
    fig.subplots_adjust(left=0.078, right=0.975, bottom=0.21, top=0.73, wspace=0.24)
    fig.text(0.03, 0.935, "Synthetic glucose traces   /   Transformer ensemble", fontsize=11, color=gray)
    for panel in (ax, bars):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=7)
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#E2E9ED")

    time = (series("origin") - series("origin")[0]) * MINUTES / 60
    y = series("observed")
    lower, upper = series("lower"), series("upper")
    miss = (y < lower) | (y > upper)
    ax.set_title("One-hour forecasts for the first series", loc="left", pad=38)
    ax.fill_between(time, lower, upper, color="#CDEBE7", label="90% interval")
    ax.plot(time, series("median"), color=teal, ls="--", lw=2, label="Median")
    ax.plot(time, y, color=navy, lw=2, label="Observed")
    ax.scatter(time[miss], y[miss], s=32, color=rust, zorder=4, label="Outside interval")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=4, frameon=False,
              borderaxespad=0, columnspacing=1.2, fontsize=10, handlelength=2)
    ax.set(xlim=(0, 8), xticks=range(9), ylabel="Glucose (mg/dL)")
    ax.set_xlabel("Hours since the first test target", labelpad=10)

    bars.set_title("Low readings flagged", loc="left", pad=38)
    bars.text(0, 1.06, "All six series, by forecast horizon", transform=bars.transAxes, color=gray)
    recall = [100 * float(r["recall"]) for r in flags]
    bars.bar(range(3), recall, color=teal, width=0.53)
    bars.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100], yticklabels=["0%", "25%", "50%", "75%", "100%"])
    bars.set_xticks(range(3), [f"{r['minutes']} min" for r in flags])
    bars.set_xlabel("Forecast horizon", labelpad=10)
    for i, row in enumerate(flags):
        bars.text(i, recall[i] + 4, f"{row['hits']} of {row['positives']}", ha="center", fontsize=10)
    fig.savefig("forecast.png", dpi=150)


if __name__ == "__main__":
    main()
