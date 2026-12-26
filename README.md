# Uncertainty-aware glucose forecasting

How much does a forecast tell us about the chance of a low reading an hour from now?

I built this small experiment to show how I evaluate time-series models for continuous glucose monitoring (CGM). A Transformer predicts glucose 15, 30 and 60 minutes ahead. I compare its prediction intervals with a simple baseline that carries the most recent reading forward, then check how often the forecasts flag low and high values.

**All six series are simulated.** The code runs on a CPU without patient records, pretrained weights or a data download. I wrote it separately from my unpublished research.

![Rolling one-hour forecasts and low-reading recall at three horizons on simulated data](forecast.png)

At 60 minutes, the ensemble's 90% interval covered **89.7%** of the test readings. At a fixed probability cutoff, it flagged only **4 of 30** low readings and raised 18 false flags. Coverage across the full series can look good even when forecasts miss most of the lows.

## Run the experiment

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m forecast
python plot.py
```

The first command installs the CPU build for Linux or Windows. On macOS, start with the requirements file. The default run trains four networks for eight epochs each. For a quick check, use `python -m forecast --epochs 1 --out smoke`. The plot reads the default `results/` directory.

## What changes with the forecast horizon?

The table shows the default run on 1,049 test windows per horizon. Each interval targets 90% coverage. MAE measures the median forecast's absolute error. PICP is the fraction of readings inside the interval. MPIW is the mean distance between its bounds. All values except coverage and time are in mg/dL.

| Horizon | Model | MAE | PICP | MPIW | Interval score |
|---|---|---:|---:|---:|---:|
| 15 min | Last reading | 9.04 | 90.0% | 37.72 | 47.39 |
| 15 min | Ensemble | 7.35 | 92.2% | 32.64 | 38.84 |
| 30 min | Last reading | 15.87 | 89.1% | 65.45 | 83.13 |
| 30 min | Ensemble | 12.71 | 91.0% | 54.40 | 66.69 |
| 60 min | Last reading | 26.19 | 90.2% | 113.12 | 138.17 |
| 60 min | Ensemble | 20.43 | 89.7% | 87.90 | 112.16 |

The interval score charges for width and adds 20 times the distance of any observation outside the nearest bound. Lower is better. At 60 minutes, ensemble coverage ranged from 87.8% to 91.2% across individual series. The [full interval table](example/intervals.csv) includes every model before and after calibration, with a calibrated interval for the last-reading baseline.

## How it works

1. **Split each series first.** [The simulator](forecast/data.py) combines periodic signals, pulses and correlated noise. Each series has its own chronological 60% training, 20% calibration and 20% test segments. I standardize levels using each series' training segment. A window contains 18 five-minute readings and their changes. Neither history nor targets can cross a split.
2. **Predict all three horizons together.** [The encoder](forecast/model.py) uses one self-attention layer. One head predicts ordered 5th, 50th and 95th percentiles with quantile loss. A separate model predicts a Gaussian change at each horizon. I compare a single fit, 12 Monte Carlo dropout passes and an ensemble of three independent fits. For the latter two, I average the component CDFs and invert the result to get quantiles.
3. **Calibrate on validation only.** [The calibration step](forecast/evaluate.py) pools validation windows across series separately for each horizon. For each interval, the score is the larger of the lower bound minus the observation and the observation minus the upper bound. I take the score at rank `ceil(0.90 × (n + 1))` and expand each side by that amount if positive. The ensemble needed no expansion in this run. The correction stays fixed throughout testing.
4. **Check the tails separately.** For models with a distribution, I compute the probability of a reading below 70 or above 180 mg/dL at the exact forecast time. The example flags a probability of at least 0.30. These probabilities come from the original distribution. Widening an interval does not recalibrate them.

The [flag table](example/flags.csv) reports hits, misses, false flags, precision, recall and Brier score. Blank rates have zero denominators. Each forecast counts separately, so consecutive flags can refer to the same excursion. The cutoffs are illustrative and have no clinical use.

## Reproducibility and scope

[The run settings](example/settings.json) record seeds, split boundaries, window counts, calibration offsets and software versions. Running the experiment writes the same three files to `results/` plus `ensemble.csv`, which contains the forecasts behind the plot. The left panel aligns each prediction with its target time. The right panel uses all six series. Small numerical differences across platforms are possible.

Overlapping windows are dependent. Split conformal calibration here is an empirical check with no claim of guaranteed coverage on future time series. The test asks how well a model predicts later readings for familiar series. Generalization to new people is a separate question.

My broader research includes Gaussian mixture Transformers, evidential regression, Tube Loss and adaptive conformal calibration. This example covers a smaller set of methods so the full comparison is easy to run and inspect. It cannot reproduce patient-level research results or guide treatment.
