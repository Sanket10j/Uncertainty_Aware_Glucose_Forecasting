# Uncertainty-aware glucose forecasting

A glucose forecast can answer three different questions. What reading do we expect? How wide is the likely range? How likely is the reading to cross a threshold?

This repository shows how I approach each question in PyTorch. A Transformer reads a person's recent continuous glucose monitor (CGM) history and forecasts **15, 30 and 60 minutes ahead** in one pass.

## How the code fits together

| Step | What it does |
|---|---|
| [Prepare the history](forecast/data.py) | Split each person's readings in time order. Keep only complete windows on a five-minute grid. |
| [Train the Transformer](forecast/model.py) | Use glucose levels and recent changes to predict all three horizons together. |
| [Estimate uncertainty](forecast/uncertainty.py) | Estimate bounds directly with quantile regression or Tube Loss, or derive them from a predictive distribution. |
| [Calibrate the intervals](forecast/pipeline.py) | Apply split or adaptive conformal calibration on validation readings. Freeze the adjustments before testing. |
| [Evaluate forecasts and alerts](forecast/evaluate.py) | Check coverage alongside interval width, and count false alerts alongside missed readings. |

## Use your own readings

Use Python 3.12 and install PyTorch and SciPy with `python -m pip install -r requirements.txt`. Run the following from the repository root with a local CSV containing `patient_id`, `timestamp` and `glucose`. Timestamps must include a UTC offset. Glucose is in mg/dL.

```python
from forecast import load_windows, fit, evaluate

train, calibration, test = load_windows("data/readings.csv")
model = fit(train, calibration, method="ensemble")

forecast = model.predict(test.history)
report = evaluate(test, forecast, cutoff=0.30)
```

Use `forecast.calibrated` for the lower bound, point forecast and upper bound at each horizon. Use `report["intervals"]` and `report["flags"]` for pooled and per-person metrics. All calculations stay local.

## Choose a method

| `method` | What changes | Available predictions |
|---|---|---|
| `quantile` | Learn the 5th, 50th and 95th percentiles directly. | Median and interval |
| [`tube`](METHODS.md#tube-loss) | Learn the lower and upper bounds together with Tube Loss. | Interval and midpoint |
| [`evidential`](METHODS.md#evidential-regression) | Estimate a Student-t distribution in a single pass using evidential regression. | Median, interval and threshold probabilities |
| `gaussian` | Learn a mean and standard deviation for each horizon. | Median, interval and threshold probabilities |
| `dropout` | Keep dropout active for repeated passes through one trained model. | Median, interval and threshold probabilities |
| `ensemble` | Combine forecasts from independently trained models. | Median, interval and threshold probabilities |

## Choose a calibration method

The default `calibrator="split"` uses one validation adjustment per horizon. [Adaptive conformal calibration](METHODS.md#adaptive-conformal-calibration) updates the adjustment separately for each person and horizon as validation outcomes become available. It works with all six methods and requires at least 24 complete validation windows per person.

```python
model = fit(train, calibration, method="evidential", calibrator="adaptive")
forecast = model.predict(test.history, person=test.person)
report = evaluate(test, forecast)
```

To learn intervals directly with Tube Loss, change `method` to `"tube"`. This gives interval metrics and leaves the flag list empty because two bounds alone do not specify threshold probabilities.

[Read the methodology](METHODS.md) for the training objectives, conformal correction, probability calculations and evaluation rules.

This is a standalone implementation of selected forecasting methods. The research datasets, experimental training code and model weights remain private. The alert logic is for retrospective evaluation only.
