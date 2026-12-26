# Uncertainty-aware glucose forecasting

A glucose forecast can answer three different questions. What reading do we expect? How wide is the likely range? How likely is the reading to cross a threshold?

This repository shows how I approach each question in PyTorch. A Transformer reads a person's recent continuous glucose monitor (CGM) history and forecasts **15, 30 and 60 minutes ahead** in one pass.

## How the code fits together

| Step | What it does |
|---|---|
| [Prepare the history](forecast/data.py) | Split each person's readings in time order. Keep only complete windows on a five-minute grid. |
| [Train the Transformer](forecast/model.py) | Use glucose levels and recent changes to predict all three horizons together. |
| [Estimate uncertainty](forecast/uncertainty.py) | Predict quantiles directly or combine probability distributions from multiple forecasts. |
| [Calibrate the intervals](forecast/pipeline.py) | Use validation errors to adjust each horizon separately. Freeze the adjustments before testing. |
| [Evaluate forecasts and alerts](forecast/evaluate.py) | Check coverage alongside interval width, and count false alerts alongside missed readings. |

## Use your own readings

Use Python 3.12 and install PyTorch with `python -m pip install -r requirements.txt`. Run the following from the repository root with a local CSV containing `patient_id`, `timestamp` and `glucose`. Timestamps must include a UTC offset. Glucose is in mg/dL.

```python
from forecast import load_windows, fit, evaluate

train, calibration, test = load_windows("data/readings.csv")
model = fit(train, calibration, method="ensemble")

forecast = model.predict(test.history)
report = evaluate(test, forecast, cutoff=0.30)
```

Use `forecast.calibrated` for the lower bound, median and upper bound at each horizon. Use `report["intervals"]` and `report["flags"]` for pooled and per-person metrics. All calculations stay local.

## Choose a method

| `method` | What changes | Available predictions |
|---|---|---|
| `quantile` | Learn the 5th, 50th and 95th percentiles directly. | Median and interval |
| `gaussian` | Learn a mean and standard deviation for each horizon. | Median, interval and threshold probabilities |
| `dropout` | Keep dropout active for repeated passes through one trained model. | Median, interval and threshold probabilities |
| `ensemble` | Combine forecasts from independently trained models. | Median, interval and threshold probabilities |

[Read the methodology](METHODS.md) for the training objectives, conformal correction, probability calculations and evaluation rules.

This is a standalone implementation of selected forecasting methods. The research datasets, experimental training code and model weights remain private. The alert logic is for retrospective evaluation only.
