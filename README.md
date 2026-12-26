# Uncertainty-aware glucose forecasting

A glucose forecast can answer three different questions. What reading do we expect? How wide is the likely range? How likely is the reading to cross a threshold?

This repository shows how I approach each question in PyTorch. A Transformer reads a person's recent continuous glucose monitor (CGM) history and forecasts **15, 30 and 60 minutes ahead** in one pass.

The [Gaussian mixture Transformer](METHODS.md#gaussian-mixture-transformer) learns two possible glucose distributions at each horizon. Each has its own mean, variance and weight. The model combines them to estimate a prediction interval and the probabilities of low and high glucose.

## Forecasting pipeline

![CGM history enters a Transformer that forecasts glucose at 15, 30 and 60 minutes. All methods produce calibrated intervals. Distribution models also estimate low and high glucose risk. Both paths are evaluated on held-out readings.](docs/forecasting-pipeline.svg)

The shaded band shows the prediction interval. The two shaded tails show the probabilities of low and high glucose at a single forecast time. Conformal calibration adjusts the interval bounds and leaves those probabilities unchanged.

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
model = fit(train, calibration, method="mixture")

forecast = model.predict(test.history)
cutoff = 0.30
alerts = forecast.alerts(cutoff=cutoff)
report = evaluate(test, forecast, cutoff=cutoff)
```

Each row corresponds to a forecast time. The columns are ordered by horizon, from 15 to 30 to 60 minutes.

| Output | What it tells you |
|---|---|
| `forecast.calibrated` | Lower bound, point forecast and upper bound at each horizon |
| `forecast.variance` | Total predictive variance in (mg/dL)² before interval calibration |
| `forecast.low_risk`, `forecast.high_risk` | Probability of a reading below 70 or above 180 mg/dL at that horizon |
| `alerts["low"]`, `alerts["high"]` | Boolean hypoglycemia and hyperglycemia flags at the chosen probability cutoff |
| `report["intervals"]`, `report["flags"]` | Pooled and per-person metrics |

For example, `alerts["low"][:, 1]` contains the 30-minute low flags. These refer to glucose **at** 30 minutes. An earlier low that resolves by then is a different outcome. The cutoff is illustrative. All calculations stay local.

## Choose a method

| `method` | What changes | Available predictions |
|---|---|---|
| [`mixture`](METHODS.md#gaussian-mixture-transformer) | Learn two weighted Gaussian components and a separate variance at each horizon. | Median, interval and threshold probabilities |
| [`quantile`](METHODS.md#quantile-regression) | Learn the 5th, 50th and 95th percentiles directly. | Median and interval |
| [`tube`](METHODS.md#tube-loss) | Learn the lower and upper bounds together with Tube Loss. | Interval and midpoint |
| [`evidential`](METHODS.md#evidential-regression) | Estimate a Student-t distribution in a single pass using evidential regression. | Median, interval and threshold probabilities |
| [`gaussian`](METHODS.md#gaussian-regression) | Learn a mean and standard deviation for each horizon. | Median, interval and threshold probabilities |
| [`dropout`](METHODS.md#monte-carlo-dropout) | Keep dropout active for repeated passes through one trained model. | Median, interval and threshold probabilities |
| [`ensemble`](METHODS.md#deep-ensembles) | Combine forecasts from independently trained models. | Median, interval and threshold probabilities |

For `quantile` and `tube`, skip the `alerts` line. These methods return intervals without a full distribution, so variance and risk fields are `None` and the report's flag list is empty.

## Choose a calibration method

The default `calibrator="split"` uses one validation adjustment per horizon. [Adaptive conformal calibration](METHODS.md#adaptive-conformal-calibration) updates the adjustment separately for each person and horizon as validation outcomes become available. It works with all seven methods and requires at least 24 complete validation windows per person.

```python
model = fit(train, calibration, method="evidential", calibrator="adaptive")
forecast = model.predict(test.history, person=test.person)
report = evaluate(test, forecast)
```

[Read the methodology](METHODS.md) for equations and implementation notes for each model, both calibration methods and the alert rules.

This is a standalone implementation of selected forecasting methods. The research datasets, experimental training code and model weights remain private. The alert logic is for retrospective evaluation only.
