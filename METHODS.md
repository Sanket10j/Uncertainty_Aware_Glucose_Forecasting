# Forecasting methodology

## 1. Define what the model can see

At a forecast time of 10:00, the input ends at 10:00. The targets are the readings at 10:15, 10:30 and 11:00. The model never receives a future reading as an input, even when predicting the longer horizons.

[The loader](forecast/data.py) expects a CSV with one row per reading.

| Column | Requirement |
|---|---|
| `patient_id` | A nonempty, stable identifier. Use a local pseudonym. |
| `timestamp` | An ISO 8601 timestamp with a UTC offset, including `Z` for UTC. |
| `glucose` | A positive, finite value in mg/dL. |

The loader converts times to UTC and sorts each person's readings separately. Duplicate timestamps within a person raise an error. Extra columns are ignored. The integer used for per-person reporting follows the order in which identifiers first appear in the file, starting at 1.

Each person's earliest 60% of rows go to training, the next 20% to calibration and the last 20% to testing. Windows are built **after** the split. This measures performance on later readings from the same people. Evaluating a new person would require a different split.

Each window needs 18 historical readings and 12 future five-minute steps. The loader advances one reading at a time. It skips windows containing a missing or irregular time step, including gaps between the forecast time and the final target. Each person needs at least one complete 30-row window in each partition. Calibration needs at least nine valid windows across people.

No interpolation is performed. A regular timestamp alone cannot establish when a reading became available. If a file already contains values filled using future observations, remove those values before windowing.

## 2. Predict all horizons together

[The Transformer](forecast/model.py) receives two features at each time step. The first is the glucose level, scaled as `glucose / 100 - 1`. The second is the change since the previous reading divided by five. The first change in a window is zero. These fixed scales require no statistics from later observations.

A linear layer projects the two features into 24 dimensions. A learned position vector keeps the readings in order. One encoder layer uses three attention heads to relate the most recent observation to earlier readings. The final position supplies the representation for all three horizons.

The training target at each horizon is the change from the last input, divided by 20 mg/dL. Prediction reverses that transformation. The 60-minute forecast therefore does not depend on feeding the model's 15-minute prediction back as an observation.

## 3. Choose what the model learns

### Quantile regression

For each horizon, the model learns a median and two positive distances from it. Subtracting one distance and adding the other keeps the lower, middle and upper predictions in order. The interval can be asymmetric.

For quantile `q`, define the error as the target minus the prediction. The pinball loss is `max(q × error, (q − 1) × error)`. The training loss averages this quantity over the three quantiles and horizons. The 5th and 95th percentiles form the central 90% interval.

### Gaussian regression

The second head predicts a mean and a positive standard deviation at each horizon. Gaussian negative log-likelihood penalizes errors relative to the predicted spread and also penalizes excessive spread. Each horizon describes a separate marginal distribution. This implementation does not estimate the probability of a complete future trajectory.

### Monte Carlo dropout and deep ensembles

[The uncertainty code](forecast/uncertainty.py) uses two ways to obtain multiple Gaussian forecasts.

- **Monte Carlo dropout** runs one fitted network 12 times with dropout active. Gradients stay disabled, and the model returns to evaluation mode after the passes.
- **Deep ensembles** train three networks from independent initializations and run each once with dropout off.

Each forecast contributes equally to the predictive distribution. At a candidate glucose value, the code averages the component cumulative probabilities. It then uses bisection to locate the 5th, 50th and 95th percentiles of that mixture. Averaging the members' interval endpoints would lose information about disagreement between their centers.

## 4. Calibrate on validation readings

[The fitting pipeline](forecast/pipeline.py) trains for a fixed number of epochs, then collects validation forecasts. The default is eight epochs with AdamW, batches of 128 and a learning rate of 0.003. The seed and epoch count are arguments to `fit`. Keep the calibration segment separate from model selection.

For each horizon, let `L` and `U` be the raw interval bounds and `y` the observed reading.

1. Measure how far each validation reading falls outside the interval with `max(L − y, y − U)`.
2. Pool the scores across people for this horizon. With `n` scores, take the value at the one-based rank `ceil(0.90 × (n + 1))` in ascending order.
3. Replace a negative correction with zero. Subtract the correction from the lower bound and add it to the upper bound. The median stays fixed.

This expansion-only version of split conformal calibration never shrinks an interval. The three corrections are stored in `model.offset`. Overlapping windows are dependent, so the target coverage is an empirical goal. It does not guarantee coverage for each person or simultaneous coverage at all three horizons.

## 5. Evaluate low and high glucose flags

An interval answers a different question from a threshold probability. Three quantiles do not specify how probability is distributed between them. The quantile model therefore leaves `low_risk` and `high_risk` unset and returns an empty flag list.

For a predictive cumulative distribution `F`, the low probability is `F(70)` and the high probability is `1 − F(180)`. Both use the original distribution. Interval expansion does not alter those probabilities. A flag is counted when its probability reaches the chosen cutoff. The example cutoff of 0.30 is an illustration. Set it before test evaluation.

A 60-minute low flag refers to the reading exactly 60 minutes ahead. A low reading that occurs and resolves earlier is a different outcome. Consecutive flags are counted individually, so the counts do not represent distinct episodes.

## 6. Read the evaluation

[The evaluation module](forecast/evaluate.py) separates pooled and per-person metrics at every horizon. People with longer records contribute more windows to the pooled summaries.

| Metric | Interpretation |
|---|---|
| MAE | Mean absolute difference between the forecast median and the reading, in mg/dL. |
| PICP | Fraction of readings inside the interval, including both bounds. |
| MPIW | Mean upper bound minus lower bound, in mg/dL. Check coverage before comparing widths. |
| Interval score | Width plus 20 times the distance outside a 90% interval. Lower is better. |
| Recall | Fraction of low or high readings that were flagged. Misses reduce recall. |
| Precision | Fraction of flags that corresponded to the specified outcome. False flags reduce precision. |
| Brier score | Mean squared difference between the forecast probability and the binary outcome. Lower is better. |

Raw and calibrated intervals appear separately. Precision or recall is `None` when its denominator is zero. The code evaluates forecasts and makes no treatment decisions.
