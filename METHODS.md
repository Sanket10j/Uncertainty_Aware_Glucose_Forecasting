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

Each window needs 18 historical readings and 12 future five-minute steps. The loader advances one reading at a time. It skips windows containing a missing or irregular time step, including gaps between the forecast time and the final target. Each person needs at least one complete 30-row window in each partition. Split calibration needs at least nine valid windows across people. Adaptive calibration needs at least 24 per person.

No interpolation is performed. A regular timestamp alone cannot establish when a reading became available. If a file already contains values filled using future observations, remove those values before windowing.

## 2. Predict all horizons together

[The Transformer](forecast/model.py) receives two features at each time step. The first is the glucose level, scaled as `glucose / 100 - 1`. The second is the change since the previous reading divided by five. The first change in a window is zero. These fixed scales require no statistics from later observations.

A linear layer projects the two features into 24 dimensions. A learned position vector keeps the readings in order. One encoder layer uses three attention heads to relate the most recent observation to earlier readings. The final position supplies the representation for all three horizons.

The training target at each horizon is the change from the last input, divided by 20 mg/dL. Prediction reverses that transformation. The 60-minute forecast therefore does not depend on feeding the model's 15-minute prediction back as an observation.

## 3. Choose what the model learns

### Quantile regression

For each horizon, the model learns a median and two positive distances from it. Subtracting one distance and adding the other keeps the lower, middle and upper predictions in order. The interval can be asymmetric.

For quantile `q`, define the error as the target minus the prediction. The pinball loss is `max(q × error, (q − 1) × error)`. The training loss averages this quantity over the three quantiles and horizons. The 5th and 95th percentiles form the central 90% interval.

### Tube Loss

Use `method="tube"` when the interval itself is the prediction of interest. The model learns a center and a positive radius. Subtracting and adding that radius produces ordered bounds. The center is the interval midpoint, with no assumption that it estimates the conditional median.

[The loss function](forecast/losses.py) uses the symmetric form with a midpoint split. Every target contributes exactly one term. With lower bound `L`, upper bound `U` and midpoint `m`, the 90% version works as follows.

| Target position | Loss |
|---|---|
| Below the interval | `0.90 × (L − y)` |
| From the lower bound up to the midpoint | `0.10 × (y − L)` |
| From the midpoint through the upper bound | `0.10 × (U − y)` |
| Above the interval | `0.90 × (y − U)` |

A miss pulls the nearer bound outward. An interior reading draws the nearer bound inward. A reading on a boundary contributes zero loss. This example uses the midpoint convention for ties and omits the optional width penalty. See [Anand, Bandyopadhyay and Chandra, equation 11](https://arxiv.org/pdf/2412.06853#page=7).

### Evidential regression

Use `method="evidential"` to predict a distribution with one forward pass. At each horizon, the Transformer outputs four parameters of a Normal-Inverse-Gamma distribution. The location `m` predicts the change in glucose. The strength `v` and rate `b` are positive, and the shape `a` exceeds one.

[The training objective](forecast/losses.py) integrates over the unknown Gaussian mean and variance. This gives a Student-t distribution with location `m`, degrees of freedom `2a` and scale `sqrt(b × (1 + v) / (v × a))`. The loss combines its negative log likelihood with `0.01 × |y − m| × (2v + a)`. Here `y` is the scaled change. The extra term penalizes large errors more when the model assigns strong evidence to its prediction. The coefficient is an illustrative default. See [Amini et al., equations 7–10](https://proceedings.neurips.cc/paper/2020/file/aab085461de182608ee9f607f3f7d18f-Paper.pdf).

[At prediction time](forecast/uncertainty.py), the code converts location and scale back to mg/dL. SciPy computes the 5th and 95th percentiles and the two tail probabilities. These probabilities reflect the fitted model and require separate evaluation.

### Gaussian regression

The Gaussian head predicts a mean and a positive standard deviation at each horizon. Gaussian negative log-likelihood penalizes errors relative to the predicted spread and also penalizes excessive spread. Each horizon describes a separate marginal distribution. This implementation does not estimate the probability of a complete future trajectory.

### Monte Carlo dropout and deep ensembles

[The uncertainty code](forecast/uncertainty.py) uses two ways to obtain multiple Gaussian forecasts.

- **Monte Carlo dropout** runs one fitted network 12 times with dropout active. Gradients stay disabled, and the model returns to evaluation mode after the passes.
- **Deep ensembles** train three networks from independent initializations and run each once with dropout off.

Each forecast contributes equally to the predictive distribution. At a candidate glucose value, the code averages the component cumulative probabilities. It then uses bisection to locate the 5th, 50th and 95th percentiles of that mixture. Averaging the members' interval endpoints would lose information about disagreement between their centers.

## 4. Calibrate on validation readings

[The fitting pipeline](forecast/pipeline.py) trains for a fixed number of epochs, then collects validation forecasts. The default is eight epochs with AdamW, batches of 128 and a learning rate of 0.003. The seed and epoch count are arguments to `fit`. Keep the calibration segment separate from model selection.

### Split conformal calibration

For each horizon, let `L` and `U` be the raw interval bounds and `y` the observed reading.

1. Measure how far each validation reading falls outside the interval with `max(L − y, y − U)`.
2. Pool the scores across people for this horizon. With `n` scores, take the value at the one-based rank `ceil(0.90 × (n + 1))` in ascending order.
3. Replace a negative correction with zero. Subtract the correction from the lower bound and add it to the upper bound. The point forecast stays fixed.

This expansion-only version of split conformal calibration never shrinks an interval. The three corrections are stored in `model.offset`. Overlapping windows are dependent, so the target coverage is an empirical goal. It does not guarantee coverage for each person or simultaneous coverage at all three horizons.

### Adaptive conformal calibration

Set `calibrator="adaptive"` in `fit` and pass `person=test.person` to `predict`. Keep the validation windows in the chronological order returned by `load_windows`. Use the same file's person indices at prediction time. A missing or unknown index raises an error.

[The adaptive example](forecast/adaptive.py) uses a separate score distribution and update for each person and horizon. It adapts only on the validation segment. The update follows [Gibbs and Candès, equation 2](https://arxiv.org/pdf/2106.00170). The spacing, clipping and freeze below are choices for this example.

1. Sort the interval scores from the first half of that person's validation windows to form a fixed reference. Start the working miss rate `p` at 0.10.
2. Choose the reference score at rank `ceil((n + 1) × (1 − p))`. Apply only nonnegative expansions. Here `n` is the number of reference scores.
3. Wait until the final reference outcome is available. For a 30-minute forecast, advance six five-minute windows between updates. The 15- and 60-minute horizons use three and twelve windows respectively. If the loader skips a gap, the wait can be longer.
4. For each selected forecast, record `miss = 1` if its target falls outside the expanded interval and zero otherwise. Update `p` to `p + 0.02 × (0.10 − miss)` and clip it to the range from `1 / (n + 1)` through `0.50`.
5. Freeze the final expansion in `model.offset` under that person's index. Predictions on test histories use the stored values without consulting any test outcomes.

A miss lowers the working miss rate and can widen the next interval. A covered reading nudges it in the opposite direction. Several updates may choose the same rank when the reference is short. This validation replay makes no online coverage guarantee.

## 5. Evaluate low and high glucose flags

An interval answers a different question from a threshold probability. Three quantiles or a pair of learned bounds do not specify how probability is distributed between them. The quantile and Tube Loss models therefore leave `low_risk` and `high_risk` unset and return an empty flag list.

For a predictive cumulative distribution `F`, the low probability is `F(70)` and the high probability is `1 − F(180)`. Both use the original distribution. Interval expansion does not alter those probabilities. A flag is counted when its probability reaches the chosen cutoff. The example cutoff of 0.30 is an illustration. Set it before test evaluation.

A 60-minute low flag refers to the reading exactly 60 minutes ahead. A low reading that occurs and resolves earlier is a different outcome. Consecutive flags are counted individually, so the counts do not represent distinct episodes.

## 6. Read the evaluation

[The evaluation module](forecast/evaluate.py) separates pooled and per-person metrics at every horizon. People with longer records contribute more windows to the pooled summaries.

| Metric | Interpretation |
|---|---|
| MAE | Mean absolute difference between the point forecast and the reading, in mg/dL. |
| PICP | Fraction of readings inside the interval, including both bounds. |
| MPIW | Mean upper bound minus lower bound, in mg/dL. Check coverage before comparing widths. |
| Interval score | Width plus 20 times the distance outside a 90% interval. Lower is better. |
| Recall | Fraction of low or high readings that were flagged. Misses reduce recall. |
| Precision | Fraction of flags that corresponded to the specified outcome. False flags reduce precision. |
| Brier score | Mean squared difference between the forecast probability and the binary outcome. Lower is better. |

Raw and calibrated intervals appear separately. Precision or recall is `None` when its denominator is zero. The code evaluates forecasts and makes no treatment decisions.
