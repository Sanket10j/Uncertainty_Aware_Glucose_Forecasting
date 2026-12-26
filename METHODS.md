# Forecasting methodology

At 10:00 the model sees a history ending at 10:00. It predicts readings at 10:15, 10:30 and 11:00. Each model uses the same history and target times. What changes is how it represents uncertainty.

[Inputs](#1-prepare-the-inputs) · [Transformer](#2-encode-the-history) · [Models](#3-choose-a-forecasting-method) · [Calibration](#4-calibrate-the-intervals) · [Alerts](#5-estimate-risk-and-flag-readings) · [Evaluation](#6-evaluate-the-forecasts)

## 1. Prepare the inputs

[The loader](forecast/data.py) expects one row per reading.

| Column | Requirement |
|---|---|
| `patient_id` | A stable local pseudonym |
| `timestamp` | ISO 8601 with a UTC offset, including `Z` for UTC |
| `glucose` | A positive, finite value in mg/dL |

The loader converts timestamps to UTC, rejects duplicates within a person and sorts each person's readings separately. Person indices start at 1 and follow the order in which identifiers first appear in the file.

Each person's earliest 60% of rows go to training, the next 20% to calibration and the last 20% to testing. Windows are built **after** the split. This evaluates later readings for familiar people. Generalization to unseen people would need a different split.

A complete window contains 18 historical readings and 12 future steps on a five-minute grid. The loader advances one row at a time and skips windows that cross gaps. Every person needs at least one complete window per partition. The calibration methods have additional requirements below.

No interpolation is performed. A regular timestamp alone cannot establish when a reading became available. Exclude readings filled using future observations before constructing windows.

## 2. Encode the history

Let $g_t$ be the last observed glucose value. The horizon $h$ counts five-minute steps. Each training target $y_h$ is a scaled change and $G_h$ is the future reading in mg/dL.

```math
h\in\{3,6,12\},\qquad G_h=g_{t+h},\qquad y_h=\frac{G_h-g_t}{20}.
```

[The Transformer](forecast/model.py) receives two features per time step. It uses zero for the first change in a window. A linear embedding and a learned position vector preserve time order.

```math
x_i=\left(\frac{g_i}{100}-1,\ \frac{g_i-g_{i-1}}{5}\right),\qquad e_i=W x_i+b+p_i.
```

One encoder layer uses three attention heads. Within a head, query, key and value vectors are projections of the embeddings. Before dropout, attention weights determine how much each observed time step contributes. [Vaswani et al.](https://arxiv.org/abs/1706.03762)

```math
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
```

The last encoded position feeds all three forecasts directly. No prediction becomes an input to a later horizon. To return to mg/dL, add $g_t$ to 20 times the predicted change. Multiply standard deviations by 20 and variances by 400.

## 3. Choose a forecasting method

The formulas below describe one horizon unless a sum over horizons is shown. The [training loop](forecast/model.py) averages losses across windows and horizons. Defaults are eight epochs, AdamW with learning rate 0.003 and batches of 128.

### Gaussian mixture Transformer

With `method="mixture"`, [one network](forecast/mixture.py) predicts two Gaussian components per horizon. This is a small example of a [mixture density network](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/). The components describe possible outcomes for a given history. They have no assigned physiological meaning.

For component $k$, the model learns a weight logit $a_{hk}$, mean $\mu_{hk}$ and spread parameter $s_{hk}$. The softmax runs across components **within each horizon**.

```math
\pi_{hk}=\frac{\exp(a_{hk})}{\sum_{j=1}^{2}\exp(a_{hj})},\qquad
\sigma_{hk}=\operatorname{softplus}(s_{hk})+0.02.
```

The density of the scaled change combines the two components. The sole training objective is the average negative log likelihood of the three observed changes. The code uses `logsumexp` for numerical stability.

```math
p_h(y)=\sum_{k=1}^{2}\pi_{hk}\,\mathcal{N}(y\mid\mu_{hk},\sigma_{hk}^2),
\qquad \mathcal{L}=-\frac{1}{3}\sum_{h\in\{3,6,12\}}\log p_h(y_h).
```

**Why estimate variance at each horizon?** The same history can support a narrow range at 15 minutes and a wider one at 60 minutes. Each horizon learns its own spread, without a constraint that it must increase over time. Total variance includes both the variance within each component and the distance between component means.

```math
\bar\mu_h=\sum_k\pi_{hk}\mu_{hk},\qquad
\operatorname{Var}(G_h)=400\sum_k\pi_{hk}\left[\sigma_{hk}^2+(\mu_{hk}-\bar\mu_h)^2\right].
```

`forecast.variance` reports this quantity. The point forecast is the mixture median, which can differ from its mean. The [alert calculation](#5-estimate-risk-and-flag-readings) uses the full distribution.

### Gaussian regression

With `method="gaussian"`, one mean and one positive standard deviation describe each horizon. Up to a constant, the Gaussian negative log likelihood is

```math
\mathcal{L}_h=\log\sigma_h+\frac{(y_h-\mu_h)^2}{2\sigma_h^2}.
```

The squared error term penalizes a confident miss. The logarithm penalizes excessive spread.

### Monte Carlo dropout

With `method="dropout"`, a single trained Gaussian model makes 12 passes with different dropout masks. The probability of a reading below a value is averaged across passes. Here $\Phi$ denotes the standard normal cumulative distribution function. [Gal and Ghahramani](https://proceedings.mlr.press/v48/gal16.html)

```math
F_h^{\mathrm{MC}}(y)=\frac{1}{12}\sum_{r=1}^{12}\Phi\left(\frac{y-\mu_h^{(r)}}{\sigma_h^{(r)}}\right).
```

Gradients remain disabled and the network returns to evaluation mode after the passes.

### Deep ensembles

With `method="ensemble"`, three Gaussian models train from independent initializations. Each model contributes equal weight. [Lakshminarayanan et al.](https://arxiv.org/abs/1612.01474)

```math
p_h^{\mathrm{ens}}(y)=\frac{1}{3}\sum_{j=1}^{3}\mathcal{N}\left(y\mid\mu_h^{(j)},(\sigma_h^{(j)})^2\right).
```

For both ensembles and dropout, [the prediction code](forecast/uncertainty.py) inverts the averaged CDF to find the 5th, 50th and 95th percentiles. The same total variance calculation applies with equal weights.

### Quantile regression

With `method="quantile"`, the head predicts a median and two positive distances from it. This keeps the lower, middle and upper quantiles ordered while allowing asymmetric intervals.

```math
e_q=y_h-\hat y_{h,q},\qquad
\rho_q(e_q)=\max(qe_q,(q-1)e_q),\qquad q\in\{0.05,0.50,0.95\}.
```

The model averages this pinball loss over the three quantiles. The outer two give a nominal 90% interval.

### Tube Loss

With `method="tube"`, the model learns a center and a positive radius. The midpoint $m=(L+U)/2$ is the point forecast. It need not be the median. [The symmetric loss](forecast/losses.py) scores each target in exactly one of four regions. [Anand, Bandyopadhyay and Chandra, equation 11](https://arxiv.org/pdf/2412.06853#page=7)

```math
\mathcal{L}_{\mathrm{tube}}(y)=
\begin{cases}
0.90(L-y) & y<L,\\
0.10(y-L) & L\leq y<m,\\
0.10(U-y) & m\leq y\leq U,\\
0.90(y-U) & y>U.
\end{cases}
```

An observation outside the interval pulls the nearer bound outward. An interior observation draws the nearer bound inward. The loss is zero at either boundary. This version omits the optional width penalty.

### Evidential regression

With `method="evidential"`, one forward pass predicts four Normal-Inverse-Gamma parameters. The location $m$ predicts the change, the strength $v$ and rate $b$ are positive, and the shape $a$ exceeds one. Integrating over the Gaussian mean and variance yields a Student-t distribution with location $m$, degrees of freedom $\nu$ and scale $s$.

```math
\nu=2a,\qquad s^2=\frac{b(1+v)}{va},\qquad
\mathcal{L}_h=-\log t_\nu(y_h\mid m,s)+0.01| y_h-m|(2v+a).
```

[The extra penalty](forecast/losses.py) increases when a large error accompanies strong evidence. Its coefficient is illustrative. SciPy computes the predictive quantiles and tails after conversion to mg/dL. [Amini et al., equations 7–10](https://proceedings.neurips.cc/paper/2020/file/aab085461de182608ee9f607f3f7d18f-Paper.pdf)

## 4. Calibrate the intervals

[The fitting pipeline](forecast/pipeline.py) estimates interval adjustments using validation readings only. Keep model selection separate from calibration. From here on $L_i$, $U_i$ and $G_i$ denote interval bounds and the observed glucose in mg/dL at one horizon for window $i$.

### Split conformal calibration

The default `calibrator="split"` pools at least nine validation windows across people for each horizon. A score is positive when the observation falls outside its predicted bounds. Let $S_{(k)}$ denote the $k$th smallest score. This expansion-only approach adapts [conformalized quantile regression](https://arxiv.org/abs/1905.03222) to the interval outputs.

```math
S_i=\max(L_i-G_i,G_i-U_i),\qquad
k=\lceil 0.90(n+1)\rceil,\qquad d=\max(0,S_{(k)}).
```

```math
[L_i',U_i']=[L_i-d,U_i+d].
```

The three offsets in `model.offset` stay fixed during testing. Calibration changes the interval bounds only. It leaves the point forecast, variance and threshold probabilities unchanged.

### Adaptive conformal calibration

Set `calibrator="adaptive"` and pass `person=test.person` to `predict`. Keep validation windows in chronological order and use person indices from the same `load_windows` call. The [adaptive example](forecast/adaptive.py) requires at least 24 complete validation windows per person.

1. For each person and horizon, sort the first half of the validation scores to form a fixed reference of size $n$. Start the working miss rate $p$ at 0.10.
2. Use rank $\lceil(n+1)(1-p)\rceil$ and the same nonnegative expansion as above.
3. Wait for the last reference target. Then advance by three, six or twelve valid windows between updates for the 15-, 30- or 60-minute horizon respectively. This spacing lets the previous target become available before the next update on a complete five-minute grid. Skipped gaps can extend the wait.
4. After each selected target becomes available, update the working miss rate. The indicator is one for a miss and zero for a covered reading.

```math
E_i=\mathbf{1}\{G_i\notin[L_i',U_i']\},\qquad
p_{i+1}=\operatorname{clip}\left(p_i+0.02(0.10-E_i),\frac{1}{n+1},0.50\right).
```

A miss lowers $p$ and can widen the next interval. A covered observation nudges it in the opposite direction. Short references can yield the same rank after several updates.

The update follows [Gibbs and Candès, equation 2](https://arxiv.org/pdf/2106.00170). This example adds spacing, clipping and a final freeze. It stores the last correction for each person and horizon before testing. Neither calibration option updates on test outcomes. Overlapping windows are dependent, so the coverage target is an empirical goal, with no guarantee for each person or all horizons simultaneously.

## 5. Estimate risk and flag readings

For the Gaussian mixture, convert the component means and standard deviations to mg/dL. The probability that the reading at horizon $h$ is at or below $g$ is the weighted sum of Gaussian cumulative probabilities.

```math
M_{hk}=g_t+20\mu_{hk},\qquad D_{hk}=20\sigma_{hk},\qquad
F_h(g)=\sum_k\pi_{hk}\Phi\left(\frac{g-M_{hk}}{D_{hk}}\right).
```

The [risk calculation](forecast/uncertainty.py) uses the two tails of the predictive distribution. For the continuous models in this repository, the low and high probabilities are

```math
r_h^{\mathrm{low}}=P(G_h<70)=F_h(70),\qquad
r_h^{\mathrm{high}}=P(G_h>180)=1-F_h(180).
```

`forecast.alerts(cutoff=0.30)` returns separate Boolean flags for hypoglycemia and hyperglycemia without reading any future targets. For a fixed cutoff $\tau$, the rule is

```math
A_h^{\mathrm{low}}=\mathbf{1}\{r_h^{\mathrm{low}}\geq\tau\},\qquad
A_h^{\mathrm{high}}=\mathbf{1}\{r_h^{\mathrm{high}}\geq\tau\}.
```

The two flags can both be true when substantial probability lies in both tails. A 60-minute flag concerns the reading exactly one hour ahead. It says nothing about an earlier excursion that resolves before then. The cutoff is illustrative and must be fixed before test evaluation. These examples are for retrospective analysis only.

Quantile regression and Tube Loss do not determine a full distribution. Their variance and risk fields are `None`, `alerts()` raises an error and `evaluate` returns an empty flag list.

## 6. Evaluate the forecasts

[The evaluator](forecast/evaluate.py) reports pooled and per-person metrics at every horizon. People with longer records contribute more windows to pooled summaries. Let $N$ count windows and $\hat G_i$ be the point forecast. Mean absolute error and the two interval measures are

```math
\mathrm{MAE}=\frac{1}{N}\sum_i|G_i-\hat G_i|,\qquad
\mathrm{PICP}=\frac{1}{N}\sum_i\mathbf{1}\{L_i\leq G_i\leq U_i\}.
```

```math
\mathrm{MPIW}=\frac{1}{N}\sum_i(U_i-L_i),\qquad
\mathrm{IS}_{90}=\frac{1}{N}\sum_i\left[U_i-L_i+20\max(0,L_i-G_i,G_i-U_i)\right].
```

Check coverage (PICP) alongside mean width (MPIW). A narrow interval can miss many readings. The interval score charges for width and adds a penalty for misses. Lower scores are better. Raw and calibrated intervals appear separately.

For each alert type, let $z_i$ indicate the observed event and $r_i$ its predicted probability. True positives are hits, false positives are false flags and false negatives are missed readings.

```math
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN},\qquad
\mathrm{Brier}=\frac{1}{N}\sum_i(r_i-z_i)^2.
```

Precision and recall are `None` when their denominators are zero. The Brier score evaluates the probabilities before applying a cutoff. Consecutive flags count individually, so counts can include several forecasts for one excursion.
