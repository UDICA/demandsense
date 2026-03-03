# Drift Detection

## Why Drift Matters

A forecasting model is a snapshot of the patterns in the data at training time. The moment it is deployed, the world starts diverging from that snapshot. Consumer behavior shifts, competitors change prices, supply chains get disrupted, new products cannibalize old ones. The model does not know any of this. It keeps producing forecasts based on patterns that may no longer hold.

There are two ways this manifests:

1. **Data drift**: the input features have changed. The distribution of prices, promotion frequencies, or demand volumes coming into the model no longer resembles what the model was trained on. The model is being asked to extrapolate into territory it has not seen.

2. **Concept drift**: the relationship between inputs and outputs has changed. Even if the features look the same, the demand response to those features is different. A price that used to drive 200 units now drives 150. The model's learned mapping is stale.

DemandSense monitors both, independently, because they can happen at different times and require different interpretations.

## Data Drift Detection

Data drift is detected by comparing the distribution of each input feature over a recent window against the reference distribution captured from training data.

### Population Stability Index (PSI)

PSI measures how much a feature's distribution has shifted by comparing two histograms (reference vs. current).

**Calculation:**

1. Bin the reference distribution into N equal-frequency buckets
2. Compute the proportion of observations in each bucket for both reference (R) and current (C)
3. PSI = sum over buckets of: (C_i - R_i) * ln(C_i / R_i)

**Interpretation:**

| PSI | Interpretation |
|---|---|
| < 0.1 | No significant shift |
| 0.1 - 0.2 | Moderate shift (warning) |
| > 0.2 | Significant shift (action needed) |

PSI is symmetric in the sense that it detects any distributional change, but it is most sensitive to shifts in the tails. A feature whose mean moves slightly but whose shape changes substantially will produce a high PSI.

**Default threshold**: 0.2 (critical), 0.1 (warning). Configurable via `DRIFT_PSI_THRESHOLD`.

### Kolmogorov-Smirnov Test

The KS test is a non-parametric test that compares two distributions by measuring the maximum distance between their cumulative distribution functions (CDFs).

**How it works:**

1. Sort both the reference and current samples
2. Compute the empirical CDF for each
3. The KS statistic D = max |F_ref(x) - F_current(x)| over all x
4. The p-value indicates the probability of observing this distance under the null hypothesis that both samples come from the same distribution

**Interpretation:**

A low p-value (below the threshold) indicates the distributions are statistically different. The KS test is sensitive to any kind of distributional change (location, spread, shape) but requires a meaningful sample size to have power.

**Default threshold**: p-value < 0.05 (drift detected). Configurable via `DRIFT_KS_THRESHOLD`.

### Jensen-Shannon Divergence

JS divergence is a symmetrized, smoothed version of KL divergence. It measures how distinguishable two probability distributions are.

**Calculation:**

1. Compute the histogram (probability distribution) for reference (P) and current (Q)
2. M = (P + Q) / 2
3. JSD = (KL(P || M) + KL(Q || M)) / 2

Where KL is the Kullback-Leibler divergence: KL(P || Q) = sum P_i * ln(P_i / Q_i)

**Interpretation:**

| JSD | Interpretation |
|---|---|
| < 0.05 | Distributions are very similar |
| 0.05 - 0.1 | Moderate divergence (warning) |
| > 0.1 | Significant divergence (action needed) |

JS divergence is bounded between 0 and ln(2) (approximately 0.693), making it more interpretable than raw KL divergence. It handles zero-probability bins gracefully through the mixture distribution M.

**Default threshold**: 0.1 (critical), 0.05 (warning). Configurable via `DRIFT_JS_THRESHOLD`.

### Combined Assessment

Each feature is tested with all three methods. The per-feature status is determined by the worst result across the three tests. The overall data drift status is the worst status across all features.

This design is intentionally conservative: if any test on any feature signals critical drift, the system reports critical. False positives are preferable to missed drift, because the retraining pipeline validates before promoting a new model anyway. A false positive triggers retraining that produces a new model which fails the champion/challenger comparison and gets discarded. A missed drift leaves a degrading model in production.

## Concept Drift Detection

Concept drift is detected by monitoring the stream of prediction errors over time. Unlike data drift, which looks at input features, concept drift looks at outcomes: are the forecasts getting worse?

### ADWIN (ADaptive WINdowing)

ADWIN detects **abrupt changes** in the error distribution. It maintains a variable-length window of recent errors and looks for a point where the window can be split into two sub-windows with statistically different means.

**How it works:**

1. Maintain a window of the N most recent prediction errors
2. For each possible split point, divide the window into two sub-windows (left and right)
3. Compute the mean of each sub-window
4. Use a Hoeffding bound to test whether the difference in means is statistically significant given the sub-window sizes
5. If a significant split is found, drift is detected at that change point

**Key parameter**: `delta` controls the confidence level. Smaller delta = more sensitive (more false positives). Default: 0.002.

**When ADWIN fires**: a sudden event disrupted demand patterns. A competitor launched a promotion, a supply shortage hit, a viral social media post drove unexpected demand. The error mean jumped at a specific point in time.

### Page-Hinkley Test

Page-Hinkley detects **gradual trends** in the error mean. While ADWIN looks for a change point, Page-Hinkley looks for a sustained upward drift.

**How it works:**

1. Maintain a running estimate of the error mean
2. At each new observation, compute the cumulative sum of deviations from the mean (minus a tolerance delta)
3. Track the minimum of this cumulative sum seen so far
4. If the current cumulative sum exceeds the minimum by more than the threshold, the test fires

**Key parameters:**

- `delta`: minimum magnitude of change to detect. Filters out small fluctuations. Default: 0.005.
- `threshold`: cumulative-sum threshold for the alarm. Higher = less sensitive. Default: 50.0.
- `alpha`: exponential decay for the running mean estimate. Default: 0.9999 (very slow decay, so the baseline is stable).

**When Page-Hinkley fires**: the model is slowly getting worse. Seasonality is shifting, a long-term trend is changing, or the market is gradually evolving away from the patterns the model learned. There is no single change point; the degradation is continuous.

## How DemandSense Combines Them

The drift detection worker runs on a configurable schedule (default: daily as a Kubernetes CronJob). Each run:

1. **Pulls recent data**: predictions and their matched actuals from the last N days
2. **Computes errors**: absolute error for each prediction-actual pair
3. **Runs data drift tests**: compares recent feature distributions against training-time reference
4. **Runs concept drift tests**: feeds the error stream into ADWIN and Page-Hinkley
5. **Combines results**:
   - If any test reports **critical**: overall status = critical
   - If any test reports **warning** (and none are critical): overall status = warning
   - Otherwise: overall status = healthy
6. **Persists the result**: writes a drift event to the database with full details
7. **Triggers response**: if status is critical, the drift response handler fires

The dashboard reads these drift events and displays them as a timeline with status indicators.

## Tuning Thresholds

The default thresholds are calibrated for the sample dataset and work well as a starting point. For real data, you will likely need to adjust them.

### When to loosen thresholds (increase PSI/JS, decrease KS p-value)

- Your data is inherently noisy or volatile (e.g., fashion retail, flash sales)
- You are getting too many false positives (retraining is triggering too often without improving the model)
- Your products have high demand variance by nature

### When to tighten thresholds (decrease PSI/JS, increase KS p-value)

- Your data is stable and predictable (e.g., utilities, staples)
- The cost of a degraded forecast is high (e.g., perishable goods, capacity planning)
- You want earlier warning of subtle shifts

### Configuration

All thresholds are set via environment variables or Helm values:

| Variable | Default | Effect |
|---|---|---|
| `DRIFT_PSI_THRESHOLD` | 0.2 | PSI above this = critical |
| `DRIFT_KS_THRESHOLD` | 0.05 | KS p-value below this = drift detected |
| `DRIFT_JS_THRESHOLD` | 0.1 | JS divergence above this = critical |
| `DRIFT_ADWIN_DELTA` | 0.002 | ADWIN sensitivity (smaller = more sensitive) |
| `DRIFT_PAGE_HINKLEY_DELTA` | 0.005 | Page-Hinkley minimum change magnitude |
| `DRIFT_PAGE_HINKLEY_THRESHOLD` | 50.0 | Page-Hinkley cumulative-sum alarm threshold |
| `DRIFT_PAGE_HINKLEY_ALPHA` | 0.9999 | Page-Hinkley running mean decay |

## Automated Response Pipeline

When drift is detected at the critical level, the following sequence runs automatically:

```
Drift Detected (critical)
    │
    ▼
Cooldown Check ──── Within cooldown period? ──► Log and wait
    │                                            (no retraining)
    │ (cooldown expired)
    ▼
Retraining Triggered
    │
    ▼
Pull Latest Data (including recent actuals)
    │
    ▼
Feature Engineering (full pipeline on updated data)
    │
    ▼
Hyperparameter Optimization (Optuna)
    │
    ▼
Model Training + Evaluation
    │
    ▼
Register New Model in MLflow (as challenger)
    │
    ▼
Champion/Challenger Comparison
    │
    ├── Challenger wins by margin ──► Promote to production
    │                                  API hot-reloads new model
    │                                  Dashboard shows model swap
    │
    └── Challenger does not win ──► Keep current model
                                     Log outcome
                                     Set cooldown timer
```

The cooldown period (`RETRAIN_COOLDOWN_HOURS`, default 24h) prevents the system from retraining in a loop during extended periods of volatility. If drift persists after the cooldown expires, the system will try again with even more recent data.

The champion margin (`RETRAIN_CHAMPION_MARGIN`, default 0.05 = 5%) ensures that retraining only takes effect when there is a meaningful improvement. A model that is 0.1% better is not worth the risk of a production swap; one that is 5% better is.
