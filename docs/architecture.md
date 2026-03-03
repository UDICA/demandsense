# Architecture

## High-Level Overview

DemandSense is a closed-loop forecasting system. The core idea: predictions are only useful if someone is watching whether they are still right. The architecture is organized around that feedback loop.

```
                        ┌──────────────────────┐
                        │   Monitoring Dashboard│
                        │       (React)         │
                        └──────────┬───────────┘
                                   │ reads metrics
                                   ▼
┌──────────┐  forecasts  ┌─────────────────┐  predictions+actuals  ┌──────────────────┐
│  Clients ├────────────►│  Prediction API  ├─────────────────────►│ Drift Detection  │
│  (ERP,   │◄────────────┤    (FastAPI)     │                      │    Engine         │
│  scripts)│  responses  └───────┬─────────┘                      └────────┬─────────┘
└──────────┘                     │                                         │
                                 │ loads model                             │ triggers
                                 ▼                                         ▼
                        ┌─────────────────┐                      ┌──────────────────┐
                        │  Model Registry  │◄─────────────────────┤   Retraining     │
                        │    (MLflow)      │   registers new ver  │    Pipeline       │
                        └───────┬─────────┘                      └──────────────────┘
                                │
                                │ stores metadata
                                ▼
                        ┌─────────────────┐
                        │   PostgreSQL     │
                        └─────────────────┘
```

## Components

### Prediction API (FastAPI)

The serving layer. Handles forecast requests, batch predictions, actuals ingestion, and exposes drift status and model information. Runs as a Kubernetes Deployment with a Horizontal Pod Autoscaler — most of the time it is lightly loaded, but it can scale during planning cycles when downstream systems pull forecasts heavily.

Key design choice: every prediction is logged with its timestamp, model version, and product ID. This log is what makes the entire monitoring loop possible. When actuals arrive later, the system matches them against logged predictions to compute accuracy retroactively.

**Endpoints:**
- `POST /api/v1/predict` -- single product forecast
- `POST /api/v1/predict/batch` -- multi-product forecast
- `POST /api/v1/actuals` -- ingest actual demand values
- `GET /api/v1/models/info` -- current model metadata
- `GET /api/v1/drift/status` -- current drift assessment
- `GET /api/v1/metrics/performance` -- rolling accuracy metrics
- `GET /health` -- liveness probe
- `GET /ready` -- readiness probe (503 if model not loaded)

### Forecasting Models

Two model implementations behind a common interface (`BaseForecaster`):

- **LightGBM** (default): gradient-boosted trees operating on engineered features (lags, rolling stats, calendar features). Fast to train, strong baseline, natively supports prediction intervals via quantile regression.
- **Prophet**: Facebook's time-series decomposition model. Better for data with strong seasonality and holiday effects. More interpretable, slower to train.

Both produce point forecasts and 90% prediction intervals. The rest of the pipeline (serving, drift detection, retraining) is model-agnostic — swap models with a single environment variable (`FORECAST_MODEL_TYPE`).

### Feature Engineering Pipeline

Transforms raw time-series data into a tabular feature matrix for model training and inference:

- **Lag features**: demand values at configurable offsets (7, 14, 28 days back)
- **Rolling statistics**: mean, standard deviation, min, max over configurable windows
- **Calendar features**: day of week, month, quarter, is_weekend, is_month_start/end
- **Trend decomposition**: linear trend component extracted from the series

All windows and lags are configurable via environment variables.

### Drift Detection Engine

Two parallel detection mechanisms:

**Data drift** monitors whether the statistical distribution of input features has shifted relative to the training data. Uses three tests: Population Stability Index (PSI), Kolmogorov-Smirnov test, and Jensen-Shannon divergence. Each feature is tested independently; the overall status is the worst-case across features.

**Concept drift** monitors whether prediction errors are getting systematically worse, indicating the relationship between features and demand has changed. Uses ADWIN (detects sudden changes) and Page-Hinkley (detects gradual trends).

The `DriftMonitor` orchestrator runs both detectors, combines their assessments into an overall status (healthy / warning / critical), and persists results. See [drift-detection.md](drift-detection.md) for the statistical details.

### Retraining Pipeline

When drift crosses the critical threshold (or on a scheduled cadence):

1. Pulls latest data including recent actuals
2. Runs the full training pipeline: validation, feature engineering, hyperparameter optimization (Optuna), cross-validation
3. Registers the new model in MLflow
4. **Champion/Challenger evaluation**: runs both the current production model and the new model on a recent holdout window
5. Promotes the new model only if it outperforms by a configurable margin
6. If the new model does not improve, the current model stays in production and the system logs the outcome

A configurable cooldown period prevents retraining loops during temporary volatility.

### Model Registry (MLflow)

Every training run is logged: hyperparameters, evaluation metrics (MAE, MAPE, RMSE, coverage), training data hash, artifacts. Models are versioned with stage transitions (staging -> production). The prediction API loads the current production model on startup and supports hot-reload when a new model is promoted.

### PostgreSQL

Single database backing both MLflow (experiment metadata, model registry) and the application (predictions log, actuals, drift events, retraining history). In production, these could be separate databases; the Helm chart uses a single instance to keep the deployment simple.

### Monitoring Dashboard (React)

Four views:

- **Forecast Performance**: actual vs. predicted demand over time, rolling error metrics, prediction interval coverage
- **Drift Monitor**: per-feature drift indicators, error drift status, drift event timeline, system status badge
- **Model Registry**: version history with metrics comparison, champion/challenger results, training run history
- **System Health**: API latency and throughput, prediction volume, retraining job status, alert history

Polls the API for updates. All data flows through the same API that serves predictions.

## Data Flow

```
Historical CSV ──► Feature Engineering ──► Training Pipeline ──► MLflow Registry
                                                                      │
                                                                      ▼
API Request ──► Feature Engineering ──► Model Inference ──► Response + Prediction Log
                                                                      │
                                                                      ▼
Actuals Upload ──► Match predictions ──► Error computation ──► Drift Detection
                                                                      │
                                                              ┌───────┴────────┐
                                                              ▼                ▼
                                                     Data Drift Test    Concept Drift Test
                                                              │                │
                                                              └───────┬────────┘
                                                                      ▼
                                                              Drift Assessment
                                                              (healthy/warning/critical)
                                                                      │
                                                                      ▼ (if critical)
                                                              Retraining Triggered
                                                                      │
                                                                      ▼
                                                              Champion/Challenger
                                                                      │
                                                              ┌───────┴────────┐
                                                              ▼                ▼
                                                        New model wins   Current model wins
                                                        → Promote         → Keep, log, cooldown
```

## Communication Patterns

| From | To | Protocol | Purpose |
|---|---|---|---|
| Clients | Prediction API | HTTP/REST | Forecast requests, actuals submission |
| Dashboard | Prediction API | HTTP/REST | Metrics, drift status, model info |
| Prediction API | PostgreSQL | TCP (asyncpg) | Prediction logging, actuals storage, drift events |
| Prediction API | MLflow | HTTP | Load production model, model metadata |
| Drift Worker | PostgreSQL | TCP (asyncpg) | Read predictions/actuals, write drift events |
| Retraining Job | MLflow | HTTP | Register new model, read current champion |
| Retraining Job | PostgreSQL | TCP (asyncpg) | Read training data, write retraining history |
| MLflow | PostgreSQL | TCP (psycopg2) | Experiment and registry metadata |

## Technology Choices

| Component | Technology | Rationale |
|---|---|---|
| API framework | FastAPI | Async support, automatic OpenAPI docs, Pydantic integration, strong typing |
| Primary model | LightGBM | Fast training, strong baseline for tabular data, native quantile regression |
| Alternative model | Prophet | Strong seasonality handling, interpretable decomposition, good with holidays |
| Hyperparameter search | Optuna | Bayesian optimization, pruning, minimal boilerplate |
| Model registry | MLflow | Industry standard, versioning with stage transitions, full experiment tracking |
| Drift detection | Custom (scipy) | Full control over thresholds and behavior; avoids heavy dependencies for three well-understood tests |
| Database | PostgreSQL | Reliable, MLflow supports it natively, async driver available (asyncpg) |
| Dashboard | React + TypeScript | Type safety, component model fits the multi-view dashboard, Recharts for time-series visualization |
| Container orchestration | Kubernetes + Helm | Parameterized deployment, HPA for API autoscaling, Jobs for retraining, CronJobs for drift checks |
| CI/CD | GitHub Actions | Native to the repository, GHCR integration for container images |

## Kubernetes Resource Mapping

| Component | K8s Resource | Scaling | Always Running? |
|---|---|---|---|
| Prediction API | Deployment + HPA | Horizontal (CPU-based) | Yes |
| Dashboard | Deployment | Fixed replica count | Yes |
| MLflow | Deployment | Fixed (single instance) | Yes |
| PostgreSQL | StatefulSet + PVC | Fixed (single instance) | Yes |
| Drift Detection | CronJob | N/A (runs on schedule) | No |
| Retraining | Job (on-demand) | N/A (runs to completion) | No |

The always-on components are lightweight. The expensive compute (retraining with hyperparameter optimization) only runs when drift is detected and terminates when done.
