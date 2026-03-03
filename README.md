# DemandSense

**Demand forecasting that stays accurate after you deploy it.**

---

Your demand forecast was accurate when you deployed it three months ago. Is it still accurate today? If you don't know, that's the problem DemandSense solves.

## What DemandSense Does

Every forecasting model has a shelf life. A demand model trained on last year's data might be accurate for a few weeks after deployment, but the world keeps changing: consumer behavior shifts, competitors launch promotions, supply chains get disrupted, new products cannibalize old ones. The model doesn't know any of this -- it keeps producing forecasts based on patterns that no longer hold.

Most teams discover the problem too late. Someone notices the forecasts have been off for weeks, a data scientist manually retrains the model, someone else redeploys it, and the cycle repeats. There's no systematic monitoring, no alerting, and no automated response.

DemandSense treats the model as a living system, not a static artifact. It continuously monitors prediction quality against actuals, detects statistical drift in both the input features and the forecast errors, triggers retraining when drift is confirmed, validates the new model against the old one, and promotes it to production only if it's actually better. The entire lifecycle is automated, observable, and auditable.

The only ongoing responsibility for the user is feeding actual demand data. Everything else -- monitoring, drift detection, retraining, validation, promotion -- is automated.

## Quick Start (Local)

```bash
git clone https://github.com/your-org/demand-sense.git
cd demand-sense
cp .env.example .env
docker-compose up --build
```

| Service | URL |
|---|---|
| Prediction API | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Monitoring Dashboard | http://localhost:3000 |
| MLflow | http://localhost:5000 |

Seed the initial model and sample data:

```bash
./scripts/setup-local.sh
```

## Quick Start (Kubernetes)

```bash
# Default configuration
helm install demand-sense ./helm/demand-sense

# Staging
helm install demand-sense ./helm/demand-sense \
  -f helm/demand-sense/values-staging.yaml \
  --namespace staging --create-namespace

# Production
helm install demand-sense ./helm/demand-sense \
  -f helm/demand-sense/values-production.yaml \
  --namespace production --create-namespace
```

See the [deployment guide](docs/deployment.md) for full instructions.

## The Lifecycle

DemandSense runs a continuous feedback loop: train, deploy, serve, monitor, detect, retrain, validate, promote. Here's what each stage looks like.

### 1. Provide Your Data

Upload a CSV with historical demand data. At minimum: a date column, a demand column, and optionally a product_id for multi-SKU forecasting. Additional columns (price, promotion flags) are used as features if present.

### 2. Get Forecasts

Once trained, the model serves predictions through the API:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "product_id": "SKU_001",
    "horizon_days": 30
  }'
```

Response:

```json
{
  "product_id": "SKU_001",
  "model_version": "v1",
  "forecasts": [
    {"date": "2025-03-03T00:00:00", "predicted": 148.0, "lower_90": 125.0, "upper_90": 171.0},
    {"date": "2025-03-04T00:00:00", "predicted": 155.0, "lower_90": 130.0, "upper_90": 180.0}
  ]
}
```

Every prediction is logged with its timestamp, model version, and product ID. This log is what makes the entire monitoring loop possible.

### 3. Feed Actuals

The system needs to know what actually happened so it can compare against its predictions:

```bash
curl -X POST http://localhost:8000/api/v1/actuals \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {"product_id": "SKU_001", "date": "2025-03-03", "actual_demand": 142},
      {"product_id": "SKU_001", "date": "2025-03-04", "actual_demand": 160}
    ]
  }'
```

This is the user's only recurring responsibility. Feed actuals daily or weekly -- through the API, a cron job, or a batch upload. Without actuals, there's no monitoring.

### 4. Monitoring (Automatic)

The drift detection worker runs on a configurable schedule (default: daily). Each run, it:

- Pulls recent predictions and their matched actuals
- Computes rolling error metrics (MAE, MAPE, RMSE)
- Runs data drift tests on incoming feature distributions (PSI, KS test, JS divergence)
- Runs concept drift tests on the error stream (ADWIN, Page-Hinkley)
- Updates the dashboard: green (healthy), yellow (warning), red (critical)

### 5. Drift Detection, Retraining, and Promotion (Automatic)

When drift crosses the critical threshold:

1. **Retraining triggers** -- a new model is trained on the latest data with full hyperparameter optimization
2. **Champion/Challenger** -- the new model is evaluated against the current production model on a recent holdout window
3. **Promotion decision** -- if the new model outperforms by a configurable margin, it replaces the current model. If not, the current model stays and the outcome is logged

The prediction API hot-reloads the new model. The dashboard shows the model swap event and metrics settling back to normal.

**What if the new model isn't better?** The system keeps the current model, logs the outcome, and sets a cooldown period before trying again. Retraining regressions are a real risk in production -- the champion/challenger gate prevents them.

### Demo the Full Lifecycle

```bash
python scripts/simulate-drift.py --api-url http://localhost:8000
```

This injects artificial drift into the data stream so you can watch the entire detection-retraining-promotion cycle through the dashboard in minutes, without waiting for organic drift.

## Architecture

```
Clients ──► Prediction API (FastAPI) ──► Drift Detection Engine
                    │                            │
                    ▼                            ▼ (if critical)
              Model Registry ◄──── Retraining Pipeline
                (MLflow)           (Champion/Challenger)
                    │
                    ▼
              PostgreSQL ◄──── Monitoring Dashboard (React)
```

| Component | Technology | Role |
|---|---|---|
| Prediction API | FastAPI + Uvicorn | Forecast serving, actuals ingestion, metrics |
| Forecasting Models | LightGBM (primary), Prophet (alternative) | Point forecasts + prediction intervals |
| Feature Engineering | Pandas + NumPy | Lag features, rolling stats, calendar features |
| Drift Detection | SciPy + custom implementations | PSI, KS test, JS divergence, ADWIN, Page-Hinkley |
| Model Registry | MLflow | Versioning, experiment tracking, stage transitions |
| Retraining Pipeline | Optuna + scikit-learn | Hyperparameter optimization, champion/challenger |
| Monitoring Dashboard | React + TypeScript + Recharts | Real-time forecast, drift, and system views |
| Database | PostgreSQL (asyncpg) | Predictions, actuals, drift events, MLflow metadata |
| Orchestration | Kubernetes + Helm | Deployments, HPA, CronJobs, Jobs |
| CI/CD | GitHub Actions | Lint, test, build, deploy |

See [docs/architecture.md](docs/architecture.md) for the full system design.

## Drift Detection

Two parallel mechanisms:

**Data drift** detects when input feature distributions shift away from training data, using Population Stability Index (PSI), Kolmogorov-Smirnov tests, and Jensen-Shannon divergence. Each feature is tested independently.

**Concept drift** detects when prediction errors degrade systematically, using ADWIN (catches sudden changes) and Page-Hinkley (catches gradual trends).

Both run on a configurable schedule. The overall status is the worst case across all tests.

See [docs/drift-detection.md](docs/drift-detection.md) for the statistical details, threshold interpretation, and tuning guidance.

## Model Configuration

### Switching Models

Set the `FORECAST_MODEL_TYPE` environment variable:

```bash
# LightGBM (default) -- fast, strong baseline, tabular features
FORECAST_MODEL_TYPE=lightgbm

# Prophet -- strong seasonality handling, interpretable decomposition
FORECAST_MODEL_TYPE=prophet
```

The rest of the pipeline (serving, drift detection, retraining) works identically regardless of which model is plugged in. Both implement the same `BaseForecaster` interface.

### Feature Configuration

```bash
# Lag features: demand values at these offsets (days)
LAG_WINDOWS=7,14,28

# Rolling statistics: computed over these windows (days)
ROLLING_WINDOWS=7,14,28

# Forecast horizon
FORECAST_HORIZON_DAYS=30
```

### Drift Thresholds

```bash
# Data drift
DRIFT_PSI_THRESHOLD=0.2          # PSI above this = critical
DRIFT_KS_THRESHOLD=0.05          # KS p-value below this = drift
DRIFT_JS_THRESHOLD=0.1           # JS divergence above this = critical

# Concept drift
DRIFT_ADWIN_DELTA=0.002          # ADWIN sensitivity
DRIFT_PAGE_HINKLEY_DELTA=0.005   # Page-Hinkley minimum change
DRIFT_PAGE_HINKLEY_THRESHOLD=50  # Page-Hinkley alarm threshold

# Retraining
RETRAIN_COOLDOWN_HOURS=24        # Min hours between retraining runs
RETRAIN_CHAMPION_MARGIN=0.05     # New model must beat current by 5%
```

## Kubernetes Deployment

The Helm chart deploys the full stack: API, dashboard, MLflow, PostgreSQL, drift detection CronJob, and retraining Job.

```bash
helm install demand-sense ./helm/demand-sense \
  -f helm/demand-sense/values-production.yaml \
  --namespace production --create-namespace
```

Key Helm values:

| Value | Default | Description |
|---|---|---|
| `replicaCount.api` | 2 | API replicas (HPA scales up to 10) |
| `config.driftCheckSchedule` | `0 0 * * *` | Cron schedule for drift checks |
| `config.retrainCooldownHours` | 24 | Cooldown between retraining runs |
| `config.championMargin` | 0.05 | Minimum improvement margin for model promotion |
| `postgres.storage` | 10Gi | Database persistent volume size |
| `ingress.enabled` | false | Enable Ingress resources |

See [docs/deployment.md](docs/deployment.md) for the full values reference and environment-specific configuration.

## CI/CD Pipeline

Three GitHub Actions workflows:

| Workflow | Trigger | What it does |
|---|---|---|
| **CI** | Push/PR to `main` | Lint (ruff, mypy, tsc), test (pytest with PostgreSQL), build Docker images, validate Helm chart |
| **Deploy Staging** | Push to `main` | Build and push images to GHCR, validate Helm templates with staging values |
| **Deploy Production** | Release published | Build and push versioned images, validate Helm templates with production values |

## Connecting Your Data

Replace the sample data with your own:

### CSV Format

At minimum:

| Column | Type | Required |
|---|---|---|
| `date` | date | Yes |
| `demand` | numeric | Yes |
| `product_id` | string | No (single product assumed if omitted) |
| `price` | numeric | No |
| `promotion` | 0/1 | No |

Additional numeric columns are used as external regressors if present.

### Via the API

Push actuals programmatically as your sales data becomes available:

```bash
curl -X POST http://localhost:8000/api/v1/actuals \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {"product_id": "SKU_001", "date": "2025-03-03", "actual_demand": 142},
      {"product_id": "SKU_002", "date": "2025-03-03", "actual_demand": 87}
    ]
  }'
```

A simple cron job that pushes daily sales to DemandSense is usually sufficient.

## API Reference

All prediction and data endpoints are under `/api/v1`. Health probes are at the root path.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/predict` | Generate forecast for a single product |
| `POST` | `/api/v1/predict/batch` | Batch forecast for multiple products |
| `POST` | `/api/v1/actuals` | Submit observed demand values |
| `GET` | `/api/v1/model/info` | Current production model metadata |
| `GET` | `/api/v1/model/history` | Model version history |
| `POST` | `/api/v1/model/reload` | Trigger model hot-reload |
| `GET` | `/api/v1/drift/status` | Current drift detection status |
| `GET` | `/api/v1/drift/events` | Drift event history |
| `GET` | `/api/v1/metrics` | Rolling forecast quality metrics |
| `GET` | `/api/v1/metrics/history` | Historical metrics over time |
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (503 if model not loaded) |

Full OpenAPI documentation is available at `/docs` when the API is running.

## Tech Stack

**Backend:** Python 3.11+ / FastAPI / LightGBM / Prophet / scikit-learn / Optuna / MLflow / SQLAlchemy + asyncpg / Pydantic

**Frontend:** React 18 / TypeScript / Vite / Tailwind CSS / shadcn/ui / Recharts

**Infrastructure:** Docker / Kubernetes / Helm / GitHub Actions / PostgreSQL / GHCR

**Testing:** pytest / pytest-asyncio / pytest-cov / ruff / mypy

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes with tests
4. Run the test suite: `cd backend && python -m pytest tests/ -v`
5. Run the linter: `cd backend && ruff check src/`
6. Open a pull request

## License

[MIT](LICENSE)
