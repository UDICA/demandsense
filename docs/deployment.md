# Deployment Guide

## Prerequisites

### Local Development
- Docker and Docker Compose (v2+)
- Python 3.11+ (for running scripts outside containers)
- Node.js 20+ (for frontend development outside containers)

### Kubernetes Deployment
- A running Kubernetes cluster (1.27+)
- `kubectl` configured for your cluster
- Helm 3.12+
- Access to a container registry (GitHub Container Registry is the default)

## Local Development (docker-compose)

The fastest way to get the full stack running.

### 1. Clone and configure

```bash
git clone https://github.com/your-org/demand-sense.git
cd demand-sense
cp .env.example .env
```

Edit `.env` if you need to change any defaults. The defaults work for local development with no changes.

### 2. Start all services

```bash
docker-compose up --build
```

This starts:
- **PostgreSQL** on port 5432 (with health checks)
- **MLflow** on port 5000 (tracking server backed by PostgreSQL)
- **Prediction API** on port 8000 (FastAPI with live reload)
- **Dashboard** on port 3000 (React app served via nginx)

### 3. Seed the initial model

In a separate terminal:

```bash
./scripts/setup-local.sh
```

This script generates sample demand data, trains an initial model, registers it in MLflow, and verifies the API is responding.

### 4. Verify

- API health: http://localhost:8000/health
- API docs: http://localhost:8000/docs
- MLflow UI: http://localhost:5000
- Dashboard: http://localhost:3000

### 5. Demo the drift lifecycle

```bash
python scripts/simulate-drift.py --api-url http://localhost:8000
```

This injects artificial drift into the data stream so you can watch the drift detection and retraining pipeline respond in real time through the dashboard.

### Stopping

```bash
docker-compose down          # Stop containers, keep data volumes
docker-compose down -v       # Stop containers and delete data volumes
```

## Kubernetes Deployment (Helm)

### 1. Build and push images

```bash
# Build images
docker build ./backend -t ghcr.io/your-org/demandsense-api:0.1.0
docker build ./frontend -t ghcr.io/your-org/demandsense-dashboard:0.1.0

# Push to registry
docker push ghcr.io/your-org/demandsense-api:0.1.0
docker push ghcr.io/your-org/demandsense-dashboard:0.1.0
```

### 2. Deploy with Helm

**Default configuration** (suitable for testing):

```bash
helm install demand-sense ./helm/demand-sense
```

**Staging environment:**

```bash
helm install demand-sense ./helm/demand-sense \
  -f helm/demand-sense/values-staging.yaml \
  --namespace staging --create-namespace
```

**Production environment:**

```bash
helm install demand-sense ./helm/demand-sense \
  -f helm/demand-sense/values-production.yaml \
  --namespace production --create-namespace
```

### 3. Verify the deployment

```bash
kubectl get pods -n <namespace>
kubectl get svc -n <namespace>

# Check API health
kubectl port-forward svc/demand-sense-api 8000:8000 -n <namespace>
curl http://localhost:8000/health
```

### 4. Access the dashboard

If ingress is configured:
- Dashboard: `https://demandsense.your-domain.com`
- API: `https://api.demandsense.your-domain.com`
- MLflow: `https://mlflow.demandsense.your-domain.com`

Without ingress, use port-forwarding:

```bash
kubectl port-forward svc/demand-sense-dashboard 3000:80 -n <namespace>
kubectl port-forward svc/demand-sense-api 8000:8000 -n <namespace>
kubectl port-forward svc/demand-sense-mlflow 5000:5000 -n <namespace>
```

## Helm Values Reference

### Image Configuration

| Key | Default | Description |
|---|---|---|
| `image.api.repository` | `ghcr.io/demandsense/api` | API container image |
| `image.api.tag` | `0.1.0` | API image tag |
| `image.dashboard.repository` | `ghcr.io/demandsense/dashboard` | Dashboard container image |
| `image.dashboard.tag` | `0.1.0` | Dashboard image tag |
| `image.mlflow.repository` | `ghcr.io/mlflow/mlflow` | MLflow container image |
| `image.mlflow.tag` | `v2.12.1` | MLflow image tag |

### Replica Counts

| Key | Default | Staging | Production | Description |
|---|---|---|---|---|
| `replicaCount.api` | 2 | 1 | 3 | API server replicas |
| `replicaCount.dashboard` | 1 | 1 | 2 | Dashboard replicas |
| `replicaCount.mlflow` | 1 | 1 | 1 | MLflow replicas |

### Autoscaling (API)

| Key | Default | Description |
|---|---|---|
| `autoscaling.enabled` | `true` | Enable HPA for the API |
| `autoscaling.minReplicas` | 2 | Minimum API replicas |
| `autoscaling.maxReplicas` | 10 | Maximum API replicas |
| `autoscaling.targetCPU` | 70 | Target CPU utilization (%) |

### Drift Detection

| Key | Default | Description |
|---|---|---|
| `config.driftCheckSchedule` | `0 0 * * *` | Cron expression for drift checks |
| `config.psiThreshold` | `0.2` | PSI threshold for critical drift |
| `config.ksThreshold` | `0.05` | KS test p-value threshold |
| `config.jsThreshold` | `0.1` | Jensen-Shannon divergence threshold |

### Retraining

| Key | Default | Description |
|---|---|---|
| `config.retrainCooldownHours` | `24` | Minimum hours between retraining runs |
| `config.championMargin` | `0.05` | New model must beat current by this margin |

### Database

| Key | Default | Description |
|---|---|---|
| `postgres.storage` | `10Gi` | Persistent volume size |
| `postgres.resources.requests.cpu` | `250m` | CPU request |
| `postgres.resources.requests.memory` | `256Mi` | Memory request |

### Ingress

| Key | Default | Description |
|---|---|---|
| `ingress.enabled` | `false` | Enable ingress resources |
| `ingress.className` | `nginx` | Ingress class name |
| `ingress.hosts.api` | `api.demandsense.local` | API hostname |
| `ingress.hosts.dashboard` | `demandsense.local` | Dashboard hostname |
| `ingress.hosts.mlflow` | `mlflow.demandsense.local` | MLflow hostname |

## Environment-Specific Configuration

### Staging (`values-staging.yaml`)

Staging uses minimal resources and a single replica per service. It is intended for integration testing against a real Kubernetes cluster without consuming production-grade resources.

Key differences from defaults:
- Single replica for API and dashboard
- Lower resource limits
- Ingress enabled with staging hostnames
- Same drift thresholds as production (to catch configuration issues early)

### Production (`values-production.yaml`)

Production uses higher replica counts, strict resource limits, and NetworkPolicies for service isolation.

Key differences:
- 3 API replicas with autoscaling (up to 10)
- 2 dashboard replicas
- 20Gi PostgreSQL storage
- TLS enabled on ingress
- Stricter resource limits

## Troubleshooting

### API pod not starting

**Symptom:** API pod is in `CrashLoopBackOff` or readiness probe fails.

**Common causes:**
1. PostgreSQL not ready yet. Check `kubectl get pods` and wait for the postgres pod to be `Running`.
2. MLflow not reachable. The API tries to connect to MLflow on startup to load the production model.
3. No model registered. If this is a fresh deployment, there may be no model in the registry. Run the seed script first.

```bash
kubectl logs <api-pod-name> -n <namespace>
```

### Dashboard shows no data

**Symptom:** Dashboard loads but all charts are empty.

**Common causes:**
1. API not reachable from the dashboard. Check browser console for network errors.
2. No predictions or actuals have been submitted yet. The dashboard displays data from the API; if nothing has been forecasted or no actuals have been ingested, there is nothing to show.

### Drift detection not running

**Symptom:** Drift status stays at "healthy" even after injecting drift.

**Common causes:**
1. The CronJob has not triggered yet. Check the schedule in values.yaml (`config.driftCheckSchedule`).
2. Not enough actuals. Drift detection needs both predictions and corresponding actuals to compute errors.

```bash
kubectl get cronjobs -n <namespace>
kubectl get jobs -n <namespace>
```

### Retraining job fails

**Symptom:** Retraining Job pod fails or is stuck.

**Common causes:**
1. Insufficient memory. Model training with hyperparameter optimization can be memory-intensive. Check pod resource limits.
2. Database connection timeout during long training runs.

```bash
kubectl logs <retraining-job-pod> -n <namespace>
kubectl describe job <job-name> -n <namespace>
```

### MLflow UI not accessible

**Symptom:** MLflow service is running but the UI shows a connection error.

**Common cause:** The MLflow server needs PostgreSQL to be fully initialized (tables created). On first deployment, there may be a brief startup delay.

```bash
kubectl port-forward svc/demand-sense-mlflow 5000:5000 -n <namespace>
```
