#!/usr/bin/env bash
# Setup script for local DemandSense development environment.
#
# Checks prerequisites, starts all services via docker-compose, waits for
# health checks, optionally seeds the initial model, and prints service URLs.
#
# Usage:
#   ./scripts/setup-local.sh
#   ./scripts/setup-local.sh --skip-seed
#   ./scripts/setup-local.sh --build
#   ./scripts/setup-local.sh --help
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ── Defaults ──────────────────────────────────────────────────────────────────
SKIP_SEED=false
FORCE_BUILD=false
HEALTH_TIMEOUT=120   # seconds to wait for services
API_URL="http://localhost:8000"
DASHBOARD_URL="http://localhost:3000"
MLFLOW_URL="http://localhost:5000"

# ── Argument parsing ─────────────────────────────────────────────────────────
usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Start the DemandSense local development environment.

Options:
  --skip-seed          Skip the initial model training and MLflow registration.
  --build              Force rebuild of Docker images (docker compose build).
  --timeout SECONDS    Max seconds to wait for services (default: ${HEALTH_TIMEOUT}).
  -h, --help           Show this help message.

Steps performed:
  1. Check prerequisites (docker, docker compose).
  2. Copy .env.example to .env if .env does not exist.
  3. Start all services with docker compose.
  4. Wait for the API health endpoint to respond.
  5. Run seed-mlflow.sh to train and register the initial model (unless --skip-seed).
  6. Print service URLs.
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-seed)
            SKIP_SEED=true
            shift
            ;;
        --build)
            FORCE_BUILD=true
            shift
            ;;
        --timeout)
            HEALTH_TIMEOUT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            ;;
    esac
done

# ── Helpers ───────────────────────────────────────────────────────────────────
info()  { echo "[INFO]  $*"; }
warn()  { echo "[WARN]  $*" >&2; }
error() { echo "[ERROR] $*" >&2; exit 1; }

check_command() {
    if ! command -v "$1" &>/dev/null; then
        error "'$1' is not installed. Please install it before running this script."
    fi
}

# ── 1. Check prerequisites ───────────────────────────────────────────────────
info "Checking prerequisites..."
check_command docker

# docker compose (v2 plugin) or docker-compose (standalone)
if docker compose version &>/dev/null; then
    COMPOSE="docker compose"
elif command -v docker-compose &>/dev/null; then
    COMPOSE="docker-compose"
else
    error "Neither 'docker compose' (plugin) nor 'docker-compose' (standalone) found."
fi

info "Using: ${COMPOSE}"

# ── 2. Environment file ──────────────────────────────────────────────────────
cd "${PROJECT_DIR}"

if [[ ! -f .env ]]; then
    if [[ -f .env.example ]]; then
        info "Copying .env.example -> .env"
        cp .env.example .env
    else
        warn ".env.example not found. Continuing without .env file."
    fi
else
    info ".env already exists — keeping it."
fi

# ── 3. Start services ────────────────────────────────────────────────────────
if [[ "${FORCE_BUILD}" == "true" ]]; then
    info "Building and starting services..."
    ${COMPOSE} up --build -d
else
    info "Starting services..."
    ${COMPOSE} up -d
fi

# ── 4. Wait for API health ───────────────────────────────────────────────────
info "Waiting for API health endpoint (timeout: ${HEALTH_TIMEOUT}s)..."
elapsed=0
until curl -sf "${API_URL}/health" >/dev/null 2>&1; do
    if [[ ${elapsed} -ge ${HEALTH_TIMEOUT} ]]; then
        error "API did not become healthy within ${HEALTH_TIMEOUT}s. Check logs with: ${COMPOSE} logs api"
    fi
    sleep 2
    elapsed=$((elapsed + 2))
done
info "API is healthy."

# ── 5. Seed initial model ────────────────────────────────────────────────────
if [[ "${SKIP_SEED}" == "false" ]]; then
    info "Seeding initial model..."
    if [[ -x "${SCRIPT_DIR}/seed-mlflow.sh" ]]; then
        "${SCRIPT_DIR}/seed-mlflow.sh" --api-url "${API_URL}"
    else
        warn "seed-mlflow.sh not found or not executable. Skipping seed."
    fi
else
    info "Skipping model seed (--skip-seed)."
fi

# ── 6. Print service URLs ────────────────────────────────────────────────────
echo ""
info "DemandSense is running."
echo "  API:        ${API_URL}"
echo "  Dashboard:  ${DASHBOARD_URL}"
echo "  MLflow:     ${MLFLOW_URL}"
echo "  PostgreSQL: localhost:5432"
echo ""
echo "Useful commands:"
echo "  View logs:        ${COMPOSE} logs -f"
echo "  Stop services:    ${COMPOSE} down"
echo "  Simulate drift:   python scripts/simulate-drift.py --api-url ${API_URL}"
echo ""
