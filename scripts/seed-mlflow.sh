#!/usr/bin/env bash
# Train and register the initial DemandSense forecasting model.
#
# Thin wrapper around seed-mlflow.py. Runs inside the API container when
# docker-compose is running, or locally if the Python environment has the
# backend dependencies installed.
#
# Usage:
#   ./scripts/seed-mlflow.sh
#   ./scripts/seed-mlflow.sh --api-url http://localhost:8000
#   ./scripts/seed-mlflow.sh --local
#   ./scripts/seed-mlflow.sh --help
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ── Defaults ──────────────────────────────────────────────────────────────────
API_URL="http://localhost:8000"
RUN_LOCAL=false

# ── Argument parsing ─────────────────────────────────────────────────────────
usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Train and register the initial forecasting model in MLflow.

When docker-compose is running, the script executes inside the API container
so that all Python dependencies are available. Use --local to run directly
on the host (requires the backend virtualenv to be active).

Options:
  --api-url URL    API base URL for health checks (default: ${API_URL}).
  --local          Run seed-mlflow.py on the host instead of in the container.
  -h, --help       Show this help message.

All additional arguments are forwarded to seed-mlflow.py. Run
  python scripts/seed-mlflow.py --help
for the full list of training options (--model-type, --n-trials, etc.).
EOF
    exit 0
}

FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --api-url)
            API_URL="$2"
            shift 2
            ;;
        --local)
            RUN_LOCAL=true
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            FORWARD_ARGS+=("$1")
            shift
            ;;
    esac
done

# ── Run ───────────────────────────────────────────────────────────────────────
if [[ "${RUN_LOCAL}" == "true" ]]; then
    echo "[seed] Running seed-mlflow.py locally..."
    python "${SCRIPT_DIR}/seed-mlflow.py" "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}"
else
    # Detect compose command.
    if docker compose version &>/dev/null; then
        COMPOSE="docker compose"
    elif command -v docker-compose &>/dev/null; then
        COMPOSE="docker-compose"
    else
        echo "[seed] docker compose not found, falling back to local execution." >&2
        python "${SCRIPT_DIR}/seed-mlflow.py" "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}"
        exit $?
    fi

    echo "[seed] Running seed-mlflow.py in the API container..."
    ${COMPOSE} exec -T api python /app/scripts/seed-mlflow.py "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}" \
        || {
            # If the container doesn't have the script mounted, copy and run.
            echo "[seed] Script not found in container. Copying and running..."
            CONTAINER_ID=$(${COMPOSE} ps -q api)
            docker cp "${SCRIPT_DIR}/seed-mlflow.py" "${CONTAINER_ID}:/app/seed-mlflow.py"
            docker exec "${CONTAINER_ID}" python /app/seed-mlflow.py "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}"
        }
fi

echo "[seed] Done."
