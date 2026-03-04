# --- Stage 1: Build dependencies ---
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools needed by native extensions (LightGBM, numpy, etc.)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./

# Install the project and all runtime dependencies into the system site-packages.
# Prophet pulls in cmdstanpy which needs a compiler; skip it if not needed at
# build time (the wheel is pre-built).
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .


# --- Stage 2: Runtime ---
FROM python:3.11-slim AS runtime

# libgomp is required at runtime by LightGBM for OpenMP parallelism.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Non-root user for runtime.
RUN groupadd -r appuser && useradd -r -g appuser -d /app appuser

WORKDIR /app

# Copy installed packages and executables from the builder stage.
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source.
COPY src/ ./src/

# Ensure the shared MLflow artifacts volume is writable by the non-root user.
RUN mkdir -p /mlartifacts && chown appuser:appuser /mlartifacts

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
