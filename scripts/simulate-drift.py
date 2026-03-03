#!/usr/bin/env python3
"""Inject drift into DemandSense to demonstrate the full lifecycle.

Feeds actuals to the API that initially match the model's predictions, then
introduces a regime change (mean shift, variance change, or trend break) to
trigger drift detection. The system should respond by flagging warnings, then
critical drift, and eventually triggering automated retraining.

Usage:
    python scripts/simulate-drift.py --api-url http://localhost:8000
    python scripts/simulate-drift.py --api-url http://localhost:8000 --speed fast
    python scripts/simulate-drift.py --drift-type mean_shift --magnitude 0.4
    python scripts/simulate-drift.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta

import numpy as np

try:
    import requests
except ImportError:
    print(
        "ERROR: 'requests' library is required. Install with: pip install requests",
        file=sys.stderr,
    )
    raise SystemExit(1)


# ── Argument parsing ─────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Simulate demand drift by feeding actuals to the DemandSense API. "
            "First sends normal actuals (close to predictions), then introduces "
            "a regime change to trigger drift detection."
        ),
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Base URL of the DemandSense API (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--product-id",
        default="SKU_001",
        help="Product ID to simulate actuals for (default: SKU_001).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=60,
        help="Total days of actuals to simulate (default: 60).",
    )
    parser.add_argument(
        "--drift-start",
        type=int,
        default=30,
        help="Day at which drift begins (default: 30).",
    )
    parser.add_argument(
        "--drift-type",
        choices=["mean_shift", "variance", "trend"],
        default="mean_shift",
        help="Type of drift to introduce (default: mean_shift).",
    )
    parser.add_argument(
        "--magnitude",
        type=float,
        default=0.35,
        help=(
            "Drift magnitude as a fraction of the baseline demand. "
            "0.35 = 35%% shift (default: 0.35)."
        ),
    )
    parser.add_argument(
        "--base-demand",
        type=float,
        default=200.0,
        help="Mean baseline demand before drift (default: 200.0).",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=20.0,
        help="Standard deviation of normal noise around demand (default: 20.0).",
    )
    parser.add_argument(
        "--speed",
        choices=["slow", "fast", "instant"],
        default="fast",
        help=(
            "Pacing of actuals submission: "
            "slow = 2s between days, fast = 0.2s, instant = no delay "
            "(default: fast)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=7,
        help="Number of days to submit per API call (default: 7).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--check-drift",
        action="store_true",
        help="Poll the drift status endpoint after each batch.",
    )
    return parser.parse_args()


# ── Demand generation ────────────────────────────────────────────────────────


def generate_actuals(
    days: int,
    drift_start: int,
    drift_type: str,
    magnitude: float,
    base_demand: float,
    noise_std: float,
    rng: np.random.Generator,
) -> list[float]:
    """Generate simulated daily demand values with an optional regime change.

    Args:
        days: Total number of days.
        drift_start: Day index where drift begins (0-based).
        drift_type: One of 'mean_shift', 'variance', or 'trend'.
        magnitude: Drift strength as a fraction of base_demand.
        base_demand: Mean demand in the normal regime.
        noise_std: Standard deviation of Gaussian noise.
        rng: Numpy random generator.

    Returns:
        List of demand values, one per day.
    """
    values: list[float] = []
    for day in range(days):
        noise = rng.normal(0, noise_std)

        # Weekly seasonality: slightly higher on weekdays, dip on weekends.
        weekday = day % 7
        seasonal = base_demand * 0.05 * (1 if weekday < 5 else -1)

        if day < drift_start:
            # Normal regime.
            demand = base_demand + seasonal + noise
        else:
            days_since_drift = day - drift_start
            shift = magnitude * base_demand

            if drift_type == "mean_shift":
                # Abrupt upward shift.
                demand = base_demand + shift + seasonal + noise
            elif drift_type == "variance":
                # Same mean, but much noisier.
                extra_noise = rng.normal(0, noise_std * (1 + magnitude * 3))
                demand = base_demand + seasonal + noise + extra_noise
            elif drift_type == "trend":
                # Gradual increasing trend.
                trend = shift * (days_since_drift / max(1, days - drift_start))
                demand = base_demand + trend + seasonal + noise
            else:
                demand = base_demand + seasonal + noise

        values.append(max(0, round(demand, 1)))

    return values


# ── API interaction ──────────────────────────────────────────────────────────


def check_api_health(api_url: str) -> bool:
    """Verify the API is reachable."""
    try:
        resp = requests.get(f"{api_url}/health", timeout=5)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False


def submit_actuals(
    api_url: str,
    product_id: str,
    records: list[dict[str, object]],
) -> dict[str, object]:
    """Post a batch of actuals to the API."""
    payload = {"records": records}
    resp = requests.post(
        f"{api_url}/api/v1/actuals",
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def get_drift_status(api_url: str) -> dict[str, object]:
    """Fetch the current drift detection status."""
    resp = requests.get(f"{api_url}/api/v1/drift/status", timeout=10)
    resp.raise_for_status()
    return resp.json()


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> int:
    """Run the drift simulation."""
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    delay = {"slow": 2.0, "fast": 0.2, "instant": 0.0}[args.speed]

    # Validate API is reachable.
    print(f"Checking API at {args.api_url}...")
    if not check_api_health(args.api_url):
        print(
            f"ERROR: API not reachable at {args.api_url}. "
            "Is the service running?",
            file=sys.stderr,
        )
        return 1
    print("  API is healthy.\n")

    # Generate demand values.
    demands = generate_actuals(
        days=args.days,
        drift_start=args.drift_start,
        drift_type=args.drift_type,
        magnitude=args.magnitude,
        base_demand=args.base_demand,
        noise_std=args.noise_std,
        rng=rng,
    )

    # Build records with dates starting from yesterday and going backwards,
    # so the most recent actuals line up with recent predictions.
    start_date = datetime.now().date() - timedelta(days=args.days)
    records = []
    for i, demand in enumerate(demands):
        date = start_date + timedelta(days=i)
        records.append({
            "product_id": args.product_id,
            "date": date.isoformat(),
            "actual_demand": demand,
        })

    # Submit in batches.
    total_batches = (len(records) + args.batch_size - 1) // args.batch_size
    print(
        f"Simulating {args.days} days of demand for {args.product_id}\n"
        f"  Drift type:  {args.drift_type}\n"
        f"  Drift start: day {args.drift_start}\n"
        f"  Magnitude:   {args.magnitude:.0%}\n"
        f"  Batches:     {total_batches} (batch size: {args.batch_size})\n"
    )

    normal_demands = demands[: args.drift_start]
    drifted_demands = demands[args.drift_start :]
    if normal_demands:
        print(
            f"  Normal regime (days 1-{args.drift_start}): "
            f"mean={np.mean(normal_demands):.1f}, std={np.std(normal_demands):.1f}"
        )
    if drifted_demands:
        print(
            f"  Drift regime  (days {args.drift_start + 1}-{args.days}): "
            f"mean={np.mean(drifted_demands):.1f}, std={np.std(drifted_demands):.1f}"
        )
    print()

    for batch_idx in range(total_batches):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, len(records))
        batch = records[start:end]

        first_date = batch[0]["date"]
        last_date = batch[-1]["date"]
        batch_demands = demands[start:end]
        is_drift = start >= args.drift_start

        regime = "DRIFT" if is_drift else "normal"
        avg = np.mean(batch_demands)

        try:
            result = submit_actuals(args.api_url, args.product_id, batch)
            print(
                f"  Batch {batch_idx + 1}/{total_batches}: "
                f"days {first_date} to {last_date} | "
                f"avg demand={avg:.1f} [{regime}] | "
                f"ingested={result.get('ingested', '?')}"
            )
        except requests.HTTPError as exc:
            print(
                f"  Batch {batch_idx + 1}/{total_batches}: "
                f"FAILED ({exc.response.status_code}): {exc.response.text}",
                file=sys.stderr,
            )

        # Optionally check drift status after each batch.
        if args.check_drift and is_drift:
            try:
                status = get_drift_status(args.api_url)
                overall = status.get("overall_status", "unknown")
                print(f"    -> Drift status: {overall}")
            except Exception:  # noqa: BLE001
                pass

        if delay > 0 and batch_idx < total_batches - 1:
            time.sleep(delay)

    # Final drift status check.
    print("\n--- Final Status ---")
    try:
        status = get_drift_status(args.api_url)
        print(json.dumps(status, indent=2, default=str))
    except Exception as exc:  # noqa: BLE001
        print(f"Could not fetch drift status: {exc}")

    print("\nSimulation complete.")
    print(
        "Check the monitoring dashboard to observe drift indicators and "
        "any automated retraining responses."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
