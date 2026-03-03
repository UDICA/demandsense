# Sample Demand Data

Synthetic daily demand data for testing and demonstrating the full
DemandSense lifecycle: training, serving, drift detection, and retraining.

## Schema

| Column       | Type    | Description                                 |
|------------- |-------- |---------------------------------------------|
| `date`       | string  | ISO-format date (`YYYY-MM-DD`)              |
| `product_id` | string  | Product SKU identifier (`SKU_001` … `SKU_005`) |
| `demand`     | float   | Units sold (non-negative)                   |
| `price`      | float   | Unit price — slightly lower during promos   |
| `promotion`  | int     | `1` if a promotion was active, `0` otherwise |
| `day_of_week`| int     | `0` (Monday) through `6` (Sunday)           |
| `month`      | int     | `1` (January) through `12` (December)       |
| `is_holiday` | int     | `1` on major US retail holidays, else `0`   |

## Embedded Patterns

The generator plants several overlapping signals that mirror real retail
demand data:

- **Weekly seasonality** — weekday demand is ~10 % higher than weekends.
- **Monthly seasonality** — slight lift around month-end and month-start
  (pay-cycle effect).
- **Annual seasonality** — November/December spike (~25 %), summer dip
  (~10 % below baseline).
- **Growth trend** — ~5 % year-over-year increase.
- **Promotional lifts** — roughly 10 % of days have a promotion flag;
  demand increases 20–40 % on those days with a corresponding price drop.
- **Holidays** — demand lifts on major retail holidays (New Year, Black
  Friday, Christmas, etc.).
- **Regime change at month 18** — mean demand drops ~15 % and volatility
  increases. This simulates a market disruption (new competitor, supply
  shift, category decline) and is the signal the drift detector should
  catch when a model trained on earlier data starts making predictions
  after the change point.

## Products

Five SKUs with different baseline demand levels (roughly 80–300 daily
units) and price ranges. Each product has the same seasonal structure but
its own noise stream, so cross-product patterns are similar but not
identical.

## Regenerating

```bash
# Default: 5 products, 2023-01-01 to 2024-12-31, seed 42
python sample-data/generate_demand_data.py

# Custom parameters
python sample-data/generate_demand_data.py \
    --products 8 \
    --start-date 2022-01-01 \
    --end-date 2025-06-30 \
    --seed 99 \
    --output sample-data/custom_data.csv

# Full usage
python sample-data/generate_demand_data.py --help
```

The `--seed` flag makes output fully reproducible. The checked-in
`demand_history.csv` was generated with `--seed 42`.
