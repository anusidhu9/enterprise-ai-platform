"""Generate the sample datasets in ``sample_data/``.

Deterministic (fixed seed), so re-running produces identical files. The sales
data is deliberately realistic and a little messy, to exercise the loader and
give the analysis engine something to find:

* prices formatted as currency text ("$1,200.00") and discounts as "10%";
* revenue that grows through the year, with a dominant region;
* ~6% missing satisfaction scores and three data-entry outliers.

Usage: python scripts/make_samples.py
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "sample_data"

PRODUCTS = {"Analytics Suite": 1200.0, "Cloud Storage": 300.0, "Support Plan": 650.0, "Training": 450.0}
REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.45, 0.2, 0.2, 0.15]
CHANNELS = ["Direct", "Partner", "Online"]


def make_sales(path: Path, rows: int = 720, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    start = date(2025, 1, 1)
    days = sorted(rng.integers(0, 365, rows))
    outliers = set(rng.choice(rows, 3, replace=False).tolist())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["order_id", "order_date", "region", "product", "channel", "units",
                         "unit_price", "discount", "revenue", "customer_satisfaction"])
        for i, day in enumerate(days):
            product = rng.choice(list(PRODUCTS))
            price = PRODUCTS[product]
            growth = 1 + 0.9 * day / 365  # demand nearly doubles over the year
            units = max(1, int(rng.poisson(4 * growth)))
            if i in outliers:
                units *= 40
            discount = rng.choice([0, 0, 0, 5, 10, 15])
            revenue = round(units * price * (1 - discount / 100), 2)
            satisfaction = "" if rng.random() < 0.06 else round(float(np.clip(rng.normal(4.1, 0.6), 1, 5)), 1)
            writer.writerow([
                10_000 + i, (start + timedelta(days=int(day))).isoformat(),
                rng.choice(REGIONS, p=REGION_WEIGHTS), product, rng.choice(CHANNELS),
                units, f"${price:,.2f}", f"{discount}%", revenue, satisfaction,
            ])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_sales(OUT / "sales_2025.csv")
    print(f"Wrote {OUT / 'sales_2025.csv'}")
