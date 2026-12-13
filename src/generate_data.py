"""Write synthetic order files with deliberate faults into data/raw."""

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.schema import STATUSES

ROWS = 40


def _orders(rng: random.Random, prefix: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "order_id": f"{prefix}-{i:04d}",
                "customer_email": f"customer{rng.randrange(1000)}@example.com",
                "order_date": (date(2026, 1, 1) + timedelta(days=rng.randrange(330))).isoformat(),
                "quantity": str(rng.randint(1, 9)),
                "unit_price": f"{rng.uniform(5, 3000):.2f}",
                "status": rng.choice(STATUSES),
            }
            for i in range(ROWS)
        ]
    )


def generate(data_dir: Path, seed: int = 42) -> list[Path]:
    rng = random.Random(seed)
    files: dict[str, pd.DataFrame] = {}

    files["orders_clean"] = _orders(rng, "CL")

    files["orders_renamed"] = _orders(rng, "RN").rename(
        columns={"customer_email": "email", "quantity": "qty", "unit_price": "price"}
    )

    dates = _orders(rng, "DT")
    formats = ["%Y-%m-%d", "%d.%m.%Y", "%b %d, %Y"]
    dates["order_date"] = [
        date.fromisoformat(v).strftime(formats[i % len(formats)])
        for i, v in enumerate(dates["order_date"])
    ]
    files["orders_mixed_dates"] = dates

    prices = _orders(rng, "PR")
    prices["unit_price"] = [f"${float(v):,.2f}" for v in prices["unit_price"]]
    files["orders_prices"] = prices

    status = _orders(rng, "ST")
    synonyms = {
        "pending": "Awaiting",
        "shipped": "In Transit",
        "delivered": "DELIVERED ",
        "cancelled": "canceled",
    }
    status["status"] = status["status"].map(synonyms)
    files["orders_status"] = status

    broken = _orders(rng, "BK")
    broken.loc[3, "quantity"] = "-2"
    broken.loc[7, "order_id"] = ""
    broken.loc[11, "order_id"] = broken.loc[10, "order_id"]
    broken.loc[15, "customer_email"] = "not-an-email"
    broken.loc[19, "order_date"] = "2026-02-30"
    files["orders_unfixable"] = broken

    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in files.items():
        path = raw / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for written in generate(args.data_dir, args.seed):
        print(written)
