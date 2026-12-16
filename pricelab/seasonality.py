"""Turn a single 'base' nightly price into a day-by-day dynamic price calendar.

Factors are *learned* from an Inside Airbnb ``calendar.csv(.gz)`` when you provide one.
Otherwise generic defaults are used and clearly labelled as assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import parse_money

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

DEFAULT_DOW = {0: 0.96, 1: 0.95, 2: 0.96, 3: 1.00, 4: 1.13, 5: 1.19, 6: 1.00}
DEFAULT_MONTH = {1: 0.92, 2: 0.92, 3: 0.96, 4: 1.00, 5: 1.04, 6: 1.10,
                 7: 1.14, 8: 1.12, 9: 1.04, 10: 1.00, 11: 0.94, 12: 1.03}


@dataclass
class SeasonalFactors:
    dow: dict[int, float] = field(default_factory=lambda: dict(DEFAULT_DOW))
    month: dict[int, float] = field(default_factory=lambda: dict(DEFAULT_MONTH))
    source: str = "Generic defaults (assumption, not learned from data)"
    busy_share_by_month: dict[int, float] | None = None


def _normalise(factors: pd.Series) -> dict[int, float]:
    scaled = factors / factors.mean()
    return {int(k): float(v) for k, v in scaled.items()}


def learn_factors(calendar: pd.DataFrame, min_listing_days: int = 30) -> SeasonalFactors:
    """Estimate weekday and month price multipliers from a calendar table.

    Each listing's log price is centred on its own median first, so the factors capture
    *relative* seasonality and are not distorted by which listings happen to be listed.
    """
    if not {"date", "price"} <= set(calendar.columns):
        raise ValueError("Calendar file needs 'date' and 'price' columns.")
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"], errors="coerce")
    cal["price"] = parse_money(cal["price"])
    cal = cal.dropna(subset=["date", "price"])
    cal = cal[cal["price"] > 0]
    id_col = "listing_id" if "listing_id" in cal.columns else None
    if id_col is None:
        cal["listing_id"] = 0
    cal["log_price"] = np.log(cal["price"])
    cal = cal.groupby("listing_id").filter(lambda g: len(g) >= min_listing_days)
    if cal.empty:
        raise ValueError("Not enough calendar rows with prices to learn seasonality.")
    cal["rel"] = cal["log_price"] - cal.groupby("listing_id")["log_price"].transform("median")

    dow = np.exp(cal.groupby(cal["date"].dt.dayofweek)["rel"].mean())
    month = np.exp(cal.groupby(cal["date"].dt.month)["rel"].mean())

    busy = None
    if "available" in calendar.columns:
        flag = calendar.loc[cal.index, "available"].astype(str).str.lower().isin(["f", "false", "0"])
        busy = flag.groupby(cal["date"].dt.month).mean().to_dict()

    # Fill any weekday/month absent from the file with 1.0 so lookups never fail.
    dow = dow.reindex(range(7), fill_value=1.0)
    month = month.reindex(range(1, 13), fill_value=1.0)
    return SeasonalFactors(
        dow=_normalise(dow), month=_normalise(month),
        source=f"Learned from {cal['listing_id'].nunique():,} listings / {len(cal):,} calendar rows",
        busy_share_by_month={int(k): float(v) for k, v in busy.items()} if busy else None,
    )


def price_calendar(base_price: float, start: pd.Timestamp | str, days: int,
                   factors: SeasonalFactors, demand: float = 1.0,
                   last_minute_days: int = 0, last_minute_discount: float = 0.0,
                   floor: float | None = None, ceiling: float | None = None) -> pd.DataFrame:
    """Day-by-day suggested price.

    ``base_price`` is the model's estimate for an average night. ``demand`` is a manual
    multiplier (1.10 = +10 % for a local event, 0.9 = -10 % for a slow stretch).
    """
    dates = pd.date_range(pd.Timestamp(start).normalize(), periods=days)
    dow = np.array([factors.dow.get(int(d), 1.0) for d in dates.dayofweek])
    month = np.array([factors.month.get(int(m), 1.0) for m in dates.month])
    price = base_price * dow * month * demand

    if last_minute_days > 0 and last_minute_discount > 0:
        price = np.where(np.arange(days) < last_minute_days, price * (1 - last_minute_discount), price)
    if floor is not None:
        price = np.maximum(price, floor)
    if ceiling is not None:
        price = np.minimum(price, ceiling)

    return pd.DataFrame({
        "date": dates,
        "weekday": [WEEKDAYS[d] for d in dates.dayofweek],
        "suggested_price": np.round(price).astype(int),
    })
