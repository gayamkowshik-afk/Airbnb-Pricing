"""Per-listing explanations and comparable-listing search."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .features import EARTH_RADIUS_KM
from .model import ModelBundle, _to_price


def explain_listing(bundle: ModelBundle, raw: pd.DataFrame, top: int = 12) -> pd.DataFrame:
    """Approximate dollar contribution of each feature for ONE listing.

    Each feature is swapped for the typical (median / most common) value in turn and the
    price is re-predicted; the difference is that feature's contribution. Features
    interact, so the numbers are indicative and will not add up exactly to the total.
    """
    X = bundle.feature_builder.transform(raw.iloc[[0]])
    base_price = float(_to_price(bundle.champion.predict(X))[0])

    variants = pd.concat([X] * len(X.columns), ignore_index=True)
    for i, col in enumerate(X.columns):
        variants.loc[i, col] = bundle.feature_defaults[col]
    typical_prices = _to_price(bundle.champion.predict(variants))

    out = pd.DataFrame({
        "feature": X.columns,
        "this_listing": [X.iloc[0][c] for c in X.columns],
        "typical": [bundle.feature_defaults[c] for c in X.columns],
        "effect": base_price - typical_prices,
    })
    out["this_listing"] = out["this_listing"].astype(str)
    out["typical"] = out["typical"].map(lambda v: f"{v:.2f}" if isinstance(v, float) else str(v))
    out = out[out["effect"].abs() >= 0.01]
    return out.reindex(out["effect"].abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)


def find_comparables(bundle: ModelBundle, latitude: float, longitude: float, room_type: str,
                     accommodates: float, k: int = 8) -> pd.DataFrame:
    """Nearest listings of the same room type and similar capacity (haversine distance)."""
    ref = bundle.reference
    pool = ref[(ref["room_type"] == room_type) & ((ref["accommodates"] - accommodates).abs() <= 1)]
    if len(pool) < k:  # relax the capacity filter before giving up
        pool = ref[ref["room_type"] == room_type]
    if pool.empty:
        pool = ref
    k = min(k, len(pool))
    tree = BallTree(np.radians(pool[["latitude", "longitude"]].to_numpy()), metric="haversine")
    dist, idx = tree.query(np.radians([[latitude, longitude]]), k=k)
    comps = pool.iloc[idx[0]].copy()
    comps.insert(0, "distance_km", dist[0] * EARTH_RADIUS_KM)
    return comps.reset_index(drop=True)


def price_verdict(asking: float, low: float, high: float) -> tuple[str, str]:
    """Compare an asking price with the calibrated interval. Returns (label, explanation)."""
    if asking < low:
        return "Under-priced", (f"Your price is below the 80% range ({low:,.0f}–{high:,.0f}). "
                                "You may be leaving money on the table unless you want fast bookings.")
    if asking > high:
        return "Over-priced", (f"Your price is above the 80% range ({low:,.0f}–{high:,.0f}). "
                               "Expect fewer bookings unless something not in the data justifies it.")
    return "In range", f"Your price sits inside the 80% range ({low:,.0f}–{high:,.0f}) for similar listings."
