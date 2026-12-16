"""Loading, cleaning and demo-data generation for Inside Airbnb style tables."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["latitude", "longitude", "price"]

# Optional columns. Anything missing is created as NaN so the rest of the
# pipeline never has to care which columns a given city export happens to have.
OPTIONAL_COLUMNS = [
    "room_type",
    "property_type",
    "neighbourhood_cleansed",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "bathrooms_text",
    "amenities",
    "minimum_nights",
    "number_of_reviews",
    "review_scores_rating",
    "host_is_superhost",
    "availability_365",
]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def read_table(source: Any) -> pd.DataFrame:
    """Read a CSV or CSV.GZ from a path or an uploaded file-like object."""
    name = str(getattr(source, "name", source)).lower()
    compression = "gzip" if name.endswith(".gz") else None
    return pd.read_csv(source, compression=compression, low_memory=False)


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------
def parse_money(series: pd.Series) -> pd.Series:
    """'$1,234.50' -> 1234.5. Numeric input is passed through."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(cleaned.replace("", np.nan), errors="coerce")


def parse_bathrooms(text: Any) -> float:
    """'1.5 shared baths' -> 1.5, 'Half-bath' -> 0.5, anything else -> NaN."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return np.nan
    value = str(text).lower()
    if "half" in value:
        return 0.5
    match = re.search(r"\d+(?:\.\d+)?", value)
    return float(match.group()) if match else np.nan


def _to_flag(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    mapped = series.astype(str).str.strip().str.lower().map(
        {"t": 1.0, "true": 1.0, "1": 1.0, "yes": 1.0, "f": 0.0, "false": 0.0, "0": 0.0, "no": 0.0}
    )
    return mapped.astype(float)


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Make column names, types and optional columns consistent (no price needed)."""
    out = df.copy()
    if "neighbourhood_cleansed" not in out.columns and "neighbourhood" in out.columns:
        out["neighbourhood_cleansed"] = out["neighbourhood"]

    for col in OPTIONAL_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    for col in ["latitude", "longitude"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    numeric = ["accommodates", "bedrooms", "beds", "minimum_nights",
               "number_of_reviews", "review_scores_rating", "availability_365"]
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Bathrooms: newer exports only carry the text version.
    parsed = out["bathrooms_text"].map(parse_bathrooms)
    out["bathrooms"] = pd.to_numeric(out["bathrooms"], errors="coerce").fillna(parsed)
    out["shared_bath"] = (
        out["bathrooms_text"].astype(str).str.lower().str.contains("shared", na=False).astype(float)
    )

    out["host_is_superhost"] = _to_flag(out["host_is_superhost"])

    for col, default in [("room_type", "Unknown"), ("property_type", "Unknown"),
                         ("neighbourhood_cleansed", "Unknown")]:
        out[col] = out[col].fillna(default).astype(str)
    return out


def clean_listings(df: pd.DataFrame, trim: tuple[float, float] = (0.01, 0.99)):
    """Standardise a listings table and drop unusable rows.

    Returns ``(clean_df, report)``. ``report`` describes what was removed so the
    UI can show it instead of silently discarding data.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"The listings file is missing required column(s): {', '.join(missing)}. "
            "Expected an Inside Airbnb style listings table."
        )

    rows_in = len(df)
    out = standardize(df)
    out["price"] = parse_money(df["price"]).reindex(out.index)

    bad_price = out["price"].isna() | (out["price"] <= 0)
    bad_geo = out[["latitude", "longitude"]].isna().any(axis=1)
    out = out[~(bad_price | bad_geo)]

    lo, hi = out["price"].quantile(trim[0]), out["price"].quantile(trim[1])
    kept = out["price"].between(lo, hi)
    dropped_outliers = int((~kept).sum())
    out = out[kept].reset_index(drop=True)

    report = {
        "rows_in": rows_in,
        "rows_out": len(out),
        "dropped_bad_price_or_location": int((bad_price | bad_geo).sum()),
        "dropped_price_outliers": dropped_outliers,
        "price_floor": float(lo),
        "price_ceiling": float(hi),
        "median_price": float(out["price"].median()),
    }
    return out, report


def column_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Share of non-missing values per modelling column (for the Data tab)."""
    cols = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
    rows = [{"column": c, "filled_%": round(100 * df[c].notna().mean(), 1)} for c in cols if c in df.columns]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Synthetic demo data (so the app works with no download at all)
# --------------------------------------------------------------------------
_DEMO_AMENITIES = [
    ("Wifi", 0.95), ("Kitchen", 0.85), ("Air conditioning", 0.55), ("Heating", 0.8),
    ("Washer", 0.6), ("Dryer", 0.5), ("Free parking", 0.35), ("Pool", 0.06),
    ("Hot tub", 0.05), ("Gym", 0.12), ("TV", 0.75), ("Dedicated workspace", 0.45),
    ("Elevator", 0.3), ("BBQ grill", 0.1), ("Pets allowed", 0.2), ("Self check-in", 0.5),
]
_DEMO_PRICE_BUMP = {"Air conditioning": 0.05, "Pool": 0.18, "Hot tub": 0.12, "Gym": 0.04,
                    "Free parking": 0.04, "Kitchen": 0.03, "Dedicated workspace": 0.02}
DEMO_CENTRE = (40.0, -75.0)  # fictional city centre


def make_demo_listings(n: int = 3000, seed: int = 7) -> pd.DataFrame:
    """Synthetic city with realistic structure: price falls with distance from
    the centre and rises with capacity, room type, amenities and reviews."""
    rng = np.random.default_rng(seed)
    radius = rng.gamma(2.2, 3.0, n).clip(0.1, 28)  # km
    angle = rng.uniform(0, 2 * np.pi, n)
    lat = DEMO_CENTRE[0] + radius * np.cos(angle) / 111.0
    lon = DEMO_CENTRE[1] + radius * np.sin(angle) / (111.0 * np.cos(np.radians(lat)))

    sectors = ["North", "Northeast", "Southeast", "South", "Southwest", "Northwest"]
    sector = (angle / (2 * np.pi) * 6).astype(int).clip(0, 5)
    ring = np.where(radius < 3, "Core", np.where(radius < 8, "Mid", "Outer"))
    hood = [f"{sectors[s]} {r}" for s, r in zip(sector, ring)]

    room = rng.choice(["Entire home/apt", "Private room", "Shared room"], n, p=[0.65, 0.32, 0.03])
    entire, shared = room == "Entire home/apt", room == "Shared room"
    accommodates = np.where(
        entire, rng.poisson(2.4, n) + 1, np.where(shared, rng.integers(1, 3, n), rng.integers(1, 4, n))
    ).clip(1, 10)
    bedrooms = np.where(shared | (room == "Private room"), 1,
                        np.ceil(accommodates / 2.2 + rng.normal(0, 0.3, n))).clip(1, 6)
    beds = np.maximum(1, np.round(accommodates / 1.8 + rng.normal(0, 0.4, n)))
    baths = np.where(entire, np.round(np.clip(bedrooms / 1.6, 1, 4) * 2) / 2, 1.0)
    shared_bath = (~entire) & (rng.random(n) < 0.7)
    bath_text = [f"{b:g} {'shared ' if s else ''}bath{'s' if b != 1 else ''}" for b, s in zip(baths, shared_bath)]

    prop = rng.choice(
        ["Apartment", "House", "Condo", "Loft", "Townhouse", "Guesthouse", "Hotel room"],
        n, p=[0.38, 0.24, 0.18, 0.06, 0.06, 0.05, 0.03],
    )

    am_lists, am_bump = [], np.zeros(n)
    for i in range(n):
        chosen = [name for name, p in _DEMO_AMENITIES if rng.random() < p]
        am_lists.append(json.dumps(chosen))
        am_bump[i] = sum(_DEMO_PRICE_BUMP.get(a, 0.0) for a in chosen)

    superhost = rng.random(n) < 0.22
    reviews = rng.negative_binomial(1.2, 0.02, n)
    rating = np.clip(rng.normal(4.7, 0.25, n) + 0.08 * superhost, 3.2, 5.0).round(2)
    rating = np.where(reviews == 0, np.nan, rating)
    min_nights = rng.choice([1, 2, 3, 7, 30], n, p=[0.45, 0.25, 0.1, 0.07, 0.13])
    availability = rng.integers(0, 366, n)

    log_price = (
        3.35
        + 0.55 * np.log(accommodates)
        + 0.22 * entire - 0.45 * shared
        - 0.045 * np.sqrt(radius) * 2.0
        + 0.10 * (bedrooms - 1) / 2
        + am_bump
        + 0.06 * superhost
        + 0.20 * (np.nan_to_num(rating, nan=4.6) - 4.6)
        - 0.05 * (min_nights >= 30)
        + rng.normal(0, 0.27, n)
    )
    price = np.exp(log_price).round(0)

    return pd.DataFrame({
        "id": np.arange(1, n + 1),
        "latitude": lat.round(6),
        "longitude": lon.round(6),
        "neighbourhood_cleansed": hood,
        "room_type": room,
        "property_type": prop,
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "beds": beds,
        "bathrooms_text": bath_text,
        "amenities": am_lists,
        "minimum_nights": min_nights,
        "number_of_reviews": reviews,
        "review_scores_rating": rating,
        "host_is_superhost": np.where(superhost, "t", "f"),
        "availability_365": availability,
        "price": [f"${p:,.2f}" for p in price],
    })


def make_demo_calendar(listings: pd.DataFrame, n_listings: int = 150, days: int = 365,
                       start: str | pd.Timestamp | None = None, seed: int = 11) -> pd.DataFrame:
    """Synthetic calendar in the Inside Airbnb layout (listing_id, date, available, price)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start) if start is not None else pd.Timestamp.today().normalize()
    dates = pd.date_range(start, periods=days)
    dow_f = np.array([0.95, 0.94, 0.96, 1.0, 1.14, 1.2, 1.0])
    month_f = np.array([0.92, 0.92, 0.96, 1.0, 1.05, 1.1, 1.15, 1.12, 1.04, 1.0, 0.94, 1.03])

    base = parse_money(listings["price"]).to_numpy()
    ids = listings["id"].to_numpy()
    pick = rng.choice(len(listings), size=min(n_listings, len(listings)), replace=False)
    frames = []
    for idx in pick:
        factor = dow_f[dates.dayofweek] * month_f[dates.month - 1] * np.exp(rng.normal(0, 0.03, days))
        p_busy = np.clip(0.25 + 0.5 * (factor - 0.9), 0.05, 0.9)
        frames.append(pd.DataFrame({
            "listing_id": ids[idx],
            "date": dates,
            "available": np.where(rng.random(days) < p_busy, "f", "t"),
            "price": [f"${v:,.2f}" for v in (base[idx] * factor).round(0)],
        }))
    return pd.concat(frames, ignore_index=True)
