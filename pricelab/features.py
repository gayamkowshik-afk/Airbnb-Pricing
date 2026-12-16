"""Feature engineering.

``FeatureBuilder`` is fitted once on the development data and then reused, unchanged,
for validation rows, test rows and brand-new listings typed into the app. It only
learns *unsupervised* things (city centre, listing density index, category levels),
so it cannot leak the price target.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088

# name -> (label shown in the app, regex that detects it in an amenities string)
AMENITY_FLAGS: dict[str, tuple[str, str]] = {
    "wifi": ("Wifi", r"wifi|wi-fi|internet"),
    "kitchen": ("Kitchen", r"kitchen"),
    "air_conditioning": ("Air conditioning", r"air conditioning|a/c"),
    "heating": ("Heating", r"heating"),
    "washer": ("Washer", r"washer"),
    "dryer": ("Dryer", r"dryer"),
    "parking": ("Free parking", r"parking"),
    "pool": ("Pool", r"\bpool\b"),
    "hot_tub": ("Hot tub", r"hot tub|jacuzzi"),
    "gym": ("Gym", r"\bgym\b"),
    "tv": ("TV", r"\btv\b|television"),
    "workspace": ("Dedicated workspace", r"workspace|desk"),
    "elevator": ("Elevator", r"elevator"),
    "bbq": ("BBQ grill", r"bbq|grill"),
    "pets": ("Pets allowed", r"pets allowed"),
    "self_checkin": ("Self check-in", r"self check-in|lockbox|keypad|smart lock"),
}

CATEGORICAL = ["room_type", "property_group", "neighbourhood"]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _amenity_text(value) -> str:
    if isinstance(value, (list, tuple, set)):
        return " | ".join(map(str, value)).lower()
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).lower()


def _amenity_count(value) -> float:
    if isinstance(value, (list, tuple, set)):
        return float(len(value))
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return float(len(parsed))
    except (ValueError, TypeError):
        pass
    return float(len([p for p in re.split(r"[,{}|]", text) if p.strip()]))


class FeatureBuilder:
    def __init__(self, n_neighbourhoods: int = 30, n_property_groups: int = 8,
                 density_radius_km: float = 1.0):
        self.n_neighbourhoods = n_neighbourhoods
        self.n_property_groups = n_property_groups
        self.density_radius_km = density_radius_km

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.centre_ = (float(df["latitude"].median()), float(df["longitude"].median()))
        self._tree = BallTree(np.radians(df[["latitude", "longitude"]].to_numpy()), metric="haversine")
        self.neighbourhood_levels_ = list(df["neighbourhood_cleansed"].value_counts().head(self.n_neighbourhoods).index)
        self.property_levels_ = list(df["property_type"].value_counts().head(self.n_property_groups).index)
        self.room_levels_ = sorted(df["room_type"].unique())
        return self

    # ------------------------------------------------------------------
    def transform(self, df: pd.DataFrame, in_training_set: bool = False) -> pd.DataFrame:
        """Build the model matrix.

        ``in_training_set`` must be True when ``df`` is exactly the data the builder was
        fitted on, so each listing is not counted as its own neighbour.
        """
        X = pd.DataFrame(index=df.index)
        accommodates = df["accommodates"].astype(float)

        X["accommodates"] = accommodates
        X["bedrooms"] = df["bedrooms"].astype(float)
        X["beds"] = df["beds"].astype(float)
        X["bathrooms"] = df["bathrooms"].astype(float)
        X["shared_bath"] = df["shared_bath"].astype(float)
        X["beds_per_guest"] = X["beds"] / accommodates.replace(0, np.nan)
        X["baths_per_guest"] = X["bathrooms"] / accommodates.replace(0, np.nan)

        text = df["amenities"].map(_amenity_text)
        X["amenity_count"] = df["amenities"].map(_amenity_count)
        for name, (_, pattern) in AMENITY_FLAGS.items():
            X[f"has_{name}"] = text.str.contains(pattern, regex=True).astype(float)

        X["log_min_nights"] = np.log1p(df["minimum_nights"].astype(float))
        X["log_reviews"] = np.log1p(df["number_of_reviews"].astype(float))
        X["rating"] = df["review_scores_rating"].astype(float)
        X["superhost"] = df["host_is_superhost"].astype(float)
        X["availability_365"] = df["availability_365"].astype(float)

        lat, lon = df["latitude"].to_numpy(float), df["longitude"].to_numpy(float)
        X["dist_centre_km"] = haversine_km(lat, lon, *self.centre_)
        radius = self.density_radius_km / EARTH_RADIUS_KM
        counts = self._tree.query_radius(np.radians(np.c_[lat, lon]), r=radius, count_only=True)
        X["nearby_listings"] = counts - (1 if in_training_set else 0)

        X["room_type"] = df["room_type"].where(df["room_type"].isin(self.room_levels_), "Other")
        X["property_group"] = df["property_type"].where(df["property_type"].isin(self.property_levels_), "Other")
        X["neighbourhood"] = df["neighbourhood_cleansed"].where(
            df["neighbourhood_cleansed"].isin(self.neighbourhood_levels_), "Other")
        return X

    @staticmethod
    def categorical_columns() -> list[str]:
        return list(CATEGORICAL)
