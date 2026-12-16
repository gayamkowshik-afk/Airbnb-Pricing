"""Run with:  pytest -q   (the whole suite takes a few seconds)."""
import re

import numpy as np
import pandas as pd
import pytest

from pricelab import clean_listings, make_demo_calendar, make_demo_listings, train
from pricelab.data import parse_bathrooms, parse_money
from pricelab.features import AMENITY_FLAGS, FeatureBuilder
from pricelab.insight import explain_listing, find_comparables, price_verdict
from pricelab.model import listing_frame, load_bundle, predict_listing, save_bundle
from pricelab.seasonality import SeasonalFactors, learn_factors, price_calendar


@pytest.fixture(scope="module")
def raw():
    return make_demo_listings(1500, seed=3)


@pytest.fixture(scope="module")
def clean(raw):
    return clean_listings(raw)[0]


@pytest.fixture(scope="module")
def bundle(clean):
    return train(clean, quick=True)


def test_parsers():
    assert parse_money(pd.Series(["$1,234.50", "$80.00", None])).tolist()[:2] == [1234.5, 80.0]
    assert parse_bathrooms("1.5 shared baths") == 1.5
    assert parse_bathrooms("Half-bath") == 0.5
    assert np.isnan(parse_bathrooms(None))


def test_clean_reports_and_requires_columns(raw):
    df, report = clean_listings(raw)
    assert report["rows_out"] == len(df) <= report["rows_in"]
    assert df["price"].between(report["price_floor"], report["price_ceiling"]).all()
    with pytest.raises(ValueError):
        clean_listings(raw.drop(columns=["price"]))


def test_amenity_labels_match_their_own_regex():
    for name, (label, pattern) in AMENITY_FLAGS.items():
        assert re.search(pattern, label.lower()), name


def test_features_have_no_target_and_fixed_columns(clean):
    fb = FeatureBuilder().fit(clean)
    X = fb.transform(clean, in_training_set=True)
    assert "price" not in X.columns
    assert len(X) == len(clean)
    assert (X["nearby_listings"] >= 0).all()
    one = fb.transform(clean.iloc[[0]])
    assert list(one.columns) == list(X.columns)


def test_training_beats_baseline_and_interval_is_calibrated(bundle):
    lb = bundle.leaderboard.set_index("model")
    assert lb.loc[bundle.champion_name, "MAE"] < lb.loc["Median baseline", "MAE"]
    assert bundle.test_metrics["R2"] > 0.3
    assert 0.70 <= bundle.coverage_test <= 0.90
    assert sum(bundle.split_sizes.values()) <= len(bundle.reference) + bundle.split_sizes["test"]


def test_prediction_is_sensible_and_monotone_in_capacity(bundle):
    base = dict(latitude=40.0, longitude=-75.0, room_type="Entire home/apt", property_type="Apartment",
                neighbourhood_cleansed="North Core", bedrooms=1, beds=1, bathrooms=1,
                amenities=["Wifi", "Kitchen"], minimum_nights=2, number_of_reviews=20,
                review_scores_rating=4.8, host_is_superhost="f", availability_365=180)
    small = predict_listing(bundle, accommodates=2, **base)
    large = predict_listing(bundle, accommodates=8, **{**base, "bedrooms": 4, "beds": 5, "bathrooms": 2})
    assert small["low"] <= small["predicted"] <= small["high"]
    assert large["predicted"] > small["predicted"]


def test_unknown_categories_do_not_crash(bundle):
    p = predict_listing(bundle, latitude=40.1, longitude=-75.1, room_type="Hotel room", property_type="Castle",
                        neighbourhood_cleansed="Nowhere", accommodates=2)
    assert p["predicted"] > 0


def test_explanation_and_comparables(bundle):
    raw = listing_frame(latitude=40.0, longitude=-75.0, room_type="Entire home/apt", property_type="Apartment",
                        neighbourhood_cleansed="North Core", accommodates=4, bedrooms=2, beds=2, bathrooms=1,
                        amenities=["Wifi", "Pool"], minimum_nights=1, number_of_reviews=5,
                        review_scores_rating=4.9, host_is_superhost="t", availability_365=100)
    exp = explain_listing(bundle, raw)
    assert {"feature", "effect"} <= set(exp.columns) and len(exp) > 0
    comps = find_comparables(bundle, 40.0, -75.0, "Entire home/apt", 4, k=5)
    assert len(comps) == 5 and comps["distance_km"].is_monotonic_increasing


def test_verdict():
    assert price_verdict(50, 80, 120)[0] == "Under-priced"
    assert price_verdict(100, 80, 120)[0] == "In range"
    assert price_verdict(200, 80, 120)[0] == "Over-priced"


def test_seasonality_recovers_weekend_premium(raw):
    cal = make_demo_calendar(raw, n_listings=80, start="2026-01-01")
    f = learn_factors(cal)
    assert f.dow[5] > f.dow[1]          # Saturday dearer than Tuesday
    assert f.month[7] > f.month[1]      # July dearer than January
    table = price_calendar(100, "2026-06-01", 14, f, demand=1.1, last_minute_days=3,
                           last_minute_discount=0.2, floor=60, ceiling=200)
    assert len(table) == 14 and table["suggested_price"].between(60, 200).all()
    default = price_calendar(100, "2026-06-01", 7, SeasonalFactors())
    assert default["suggested_price"].max() > default["suggested_price"].min()


def test_save_and_load_roundtrip(bundle, tmp_path):
    path = tmp_path / "m.joblib"
    save_bundle(bundle, path)
    again = load_bundle(path)
    kw = dict(latitude=40.0, longitude=-75.0, room_type="Private room", accommodates=2)
    assert predict_listing(again, **kw)["predicted"] == pytest.approx(predict_listing(bundle, **kw)["predicted"])
