"""Training, model selection, calibrated intervals and persistence.

Protocol (the test set is touched exactly once):

1. Split the cleaned listings 80 / 20 into *development* and *test* (stratified on price deciles).
2. Split development into train / validation (75 / 25 of it, i.e. 60 / 20 / 20 overall).
3. Fit every candidate on *train*, rank them on *validation*.
4. Refit the champion on train + validation, score it once on *test*.
5. Fit 10 % / 90 % quantile models on train and widen them with a split-conformal
   correction computed on validation, so the 80 % interval is empirically calibrated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import clean_listings, standardize
from .features import CATEGORICAL, FeatureBuilder

COVERAGE = 0.80


# --------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------
def _tree_pre(cat_cols, num_cols):
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), cat_cols),
        ("num", "passthrough", num_cols),
    ])


def _linear_pre(cat_cols, num_cols):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ])


def candidate_models(cat_cols, num_cols, seed: int = 42, quick: bool = False) -> dict[str, Pipeline]:
    trees = 80 if quick else 300
    cat_mask = [True] * len(cat_cols) + [False] * len(num_cols)
    return {
        "Median baseline": Pipeline([("pre", _tree_pre(cat_cols, num_cols)),
                                     ("model", DummyRegressor(strategy="median"))]),
        "Ridge regression": Pipeline([("pre", _linear_pre(cat_cols, num_cols)),
                                      ("model", Ridge(alpha=3.0))]),
        "Random forest": Pipeline([("pre", _tree_pre(cat_cols, num_cols)),
                                   ("model", RandomForestRegressor(n_estimators=trees, min_samples_leaf=2,
                                                                   n_jobs=-1, random_state=seed))]),
        "Extra trees": Pipeline([("pre", _tree_pre(cat_cols, num_cols)),
                                 ("model", ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=2,
                                                               n_jobs=-1, random_state=seed))]),
        "Gradient boosting": Pipeline([("pre", _tree_pre(cat_cols, num_cols)),
                                       ("model", HistGradientBoostingRegressor(
                                           learning_rate=0.06, max_iter=250 if quick else 600,
                                           early_stopping=True, categorical_features=cat_mask,
                                           random_state=seed))]),
    }


def _quantile_model(cat_cols, num_cols, alpha: float, seed: int, quick: bool) -> Pipeline:
    cat_mask = [True] * len(cat_cols) + [False] * len(num_cols)
    return Pipeline([("pre", _tree_pre(cat_cols, num_cols)),
                     ("model", HistGradientBoostingRegressor(
                         loss="quantile", quantile=alpha, learning_rate=0.06,
                         max_iter=150 if quick else 350, categorical_features=cat_mask, random_state=seed))])


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def price_metrics(y_true_price, y_pred_price) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true_price, float), np.asarray(y_pred_price, float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Median AE": float(median_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Median % error": float(np.median(np.abs(y_pred - y_true) / y_true) * 100),
    }


def _to_price(log_pred):
    return np.expm1(np.clip(log_pred, 0, 12))  # clip guards against runaway back-transforms


# --------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------
@dataclass
class ModelBundle:
    feature_builder: FeatureBuilder
    champion_name: str
    champion: Pipeline
    q_low: Pipeline
    q_high: Pipeline
    conformal_pad: float
    leaderboard: pd.DataFrame
    test_metrics: dict
    coverage_test: float
    importance: pd.DataFrame
    error_by_tier: pd.DataFrame
    test_predictions: pd.DataFrame
    reference: pd.DataFrame            # listings used for comparables
    feature_defaults: dict             # median / mode per feature (for explanations & the form)
    split_sizes: dict
    feature_columns: list = field(default_factory=list)
    quick: bool = False


def train(listings: pd.DataFrame, seed: int = 42, quick: bool = False,
          progress: Callable[[str, float], None] | None = None) -> ModelBundle:
    """Train and evaluate everything on a cleaned listings table."""
    say = progress or (lambda msg, frac: None)
    df = listings.reset_index(drop=True)
    if len(df) < 200:
        raise ValueError("Need at least 200 listings with a valid price to train reliably.")

    # ---- 1/2: splits -------------------------------------------------
    say("Splitting data", 0.02)
    strata = pd.qcut(df["price"], 10, labels=False, duplicates="drop")
    dev_idx, test_idx = train_test_split(df.index, test_size=0.20, stratify=strata, random_state=seed)
    dev_idx = np.asarray(dev_idx)
    dev_strata = strata.loc[dev_idx]
    tr_idx, va_idx = train_test_split(dev_idx, test_size=0.25, stratify=dev_strata, random_state=seed)

    dev, test = df.loc[dev_idx], df.loc[test_idx]
    fb = FeatureBuilder().fit(dev)
    X_dev = fb.transform(dev, in_training_set=True)
    X_test = fb.transform(test)
    y_dev, y_test = np.log1p(dev["price"]), np.log1p(test["price"])

    X_tr, X_va = X_dev.loc[tr_idx], X_dev.loc[va_idx]
    y_tr, y_va = y_dev.loc[tr_idx], y_dev.loc[va_idx]
    cat_cols = [c for c in CATEGORICAL if c in X_dev.columns]
    num_cols = [c for c in X_dev.columns if c not in cat_cols]

    # ---- 3: compare candidates on validation --------------------------
    models = candidate_models(cat_cols, num_cols, seed, quick)
    rows = []
    for i, (name, pipe) in enumerate(models.items()):
        say(f"Training {name}", 0.08 + 0.55 * i / len(models))
        pipe.fit(X_tr, y_tr)
        m = price_metrics(np.expm1(y_va), _to_price(pipe.predict(X_va)))
        rows.append({"model": name, **m})
    leaderboard = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    leaderboard.insert(0, "rank", leaderboard.index + 1)
    champion_name = leaderboard.loc[0, "model"]

    # ---- 4: refit champion, single test evaluation --------------------
    say(f"Refitting {champion_name} on train + validation", 0.66)
    champion = clone(models[champion_name]).fit(X_dev, y_dev)
    test_pred = _to_price(champion.predict(X_test))
    test_metrics = price_metrics(np.expm1(y_test), test_pred)

    # ---- 5: calibrated prediction interval ----------------------------
    say("Fitting interval models", 0.74)
    lo_alpha, hi_alpha = (1 - COVERAGE) / 2, 1 - (1 - COVERAGE) / 2
    q_low = _quantile_model(cat_cols, num_cols, lo_alpha, seed, quick).fit(X_tr, y_tr)
    q_high = _quantile_model(cat_cols, num_cols, hi_alpha, seed, quick).fit(X_tr, y_tr)
    lo_va, hi_va = q_low.predict(X_va), q_high.predict(X_va)
    scores = np.maximum(lo_va - y_va.to_numpy(), y_va.to_numpy() - hi_va)
    level = min(1.0, np.ceil((len(scores) + 1) * COVERAGE) / len(scores))
    pad = float(max(0.0, np.quantile(scores, level, method="higher")))
    lo_te = q_low.predict(X_test) - pad
    hi_te = q_high.predict(X_test) + pad
    coverage = float(np.mean((y_test.to_numpy() >= lo_te) & (y_test.to_numpy() <= hi_te)))

    # ---- diagnostics ---------------------------------------------------
    say("Permutation importance", 0.86)
    sample = X_test.sample(min(len(X_test), 1200), random_state=seed)
    imp = permutation_importance(champion, sample, y_test.loc[sample.index],
                                 scoring="neg_root_mean_squared_error",
                                 n_repeats=3 if quick else 6, random_state=seed, n_jobs=-1)
    importance = (pd.DataFrame({"feature": sample.columns, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    preds = pd.DataFrame({"actual": test["price"].to_numpy(), "predicted": test_pred,
                          "low": _to_price(lo_te), "high": _to_price(hi_te)}, index=test.index)
    tier = pd.qcut(preds["actual"], 4, labels=["Budget (Q1)", "Mid (Q2)", "Upper (Q3)", "Luxury (Q4)"])
    error_by_tier = preds.groupby(tier, observed=True).apply(
        lambda g: pd.Series({
            "listings": len(g),
            "MAE": mean_absolute_error(g["actual"], g["predicted"]),
            "Median % error": float(np.median(np.abs(g["predicted"] - g["actual"]) / g["actual"]) * 100),
            "Bias (pred - actual)": float((g["predicted"] - g["actual"]).mean()),
        }), include_groups=False).reset_index().rename(columns={"actual": "price tier"})

    defaults = {}
    for col in X_dev.columns:
        defaults[col] = X_dev[col].mode().iloc[0] if col in cat_cols else float(X_dev[col].median())

    ref_cols = [c for c in ["id", "latitude", "longitude", "price", "room_type", "accommodates",
                            "bedrooms", "neighbourhood_cleansed", "review_scores_rating"] if c in dev.columns]
    say("Done", 1.0)
    return ModelBundle(
        feature_builder=fb, champion_name=champion_name, champion=champion,
        q_low=q_low, q_high=q_high, conformal_pad=pad, leaderboard=leaderboard,
        test_metrics=test_metrics, coverage_test=coverage, importance=importance,
        error_by_tier=error_by_tier, test_predictions=preds,
        reference=dev[ref_cols].reset_index(drop=True), feature_defaults=defaults,
        split_sizes={"train": len(tr_idx), "validation": len(va_idx), "test": len(test_idx)},
        feature_columns=list(X_dev.columns), quick=quick,
    )


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def listing_frame(**fields) -> pd.DataFrame:
    """Build a one-row raw listing (same schema as the cleaned table) from keyword fields."""
    row = {k: [v] for k, v in fields.items()}
    return standardize(pd.DataFrame(row))


def predict_frame(bundle: ModelBundle, raw: pd.DataFrame) -> pd.DataFrame:
    """Predict price and calibrated interval for standardised raw listings."""
    X = bundle.feature_builder.transform(raw)
    return pd.DataFrame({
        "predicted": _to_price(bundle.champion.predict(X)),
        "low": _to_price(bundle.q_low.predict(X) - bundle.conformal_pad),
        "high": _to_price(bundle.q_high.predict(X) + bundle.conformal_pad),
    }, index=raw.index)


def predict_listing(bundle: ModelBundle, **fields) -> dict:
    raw = listing_frame(**fields)
    out = predict_frame(bundle, raw).iloc[0].to_dict()
    out["low"] = min(out["low"], out["predicted"])
    out["high"] = max(out["high"], out["predicted"])
    return out


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------
def save_bundle(bundle: ModelBundle, path) -> None:
    joblib.dump(bundle, path, compress=3)


def load_bundle(path_or_file) -> ModelBundle:
    obj = joblib.load(path_or_file)
    if not isinstance(obj, ModelBundle):
        raise ValueError("That file is not a PriceLab model bundle.")
    return obj
