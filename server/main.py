"""FastAPI backend + static frontend in ONE process (one Render web service).

    /api/...   JSON endpoints (data, training, prediction, calendar)
    /          the HTML/JS single-page frontend in ../frontend
"""
from __future__ import annotations

import io
import json
import logging
import os
import threading
from datetime import date
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from pricelab import clean_listings, make_demo_calendar, make_demo_listings, predict_listing, read_table, train
from pricelab.data import column_coverage
from pricelab.features import AMENITY_FLAGS
from pricelab.insight import explain_listing, find_comparables, price_verdict
from pricelab.model import ModelBundle, listing_frame
from pricelab.seasonality import SeasonalFactors, learn_factors, price_calendar

from .sessions import Session, get_session, new_job

log = logging.getLogger("pricelab")

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "60"))
MAX_ROWS = int(os.getenv("MAX_ROWS", "30000"))          # keeps training inside a small instance's RAM
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="PriceLab API", version="1.0.0", docs_url="/api/docs", redoc_url=None,
              openapi_url="/api/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if not request.url.path.startswith("/api/docs"):  # Swagger UI needs inline assets
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'")
    return response


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
Sess = Annotated[Session, Depends(get_session)]


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts (NaN becomes null)."""
    return json.loads(df.to_json(orient="records"))


class _NamedBytes(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


def _read_upload(upload: UploadFile) -> _NamedBytes:
    limit = MAX_UPLOAD_MB * 1024 * 1024
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    return _NamedBytes(data, upload.filename or "upload.csv")


def _finish_load(sess: Session, listings_raw: pd.DataFrame, calendar_raw: pd.DataFrame | None, source: str) -> None:
    listings, report = clean_listings(listings_raw)
    if len(listings) > MAX_ROWS:
        listings = listings.sample(MAX_ROWS, random_state=0).reset_index(drop=True)
        report["sampled_to"] = MAX_ROWS
        report["rows_out"] = len(listings)
    factors = SeasonalFactors()
    if calendar_raw is not None:
        factors = learn_factors(calendar_raw)
    sess.listings, sess.report, sess.calendar, sess.factors = listings, report, calendar_raw, factors
    sess.bundle, sess.job, sess.source = None, new_job(), source


def _need_data(sess: Session) -> pd.DataFrame:
    if sess.listings is None:
        raise HTTPException(409, "Load data first (demo or upload).")
    return sess.listings


def _need_model(sess: Session) -> ModelBundle:
    if sess.bundle is None:
        raise HTTPException(409, "Train a model first.")
    return sess.bundle


def explore_stats(df: pd.DataFrame) -> dict:
    counts, edges = np.histogram(df["price"], bins=30)
    cap = df.groupby(df["accommodates"].clip(upper=12))["price"].median().dropna()
    hoods = (df.groupby("neighbourhood_cleansed")["price"].agg(listings="count", median_price="median")
             .sort_values("listings", ascending=False).head(15).reset_index()
             .rename(columns={"neighbourhood_cleansed": "neighbourhood"}))
    pts = df[["longitude", "latitude", "price"]].sample(min(len(df), 2500), random_state=0)
    return {
        "hist": {"edges": [round(float(e), 1) for e in edges], "counts": [int(c) for c in counts]},
        "room": {k: round(float(v), 1) for k, v in df.groupby("room_type")["price"].median().items()},
        "capacity": {"x": [int(i) for i in cap.index], "y": [round(float(v), 1) for v in cap.values]},
        "hoods": records(hoods.round(1)),
        "points": pts.round(5).values.tolist(),
    }


def model_summary(b: ModelBundle) -> dict:
    scatter = b.test_predictions.sample(min(len(b.test_predictions), 600), random_state=0)
    return {
        "trained": True,
        "champion": b.champion_name,
        "test_metrics": b.test_metrics,
        "coverage": b.coverage_test,
        "split_sizes": b.split_sizes,
        "leaderboard": records(b.leaderboard.round(3)),
        "error_by_tier": records(b.error_by_tier.round(2)),
        "importance": records(b.importance.head(15).round(5)),
        "scatter": scatter[["actual", "predicted"]].round(1).values.tolist(),
    }


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/data/demo")
def load_demo(sess: Sess):
    raw = make_demo_listings()
    _finish_load(sess, raw, make_demo_calendar(raw), "demo")
    return {"ok": True}


@app.post("/api/data/upload")
def upload(sess: Sess, listings: UploadFile = File(...), calendar: Optional[UploadFile] = File(None)):
    try:
        listings_raw = read_table(_read_upload(listings))
        calendar_raw = read_table(_read_upload(calendar)) if calendar is not None and calendar.filename else None
        _finish_load(sess, listings_raw, calendar_raw, "upload")
    except HTTPException:
        raise
    except (ValueError, KeyError, pd.errors.ParserError) as err:
        raise HTTPException(422, f"Could not read the files: {err}") from err
    return {"ok": True}


@app.get("/api/data/summary")
def data_summary(sess: Sess):
    if sess.listings is None:
        return {"loaded": False}
    df = sess.listings
    preview = df.drop(columns=["amenities", "bathrooms_text"], errors="ignore").head(30)
    return {
        "loaded": True,
        "source": sess.source,
        "report": sess.report,
        "seasonality_source": sess.factors.source,
        "preview": records(preview.round(4)),
        "coverage": records(column_coverage(df)),
        "explore": explore_stats(df),
    }


# ---------------------------------------------------------------------------
# training (background thread so the HTTP request returns immediately)
# ---------------------------------------------------------------------------
_TRAIN_SLOT = threading.Semaphore(1)  # one training run at a time per instance (protects RAM)


class TrainIn(BaseModel):
    quick: bool = True
    seed: int = Field(42, ge=0, le=2**31 - 1)


def _run_training(sess: Session, listings: pd.DataFrame, quick: bool, seed: int) -> None:
    try:
        def progress(message: str, frac: float) -> None:
            sess.job.update(progress=float(frac), message=message)

        sess.bundle = train(listings, seed=seed, quick=quick, progress=progress)
        sess.job.update(state="done", progress=1.0, message="Done")
    except ValueError as err:
        sess.job.update(state="error", error=str(err))
    except Exception:  # noqa: BLE001 - never leak internals to the client
        log.exception("training failed")
        sess.job.update(state="error", error="Training failed on the server. Try Quick mode or a smaller file.")
    finally:
        _TRAIN_SLOT.release()


@app.post("/api/train", status_code=202)
def start_training(body: TrainIn, sess: Sess):
    listings = _need_data(sess)
    if sess.job["state"] == "running":
        raise HTTPException(409, "Training is already running for this session.")
    if not _TRAIN_SLOT.acquire(blocking=False):
        raise HTTPException(409, "The server is training another model. Try again in a minute.")
    sess.job = {"state": "running", "progress": 0.0, "message": "Starting", "error": None}
    threading.Thread(target=_run_training, args=(sess, listings, body.quick, body.seed), daemon=True).start()
    return sess.job


@app.get("/api/train/status")
def training_status(sess: Sess):
    return sess.job


@app.get("/api/model")
def model(sess: Sess):
    return model_summary(sess.bundle) if sess.bundle is not None else {"trained": False}


@app.get("/api/model/download")
def model_download(sess: Sess):
    import joblib
    buf = io.BytesIO()
    joblib.dump(_need_model(sess), buf, compress=3)
    return Response(buf.getvalue(), media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="pricelab_model.joblib"'})


# ---------------------------------------------------------------------------
# prediction + calendar
# ---------------------------------------------------------------------------
@app.get("/api/options")
def options(sess: Sess):
    b = _need_model(sess)
    fb, d = b.feature_builder, b.feature_defaults

    def typical(key, fallback):
        v = d.get(key, fallback)
        return fallback if v is None or not np.isfinite(v) else float(v)

    return {
        "centre": {"latitude": fb.centre_[0], "longitude": fb.centre_[1]},
        "room_types": fb.room_levels_,
        "property_types": fb.property_levels_,
        "neighbourhoods": fb.neighbourhood_levels_,
        "amenities": [label for label, _ in AMENITY_FLAGS.values()],
        "defaults": {"accommodates": round(typical("accommodates", 2)), "bedrooms": round(typical("bedrooms", 1)),
                     "beds": round(typical("beds", 1)), "bathrooms": round(typical("bathrooms", 1) * 2) / 2},
    }


ShortText = Annotated[str, StringConstraints(max_length=80)]


class PredictIn(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    room_type: ShortText
    property_type: ShortText
    neighbourhood: ShortText = "auto"
    accommodates: int = Field(2, ge=1, le=16)
    bedrooms: float = Field(1, ge=0, le=12)
    beds: float = Field(1, ge=0, le=20)
    bathrooms: float = Field(1, ge=0, le=10)
    amenities: list[ShortText] = Field(default_factory=list, max_length=40)
    minimum_nights: int = Field(2, ge=1, le=365)
    number_of_reviews: int = Field(0, ge=0, le=10000)
    review_scores_rating: Optional[float] = Field(None, ge=0, le=5)
    superhost: bool = False
    availability_365: int = Field(200, ge=0, le=365)
    current_price: Optional[float] = Field(None, ge=0, le=1_000_000)


@app.post("/api/predict")
def predict(body: PredictIn, sess: Sess):
    b = _need_model(sess)
    hood = body.neighbourhood
    if hood.lower() == "auto":
        near = find_comparables(b, body.latitude, body.longitude, body.room_type, body.accommodates, k=1)
        hood = str(near.loc[0, "neighbourhood_cleansed"])
    rating = body.review_scores_rating if (body.review_scores_rating or 0) > 0 and body.number_of_reviews > 0 else np.nan
    fields = dict(
        latitude=body.latitude, longitude=body.longitude, room_type=body.room_type,
        property_type=body.property_type, neighbourhood_cleansed=hood, accommodates=body.accommodates,
        bedrooms=body.bedrooms, beds=body.beds, bathrooms=body.bathrooms, amenities=body.amenities,
        minimum_nights=body.minimum_nights, number_of_reviews=body.number_of_reviews,
        review_scores_rating=rating, host_is_superhost="t" if body.superhost else "f",
        availability_365=body.availability_365,
    )
    pred = predict_listing(b, **fields)
    comps = find_comparables(b, body.latitude, body.longitude, body.room_type, body.accommodates)
    verdict = None
    if body.current_price:
        label, text = price_verdict(body.current_price, pred["low"], pred["high"])
        verdict = {"label": label, "text": text}
    return {
        "predicted": round(pred["predicted"], 2), "low": round(pred["low"], 2), "high": round(pred["high"], 2),
        "neighbourhood_used": hood, "verdict": verdict,
        "median_comparable_price": float(comps["price"].median()),
        "comparables": records(comps.drop(columns=["latitude", "longitude", "id"], errors="ignore").round(2)),
        "explanation": records(explain_listing(b, listing_frame(**fields)).round(2)),
    }


class CalendarIn(BaseModel):
    base_price: float = Field(gt=0, le=1_000_000)
    start: Optional[date] = None
    days: int = Field(60, ge=1, le=180)
    demand: float = Field(1.0, ge=0.5, le=2.0)
    last_minute_days: int = Field(0, ge=0, le=30)
    last_minute_discount: float = Field(0.0, ge=0, le=0.6)
    floor: Optional[float] = Field(None, ge=0)
    ceiling: Optional[float] = Field(None, ge=0)


@app.post("/api/calendar")
def calendar(body: CalendarIn, sess: Sess):
    factors = sess.factors or SeasonalFactors()
    table = price_calendar(body.base_price, body.start or date.today(), body.days, factors, demand=body.demand,
                           last_minute_days=body.last_minute_days, last_minute_discount=body.last_minute_discount,
                           floor=body.floor or None, ceiling=body.ceiling or None)
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    return {
        "rows": records(table),
        "seasonality_source": factors.source,
        "weekday_factors": [round(factors.dow[i], 3) for i in range(7)],
    }


# ---------------------------------------------------------------------------
# frontend (mounted last so /api/* always wins)
# ---------------------------------------------------------------------------
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
