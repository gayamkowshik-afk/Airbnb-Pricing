"""API tests: FastAPI TestClient exercises the real endpoints end to end."""
import io
import time

import pytest
from fastapi.testclient import TestClient

from pricelab import make_demo_calendar, make_demo_listings
from server.main import app

H = {"X-Session-Id": "test-session-0001"}
OTHER = {"X-Session-Id": "test-session-0002"}


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def trained(client):
    assert client.post("/api/data/demo", headers=H).status_code == 200
    r = client.post("/api/train", json={"quick": True}, headers=H)
    assert r.status_code == 202
    for _ in range(120):
        s = client.get("/api/train/status", headers=H).json()
        if s["state"] != "running":
            break
        time.sleep(0.5)
    assert s["state"] == "done", s
    return client


def test_health_and_frontend_served(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    page = client.get("/")
    assert page.status_code == 200 and "PriceLab" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]


def test_session_header_required_and_validated(client):
    assert client.get("/api/data/summary").status_code == 422
    assert client.get("/api/data/summary", headers={"X-Session-Id": "bad id!"}).status_code == 400


def test_nothing_loaded_yet_and_guards(client):
    assert client.get("/api/data/summary", headers=OTHER).json() == {"loaded": False}
    assert client.post("/api/train", json={}, headers=OTHER).status_code == 409
    assert client.get("/api/options", headers=OTHER).status_code == 409


def test_summary_after_demo(trained):
    s = trained.get("/api/data/summary", headers=H).json()
    assert s["loaded"] and s["report"]["rows_out"] > 1000
    assert len(s["explore"]["hist"]["counts"]) == 30 and s["explore"]["points"]
    assert trained.get("/api/data/summary", headers=OTHER).json() == {"loaded": False}  # isolation


def test_model_summary(trained):
    m = trained.get("/api/model", headers=H).json()
    assert m["trained"] and m["champion"] and 0.6 < m["coverage"] < 0.95
    assert len(m["leaderboard"]) == 5 and m["scatter"]


def test_predict_calendar_roundtrip(trained):
    opts = trained.get("/api/options", headers=H).json()
    body = {"latitude": opts["centre"]["latitude"], "longitude": opts["centre"]["longitude"],
            "room_type": opts["room_types"][0], "property_type": opts["property_types"][0],
            "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1,
            "amenities": ["Wifi", "Kitchen", "Pool"], "current_price": 5}
    p = trained.post("/api/predict", json=body, headers=H).json()
    assert p["low"] <= p["predicted"] <= p["high"]
    assert p["verdict"]["label"] == "Under-priced" and p["comparables"] and p["explanation"]
    c = trained.post("/api/calendar", json={"base_price": p["predicted"], "days": 14, "last_minute_days": 3,
                                            "last_minute_discount": 0.1}, headers=H).json()
    assert len(c["rows"]) == 14 and len(c["weekday_factors"]) == 7


def test_validation_rejects_bad_input(trained):
    bad = {"latitude": 123, "longitude": 0, "room_type": "x", "property_type": "y"}
    assert trained.post("/api/predict", json=bad, headers=H).status_code == 422
    assert trained.post("/api/calendar", json={"base_price": -1}, headers=H).status_code == 422


def test_upload_and_error_paths(client):
    raw = make_demo_listings(900, seed=5)
    cal = make_demo_calendar(raw, n_listings=40, start="2026-01-01")
    files = {"listings": ("listings.csv", raw.to_csv(index=False), "text/csv"),
             "calendar": ("calendar.csv", cal.to_csv(index=False), "text/csv")}
    r = client.post("/api/data/upload", files=files, headers=OTHER)
    assert r.status_code == 200
    s = client.get("/api/data/summary", headers=OTHER).json()
    assert s["source"] == "upload" and s["seasonality_source"].startswith("Learned")

    broken = {"listings": ("x.csv", "a,b\n1,2\n", "text/csv")}
    r = client.post("/api/data/upload", files=broken, headers=OTHER)
    assert r.status_code == 422 and "price" in r.json()["detail"]


def test_model_download(trained):
    r = trained.get("/api/model/download", headers=H)
    assert r.status_code == 200 and len(r.content) > 1000
