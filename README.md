# PriceLab · Airbnb Dynamic Pricing Studio

**Live demo: <https://airbnb-pricing-ge2a.onrender.com>**
(API docs: <https://airbnb-pricing-ge2a.onrender.com/api/docs>)

PriceLab trains, compares and explains nightly-price models on [Inside Airbnb](http://insideairbnb.com/get-the-data/)
data for any city, then turns the result into a day-by-day dynamic price calendar. One FastAPI process serves both the
JSON API and the HTML/JS web interface, so the whole project deploys as a **single Render web service**.


> **Note on the live demo:** it runs on Render's free plan, so it sleeps after about 15 idle minutes (the first visit
> afterwards is slow), and uploads and trained models are kept in memory and disappear on sleep or restart.

---

## What you can do

| Tab | What happens |
|---|---|
| **1 · Data** | Click **Use demo data** (a synthetic city) or upload `listings.csv(.gz)` and optionally `calendar.csv(.gz)`. The cleaning report shows exactly what was removed. |
| **2 · Explore** | Price distribution, price by room type and guest capacity, busiest neighbourhoods, and a map coloured by price. |
| **3 · Train** | Five models are compared on a validation set. The winner is refit and scored once on a held-out test set. You get a leaderboard, predicted-vs-actual chart, error by price tier, feature importance, and a downloadable model. |
| **4 · Price a listing** | Describe a listing and get a suggested nightly price, an 80 % calibrated range, nearest comparables, an under/over-priced verdict, a breakdown of why, and a **dynamic price calendar** with weekday and month seasonality, a demand slider, last-minute discount, floor/ceiling and CSV export. |

## How to use it (2 minutes)

1. Open the live demo and click **Use demo data**.
2. Go to **3 · Train**, leave **Quick mode** on, and click **Train models**.
3. Go to **4 · Price a listing**, adjust the form and click **Estimate price**.
4. Move the calendar sliders to see the dynamic price schedule change.

## Architecture

```
Browser  (frontend/: index.html + app.js + styles.css, no build step, no external requests)
   │  fetch("/api/...")  with header  X-Session-Id
   ▼
FastAPI  (server/main.py)  ──►  pricelab/  (cleaning, features, models, intervals, seasonality)
   └─ also serves "/" → frontend/
```

```
server/
  main.py            API routes, background training job, security headers, static frontend mount
  sessions.py        per-visitor in-memory state (LRU + TTL) so visitors don't see each other's data
frontend/            single-page UI: tabs, forms, hand-drawn SVG charts
pricelab/
  data.py            reading, cleaning, outlier report, synthetic demo city and calendar
  features.py        FeatureBuilder: capacity, amenities, reviews, host, distance, local density
  model.py           splits, 5 candidate models, champion refit, conformal interval, save/load
  insight.py         per-listing explanation, comparable listings, price verdict
  seasonality.py     learn weekday/month factors from calendar.csv, build the price calendar
  cli.py             optional command-line training
tests/               20 tests: modelling pipeline + API endpoints
render.yaml          Render Blueprint (one web service)
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn server.main:app --reload
# open http://127.0.0.1:8000
pytest -q                                                 # 20 tests
```

Optional CLI: `python -m pricelab.cli train --demo --quick --out models/demo.joblib`

## Deploy to Render (single service)

1. Push this folder to a GitHub repository (`data/*` and `models/*.joblib` are git-ignored).
2. In Render choose **New → Web Service** (or **New → Blueprint** to use `render.yaml`) and select the repo.
3. Settings:
   - Runtime: **Python**
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn server.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - Health check path: `/api/health`
   - Environment: `PYTHON_VERSION=3.12`, `MAX_ROWS=15000`, `MAX_UPLOAD_MB=40`, `MAX_SESSIONS=4`
4. Open the `onrender.com` URL: the same address serves the page and `/api/*`.

Keep **one worker**: sessions and trained models live in the process's memory.

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MAX_ROWS` | 30000 | Listings kept for training; larger files are randomly sampled (protects small instances). |
| `MAX_UPLOAD_MB` | 60 | Maximum size of each uploaded file. |
| `MAX_SESSIONS` | 8 | Visitors held in memory at once (least recently used is evicted). |
| `SESSION_TTL_HOURS` | 3 | Idle time after which a session is dropped. |

## API

| Method & path | Purpose |
|---|---|
| `GET /api/health` | liveness check |
| `POST /api/data/demo` | load the synthetic demo city |
| `POST /api/data/upload` | multipart: `listings` (required), `calendar` (optional) |
| `GET /api/data/summary` | cleaning report, preview, column coverage, explore statistics |
| `POST /api/train` `{quick, seed}` | start training in a background thread (returns 202) |
| `GET /api/train/status` | `{state, progress, message, error}` |
| `GET /api/model` | leaderboard, test metrics, interval coverage, feature importance |
| `GET /api/model/download` | trained model as `.joblib` |
| `GET /api/options` | form options and typical values |
| `POST /api/predict` | price, 80 % range, verdict, comparables, explanation |
| `POST /api/calendar` | day-by-day dynamic price calendar |

Every endpoint except `/api/health` needs an `X-Session-Id` header (8–64 characters from `A–Z a–z 0–9 _ -`).
The frontend creates one per browser. Full interactive docs are at `/api/docs`.

## Method

- **Target:** `log(1 + price)`; all errors are reported back in currency.
- **Splits:** 60 % train / 20 % validation / 20 % test, stratified on price deciles. Models are ranked on validation;
  the test set is opened once, after the champion is chosen and refit on train + validation.
- **Features (~35):** guests, bedrooms, beds, bathrooms and per-guest ratios, 16 amenity flags and an amenity count,
  review count and rating, superhost, availability, minimum nights, distance to the city centre, listings within
  1 km, and room type / property group / neighbourhood. The feature builder learns only unsupervised statistics, so
  it cannot leak the price.
- **Models:** median baseline, ridge regression, random forest, extra trees, histogram gradient boosting.
- **Uncertainty:** 10 % and 90 % quantile models, widened by a split-conformal correction computed on the
  validation set, so the "80 % range" is measured against unseen listings (coverage is shown on the Train tab).
- **Explanations:** permutation importance (whole market) and swap-to-typical-value effects (one listing). Effects are
  approximate because features interact.
- **Dynamic pricing:** `price(day) = model price × weekday factor × month factor × demand adjustment`, then last-minute
  discount and floor/ceiling. Factors are learned from `calendar.csv` when provided, otherwise clearly labelled generic
  defaults are used.

## Security notes

- All text from the server is inserted with `textContent` (no `innerHTML`); responses carry a strict
  Content-Security-Policy plus `nosniff` and no-referrer headers.
- Uploads are size-limited and parsed as CSV only. **Model upload is deliberately not offered**: unpickling a file from
  a stranger can execute code on the server.
- The app has no login, so anyone with the URL can use its CPU. Add authentication or keep the link private if that
  matters.

## Limitations

- One city and one snapshot; prices are asking prices, not what guests actually paid.
- In some Inside Airbnb exports `price` is a quote for a specific stay length, so long-stay discounts can leak into it.
  Check your file.
- Tree models tend to under-predict luxury listings and over-predict budget ones (see *Error by price tier*).
- The calendar changes the *level* of price by day. It does not forecast occupancy or optimise revenue.
- Developed and tested on the synthetic demo city and in a simulated browser; real city files differ, so read the
  cleaning report and column coverage on the Data tab first.
- Free-plan hosting means a small CPU and 512 MB of RAM: keep Quick mode on and expect training to be slower than on a
  laptop.

## Data and licence

Real data: [Inside Airbnb](http://insideairbnb.com/) (CC0 1.0). This project is not affiliated with Airbnb, Inc.
Add your own licence file before publishing.
