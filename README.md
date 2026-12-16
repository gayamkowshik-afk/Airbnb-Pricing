# PriceLab · Airbnb dynamic pricing studio (FastAPI + HTML/JS, one Render service)

Train, compare and explain Airbnb nightly-price models for any Inside Airbnb city, then turn the result into a
day-by-day dynamic price calendar. **One process serves both the JSON API and the web interface**, so it deploys to
Render as a single web service.

> Author: _your name_ · Course / purpose: _fill in_

```
Browser (frontend/: index.html + app.js + styles.css, no build step)
   │  fetch("/api/...")   header X-Session-Id
   ▼
FastAPI (server/main.py)  ──►  pricelab/ (cleaning, features, models, intervals, seasonality)
   │  also serves "/" → frontend/
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn server.main:app --reload
# open http://127.0.0.1:8000        (interactive API docs: /api/docs)
pytest -q                                                 # 20 tests, ~10 s
```

Click **Use demo data** to try everything with no download, or upload `listings.csv(.gz)` (and optionally
`calendar.csv(.gz)`) from <http://insideairbnb.com/get-the-data/> (CC0).

## Deploy to Render (one service)

1. Push this folder to a GitHub repo (`models/*.joblib` and `data/*` are git-ignored).
2. Render dashboard → **New → Blueprint** → pick the repo. `render.yaml` creates the web service.
   *Manual alternative:* New → Web Service, runtime **Python**, build `pip install -r requirements.txt`,
   start `uvicorn server.main:app --host 0.0.0.0 --port $PORT --workers 1`, health check path `/api/health`,
   env var `PYTHON_VERSION=3.12`.
3. Open the `onrender.com` URL. The same URL serves the page and `/api/*`.

### What to expect on the free plan
* The service sleeps after ~15 idle minutes; the first request afterwards is slow.
* Memory is in-RAM and the filesystem is ephemeral, so **uploads, sessions and trained models vanish on
  sleep, restart or redeploy**. Use *Download model* if you want to keep one.
* The free instance has 512 MB RAM and a fraction of a CPU: keep **Quick mode** on, and rely on `MAX_ROWS`
  (default 15 000 in `render.yaml`) which randomly samples larger files. Training takes longer than on a laptop.
* Run **one worker**. State is per-process, so more workers would each have their own, separate memory.

## API

| Method & path | Purpose |
|---|---|
| `GET /api/health` | liveness check |
| `POST /api/data/demo` | load synthetic demo city |
| `POST /api/data/upload` | multipart: `listings` (required), `calendar` (optional) |
| `GET /api/data/summary` | cleaning report, preview, coverage, explore stats |
| `POST /api/train` `{quick, seed}` | start training in a background thread (202) |
| `GET /api/train/status` | `{state, progress, message, error}` |
| `GET /api/model` | leaderboard, test metrics, interval coverage, importance |
| `GET /api/model/download` | trained model (`.joblib`) |
| `GET /api/options` | form options and typical values |
| `POST /api/predict` | price, 80 % range, verdict, comparables, explanation |
| `POST /api/calendar` | day-by-day price calendar |

All endpoints except `/api/health` need an `X-Session-Id` header (8–64 chars `A–Z a–z 0–9 _ -`). The frontend
creates one per browser. Sessions isolate visitors from each other.

## Method (unchanged from the modelling core)

* **Target** `log(1 + price)`; errors reported in currency. **Splits** 60/20/20 stratified on price deciles;
  validation picks the champion, the test set is opened once.
* **Features (~35):** capacity, bathrooms, 16 amenity flags, reviews, superhost, availability, distance to centre,
  listings within 1 km, room type / property group / neighbourhood.
* **Models:** median baseline, ridge, random forest, extra trees, histogram gradient boosting.
* **Uncertainty:** quantile gradient boosting widened by a split-conformal correction, so "80 %" is measured.
* **Explanations:** permutation importance (market) and swap-to-typical-value effects (one listing).
* **Calendar:** model price × weekday × month × demand slider, then last-minute discount and floor/ceiling;
  factors learned from `calendar.csv` when provided, otherwise labelled generic defaults.

## Security notes
* The frontend inserts all text with `textContent` (no `innerHTML`); responses carry a strict
  Content-Security-Policy, `nosniff` and no-referrer headers.
* Uploads are size-limited and parsed as CSV only. **Model upload is intentionally not offered**: loading a
  `.joblib`/pickle from a stranger can execute code on the server.
* The app has no login. Anyone with the URL can use the CPU. Add auth or keep the URL private if that matters.

## Limitations
* One city, one snapshot; asking prices, not realised prices. In some Inside Airbnb exports `price` is a quote for a
  specific stay length, so check your file.
* Tree models under-predict luxury listings and over-predict budget ones (see *Error by price tier*).
* The calendar changes the *level* of price by day; it does not forecast occupancy or optimise revenue.
* Tested on the synthetic demo city and in a simulated browser; real city files differ, so read the cleaning
  report first. Not affiliated with Airbnb, Inc. Add your own licence file before publishing.
