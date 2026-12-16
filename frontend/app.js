"use strict";
/* PriceLab frontend: plain JS, no build step, no external requests.
   Every piece of server/user text is inserted with textContent (never innerHTML). */

const $ = (sel, root = document) => root.querySelector(sel);
const NS = "http://www.w3.org/2000/svg";

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === false || kid == null || kid === "") continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
function sv(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return el;
}

/* ------------------------------------------------------------------ session + api */
function sessionId() {
  let id = null;
  try { id = localStorage.getItem("pricelab_sid"); } catch (e) { /* storage blocked */ }
  if (!id) {
    const raw = (window.crypto && crypto.randomUUID) ? crypto.randomUUID()
      : Math.random().toString(36).slice(2) + Date.now().toString(36) + "pricelab";
    id = raw.replace(/[^A-Za-z0-9_-]/g, "");
    try { localStorage.setItem("pricelab_sid", id); } catch (e) { /* ignore */ }
  }
  return id;
}
const SID = sessionId();

async function api(path, { method = "GET", body, form } = {}) {
  const opts = { method, headers: { "X-Session-Id": SID } };
  if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  if (form) opts.body = form;
  let res;
  try { res = await fetch("/api" + path, opts); }
  catch (e) { throw new Error("Cannot reach the server. Check your connection and try again."); }
  if (!res.ok) {
    let msg = res.statusText || "Request failed";
    try {
      const j = await res.json();
      if (typeof j.detail === "string") msg = j.detail;
      else if (Array.isArray(j.detail)) msg = j.detail.map(d => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
    } catch (e) { /* not JSON */ }
    throw new Error(msg);
  }
  return res.json();
}

/* ------------------------------------------------------------------ state + helpers */
const state = { summary: null, model: null, options: null, result: null, calendar: null, polling: false };
const cur = () => $("#currency").value;
const money = v => `${cur()}${Math.round(v).toLocaleString()}`;
const sleep = ms => new Promise(r => setTimeout(r, ms));

function notify(msg, kind = "err") {
  const box = $("#banner");
  box.hidden = false;
  box.className = "banner " + kind;
  box.replaceChildren(h("div", { role: "status" }, msg));
  if (kind === "ok") setTimeout(() => { if (box.textContent === msg) box.hidden = true; }, 4000);
}
const clearNotice = () => { $("#banner").hidden = true; };

async function guarded(button, fn) {
  button.disabled = true;
  try { await fn(); } catch (e) { notify(e.message); } finally { button.disabled = false; }
}

function fmtCell(v) {
  if (v === null || v === undefined) return "–";
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString() : (Math.round(v * 100) / 100).toLocaleString();
  return String(v);
}
function tableFrom(rows, columns) {
  if (!rows || !rows.length) return h("p", { class: "muted" }, "No rows.");
  const keys = columns || Object.keys(rows[0]);
  return h("div", { class: "tablewrap" }, h("table", {},
    h("thead", {}, h("tr", {}, keys.map(k => h("th", { class: typeof rows[0][k] === "number" ? "num" : "" }, k.replace(/_/g, " "))))),
    h("tbody", {}, rows.map(r => h("tr", {}, keys.map(k => h("td", { class: typeof r[k] === "number" ? "num" : "" }, fmtCell(r[k]))))))));
}
const card = (title, ...kids) => h("div", { class: "card" }, title ? h("h3", {}, title) : null, ...kids);
const metrics = pairs => h("div", { class: "metrics" }, pairs.map(([l, v]) =>
  h("div", { class: "metric" }, h("div", { class: "v" }, v), h("div", { class: "l" }, l))));

/* ------------------------------------------------------------------ SVG charts */
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v)), m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}
const short = v => Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(v % 1000 ? 1 : 0)}k` : String(Math.round(v * 100) / 100);

function frame(w, hgt, pad, yMax, yFmt) {
  const svg = sv("svg", { class: "chart", viewBox: `0 0 ${w} ${hgt}`, role: "img" });
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (hgt - pad.t - pad.b) * (1 - i / 4);
    svg.append(sv("line", { class: "grid", x1: pad.l, x2: w - pad.r, y1: y, y2: y }),
               sv("text", { x: pad.l - 6, y: y + 4, "text-anchor": "end" }, yFmt(yMax * i / 4)));
  }
  svg.append(sv("line", { class: "axis", x1: pad.l, x2: w - pad.r, y1: hgt - pad.b, y2: hgt - pad.b }));
  return svg;
}

function barChart(labels, values, { fmt = short, hgt = 230, title = "" } = {}) {
  const w = 640, pad = { l: 48, r: 8, t: 10, b: 36 };
  const yMax = niceMax(Math.max(...values, 0)), svg = frame(w, hgt, pad, yMax, fmt);
  const slot = (w - pad.l - pad.r) / values.length, every = Math.ceil(values.length / 8);
  values.forEach((v, i) => {
    const bh = (hgt - pad.t - pad.b) * v / yMax;
    svg.append(sv("rect", { class: "bar", x: pad.l + slot * i + slot * 0.1, y: hgt - pad.b - bh,
                            width: slot * 0.8, height: Math.max(bh, 0) }, sv("title", {}, `${labels[i]}: ${fmt(v)}`)));
    if (i % every === 0) svg.append(sv("text", { x: pad.l + slot * (i + 0.5), y: hgt - pad.b + 16, "text-anchor": "middle" },
      String(labels[i]).slice(0, 14)));
  });
  if (title) svg.setAttribute("aria-label", title);
  return svg;
}

function lineChart(labels, ys, { fmt = short, hgt = 230 } = {}) {
  const w = 640, pad = { l: 48, r: 10, t: 10, b: 30 };
  const yMax = niceMax(Math.max(...ys, 0)), svg = frame(w, hgt, pad, yMax, fmt);
  const px = i => pad.l + (w - pad.l - pad.r) * (ys.length === 1 ? 0.5 : i / (ys.length - 1));
  const py = v => hgt - pad.b - (hgt - pad.t - pad.b) * v / yMax;
  svg.append(sv("path", { class: "line", d: ys.map((v, i) => `${i ? "L" : "M"}${px(i).toFixed(1)},${py(v).toFixed(1)}`).join("") }));
  const every = Math.max(1, Math.ceil(ys.length / 6));
  labels.forEach((l, i) => { if (i % every === 0) svg.append(sv("text", { x: px(i), y: hgt - pad.b + 16, "text-anchor": "middle" }, l)); });
  return svg;
}

function scatterChart(points, { diag = false, hgt = 300 } = {}) {
  const w = 640, pad = { l: 48, r: 10, t: 10, b: 30 };
  const maxV = niceMax(Math.max(...points.flat(), 1)), svg = frame(w, hgt, pad, maxV, short);
  const px = v => pad.l + (w - pad.l - pad.r) * v / maxV, py = v => hgt - pad.b - (hgt - pad.t - pad.b) * v / maxV;
  if (diag) svg.append(sv("line", { class: "diag", x1: px(0), y1: py(0), x2: px(maxV), y2: py(maxV) }));
  points.forEach(([x, y]) => svg.append(sv("circle", { class: "dot", cx: px(x).toFixed(1), cy: py(y).toFixed(1), r: 2.6 })));
  svg.append(sv("text", { x: w / 2, y: hgt - 4, "text-anchor": "middle" }, "actual price"));
  return svg;
}

function mapChart(points) {
  const w = 640, hgt = 360, pad = 12;
  const lat0 = points.reduce((a, p) => a + p[1], 0) / points.length, k = Math.cos(lat0 * Math.PI / 180);
  const xs = points.map(p => p[0] * k), ys = points.map(p => p[1]), prices = points.map(p => p[2]).sort((a, b) => a - b);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const scale = Math.min((w - 2 * pad) / ((x1 - x0) || 1), (hgt - 2 * pad) / ((y1 - y0) || 1));
  const svg = sv("svg", { class: "chart", viewBox: `0 0 ${w} ${hgt}`, role: "img", "aria-label": "Listing locations, coloured by price" });
  points.forEach((p, i) => {
    const t = prices.findIndex(v => v >= p[2]) / prices.length;
    svg.append(sv("circle", { cx: (pad + (xs[i] - x0) * scale).toFixed(1), cy: (hgt - pad - (ys[i] - y0) * scale).toFixed(1),
      r: 2.4, fill: `hsl(${Math.round(220 - 220 * t)},75%,55%)`, "fill-opacity": 0.7 }));
  });
  return svg;
}

function hbars(items, { signed = false } = {}) {
  const max = Math.max(...items.map(i => Math.abs(i.value)), 1e-9);
  return h("div", {}, items.map(it => {
    const fill = h("div", { class: "fill" + (signed ? (it.value >= 0 ? " pos" : " neg") : " pos") });
    const frac = Math.abs(it.value) / max * (signed ? 50 : 100);
    fill.style.width = `${frac}%`;
    fill.style.left = signed ? (it.value >= 0 ? "50%" : `${50 - frac}%`) : "0";
    return h("div", { class: "contrib" }, h("span", { title: it.label }, it.label),
      h("div", { class: "track" }, fill, signed ? h("div", { class: "mid" }) : null),
      h("span", { class: "num" }, it.text));
  }));
}

/* ------------------------------------------------------------------ renderers */
function renderData() {
  const out = $("#data-out"), d = state.summary;
  out.replaceChildren();
  if (!d || !d.loaded) return;
  const r = d.report;
  out.append(
    metrics([["Rows in file", r.rows_in.toLocaleString()], ["Usable listings", r.rows_out.toLocaleString()],
             ["Median price", money(r.median_price)], ["Price range kept", `${money(r.price_floor)} – ${money(r.price_ceiling)}`]]),
    h("p", { class: "muted" },
      `Removed ${r.dropped_bad_price_or_location.toLocaleString()} rows with a missing price or location and ` +
      `${r.dropped_price_outliers.toLocaleString()} extreme prices (outside the 1st–99th percentile).` +
      (r.sampled_to ? ` Randomly sampled down to ${r.sampled_to.toLocaleString()} listings to fit this server's memory.` : "")),
    d.source === "demo" ? h("div", { class: "card" }, "This is synthetic demo data. Upload real files from insideairbnb.com for real results.") : null,
    h("div", { class: "cols" }, card("Preview (first 30 rows)", tableFrom(d.preview)), card("Column coverage (% filled)", tableFrom(d.coverage))),
    h("p", { class: "muted" }, "Seasonality source: " + d.seasonality_source));
}

function renderExplore() {
  const out = $("#explore-out"), d = state.summary;
  out.replaceChildren();
  if (!d || !d.loaded) { out.append(h("p", { class: "muted" }, "Load data first.")); return; }
  const e = d.explore, bins = e.hist.edges.slice(0, -1).map(v => money(v));
  out.append(
    h("div", { class: "cols" },
      card("Nightly price distribution", barChart(bins, e.hist.counts, { fmt: v => Math.round(v).toLocaleString() })),
      card("Median price by room type", barChart(Object.keys(e.room), Object.values(e.room), { fmt: money }))),
    h("div", { class: "cols" },
      card("Median price by guest capacity", lineChart(e.capacity.x.map(String), e.capacity.y, { fmt: money })),
      card("Busiest neighbourhoods", tableFrom(e.hoods))),
    card("Where the listings are (colour = price, blue cheap → red expensive)", e.points.length ? mapChart(e.points) : null));
}

function renderTrain() {
  const out = $("#train-out"), m = state.model;
  out.replaceChildren();
  $("#btn-download").hidden = !(m && m.trained);
  if (!m || !m.trained) return;
  const t = m.test_metrics, s = m.split_sizes;
  out.append(
    h("h2", {}, `Champion: ${m.champion}`),
    metrics([["Test MAE", money(t.MAE)], ["Median error", `${t["Median % error"].toFixed(1)}%`], ["Test R²", t.R2.toFixed(2)],
             ["80% interval coverage", `${(m.coverage * 100).toFixed(0)}%`],
             ["Train / val / test", `${s.train.toLocaleString()} / ${s.validation.toLocaleString()} / ${s.test.toLocaleString()}`]]),
    card("Model leaderboard (validation set, ranked by MAE)", tableFrom(m.leaderboard)),
    h("div", { class: "cols" },
      card("Predicted vs actual (test set; dashed = perfect)", scatterChart(m.scatter, { diag: true })),
      card("Error by price tier", tableFrom(m.error_by_tier),
           h("p", { class: "muted" }, "Models usually under-predict luxury listings and over-predict budget ones; this shows by how much."))),
    card("What drives prices in this market (permutation importance)",
      hbars(m.importance.map(i => ({ label: i.feature, value: i.importance, text: i.importance.toFixed(3) }))),
      h("p", { class: "muted" }, "How much the error grows when that feature is shuffled on the test set.")));
}

function renderResult() {
  const out = $("#price-out"), r = state.result;
  out.replaceChildren();
  if (!r) return;
  const range = `${money(r.low)} – ${money(r.high)}`;
  out.append(
    h("div", { class: "hero" },
      h("div", { class: "metric" }, h("div", { class: "v" }, money(r.predicted)), h("div", { class: "l" }, "Suggested nightly price")),
      h("div", { class: "metric" }, h("div", { class: "v" }, range), h("div", { class: "l" }, "80% likely range")),
      h("div", { class: "metric" }, h("div", { class: "v" }, money(r.median_comparable_price)), h("div", { class: "l" }, "Median comparable listing")),
      r.verdict ? h("div", { class: "metric" }, h("div", { class: "v" }, r.verdict.label), h("div", { class: "l" }, "Your current price")) : null),
    r.verdict ? h("div", { class: "card" }, r.verdict.text) : null,
    h("div", { class: "cols" },
      card(`Nearest comparable listings (neighbourhood used: ${r.neighbourhood_used})`, tableFrom(r.comparables)),
      card("Why this price: your listing vs a typical one",
        hbars(r.explanation.map(x => ({ label: `${x.feature.replace(/_/g, " ")} = ${x.this_listing}`, value: x.effect,
                                         text: (x.effect >= 0 ? "+" : "−") + money(Math.abs(x.effect)) }))),
        h("p", { class: "muted" }, "Effect of swapping each feature for the typical value. Features interact, so effects are approximate and do not sum exactly."))),
    calendarCard());
  drawCalendar();
}

/* ---- dynamic price calendar */
const calCfg = { days: 60, demand: 1, lmDays: 3, lmDisc: 10, floor: 0, ceiling: 0, start: new Date().toISOString().slice(0, 10) };
let calTimer = null;

function slider(label, key, min, max, step, fmt) {
  const out = h("output", {}, fmt(calCfg[key]));
  const input = h("input", { type: "range", min, max, step, value: calCfg[key] });
  input.addEventListener("input", () => { calCfg[key] = +input.value; out.textContent = fmt(calCfg[key]); queueCalendar(); });
  return h("label", { class: "slider" }, h("span", {}, label, " · ", out), input);
}
function numberBox(label, key) {
  const input = h("input", { type: "number", min: 0, step: 5, value: calCfg[key] });
  input.addEventListener("input", () => { calCfg[key] = +input.value || 0; queueCalendar(); });
  return h("label", {}, label, input);
}
function calendarCard() {
  const date = h("input", { type: "date", value: calCfg.start });
  date.addEventListener("input", () => { calCfg.start = date.value; queueCalendar(); });
  return h("div", { class: "card" }, h("h3", {}, "Dynamic price calendar"),
    h("p", { class: "muted", id: "cal-source" }),
    h("div", { class: "grid" },
      h("label", {}, "Start date", date),
      slider("Days", "days", 14, 120, 1, v => String(v)),
      slider("Demand adjustment", "demand", 0.7, 1.5, 0.05, v => `×${v.toFixed(2)}`),
      slider("Last-minute window (days)", "lmDays", 0, 14, 1, v => String(v)),
      slider("Last-minute discount", "lmDisc", 0, 40, 1, v => `${v}%`),
      numberBox("Floor price (0 = none)", "floor"), numberBox("Ceiling price (0 = none)", "ceiling")),
    h("div", { id: "cal-out" }));
}
function queueCalendar() { clearTimeout(calTimer); calTimer = setTimeout(loadCalendar, 250); }
async function loadCalendar() {
  if (!state.result) return;
  try {
    state.calendar = await api("/calendar", { method: "POST", body: {
      base_price: state.result.predicted, start: calCfg.start || null, days: calCfg.days, demand: calCfg.demand,
      last_minute_days: calCfg.lmDays, last_minute_discount: calCfg.lmDisc / 100,
      floor: calCfg.floor || null, ceiling: calCfg.ceiling || null } });
    drawCalendar();
  } catch (e) { notify(e.message); }
}
function drawCalendar() {
  const box = $("#cal-out"), c = state.calendar;
  if (!box) return;
  if (!c) { loadCalendar(); return; }
  $("#cal-source").textContent = "Seasonality: " + c.seasonality_source;
  const rows = c.rows, order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  const avg = order.map(d => { const v = rows.filter(r => r.weekday === d).map(r => r.suggested_price); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0; });
  const csv = "date,weekday,suggested_price\n" + rows.map(r => `${r.date},${r.weekday},${r.suggested_price}`).join("\n");
  const link = h("a", { class: "btn", href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })), download: "price_calendar.csv" }, "Download calendar (CSV)");
  box.replaceChildren(
    lineChart(rows.map(r => r.date.slice(5)), rows.map(r => r.suggested_price), { fmt: money }),
    h("div", { class: "cols" }, card("Average suggested price by weekday", barChart(order, avg, { fmt: money })),
      card("Day by day", tableFrom(rows, ["date", "weekday", "suggested_price"]))),
    link);
}

/* ------------------------------------------------------------------ actions */
function invalidateModel() { state.model = null; state.options = null; state.result = null; state.calendar = null; }

async function refreshData() {
  state.summary = await api("/data/summary");
  renderData(); renderExplore();
}
async function refreshModel() {
  state.model = await api("/model");
  renderTrain();
  await setupPrice();
}

$("#btn-demo").addEventListener("click", e => guarded(e.currentTarget, async () => {
  clearNotice(); await api("/data/demo", { method: "POST" });
  invalidateModel(); await refreshData(); await refreshModel(); notify("Demo data loaded. Next: train a model.", "ok");
}));

$("#btn-upload").addEventListener("click", e => guarded(e.currentTarget, async () => {
  clearNotice();
  const listings = $("#file-listings").files[0], calendar = $("#file-calendar").files[0];
  if (!listings) throw new Error("Choose a listings.csv or listings.csv.gz file first.");
  const form = new FormData();
  form.append("listings", listings);
  if (calendar) form.append("calendar", calendar);
  await api("/data/upload", { method: "POST", form });
  invalidateModel(); await refreshData(); await refreshModel(); notify("Files loaded and cleaned. Next: train a model.", "ok");
}));

async function pollTraining() {
  if (state.polling) return;
  state.polling = true;
  const bar = $("#progress-bar"), msg = $("#progress-msg"), btn = $("#btn-train");
  $("#progress").hidden = false; btn.disabled = true;
  try {
    for (;;) {
      const j = await api("/train/status");
      bar.style.width = `${Math.round(j.progress * 100)}%`;
      msg.textContent = j.message || "";
      if (j.state === "done") { invalidateModel(); await refreshModel(); msg.textContent = "Training finished."; break; }
      if (j.state === "error") { notify(j.error || "Training failed."); msg.textContent = ""; break; }
      if (j.state === "idle") break;
      await sleep(1000);
    }
  } catch (e) { notify(e.message); }
  finally { state.polling = false; btn.disabled = false; $("#progress").hidden = true; }
}
$("#btn-train").addEventListener("click", async () => {
  clearNotice();
  try {
    await api("/train", { method: "POST", body: { quick: $("#quick").checked, seed: Math.max(0, parseInt($("#seed").value, 10) || 0) } });
    pollTraining();
  } catch (e) { notify(e.message); }
});
$("#btn-download").addEventListener("click", async e => {
  e.preventDefault();
  try {
    const res = await fetch("/api/model/download", { headers: { "X-Session-Id": SID } });
    if (!res.ok) throw new Error("Could not download the model.");
    const url = URL.createObjectURL(await res.blob());
    h("a", { href: url, download: "pricelab_model.joblib" }).click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch (err) { notify(err.message); }
});

/* ---- price form */
async function setupPrice() {
  const gate = $("#price-gate"), wrap = $("#price-form-wrap");
  if (!state.model || !state.model.trained) { gate.hidden = false; wrap.hidden = true; renderResult(); return; }
  if (!state.options) {
    const o = state.options = await api("/options"), f = $("#price-form").elements;
    const fill = (name, values) => f[name].replaceChildren(...values.map(v => h("option", { value: v.value }, v.label)));
    fill("room_type", o.room_types.map(v => ({ value: v, label: v })));
    fill("property_type", o.property_types.map(v => ({ value: v, label: v })));
    fill("neighbourhood", [{ value: "auto", label: "Auto (nearest listing)" }, ...o.neighbourhoods.map(v => ({ value: v, label: v }))]);
    f.latitude.value = o.centre.latitude.toFixed(5); f.longitude.value = o.centre.longitude.toFixed(5);
    for (const k of ["accommodates", "bedrooms", "beds", "bathrooms"]) f[k].value = o.defaults[k];
    $("#amenities").replaceChildren(...o.amenities.map(a =>
      h("label", {}, h("input", { type: "checkbox", value: a, checked: ["Wifi", "Kitchen", "Heating"].includes(a) }), a)));
  }
  gate.hidden = true; wrap.hidden = false;
}

$("#btn-predict").addEventListener("click", e => guarded(e.currentTarget, async () => {
  clearNotice();
  const form = $("#price-form");
  if (!form.reportValidity()) return;
  const f = form.elements, num = n => Number(f[n].value);
  const body = {
    latitude: num("latitude"), longitude: num("longitude"), room_type: f.room_type.value, property_type: f.property_type.value,
    neighbourhood: f.neighbourhood.value, accommodates: Math.round(num("accommodates")), bedrooms: num("bedrooms"), beds: num("beds"),
    bathrooms: num("bathrooms"), minimum_nights: Math.round(num("minimum_nights")), number_of_reviews: Math.round(num("number_of_reviews")),
    review_scores_rating: num("review_scores_rating") || null, availability_365: Math.round(num("availability_365")),
    superhost: f.superhost.checked, current_price: num("current_price") || null,
    amenities: [...document.querySelectorAll("#amenities input:checked")].map(i => i.value),
  };
  state.result = await api("/predict", { method: "POST", body });
  state.calendar = null;
  renderResult();
}));

/* ---- tabs, currency, startup */
document.querySelectorAll(".tabs button").forEach(btn => btn.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".panel").forEach(p => { p.hidden = p.id !== "tab-" + btn.dataset.tab; });
}));
$("#currency").addEventListener("input", () => { renderData(); renderExplore(); renderTrain(); renderResult(); });

(async function start() {
  try {
    await refreshData();
    await refreshModel();
    const job = await api("/train/status");
    if (job.state === "running") { document.querySelector('[data-tab="train"]').click(); pollTraining(); }
  } catch (e) { notify(e.message); }
})();
