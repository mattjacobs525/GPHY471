"""Daymet V4 R1 daily weather at the SNOTEL pixels, and cross-checks against SNOTEL and the ERA5 storm types.

Why this exists (professor's comment, 4 Dec): ERA5 is coarse for mountain weather, and Daymet is a 1 km
station-based surface product. Daymet cannot replace ERA5 for classifying storms (it has no upper-air
fields), so it is used here for three small, honest checks:

  1. Do Daymet's temperature and precipitation at the 10 SNOTEL pixels agree with the SNOTEL record?
  2. Does Daymet reproduce the temperature/precipitation trends found from SNOTEL (SNOTEL temperature
     sensors are the weakest link of the warming result)?
  3. What does each ERA5 storm type look like at the surface (precipitation, temperature) in a product
     that is independent of ERA5?

LIMITS that must be stated wherever the results are used: Daymet's inputs include the SNOTEL stations
themselves (Thornton et al. 2021), so checks 1 and 2 are a consistency check, not an independent
validation; Daymet SWE is a crude model output and is deliberately NOT used; and the single-pixel service
only runs to the latest full calendar year, so winter 2025-26 is normally not covered.

Daymet details this code relies on: a 365-day calendar (31 December is dropped in leap years, so a leap-year
31 Dec is simply missing); day-of-year `yday`; units mm/day and deg C; the single-pixel REST API at
`daymet.ornl.gov/single-pixel/api/data` returns CSV with a few header lines before the `year,yday,...` row.
"""
from __future__ import annotations

import datetime as dt
import io
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import in_season, winter_label

BASE_URL = "https://daymet.ornl.gov/single-pixel/api/data"
SEASON_DAYS = 151                 # Nov 1 - Mar 31 in a non-leap spring


class DaymetError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- files
def raw_dir(cfg: dict) -> Path:
    d = Path(cfg["_root"]) / "data/raw/daymet"
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw_path(cfg: dict, station_id: int) -> Path:
    return raw_dir(cfg) / f"daymet_{int(station_id)}.csv"


# ----------------------------------------------------------------------------- parsing
def parse_csv(text: str) -> tuple[pd.DataFrame, dict]:
    """Daymet single-pixel CSV -> (daily table indexed by date, pixel metadata).

    Columns returned: prcp_mm, tmax_c, tmin_c, tavg_c (= (tmax+tmin)/2, the usual Daymet mean).
    Refuses to guess units.
    """
    lines = text.replace("\r", "").split("\n")
    hdr = next((i for i, ln in enumerate(lines) if re.match(r"\s*year\s*,\s*yday", ln, re.I)), None)
    if hdr is None:
        raise DaymetError("no 'year,yday,...' header row found in the Daymet response; first lines: "
                          + " | ".join(lines[:4])[:300])
    meta: dict = {"pixel_elev_m": np.nan, "pixel_lat": np.nan, "pixel_lon": np.nan}
    for ln in lines[:hdr]:
        m = re.search(r"Elevation:\s*(-?[\d.]+)\s*meters", ln, re.I)
        if m:
            meta["pixel_elev_m"] = float(m.group(1))
        m = re.search(r"Latitude:\s*(-?[\d.]+)\s+Longitude:\s*(-?[\d.]+)", ln, re.I)
        if m:
            meta["pixel_lat"], meta["pixel_lon"] = float(m.group(1)), float(m.group(2))
    raw = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), skipinitialspace=True)
    cols = {}
    for c in raw.columns:
        base = c.split("(")[0].strip().lower()
        unit = c[c.find("(") + 1:c.find(")")].strip().lower() if "(" in c else ""
        cols[base] = (c, unit)
    need = {"prcp": ("mm/day",), "tmax": ("deg c", "degc", "°c"), "tmin": ("deg c", "degc", "°c")}
    for var, units in need.items():
        if var not in cols:
            raise DaymetError(f"column {var!r} missing; got {list(raw.columns)}")
        if cols[var][1] not in units:
            raise DaymetError(f"unexpected unit {cols[var][1]!r} for {var}; refusing to guess")
    year = raw[cols.get("year", ("year", ""))[0]].astype(int)
    yday = raw[cols["yday"][0]].astype(int)
    date = pd.to_datetime(year.astype(str) + "-01-01") + pd.to_timedelta(yday - 1, unit="D")
    out = pd.DataFrame({
        "prcp_mm": raw[cols["prcp"][0]].astype(float).values,
        "tmax_c": raw[cols["tmax"][0]].astype(float).values,
        "tmin_c": raw[cols["tmin"][0]].astype(float).values,
    }, index=pd.DatetimeIndex(date, name="date"))
    out["tavg_c"] = (out["tmax_c"] + out["tmin_c"]) / 2.0
    out = out[~out.index.duplicated()].sort_index()
    if (out[["tmax_c", "tmin_c"]].abs() > 60).any().any() or (out["prcp_mm"] < 0).any():
        raise DaymetError("values outside physical range in the Daymet response")
    return out, meta


# ----------------------------------------------------------------------------- download
def _get(session, params: dict, timeout: float, retries: int, sleep=time.sleep) -> tuple[int, str]:
    """GET with retries on network errors, HTTP 429 and 5xx. Other statuses are returned to the caller."""
    last = "no response"
    for attempt in range(retries):
        try:
            r = session.get(BASE_URL, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as e:
            last = f"{type(e).__name__}: {e}"
        else:
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
            else:
                return r.status_code, r.text
        sleep(5 * 2 ** attempt)
    raise DaymetError(f"Daymet did not answer after {retries} tries ({last})")


def fetch_pixel(session, lat: float, lon: float, first_year: int, last_year: int, vars_=("tmax", "tmin", "prcp"),
                timeout: float = 120, retries: int = 4, sleep=time.sleep) -> tuple[str, int]:
    """Download one pixel. If the newest year is not published yet, step back one year at a time (up to 3).
    Returns (csv text, last year actually requested)."""
    last_err = ""
    for yr in range(last_year, last_year - 4, -1):
        params = {"lat": f"{lat:.4f}", "lon": f"{lon:.4f}", "vars": ",".join(vars_),
                  "years": ",".join(str(y) for y in range(first_year, yr + 1))}
        status, text = _get(session, params, timeout, retries, sleep)
        if status == 200:
            try:
                df, _ = parse_csv(text)
            except DaymetError as e:
                last_err = f"HTTP 200 but unreadable: {e}"
                continue
            if len(df):
                return text, yr
            last_err = "HTTP 200 but no rows"
            continue
        if status in (401, 403):
            raise DaymetError(f"HTTP {status} from Daymet: the service wants a sign-in. Send me this message.")
        last_err = f"HTTP {status}: {text[:200].strip()}"
    raise DaymetError(f"Daymet refused the request for every end year tried ({last_err})")


def download_all(cfg: dict, force: bool = False, session=None, log=print, sleep=time.sleep) -> dict:
    """Fetch the 10 SNOTEL pixels (one small request each). Skips files that are already on disk."""
    dm = cfg["daymet"]
    session = session or requests.Session()
    last = dm.get("last_year") or (dt.date.today().year - 1)
    got = {}
    for s in cfg["stations"]:
        path = raw_path(cfg, s["id"])
        if path.exists() and not force:
            log(f"  {s['name']}: already downloaded")
            got[s["id"]] = None
            continue
        text, yr = fetch_pixel(session, s["lat"], s["lon"], dm["first_year"], last, tuple(dm["vars"]),
                               timeout=dm.get("timeout_s", 120), retries=dm.get("retries", 4), sleep=sleep)
        path.write_text(text)
        got[s["id"]] = yr
        last = yr          # the newest year is the same for every pixel: do not retry the missing years again
        log(f"  {s['name']}: ok (years up to {yr})")
        sleep(1.0)         # be polite to a public service
    return got


# ----------------------------------------------------------------------------- loading
def load_pixels(cfg: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """-> ({'tavg_c'|'prcp_mm'|'tmax_c'|'tmin_c': date x station_id}, metadata by station)."""
    frames: dict[str, dict[int, pd.Series]] = {k: {} for k in ("tavg_c", "prcp_mm", "tmax_c", "tmin_c")}
    meta = {}
    for s in cfg["stations"]:
        p = raw_path(cfg, s["id"])
        if not p.exists():
            raise DaymetError(f"{p.name} is missing: run `python scripts/09_daymet_check.py` with internet first")
        df, m = parse_csv(p.read_text())
        for k in frames:
            frames[k][int(s["id"])] = df[k]
        m["station_elev_m"] = s["elev_ft"] * 0.3048
        meta[int(s["id"])] = m
    out = {k: pd.DataFrame(v).sort_index() for k, v in frames.items()}
    mt = pd.DataFrame(meta).T
    mt.index.name = "station_id"
    mt["elev_diff_m"] = mt["pixel_elev_m"] - mt["station_elev_m"]
    return out, mt


def region_mean(df: pd.DataFrame, min_n: int) -> pd.Series:
    """Mean over the pixels that have a value; undefined (NaN) with fewer than min_n pixels."""
    n = df.notna().sum(axis=1)
    return df.mean(axis=1).where(n >= min_n)


def winter_coverage(daily: pd.Series) -> pd.Series:
    """Share of each winter's 151 (or 152 in a leap spring) days that are present."""
    d = daily[in_season(daily.index)].dropna()
    return d.groupby(winter_label(d.index)).size() / SEASON_DAYS


# ----------------------------------------------------------------------------- check 1: agreement
def _monthly_anomaly(s: pd.Series) -> pd.Series:
    return s - s.groupby(s.index.month).transform("mean")


def agreement_by_station(daymet_tavg: pd.DataFrame, snotel_tavg: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Daily mean temperature, Daymet pixel vs SNOTEL sensor, November-March, per station.

    Daymet's mean is (Tmax+Tmin)/2; SNOTEL TAVG averages hourly readings, and a 1 km pixel has its own mean
    elevation, so a constant offset is expected; what matters is that the day-to-day variation agrees."""
    rows = {}
    for c in daymet_tavg.columns:
        if c not in snotel_tavg.columns:
            continue
        a = pd.concat([daymet_tavg[c], snotel_tavg[c]], axis=1, keys=["dm", "sn"]).dropna()
        a = a[in_season(a.index)]
        if len(a) < 100:
            continue
        diff = a["dm"] - a["sn"]
        rows[c] = {
            "n_days": len(a), "bias_c_daymet_minus_snotel": diff.mean(), "rmse_c": float(np.sqrt((diff ** 2).mean())),
            "r_daily": a["dm"].corr(a["sn"]),
            "r_anomaly": _monthly_anomaly(a["dm"]).corr(_monthly_anomaly(a["sn"])),
        }
    out = pd.DataFrame(rows).T
    out.index.name = "station_id"
    return out.join(meta[["pixel_elev_m", "station_elev_m", "elev_diff_m"]], how="left")


def gain_day_surface(prcp: pd.Series, tavg: pd.Series, gain: pd.Series, wet_mm: float) -> tuple[pd.DataFrame, dict]:
    """What does Daymet's regional weather look like on SNOTEL snow-gain days versus all other defined days?"""
    d = pd.DataFrame({"prcp": prcp, "tavg": tavg, "gain": gain}).dropna()
    d = d[in_season(d.index)]
    d["gain"] = d["gain"].astype(bool)
    d["wet"] = d["prcp"] >= wet_mm

    def row(x):
        return {"n_days": len(x), "mean_prcp_mm": x["prcp"].mean(), "pct_wet_days": 100 * x["wet"].mean(), "mean_tavg_c": x["tavg"].mean()}

    tab = pd.DataFrame({"snow-gain days": row(d[d["gain"]]), "other days": row(d[~d["gain"]])}).T
    recall = float((d["wet"] & d["gain"]).sum() / max(d["gain"].sum(), 1))
    precision = float((d["wet"] & d["gain"]).sum() / max(d["wet"].sum(), 1))
    return tab, {"wet_day_mm": wet_mm, "share_of_gain_days_that_are_wet": recall, "share_of_wet_days_that_are_gain_days": precision}


# ----------------------------------------------------------------------------- check 2: winter series
def winter_series(pix: dict[str, pd.DataFrame], core: list[int], all_ids: list[int], min_n: int, wet_mm: float,
                  min_coverage: float = 0.9) -> pd.DataFrame:
    """Per-winter Daymet series (indexed by winter). Winters with < min_coverage of days are left out.
    'core' = pixels of the stations that report in every winter (matches the SNOTEL core series); 'all10' = every pixel."""
    out = {}
    for tag, ids in (("core", core), ("all10", all_ids)):
        t = region_mean(pix["tavg_c"][[c for c in ids if c in pix["tavg_c"].columns]], min_n)
        p = region_mean(pix["prcp_mm"][[c for c in ids if c in pix["prcp_mm"].columns]], min_n)
        cov = winter_coverage(t)
        ok = cov[cov >= min_coverage].index
        s = in_season(t.index)
        wl = pd.Series(winter_label(t.index), index=t.index)
        ts, ps, w = t[s], p[s], wl[s]
        out[f"daymet_tavg_c_{tag}"] = ts.groupby(w).mean()
        out[f"daymet_prcp_mm_{tag}"] = ps.groupby(w).mean() * SEASON_DAYS            # per-day mean x 151: robust to a missing 31 Dec
        out[f"daymet_wet_days_{tag}"] = (ps >= wet_mm).where(ps.notna()).groupby(w).mean() * SEASON_DAYS
        if tag == "all10":
            both = pd.concat([ts, ps], axis=1, keys=["t", "p"]).dropna()
            wb = w.reindex(both.index)
            cold = (both["p"].where(both["t"] <= 0.0, 0.0)).groupby(wb).mean() * SEASON_DAYS
            tot = both["p"].groupby(wb).mean() * SEASON_DAYS
            out["daymet_prcp_on_cold_days_mm_all10"] = cold
            out["daymet_pct_prcp_on_days_above_0c_all10"] = 100 * (1 - cold / tot.replace(0, np.nan))
        for k in [k for k in out if k.endswith(f"_{tag}")]:
            out[k] = out[k].reindex(ok)
    df = pd.DataFrame(out)
    df.index.name = "winter"
    return df


# ----------------------------------------------------------------------------- check 3: storm types at the surface
def type_signature(df: pd.DataFrame, wet_mm: float, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Daymet surface weather by ERA5 storm type. `df` needs columns type, winter, prcp_mm, tavg_c (daily, regional).
    95% intervals come from resampling whole winters (same scheme as the SNOTEL storm-type table)."""
    d = df.dropna(subset=["type", "prcp_mm", "tavg_c"]).copy()
    d["type"] = d["type"].astype(int)
    d["wet"] = (d["prcp_mm"] >= wet_mm).astype(float)
    d["warm_p"] = d["prcp_mm"].where(d["tavg_c"] > 0.0, 0.0)
    types = sorted(d["type"].unique())
    wins = np.array(sorted(d["winter"].unique()))

    def arr(col, how):
        g = d.groupby(["winter", "type"])[col]
        t = g.size() if how == "size" else g.sum()
        return t.unstack(fill_value=0).reindex(index=wins, columns=types, fill_value=0).values.astype(float)

    N, W, P, PW = arr("prcp_mm", "size"), arr("wet", "sum"), arr("prcp_mm", "sum"), arr("warm_p", "sum")

    def stats(idx):
        n, w, p, pw = N[idx].sum(0), W[idx].sum(0), P[idx].sum(0), PW[idx].sum(0)
        return (p / np.maximum(n, 1), 100 * w / np.maximum(n, 1), 100 * p / p.sum() if p.sum() > 0 else np.full_like(p, np.nan),
                100 * pw / np.maximum(p, 1e-9))

    base = stats(np.arange(len(wins)))
    rng = np.random.default_rng(seed)
    boots = [stats(rng.integers(0, len(wins), len(wins))) for _ in range(n_boot)]
    lo = lambda i: np.nanpercentile([b[i] for b in boots], 2.5, axis=0)  # noqa: E731
    hi = lambda i: np.nanpercentile([b[i] for b in boots], 97.5, axis=0)  # noqa: E731
    out = pd.DataFrame({
        "n_days": N.sum(0).astype(int),
        "mean_prcp_mm_per_day": base[0], "mean_prcp_ci_lo": lo(0), "mean_prcp_ci_hi": hi(0),
        "pct_wet_days": base[1], "wet_ci_lo": lo(1), "wet_ci_hi": hi(1),
        "share_of_total_prcp_pct": base[2], "share_ci_lo": lo(2), "share_ci_hi": hi(2),
        "pct_prcp_on_days_above_0c": base[3],
    }, index=pd.Index(types, name="type"))
    out["mean_tavg_c"] = d.groupby("type")["tavg_c"].mean().reindex(types).values
    return out
