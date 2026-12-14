"""Step 2 (analysis): ERA5 daily composites -> anomalies -> standardized, area-weighted feature matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from . import era5
from .config import in_season, winter_bounds, winters


def season_keys() -> list[str]:
    """Month-day keys in season order (Nov 1 ... Mar 31), including Feb 29."""
    return list(pd.date_range("2003-11-01", "2004-03-31").strftime("%m-%d"))


def load_winter_composites(cfg: dict, winter: int, datasets: list) -> xr.Dataset | None:
    """SNOTEL-day composites for one winter, cut from whichever downloaded files cover it; None if none do."""
    start, end = winter_bounds(winter, cfg)
    t1 = end + pd.Timedelta(days=1, hours=6)
    parts = []
    for d in datasets:
        t = d.get_index("time")
        if len(t) == 0 or t[-1] < start or t[0] > t1:
            continue
        sub = d.sel(time=slice(start, t1))
        if sub.sizes["time"]:
            parts.append(sub)
    if not parts:
        return None
    ds = xr.concat(parts, dim="time").sortby("time") if len(parts) > 1 else parts[0]
    dup = ds.get_index("time").duplicated()
    if dup.any():
        ds = ds.isel(time=~dup)
    comp = era5.daily_composites(ds.load(), cfg).astype("float32")
    if comp.sizes["date"] == 0:
        return None                                        # e.g. only the 1-April file covers this winter so far
    dates = pd.DatetimeIndex(comp["date"].values)
    return comp.isel(date=np.where((dates >= start) & (dates <= end))[0])


def load_all_composites(cfg: dict, verbose: bool = True) -> tuple[xr.Dataset, dict]:
    """Daily composites for every winter with enough days. A winter needs at least
    analysis.min_winter_coverage of its days (default 90%) to be used; others are listed and skipped."""
    min_cov = cfg["analysis"].get("min_winter_coverage", 0.9)
    datasets = era5.open_each(cfg)
    parts, report = [], {"available": [], "missing": [], "too_incomplete": {}}
    for w in winters(cfg):
        c = load_winter_composites(cfg, w, datasets)
        if c is None or c.sizes["date"] == 0:
            report["missing"].append(w)
            continue
        start, end = winter_bounds(w, cfg)
        n_exp = (end - start).days + 1
        if c.sizes["date"] < min_cov * n_exp:
            report["too_incomplete"][w] = f"{c.sizes['date']}/{n_exp} days"
            if verbose:
                print(f"  winter {w - 1}-{w}: only {c.sizes['date']}/{n_exp} days: SKIPPED", flush=True)
            continue
        parts.append(c)
        report["available"].append(w)
        if verbose:
            print(f"  winter {w - 1}-{w}: {c.sizes['date']}/{n_exp} days", flush=True)
    if not parts:
        raise SystemExit("No complete ERA5 winters found in data/raw/era5. Run scripts/03_download_era5.py first "
                         "(check progress with --status).")
    return xr.concat(parts, dim="date"), report


def build_anomalies(daily: xr.Dataset, cfg: dict) -> xr.Dataset:
    """Subtract a smoothed day-of-season climatology (computed from the winters present)."""
    win = cfg["analysis"]["clim_window_days"]
    dates = pd.DatetimeIndex(daily["date"].values)
    daily = daily.isel(date=np.where(in_season(dates))[0])
    keys = pd.DatetimeIndex(daily["date"].values).strftime("%m-%d")
    daily = daily.assign_coords(key=("date", np.asarray(keys)))
    clim = daily.groupby("key").mean("date")
    order = [k for k in season_keys() if k in set(clim["key"].values)]
    clim = clim.sel(key=order).rolling(key=win, center=True, min_periods=1).mean()
    anom = (daily.groupby("key") - clim).drop_vars("key").sortby("date")
    return anom.astype("float32")


def feature_matrix(anom: xr.Dataset, cfg: dict) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """(days x features) matrix. Every variable-level field is divided by its own overall SD
    (so each carries equal weight) and multiplied by sqrt(cos(lat)) (so each grid cell counts
    by its area). Returns X, per-column metadata, and the SD used for each field."""
    e = cfg["era5"]
    lat = anom["latitude"].values
    w = np.sqrt(np.cos(np.deg2rad(lat)))[:, None].astype("float32")
    cols, meta_rows, scales = [], [], {}
    for var in e["variables"]:
        for lev in e["levels_hpa"]:
            a = anom[var].sel(level=lev).transpose("date", "latitude", "longitude")
            sd = float(a.std())
            scales[f"{var}@{lev}"] = sd
            block = (a.values / np.float32(sd) * w[None, :, :]).reshape(a.sizes["date"], -1).astype("float32")
            cols.append(block)
            la, lo = np.meshgrid(lat, a["longitude"].values, indexing="ij")
            meta_rows.append(pd.DataFrame({"var": var, "level": lev, "lat": la.ravel(), "lon": lo.ravel()}))
    X = np.concatenate(cols, axis=1)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite values in ERA5 feature matrix")
    return X, pd.concat(meta_rows, ignore_index=True), scales
