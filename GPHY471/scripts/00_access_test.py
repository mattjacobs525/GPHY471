#!/usr/bin/env python
"""Timeline step 1 (Nov 10-15): prove SNOTEL and ERA5 access on ONE winter, end to end.

Run on a machine with normal internet access:

    python scripts/00_access_test.py                  # SNOTEL + ARCO probe + CDS (one month)
    python scripts/00_access_test.py --cds-scope winter
    python scripts/00_access_test.py --skip-cds       # before your CDS account is set up

Writes reports/access_test_<winter>.json and prints PASS / WARN / FAIL / SKIP per check.
Exit code is non-zero if any check FAILs. Nothing here is downloaded for analysis; the
purpose is to verify access, units, timing conventions and data shapes before the
full downloads (scripts/01 and 03).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import era5, snotel, snowdays  # noqa: E402
from gallatin.config import load_config, stations_active_for_winter, station_table, winter_bounds  # noqa: E402

RESULTS: list[dict] = []


def record(name: str, status: str, detail: str = "", data: dict | None = None):
    RESULTS.append({"check": name, "status": status, "detail": detail, "data": data or {}})
    print(f"[{status:4s}] {name}" + (f" -- {detail}" if detail else ""))


def guarded(name):
    def deco(fn):
        def wrapper(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as exc:  # report, keep going
                record(name, "FAIL", f"{type(exc).__name__}: {exc}", {"traceback": traceback.format_exc()})
                return None

        return wrapper

    return deco


# ----------------------------------------------------------------------------- SNOTEL
@guarded("snotel.metadata")
def check_metadata(cfg):
    st = station_table(cfg)
    meta = snotel.fetch_station_metadata(cfg, st["triplet"])
    got = set(meta["stationTriplet"]) if "stationTriplet" in meta else set()
    missing = sorted(set(st["triplet"]) - got)
    if missing:
        record("snotel.metadata", "FAIL", f"triplets not returned: {missing}", {"columns": list(meta.columns)})
        return
    warn = []
    if "beginDate" in meta:
        for _, r in st.iterrows():
            m = meta[meta["stationTriplet"] == r["triplet"]].iloc[0]
            b = pd.Timestamp(m["beginDate"]).to_period("M")
            if b != r["start"].to_period("M"):
                warn.append(f"{r['name']}: config {r['start']:%Y-%m} vs AWDB {b}")
    record("snotel.metadata", "WARN" if warn else "PASS",
           "; ".join(warn) or f"{len(got)} stations resolved; start dates match config",
           {"columns": list(meta.columns)})


@guarded("snotel.one_winter")
def check_one_winter(cfg, winter):
    start, end = winter_bounds(winter, cfg)
    begin = (start - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end_s = end.strftime("%Y-%m-%d")
    ids = stations_active_for_winter(winter, cfg)
    st = station_table(cfg).set_index("id")
    wides, layouts = {}, {}
    for sid in ids:
        payload = snotel.fetch_daily_payload(cfg, st.loc[sid, "triplet"], begin, end_s)
        if sid == ids[0]:
            layouts["first_payload_keys"] = {k: (list(v.keys()) if isinstance(v, dict) else type(v).__name__)
                                              for k, v in payload[0].items()}
            if payload[0].get("data"):
                layouts["first_values_sample"] = payload[0]["data"][0].get("values", [])[:2]
                layouts["first_stationElement"] = payload[0]["data"][0].get("stationElement")
        wides[sid] = snotel.long_to_wide(snotel.parse_data_response(payload))
    panel = snotel.build_panel(wides)
    n_days = (end - start).days + 1
    rows, problems = [], []
    for sid in ids:
        w = panel.xs(sid, level="station_id").loc[start:end]
        n_swe = int(w["swe_mm"].notna().sum()) if "swe_mm" in w else 0
        rows.append({"station": st.loc[sid, "name"], "n_days": n_days, "swe_days": n_swe,
                     "swe_max_mm": round(float(w["swe_mm"].max()), 1) if n_swe else None,
                     "has_prec": "prec_mm" in w and w["prec_mm"].notna().any(),
                     "has_tavg": "tavg_c" in w and w["tavg_c"].notna().any()})
        if n_swe < 0.9 * n_days:
            problems.append(f"{st.loc[sid, 'name']}: only {n_swe}/{n_days} SWE days")
    clean, qc_rep = snowdays.qc_panel(panel, cfg)
    dswe = snowdays.daily_swe_change(clean)
    gain = snowdays.regional_snow_gain(dswe.loc[start:end], cfg)
    summary = {"stations": rows, "qc": qc_rep.to_dict("index"),
               "n_snow_gain_days_6mm": int(gain["snow_gain_day"].fillna(False).sum()),
               "n_undefined_days": int(gain["snow_gain_day"].isna().sum()), "layouts": layouts}
    record("snotel.one_winter", "WARN" if problems else "PASS",
           "; ".join(problems) or f"{len(ids)} stations, {summary['n_snow_gain_days_6mm']} snow-gain days at 6 mm",
           summary)
    return panel, dswe, gain


@guarded("snotel.period_ref")
def check_period_ref(cfg, panel, dswe, winter):
    """Does the daily value dated D equal the 00:00 PST reading at the END of day D?"""
    start, end = winter_bounds(winter, cfg)
    d = dswe.loc[start:end]
    # use the 21-day window (and station) with the most days on which SWE actually changed: the check
    # can only learn from days where SWE differs between the two midnight readings
    changed = (d.fillna(0).abs() > 0).astype(int).rolling(21, min_periods=21).sum()
    sid = int(changed.max().idxmax())
    last = changed[sid].idxmax()
    day = last - pd.Timedelta(days=10)
    trip = station_table(cfg).set_index("id").loc[sid, "triplet"]
    b = (last - pd.Timedelta(days=21)).strftime("%Y-%m-%d")
    e = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    hourly = snotel.parse_data_response(snotel.fetch_daily_payload(cfg, trip, b, e, ["WTEQ"], duration="HOURLY"))
    out = {}
    for ref in ("END", "START"):
        daily = snotel.parse_data_response(
            snotel.fetch_daily_payload(cfg, trip, b, e, ["WTEQ"], period_ref=ref))
        out[ref] = snotel.check_period_ref(daily, hourly)
    ok = out["END"]["verdict"] == "END" and out["START"]["verdict"] == "START"
    record("snotel.period_ref", "PASS" if ok else "WARN",
           f"station {sid}, {b} to {e}: periodRef=END -> {out['END']['verdict']}, "
           f"periodRef=START -> {out['START']['verdict']}. "
           + ("Alignment convention in config is confirmed." if ok else
              "NOT confirmed: inspect `data` before trusting the SNOTEL/ERA5 day alignment."), out)


# ----------------------------------------------------------------------------- ERA5
@guarded("era5.arco_probe")
def check_arco(cfg, winter):
    ds = era5.open_arco(cfg)
    e = cfg["era5"]
    need = set(e["variables"])
    have = set(ds.data_vars)
    levels = [int(x) for x in ds["level"].values]
    stop = ds.attrs.get("valid_time_stop")
    start, end = winter_bounds(winter, cfg)
    t = pd.date_range(start, periods=4, freq="6h")
    val = era5.arco_point(ds, t, "geopotential", 500, e["probe_point"]["lat"], e["probe_point"]["lon"])
    z500_m = (val / 9.80665).round(0).tolist()
    problems = []
    if not need <= have:
        problems.append(f"missing variables {sorted(need - have)}")
    if not set(e["levels_hpa"]) <= set(levels):
        problems.append("missing pressure levels")
    if stop and pd.Timestamp(stop) < end + pd.Timedelta(days=2):
        problems.append(f"store ends {stop}, before winter end {end:%Y-%m-%d}")
    if not all(4300 < z < 6100 for z in z500_m):
        problems.append(f"Z500 over {e['probe_point']['name']} implausible: {z500_m} m")
    record("era5.arco_probe", "FAIL" if problems else "PASS",
           "; ".join(problems) or f"opened store; valid_time_stop={stop}; Z500 at {e['probe_point']['name']} "
           f"on {t[0]:%Y-%m-%d}: {z500_m} m",
           {"dims": {k: int(v) for k, v in ds.sizes.items()}, "attrs_valid_time": [ds.attrs.get("valid_time_start"), stop]})
    return val


@guarded("era5.cds")
def check_cds(cfg, winter, scope, arco_val):
    has_key = (Path.home() / ".cdsapirc").exists() or os.environ.get("CDSAPI_KEY")
    if not has_key:
        record("era5.cds", "SKIP",
               "no ~/.cdsapirc. Create a free CDS account, accept the ERA5 licence on the dataset page, "
               "and save your key as described in README.md, then re-run.")
        return
    start, _ = winter_bounds(winter, cfg)
    reqs = era5.winter_requests(winter, cfg)
    if scope == "month":
        reqs = [r for r in reqs if (r["year"], r["month"]) == (start.year + 1, 1) and len(r["days"]) > 1]
    paths = [era5.download_request(cfg, r) for r in reqs]
    ds = era5.open_files(paths)
    info = {}
    if scope == "winter":
        info = era5.validate_subset(ds, cfg, winter)
        shape_ok = info["ok_shape"]
    else:
        e = cfg["era5"]
        info = {"n_times": int(ds.sizes["time"]), "n_lat": int(ds.sizes["latitude"]),
                "n_lon": int(ds.sizes["longitude"]), "variables": sorted(ds.data_vars)}
        shape_ok = info["n_times"] == 31 * len(e["hours_utc"])
    ranges = {"geopotential@500": (4.2e4, 6.2e4), "temperature@500": (205, 275), "temperature@850": (235, 300),
              "specific_humidity@850": (0, 0.02)}
    bad = []
    for key, (lo, hi) in ranges.items():
        var, lev = key.split("@")
        x = ds[var].sel(level=int(lev))
        if not (float(x.min()) >= lo and float(x.max()) <= hi):
            bad.append(f"{key} range {float(x.min()):.3g}..{float(x.max()):.3g}")
    comp = era5.daily_composites(ds, cfg)
    cross = None
    if arco_val is not None:
        e = cfg["era5"]["probe_point"]
        t0 = arco_val.index[0]
        if t0 in ds["time"].values:
            cds_v = float(ds["geopotential"].sel(level=500, time=t0).interp(latitude=e["lat"], longitude=e["lon"]))
            cross = {"cds_minus_arco_m2s2": round(cds_v - float(arco_val.iloc[0]), 1)}
            if abs(cross["cds_minus_arco_m2s2"]) > 500:
                bad.append(f"CDS vs ARCO Z500 differ by {cross['cds_minus_arco_m2s2']} m2/s2")
    ok = shape_ok and not bad
    record("era5.cds", "PASS" if ok else "FAIL",
           (f"{len(paths)} file(s), {info['n_times']} snapshots, {info['n_lat']}x{info['n_lon']} grid, "
            f"{comp.sizes['date']} complete SNOTEL-days" if ok else f"shape_ok={shape_ok}; {bad}"),
           {"info": info, "cross_check": cross, "files": [str(p) for p in paths]})


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--winter", type=int, default=None, help="winter ending year (default: config test_winter)")
    ap.add_argument("--skip-snotel", action="store_true")
    ap.add_argument("--skip-arco", action="store_true")
    ap.add_argument("--skip-cds", action="store_true")
    ap.add_argument("--cds-scope", choices=["month", "winter"], default="month")
    a = ap.parse_args()
    cfg = load_config()
    winter = a.winter or cfg["test_winter"]
    print(f"Access test, winter {winter - 1}-{winter}\n")

    if not a.skip_snotel:
        check_metadata(cfg)
        res = check_one_winter(cfg, winter)
        if res:
            check_period_ref(cfg, *res[:2], winter)
    arco_val = None if a.skip_arco else check_arco(cfg, winter)
    if not a.skip_cds:
        check_cds(cfg, winter, a.cds_scope, arco_val)

    out = Path(cfg["_root"]) / "reports" / f"access_test_{winter}.json"
    out.write_text(json.dumps(RESULTS, indent=2, default=str))
    print(f"\nReport: {out}")
    sys.exit(1 if any(r["status"] == "FAIL" for r in RESULTS) else 0)


if __name__ == "__main__":
    main()
