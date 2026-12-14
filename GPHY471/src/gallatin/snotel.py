"""NRCS AWDB (SNOTEL) client and tidy-data helpers.

Talks to the AWDB REST service directly (requests) rather than through a wrapper
package, so that `periodRef`, units and QC flags are explicit and recorded.

STATUS: the request parameters and the JSON layout parsed below follow the public AWDB
REST service as documented by NRCS and third-party clients, but were written without
live access to the service. scripts/00_access_test.py prints the real response layout
and fails loudly if anything differs. Fix `parse_data_response` first if it does.
"""
from __future__ import annotations

import json
import time
from typing import Iterable

import numpy as np
import pandas as pd
import requests

IN_TO_MM = 25.4

# element code -> (output column, unit family)
ELEMENT_COLUMNS = {
    "WTEQ": "swe_mm",     # snow water equivalent (pressure pillow)
    "PREC": "prec_mm",    # accumulated precipitation (water-year accumulation)
    "SNWD": "snwd_mm",    # snow depth
    "TAVG": "tavg_c",
    "TMAX": "tmax_c",
    "TMIN": "tmin_c",
    "TOBS": "tobs_c",
}


class AwdbError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- units
def to_metric(values: pd.Series, unit_code: str | None, element: str) -> pd.Series:
    """Convert AWDB stored units to mm (length) or degC (temperature). Never guess silently."""
    unit = (unit_code or "").strip()
    if element in ("WTEQ", "PREC", "SNWD"):
        if unit in ("in", "inch", "inches"):
            return values * IN_TO_MM
        if unit == "mm":
            return values.astype(float)
        raise AwdbError(f"Unexpected unit {unit_code!r} for {element}; refusing to guess")
    if element in ("TAVG", "TMAX", "TMIN", "TOBS"):
        if unit in ("degF", "F"):
            return (values - 32.0) * 5.0 / 9.0
        if unit in ("degC", "C"):
            return values.astype(float)
        raise AwdbError(f"Unexpected unit {unit_code!r} for {element}; refusing to guess")
    raise AwdbError(f"Unsupported element {element}")


# ----------------------------------------------------------------------------- HTTP
def _get(session: requests.Session, url: str, params: dict, timeout: float, retries: int):
    last = None
    for attempt in range(retries + 1):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise AwdbError(f"HTTP {r.status_code} from {url}")
            r.raise_for_status()
            return r
        except (requests.RequestException, AwdbError) as exc:  # retry transient failures only
            last = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                raise AwdbError(f"HTTP {status} (not retried): {url} {params}") from exc
            time.sleep(min(2**attempt, 30))
    raise AwdbError(f"Failed after {retries + 1} attempts: {url} {params}: {last}")


def fetch_station_metadata(cfg: dict, triplets: Iterable[str], session=None) -> pd.DataFrame:
    s = session or requests.Session()
    sn = cfg["snotel"]
    r = _get(
        s,
        f"{sn['api_base']}/stations",
        {"stationTriplets": ",".join(triplets), "activeOnly": "false"},
        sn["timeout_s"],
        sn["retries"],
    )
    rows = r.json()
    if not isinstance(rows, list) or not rows:
        raise AwdbError(f"Unexpected station metadata payload: {str(rows)[:200]}")
    return pd.DataFrame(rows)


def fetch_daily_payload(
    cfg: dict,
    triplet: str,
    begin: str,
    end: str,
    elements: list[str] | None = None,
    duration: str = "DAILY",
    period_ref: str | None = None,
    session=None,
) -> list:
    """Raw AWDB JSON for one station. Saved to disk untouched for provenance."""
    s = session or requests.Session()
    sn = cfg["snotel"]
    params = {
        "stationTriplets": triplet,
        "elements": ",".join(elements or sn["elements"]),
        "duration": duration,
        "beginDate": begin,
        "endDate": end,
        "periodRef": period_ref or sn["period_ref"],
        "returnFlags": "true",
    }
    r = _get(s, f"{sn['api_base']}/data", params, sn["timeout_s"], sn["retries"])
    payload = r.json()
    if not isinstance(payload, list):
        raise AwdbError(f"Unexpected data payload type {type(payload)}: {str(payload)[:200]}")
    return payload


# ----------------------------------------------------------------------------- parsing
def parse_data_response(payload: list) -> pd.DataFrame:
    """AWDB JSON -> long DataFrame [triplet, element, ordinal, height_depth, date, value, unit, qc_flag, qa_flag].

    Expected layout: [{stationTriplet, data:[{stationElement:{elementCode, ordinal,
    heightDepth, storedUnitCode, ...}, values:[{date, value, qcFlag?, qaFlag?}]}]}]
    """
    rows = []
    for st in payload:
        trip = st.get("stationTriplet")
        for blk in st.get("data", []) or []:
            el = blk.get("stationElement", {}) or {}
            code = el.get("elementCode")
            for v in blk.get("values", []) or []:
                rows.append(
                    {
                        "triplet": trip,
                        "element": code,
                        "ordinal": el.get("ordinal", 1),
                        "height_depth": el.get("heightDepth"),
                        "unit": el.get("storedUnitCode"),
                        "date": v.get("date"),
                        "value": v.get("value"),
                        "qc_flag": v.get("qcFlag"),
                        "qa_flag": v.get("qaFlag"),
                    }
                )
    df = pd.DataFrame(
        rows,
        columns=["triplet", "element", "ordinal", "height_depth", "unit", "date", "value", "qc_flag", "qa_flag"],
    )
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def long_to_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """One station's long frame -> daily wide frame in metric units (swe_mm, prec_mm, ...).

    If a station has several sensors for an element (different ordinal/heightDepth) the
    lowest ordinal is kept; duplicates are not averaged because they are different sensors.
    """
    if long_df.empty:
        return pd.DataFrame()
    cols = {}
    for element, g in long_df.groupby("element"):
        if element not in ELEMENT_COLUMNS:
            continue
        ordinals = sorted(g["ordinal"].dropna().unique())
        g = g[g["ordinal"] == ordinals[0]]
        g = g.drop_duplicates("date", keep="last").set_index("date").sort_index()
        unit = g["unit"].dropna().iloc[0] if g["unit"].notna().any() else None
        cols[ELEMENT_COLUMNS[element]] = to_metric(g["value"], unit, element)
    wide = pd.DataFrame(cols)
    wide.index.name = "date"
    return wide


def build_panel(wide_by_station: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-station wide frames into one (station_id, date) panel."""
    frames = []
    for sid, w in wide_by_station.items():
        if w.empty:
            continue
        w = w.copy()
        w["station_id"] = sid
        frames.append(w.reset_index())
    panel = pd.concat(frames, ignore_index=True).set_index(["station_id", "date"]).sort_index()
    return panel


def save_payload(payload: list, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def load_payload(path) -> list:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def reindex_daily(series: pd.Series) -> pd.Series:
    """Reindex to a gap-free daily calendar so differencing never spans a missing day."""
    if series.empty:
        return series
    return series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))


def check_period_ref(daily: pd.DataFrame, hourly: pd.DataFrame) -> dict:
    """Empirically determine which midnight reading the daily value dated D corresponds to.

    daily: long frame (element WTEQ, DAILY). hourly: long frame (element WTEQ, HOURLY,
    timestamps in station time = PST). Returns match rates for the two conventions:
      END   : daily[D] == hourly at (D+1) 00:00
      START : daily[D] == hourly at  D    00:00
    """
    d = daily[daily["element"] == "WTEQ"].set_index("date")["value"].dropna()
    h = hourly[hourly["element"] == "WTEQ"].set_index("date")["value"].dropna()
    res = {"n_compared": 0, "end_match": 0, "start_match": 0}
    for day, val in d.items():
        t_end = day + pd.Timedelta(days=1)
        ok_end = t_end in h.index
        ok_start = day in h.index
        if not (ok_end and ok_start):
            continue
        if np.isclose(h[t_end], h[day], atol=1e-6):
            continue  # SWE flat across this day: both conventions match, so it proves nothing
        res["n_compared"] += 1
        if ok_end and np.isclose(h[t_end], val, atol=1e-6):
            res["end_match"] += 1
        if ok_start and np.isclose(h[day], val, atol=1e-6):
            res["start_match"] += 1
    n = max(res["n_compared"], 1)
    res["end_rate"] = res["end_match"] / n
    res["start_rate"] = res["start_match"] / n
    if res["n_compared"] < 5:
        res["verdict"] = "UNDETERMINED (too few days where SWE changed; use a stormier window)"
    elif res["end_rate"] > 0.9 and res["start_rate"] < res["end_rate"]:
        res["verdict"] = "END"
    elif res["start_rate"] > 0.9 and res["end_rate"] < res["start_rate"]:
        res["verdict"] = "START"
    else:
        res["verdict"] = "UNDETERMINED"
    return res
