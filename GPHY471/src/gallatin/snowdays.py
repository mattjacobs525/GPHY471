"""QC, sensor-noise measurement and snow-gain-day definition (proposal methods step 1).

Input is the (station_id, date) metric panel from snotel.build_panel with columns
swe_mm, prec_mm, snwd_mm, tavg_c, tmax_c, tmin_c.

Rules that matter and are easy to get wrong:
  * SWE is NEVER interpolated. A missing day makes the adjacent dSWE values NaN, so a
    two-day change can never be mistaken for a one-day change.
  * Temperature gaps of 1-2 days (and only those) are linearly interpolated.
  * "Region day" statistics use the stations that REPORTED that day. Three of the ten
    stations begin after Nov 1990, so the denominator changes through the record.
  * dSWE is rounded to 0.01 mm before thresholding so that a gain of exactly one sensor
    quantum compares cleanly with a threshold of that size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import IN_TO_MM, in_season, in_to_mm, winter_label
from .snotel import reindex_daily


# ----------------------------------------------------------------------------- QC
def interpolate_short_gaps(s: pd.Series, max_gap: int) -> pd.Series:
    """Linear-interpolate NaN runs of length <= max_gap that have valid values on both sides."""
    s = reindex_daily(s)
    isna = s.isna()
    if not isna.any():
        return s
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    fillable = isna & (run_len <= max_gap)
    interp = s.interpolate(method="time", limit_area="inside")
    out = s.copy()
    out[fillable] = interp[fillable]
    return out


def qc_station(w: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """QC one station's daily frame. Returns cleaned frame and counts of what was removed."""
    q = cfg["qc"]
    w = w.copy()
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D"))
    rep = {}

    swe = w["swe_mm"]
    bad = (swe < 0) | (swe > q["swe_max_mm"])
    rep["swe_out_of_range"] = int(bad.sum())
    swe = swe.mask(bad)

    # one-day spikes/dips that reverse the next day (sensor glitch, not weather)
    d = swe.diff()
    d_next = d.shift(-1)
    up = (d >= q["swe_spike_mm"]) & (d_next <= -q["spike_reversal_frac"] * d)
    dn = (d <= -q["swe_spike_mm"]) & (d_next >= -q["spike_reversal_frac"] * d)
    spike = up | dn
    rep["swe_spikes"] = int(spike.sum())
    swe = swe.mask(spike)
    w["swe_mm"] = swe

    for col in ("snwd_mm",):
        if col in w:
            w[col] = w[col].mask(w[col] < 0)

    lo, hi = q["temp_range_c"]
    rep["temp_out_of_range"] = 0
    for col in ("tavg_c", "tmax_c", "tmin_c", "tobs_c"):
        if col in w:
            b = (w[col] < lo) | (w[col] > hi)
            rep["temp_out_of_range"] += int(b.sum())
            w[col] = w[col].mask(b)
            before = w[col].isna().sum()
            w[col] = interpolate_short_gaps(w[col], q["temp_max_gap_days"])
            rep[f"{col}_interpolated"] = int(before - w[col].isna().sum())
    w.index.name = "date"
    return w, rep


def qc_panel(panel: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, reports = [], []
    for sid, w in panel.groupby(level="station_id"):
        w = w.droplevel("station_id")
        clean, rep = qc_station(w, cfg)
        clean["station_id"] = sid
        frames.append(clean.reset_index())
        reports.append({"station_id": sid, **rep})
    out = pd.concat(frames, ignore_index=True).set_index(["station_id", "date"]).sort_index()
    return out, pd.DataFrame(reports).set_index("station_id")


# ----------------------------------------------------------------------------- dSWE
def daily_swe_change(panel: pd.DataFrame) -> pd.DataFrame:
    """Wide (date x station) day-over-day SWE change in mm, NaN across any missing day.

    Because values are dated by the END convention, dSWE dated D is the accumulation over
    PST day D (08:00 UTC D -> 08:00 UTC D+1).
    """
    out = {}
    for sid, w in panel.groupby(level="station_id"):
        swe = reindex_daily(w.droplevel("station_id")["swe_mm"])
        out[sid] = swe.diff().round(2)
    d = pd.DataFrame(out)
    d.index.name = "date"
    return d


# ----------------------------------------------------------------------------- noise
def quantization_step_mm(swe: pd.Series) -> float:
    """Smallest non-zero |change| seen in a SWE series: the sensor/recording quantum."""
    d = swe.diff().abs().round(3)
    d = d[d > 0]
    if d.empty:
        return float("nan")
    # use a low quantile rather than the min so one glitch cannot define the quantum
    return float(d.quantile(0.02))


def dry_day_mask(panel_station: pd.DataFrame, cfg: dict) -> pd.Series:
    n = cfg["noise"]
    p = reindex_daily(panel_station["prec_mm"])
    swe = reindex_daily(panel_station["swe_mm"])
    tavg = reindex_daily(panel_station["tavg_c"])
    dp = p.diff()  # PREC is a running accumulation; negative increments are sensor resets -> excluded
    dry_today = (dp >= 0) & (dp <= n["max_prec_increment_mm"])
    dry = dry_today & (dry_today.shift(1, fill_value=False) if n["require_prior_day_dry"] else True)
    snowpack = (swe > 0) & (swe.shift(1) > 0)
    cold = tavg <= n["max_tavg_c"]
    return (dry & snowpack & cold).fillna(False)


def estimate_noise(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-station distribution of dSWE on dry, cold, snow-covered Nov-Mar days.

    On such days the true SWE change is ~0 (or slightly negative from sublimation, wind and
    settling), so positive values estimate false-gain noise. The positive tail is only an UPPER
    bound, because the precipitation gauge undercatches snow, so some "dry" days really had snow.
    The negative tail cannot contain real snowfall, so the same quantile of -dSWE (mirror
    estimate) is the better measure of sensor noise.
    """
    q = cfg["noise"]["quantile"]
    rows = []
    for sid, w in panel.groupby(level="station_id"):
        w = w.droplevel("station_id")
        d = reindex_daily(w["swe_mm"]).diff().round(2)
        mask = dry_day_mask(w, cfg) & in_season(d.index)
        x = d[mask].dropna()
        pos = x[x > 0]
        neg = -x[x < 0]
        med = x.median() if len(x) else np.nan
        mad_sigma = 1.4826 * (x - med).abs().median() if len(x) else np.nan
        rows.append(
            {
                "station_id": sid,
                "n_dry_days": int(len(x)),
                "n_positive": int(len(pos)),
                "std_mm": float(x.std()) if len(x) > 1 else np.nan,
                "mad_sigma_mm": float(mad_sigma),
                f"q{int(q * 100)}_positive_mm": float(pos.quantile(q)) if len(pos) else np.nan,
                f"q{int(q * 100)}_negative_mm": float(neg.quantile(q)) if len(neg) else np.nan,
                "max_positive_mm": float(pos.max()) if len(pos) else np.nan,
                "quantum_mm": quantization_step_mm(reindex_daily(w["swe_mm"])),
            }
        )
    return pd.DataFrame(rows).set_index("station_id")


def noise_floor_mm(noise: pd.DataFrame, cfg: dict) -> dict:
    """Noise-based lower bound for the snow-gain threshold.

    floor = max(sensor quantum, pooled mirror estimate), where the mirror estimate is the median across
    stations of the noise quantile of -dSWE on dry cold days (falls cannot be real snow). The pooled
    positive-tail quantile is reported as an upper bound (gauge undercatch puts real snow in it).
    """
    pos_col = [c for c in noise.columns if c.endswith("_positive_mm") and c.startswith("q")][0]
    neg_col = pos_col.replace("_positive_", "_negative_")
    upper = float(noise[pos_col].median())
    mirror = float(noise[neg_col].median()) if neg_col in noise.columns else np.nan
    quantum = float(noise["quantum_mm"].median())
    base = mirror if np.isfinite(mirror) else upper
    return {"pooled_quantile_mm": upper, "mirror_quantile_mm": mirror, "quantum_mm": quantum,
            "floor_mm": max(base, quantum)}


# ----------------------------------------------------------------------------- snow-gain days
def effective_threshold_mm(threshold_mm: float, quantum_mm: float) -> float:
    """Smallest dSWE the sensor can actually report that is >= threshold.

    With a 0.1-inch (2.54 mm) recording step, 'gain >= 6 mm' behaves exactly like
    'gain >= 7.62 mm' (0.3 in), so thresholds of 6 and 7 mm are the same test.
    """
    if not np.isfinite(quantum_mm) or quantum_mm <= 0:
        return threshold_mm
    return float(np.ceil(threshold_mm / quantum_mm - 1e-9) * quantum_mm)


def regional_snow_gain(
    dswe: pd.DataFrame, cfg: dict, threshold_in: float | None = None, definition: str | None = None
) -> pd.DataFrame:
    """Region-day snow-gain classification from the (date x station) dSWE table (mm).

    Thresholds are given in inches (config) and converted to mm here.
    """
    sg = cfg["snow_gain"]
    thr = in_to_mm(sg["threshold_in"] if threshold_in is None else threshold_in)
    definition = definition or sg["definition"]
    frac = sg["station_fraction"]
    min_n = sg["min_reporting_stations"]

    d = dswe[in_season(dswe.index)]
    reporting = d.notna()
    n_rep = reporting.sum(axis=1)

    out = pd.DataFrame(index=d.index)
    out["n_reporting"] = n_rep
    out["mean_dswe_mm"] = d.mean(axis=1)
    out["median_dswe_mm"] = d.median(axis=1)

    if definition == "station_fraction":
        gain = (d >= thr).where(reporting)
        n_gain = gain.sum(axis=1)
        out["n_gain"] = n_gain
        flag = (n_gain / n_rep.replace(0, np.nan)) >= frac
    elif definition == "mean_and_fraction":
        gain = (d >= in_to_mm(sg["noise_floor_in"])).where(reporting)
        n_gain = gain.sum(axis=1)
        out["n_gain"] = n_gain
        flag = (out["mean_dswe_mm"] >= thr) & ((n_gain / n_rep.replace(0, np.nan)) >= frac)
    else:
        raise ValueError(f"Unknown definition {definition!r}")

    out["snow_gain_day"] = flag.astype("boolean")
    out.loc[n_rep < min_n, "snow_gain_day"] = pd.NA  # undefined, not 'no gain'
    out["winter"] = winter_label(out.index)
    return out


def sensitivity(dswe: pd.DataFrame, cfg: dict, quantum_mm: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Snow-gain-day counts across the threshold grid (inches). Returns (summary, per-winter counts)."""
    summaries, per_winter = [], {}
    for thr_in in cfg["snow_gain"]["sensitivity_in"]:
        res = regional_snow_gain(dswe, cfg, threshold_in=thr_in)
        flag = res["snow_gain_day"]
        counts = flag.fillna(False).astype(bool).groupby(res["winter"]).sum()
        per_winter[thr_in] = counts
        thr_mm = in_to_mm(thr_in)
        eff_mm = effective_threshold_mm(thr_mm, quantum_mm)
        summaries.append(
            {
                "threshold_in": thr_in,
                "threshold_mm": thr_mm,
                "effective_threshold_in": round(eff_mm / IN_TO_MM, 3),
                "effective_threshold_mm": round(eff_mm, 2),
                "n_snow_gain_days": int(flag.fillna(False).sum()),
                "n_undefined_days": int(flag.isna().sum()),
                "mean_per_winter": float(counts.mean()),
            }
        )
    summ = pd.DataFrame(summaries).set_index("threshold_in")
    summ["distinct_test"] = ~summ["effective_threshold_mm"].duplicated()
    return summ, pd.DataFrame(per_winter)
