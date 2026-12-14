"""Offline tests on synthetic data with known ground truth."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import snowdays  # noqa: E402
from gallatin.config import (expected_station_counts, in_season, in_to_mm, load_config,  # noqa: E402
                             stations_active_for_winter, winter_bounds, winter_label)

CFG = load_config()
Q = 2.54  # 0.1 inch in mm


def series(vals, start="2024-01-01"):
    return pd.Series(vals, index=pd.date_range(start, periods=len(vals), freq="D"), dtype=float)


# ------------------------------------------------------------------ config / calendar
def test_winter_bounds_and_labels():
    s, e = winter_bounds(1991, CFG)
    assert (s, e) == (pd.Timestamp("1990-11-01"), pd.Timestamp("1991-03-31"))
    lab = winter_label(pd.DatetimeIndex(["1990-11-01", "1990-12-31", "1991-01-01", "1991-03-31"]))
    assert list(lab) == [1991, 1991, 1991, 1991]
    assert (winter_bounds(2026, CFG)[1] - winter_bounds(2026, CFG)[0]).days + 1 == 151


def test_station_counts_change_through_record():
    assert len(CFG["stations"]) == 10
    n = expected_station_counts(CFG)
    assert n[1991] == 8 and n[1992] == 8          # Brackett (Aug 1992) and Sacajawea (Sep 1999) not yet reporting
    assert n[1993] == 9 and n[1999] == 9
    assert n[2000] == 10 and n[2026] == 10
    assert 365 not in stations_active_for_winter(1992, CFG) and 365 in stations_active_for_winter(1993, CFG)
    assert 929 not in stations_active_for_winter(1999, CFG) and 929 in stations_active_for_winter(2000, CFG)
    assert len(n) == 36


# ------------------------------------------------------------------ temperature gaps
def test_interpolate_only_short_gaps():
    s = series([1, np.nan, np.nan, 4, np.nan, np.nan, np.nan, 8, 9])
    out = snowdays.interpolate_short_gaps(s, max_gap=2)
    assert out.iloc[1] == pytest.approx(2.0) and out.iloc[2] == pytest.approx(3.0)   # 2-day gap filled
    assert out.iloc[4:7].isna().all()                                                  # 3-day gap left alone


def test_interpolate_does_not_extrapolate_edges():
    s = series([np.nan, 2, 3, np.nan])
    out = snowdays.interpolate_short_gaps(s, max_gap=2)
    assert np.isnan(out.iloc[0]) and np.isnan(out.iloc[-1])


# ------------------------------------------------------------------ dSWE and QC
def panel_from(swe_by_station: dict, prec=None, tavg=None):
    frames = []
    for sid, swe in swe_by_station.items():
        df = pd.DataFrame({"swe_mm": swe})
        df["prec_mm"] = prec if prec is not None else 0.0
        df["tavg_c"] = tavg if tavg is not None else -5.0
        df["snwd_mm"] = 500.0
        df["station_id"] = sid
        df.index.name = "date"
        frames.append(df.reset_index())
    return pd.concat(frames).set_index(["station_id", "date"]).sort_index()


def test_missing_day_never_becomes_two_day_change():
    swe = series([100, 100, np.nan, 130, 130])
    p = panel_from({1: swe})
    d = snowdays.daily_swe_change(p)[1]
    assert d.isna().tolist() == [True, False, True, True, False]  # day after the gap is NaN, not +30
    assert d.iloc[1] == 0


def test_qc_removes_reversing_spike_but_keeps_real_storm():
    base = [100.0] * 5 + [100.0] * 5
    spike = base.copy(); spike[3] = 260.0                    # +160 then -160: glitch
    storm = [100.0, 100.0, 100.0, 190.0, 195.0, 195.0, 195.0, 195.0, 195.0, 195.0]  # +90 and stays
    p = panel_from({1: series(spike), 2: series(storm)})
    clean, rep = snowdays.qc_panel(p, CFG)
    assert rep.loc[1, "swe_spikes"] == 1 and np.isnan(clean.loc[(1, pd.Timestamp("2024-01-04")), "swe_mm"])
    assert rep.loc[2, "swe_spikes"] == 0 and clean.loc[(2, pd.Timestamp("2024-01-04")), "swe_mm"] == 190.0


def test_qc_removes_impossible_values():
    p = panel_from({1: series([50, -3, 60, 9999, 70])})
    clean, rep = snowdays.qc_panel(p, CFG)
    assert rep.loc[1, "swe_out_of_range"] == 2


# ------------------------------------------------------------------ quantization / thresholds
def test_proposal_6mm_is_really_0p3_inch_on_a_0p1_inch_sensor():
    # the proposal's 3-13 mm grid (1 mm steps) collapses to 5 distinct tests on a 2.54 mm lattice
    eff = {t: snowdays.effective_threshold_mm(t, Q) for t in range(3, 14)}
    assert eff[3] == eff[4] == eff[5] == pytest.approx(5.08)
    assert eff[6] == eff[7] == pytest.approx(7.62)
    assert eff[8] == eff[9] == eff[10] == pytest.approx(10.16)
    assert len(set(round(v, 2) for v in eff.values())) == 5


def test_inch_config_lands_exactly_on_the_sensor_lattice():
    sg = CFG["snow_gain"]
    assert sg["threshold_in"] == 0.3 and sg["definition"] == "station_fraction"
    mm = [in_to_mm(x) for x in sg["sensitivity_in"]]
    assert mm == [5.08, 7.62, 10.16, 12.7, 15.24]
    # every configured threshold is a different test on a 0.1 in sensor
    assert [snowdays.effective_threshold_mm(m, Q) for m in mm] == pytest.approx(mm)
    assert in_to_mm(sg["noise_floor_in"]) == 2.54


def test_sensitivity_table_reports_inches_and_flags_duplicates():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    d = pd.DataFrame([[7.62] * 10, [5.08] * 10, [0.0] * 10], index=idx, columns=range(1, 11))
    summ, by_w = snowdays.sensitivity(d, CFG, Q)
    assert list(summ.index) == [0.2, 0.3, 0.4, 0.5, 0.6]
    assert summ["n_snow_gain_days"].tolist() == [2, 1, 0, 0, 0]     # 5.08 passes 0.2 in only; 7.62 passes 0.2 and 0.3
    assert summ["distinct_test"].all()
    # a finer-than-expected sensor (quantum 0.1 mm) would make no thresholds collapse; a coarser one would
    summ2, _ = snowdays.sensitivity(d, CFG, 7.62)           # hypothetical 0.3 in sensor step
    assert summ2["effective_threshold_in"].tolist() == [0.3, 0.3, 0.6, 0.6, 0.6]
    assert summ2["distinct_test"].tolist() == [True, False, True, False, False]


def test_quantization_step_detected():
    swe = series(np.cumsum([0, 2.54, 0, 5.08, 2.54, 0, 7.62, 2.54, 2.54, 0] * 5))
    assert snowdays.quantization_step_mm(swe) == pytest.approx(2.54, abs=0.01)


# ------------------------------------------------------------------ snow-gain-day definition
def dswe_table(rows):
    """rows: list of per-day lists across stations (NaN = not reporting)."""
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="D")
    return pd.DataFrame(rows, index=idx, columns=range(1, len(rows[0]) + 1), dtype=float)


def test_station_fraction_uses_reporting_stations_as_denominator():
    nan = np.nan
    d = dswe_table([
        [7.62] * 5 + [0.0] * 5,                    # 5/10 gain -> day
        [7.62] * 4 + [0.0] * 6,                    # 4/10 -> not
        [7.62] * 3 + [0.0] * 3 + [nan] * 4,        # 3 of 6 reporting = 0.5 -> day (3/10 would be wrong)
        [7.62] * 3 + [nan] * 7,                    # only 3 reporting (< min 4) -> undefined
    ])
    res = snowdays.regional_snow_gain(d, CFG, threshold_in=0.3)
    assert res["snow_gain_day"].tolist()[:3] == [True, False, True]
    assert pd.isna(res["snow_gain_day"].iloc[3])
    assert res["n_reporting"].tolist() == [10, 10, 6, 3]


def test_threshold_is_inclusive_and_float_safe():
    # 0.3 in = 7.62 mm exactly; a gain of exactly the threshold counts, one hundredth of a mm less does not
    d = dswe_table([[7.62] * 6 + [0.0] * 4, [7.61] * 6 + [0.0] * 4])
    res = snowdays.regional_snow_gain(d, CFG, threshold_in=0.3)
    assert res["snow_gain_day"].tolist() == [True, False]


def test_alternative_definition_mean_and_fraction():
    d = dswe_table([[20.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # mean 6.0 but only 3/10 gain
                    [12.0] * 5 + [0.0] * 5])                                   # mean 6.0 and 5/10
    res = snowdays.regional_snow_gain(d, CFG, threshold_in=0.2, definition="mean_and_fraction")   # 5.08 mm
    assert res["snow_gain_day"].tolist() == [False, True]


def test_only_november_to_march_is_classified():
    idx = pd.to_datetime(["2024-03-31", "2024-04-01", "2024-10-31", "2024-11-01"])
    d = pd.DataFrame(7.62, index=idx, columns=range(1, 11))
    res = snowdays.regional_snow_gain(d, CFG)
    assert list(res.index.strftime("%m-%d")) == ["03-31", "11-01"]


# ------------------------------------------------------------------ noise
def test_noise_uses_only_dry_cold_snow_covered_days():
    rng = np.random.default_rng(0)
    n = 400
    idx = pd.date_range("2023-11-01", periods=n, freq="D")
    swe = np.full(n, 300.0)
    prec = np.zeros(n)
    # inject 30 storms: SWE up by 20 mm and PREC increments the same day
    storm_days = rng.choice(np.arange(5, n - 5), 30, replace=False)
    # sensor jitter of +/- one quantum on dry days
    jitter = rng.choice([-Q, 0, 0, 0, Q], n)
    swe = 300 + np.cumsum(jitter) * 0.0 + jitter            # level + jitter (no drift)
    for d in storm_days:
        swe[d:] += 20.0
        prec[d:] += 20.0
    df = pd.DataFrame({"swe_mm": swe, "prec_mm": prec, "tavg_c": -8.0, "snwd_mm": 800.0}, index=idx)
    df["station_id"] = 1; df.index.name = "date"
    p = df.reset_index().set_index(["station_id", "date"])
    noise = snowdays.estimate_noise(p, CFG)
    assert noise.loc[1, "max_positive_mm"] <= 2 * Q + 1e-6          # storms (+20 mm) did not leak into noise
    assert noise.loc[1, "n_dry_days"] > 100
    floor = snowdays.noise_floor_mm(noise, CFG)
    assert floor["floor_mm"] >= Q - 1e-6


def test_mirror_estimate_ignores_snow_the_gauge_missed():
    """Snow the precipitation gauge misses lands on 'dry' days and inflates the positive tail,
    but never the negative tail: the floor must follow the negative (mirror) tail."""
    rng = np.random.default_rng(3)
    n = 900
    idx = pd.date_range("2000-11-01", periods=n, freq="D")
    idx = idx[in_season(idx)]
    n = len(idx)
    q = 2.54
    steps = rng.choice([-q, 0.0, 0.0, 0.0, 0.0, q], n)
    steps[rng.random(n) < 0.08] += 5 * q                        # real snow, gauge saw nothing
    swe = 300 + np.cumsum(steps)
    df = pd.DataFrame({"swe_mm": swe, "prec_mm": 0.0, "tavg_c": -8.0, "snwd_mm": 800.0}, index=idx)
    df["station_id"] = 1; df.index.name = "date"
    p = df.reset_index().set_index(["station_id", "date"])
    noise = snowdays.estimate_noise(p, CFG)
    floor = snowdays.noise_floor_mm(noise, CFG)
    assert floor["pooled_quantile_mm"] > 3 * q                  # positive tail is contaminated by the missed snow
    assert floor["floor_mm"] <= 2 * q + 1e-6 and floor["floor_mm"] >= q - 1e-6   # the mirror floor is not


def test_warm_days_are_excluded_from_noise():
    n = 60
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    swe = 300.0 - np.arange(n) * 5.0                      # steady melt, no precipitation
    df = pd.DataFrame({"swe_mm": swe, "prec_mm": 0.0, "tavg_c": 4.0, "snwd_mm": 800.0}, index=idx)
    df["station_id"] = 1; df.index.name = "date"
    p = df.reset_index().set_index(["station_id", "date"])
    assert snowdays.estimate_noise(p, CFG).loc[1, "n_dry_days"] == 0
