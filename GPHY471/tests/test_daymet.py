"""Daymet module: CSV parsing (365-day calendar), download fallbacks, and the three cross-checks on planted data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import daymet  # noqa: E402
from gallatin.config import in_season, winter_label  # noqa: E402


def make_csv(first=1990, last=2000, prcp_unit="mm/day", elevation=2130, seed=0, header=True) -> str:
    """Text shaped like the real single-pixel response: a few header lines, then year,yday,... (365 days, no 31 Dec in leap years)."""
    rng = np.random.default_rng(seed)
    lines = []
    if header:
        lines += ["Latitude: 45.87  Longitude: -110.93", "X & Y on Lambert Conformal Conic: -1205000.0  252000.0", "Tile: 12194",
                  f"Elevation: {elevation} meters", "All years used for annual stats", "How to cite: Thornton et al."]
    lines.append(f"year,yday,prcp ({prcp_unit}),tmax (deg c),tmin (deg c)")
    for y in range(first, last + 1):
        for yday in range(1, 366):
            lines.append(f"{y},{yday},{rng.gamma(0.5, 2):.2f},{rng.normal(2, 6):.2f},{rng.normal(-8, 6):.2f}")
    return "\n".join(lines) + "\n"


def test_parse_dates_follow_the_365_day_calendar():
    df, meta = daymet.parse_csv(make_csv(1991, 1992))
    assert meta["pixel_elev_m"] == 2130 and meta["pixel_lat"] == pytest.approx(45.87)
    assert df.index[0] == pd.Timestamp("1991-01-01") and df.index[364] == pd.Timestamp("1991-12-31")   # non-leap: yday 365 = 31 Dec
    leap = df.loc["1992"]
    assert pd.Timestamp("1992-02-29") in leap.index                                                     # 29 Feb present
    assert leap.index[-1] == pd.Timestamp("1992-12-30") and pd.Timestamp("1992-12-31") not in leap.index  # 31 Dec dropped in leap years
    assert np.allclose(df["tavg_c"], (df["tmax_c"] + df["tmin_c"]) / 2)


def test_parse_refuses_unknown_units_and_missing_header():
    with pytest.raises(daymet.DaymetError, match="unit"):
        daymet.parse_csv(make_csv(1991, 1991, prcp_unit="in/day"))
    with pytest.raises(daymet.DaymetError, match="header"):
        daymet.parse_csv("<html>Service unavailable</html>")


class FakeResp:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text


class FakeSession:
    """Answers 400 for any request that includes years beyond `newest`, 503 `flaky` times first, then data."""
    def __init__(self, newest=2024, flaky=0, status_override=None):
        self.newest, self.flaky, self.calls, self.override = newest, flaky, [], status_override

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        if self.override:
            return FakeResp(self.override, "denied")
        if self.flaky > 0:
            self.flaky -= 1
            return FakeResp(503, "busy")
        years = [int(y) for y in params["years"].split(",")]
        if max(years) > self.newest:
            return FakeResp(400, "year not available")
        return FakeResp(200, make_csv(min(years), max(years)))


def test_fetch_steps_back_when_newest_year_is_not_published():
    s = FakeSession(newest=2024, flaky=1)
    text, yr = daymet.fetch_pixel(s, 45.9, -110.9, 1990, 2026, sleep=lambda x: None)
    assert yr == 2024 and daymet.parse_csv(text)[0].index.max() == pd.Timestamp("2024-12-30")
    assert any("2026" in c["years"] for c in s.calls[:2])          # it did try the newer years first
    assert s.calls[0]["vars"] == "tmax,tmin,prcp"


def test_fetch_signin_wall_is_reported_plainly():
    with pytest.raises(daymet.DaymetError, match="sign-in"):
        daymet.fetch_pixel(FakeSession(status_override=403), 45.9, -110.9, 1990, 2025, sleep=lambda x: None)


def test_download_all_writes_files_and_skips_existing(tmp_path):
    stations = [{"id": 1, "name": "A", "lat": 45.0, "lon": -111.0, "elev_ft": 7000}, {"id": 2, "name": "B", "lat": 45.5, "lon": -110.5, "elev_ft": 8000}]
    cfg = {"_root": tmp_path, "stations": stations, "daymet": {"first_year": 1990, "last_year": 2026, "vars": ["tmax", "tmin", "prcp"]}}
    s = FakeSession(newest=2024)
    got = daymet.download_all(cfg, session=s, log=lambda *a: None, sleep=lambda x: None)
    assert got == {1: 2024, 2: 2024}
    assert daymet.raw_path(cfg, 1).exists() and daymet.raw_path(cfg, 2).exists()
    n_after_first = len(s.calls)
    # second station reused the discovered newest year, so it needed only one request
    assert n_after_first == 3 + 1          # 2026 and 2025 refused, 2024 ok; then one request for the second pixel
    s2 = FakeSession(newest=2024)
    assert daymet.download_all(cfg, session=s2, log=lambda *a: None, sleep=lambda x: None) == {1: None, 2: None}
    assert s2.calls == []
    pix, meta = daymet.load_pixels({**cfg, "stations": stations})
    assert set(pix["tavg_c"].columns) == {1, 2} and meta.loc[1, "station_elev_m"] == pytest.approx(7000 * 0.3048)


# ----------------------------------------------------------------------------- analysis on planted data
def planted_pixels(ids=(1, 2, 3, 4, 5), first=1990, last=2019, warming=0.04, seed=1):
    """Daily Daymet-like frames with a planted warming trend and 31 Dec dropped in leap years."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{first}-01-01", f"{last}-12-31")
    idx = idx[~((idx.month == 12) & (idx.day == 31) & idx.is_leap_year)]
    doy = idx.dayofyear.values
    base = -4 - 9 * np.cos(2 * np.pi * (doy - 15) / 365) + warming * (idx.year.values - first)
    t = pd.DataFrame({i: base + rng.normal(0, 3, len(idx)) for i in ids}, index=idx)
    p = pd.DataFrame({i: rng.gamma(0.4, 3, len(idx)) for i in ids}, index=idx)
    return {"tavg_c": t, "prcp_mm": p, "tmax_c": t + 5, "tmin_c": t - 5}


def test_region_mean_needs_enough_pixels():
    d = pd.DataFrame({1: [1.0, np.nan], 2: [3.0, np.nan], 3: [5.0, 7.0]}, index=pd.date_range("2000-01-01", periods=2))
    out = daymet.region_mean(d, 2)
    assert out.iloc[0] == 3.0 and np.isnan(out.iloc[1])


def test_winter_series_recovers_planted_trend_and_drops_uncovered_winters():
    pix = planted_pixels()
    ws = daymet.winter_series(pix, [1, 2, 3], [1, 2, 3, 4, 5], min_n=2, wet_mm=1.0)
    assert set(ws.index) >= set(range(1991, 2019))                 # 1990 (no Nov 1989) and 2020 are partial: must be absent
    assert 1990 not in ws["daymet_tavg_c_core"].dropna().index and 2020 not in ws["daymet_tavg_c_core"].dropna().index
    slope = np.polyfit(ws["daymet_tavg_c_core"].dropna().index, ws["daymet_tavg_c_core"].dropna().values, 1)[0]
    assert slope == pytest.approx(0.04, abs=0.015)
    # 151-day scaling is robust to the missing leap-year 31 Dec: per-day mean x 151
    daily = pix["prcp_mm"].mean(axis=1)
    w = 2005
    m = in_season(daily.index) & (winter_label(daily.index) == w)
    assert ws.loc[w, "daymet_prcp_mm_all10"] == pytest.approx(daily[m].mean() * 151, rel=1e-6)
    assert ((ws["daymet_pct_prcp_on_days_above_0c_all10"].dropna() >= 0) & (ws["daymet_pct_prcp_on_days_above_0c_all10"].dropna() <= 100)).all()


def test_agreement_flags_offset_and_tracks_variation():
    pix = planted_pixels(ids=(1, 2))
    sn = pix["tavg_c"].copy()
    sn[1] = sn[1] - 1.5 + np.random.default_rng(0).normal(0, 0.5, len(sn))   # offset sensor, small noise
    meta = pd.DataFrame({"pixel_elev_m": [2100, 2200], "station_elev_m": [2200, 2200], "elev_diff_m": [-100, 0]}, index=pd.Index([1, 2], name="station_id"))
    ag = daymet.agreement_by_station(pix["tavg_c"], sn, meta)
    assert ag.loc[1, "bias_c_daymet_minus_snotel"] == pytest.approx(1.5, abs=0.1)
    assert ag.loc[1, "r_anomaly"] > 0.97 and ag.loc[2, "bias_c_daymet_minus_snotel"] == pytest.approx(0.0, abs=1e-9)


def test_gain_day_surface_and_agreement_numbers():
    idx = pd.date_range("2001-11-01", "2001-12-31")
    gain = pd.Series(([True, False] * 31)[:len(idx)], index=idx, dtype=float)
    prcp = pd.Series(np.where(gain == 1, 4.0, 0.2), index=idx)
    tavg = pd.Series(-5.0, index=idx)
    tab, sk = daymet.gain_day_surface(prcp, tavg, gain, 1.0)
    assert tab.loc["snow-gain days", "mean_prcp_mm"] == 4.0 and tab.loc["other days", "pct_wet_days"] == 0.0
    assert sk["share_of_gain_days_that_are_wet"] == 1.0 and sk["share_of_wet_days_that_are_gain_days"] == 1.0


def test_type_signature_shares_and_intervals():
    rng = np.random.default_rng(3)
    idx = pd.date_range("1995-11-01", "2015-03-31")
    idx = idx[in_season(idx)]
    typ = rng.integers(0, 3, len(idx))
    mean_p = np.array([0.2, 3.0, 1.0])[typ]
    df = pd.DataFrame({"type": typ, "prcp_mm": rng.gamma(2, mean_p / 2), "tavg_c": np.where(typ == 2, 2.0, -6.0)}, index=idx)
    df["winter"] = winter_label(df.index).values
    sig = daymet.type_signature(df, 1.0, n_boot=200)
    assert sig["share_of_total_prcp_pct"].sum() == pytest.approx(100.0)
    assert sig["share_of_total_prcp_pct"].idxmax() == 1 and sig["mean_prcp_mm_per_day"].idxmin() == 0
    assert (sig["share_ci_lo"] <= sig["share_of_total_prcp_pct"] + 1e-9).all() and (sig["share_of_total_prcp_pct"] <= sig["share_ci_hi"] + 1e-9).all()
    assert sig.loc[2, "pct_prcp_on_days_above_0c"] == pytest.approx(100.0) and sig.loc[1, "pct_prcp_on_days_above_0c"] == pytest.approx(0.0)
