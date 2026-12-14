"""Offline tests for ERA5 handling and SNOTEL parsing (synthetic / mocked inputs).

These verify OUR logic. They cannot verify that the live services return exactly this
layout; scripts/00_access_test.py does that.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import era5, snotel  # noqa: E402
from gallatin.config import load_config, winter_bounds  # noqa: E402

CFG = load_config()


# ------------------------------------------------------------------ ERA5 alignment
def test_snotel_day_window_is_0800Z_to_0800Z():
    t = pd.DatetimeIndex(["2024-01-10 12:00", "2024-01-10 18:00", "2024-01-11 00:00",
                          "2024-01-11 06:00", "2024-01-11 08:00", "2024-01-10 06:00"])
    lab = era5.snotel_day_labels(t, 8)
    assert [str(x.date()) for x in lab] == ["2024-01-10"] * 4 + ["2024-01-11", "2024-01-09"]


def synthetic_ds(times, nlat=3, nlon=4, nlev=3):
    rng = np.random.default_rng(1)
    shape = (len(times), nlev, nlat, nlon)
    return xr.Dataset(
        {"geopotential": (("time", "level", "latitude", "longitude"), rng.normal(5e4, 10, shape))},
        coords={"time": times, "level": [500, 700, 850], "latitude": np.arange(nlat), "longitude": np.arange(nlon)},
    )


def test_daily_composite_means_the_four_snapshots_and_drops_partial_days():
    times = pd.date_range("2024-01-09 18:00", "2024-01-12 06:00", freq="6h")
    ds = synthetic_ds(times)
    comp = era5.daily_composites(ds, CFG)
    # 09 Jan has only 18Z... (12Z missing) and 12 Jan has only 00Z/06Z of the 11th's window: both partial
    assert [str(d.date()) for d in pd.DatetimeIndex(comp["date"].values)] == ["2024-01-10", "2024-01-11"]
    manual = ds["geopotential"].sel(time=pd.date_range("2024-01-10 12:00", "2024-01-11 06:00", freq="6h")).mean("time")
    np.testing.assert_allclose(comp["geopotential"].sel(date="2024-01-10").values, manual.values)


def test_winter_request_plan_covers_every_needed_snapshot():
    for w in (1991, 1992, 2026):   # 1992 has Feb 29
        reqs = era5.winter_requests(w, CFG)
        ym = [(r["year"], r["month"]) for r in reqs]
        assert ym == [(w - 1, 11), (w - 1, 12), (w, 1), (w, 2), (w, 3), (w, 4)]
        assert reqs[-1]["days"] == ["01"]
        start, end = winter_bounds(w, CFG)
        n_days = sum(len(r["days"]) for r in reqs)
        assert n_days == (end - start).days + 1 + 1
    assert len(era5.winter_requests(1992, CFG)[3]["days"]) == 29


def test_cds_request_body():
    b = era5.cds_request_body(CFG, 2026, 1, ["01", "02"])
    assert b["area"] == [60.0, -150.0, 30.0, -90.0]          # N, W, S, E
    assert b["grid"] == [1.0, 1.0] and b["time"] == ["00:00", "06:00", "12:00", "18:00"]
    assert b["pressure_level"] == ["500", "700", "850"] and b["day"] == ["01", "02"]
    assert b["data_format"] == "grib"                         # default: GRIB (much larger requests allowed)
    cfg2 = {**CFG, "era5": {**CFG["era5"], "format": "netcdf"}}
    assert era5.cds_request_body(cfg2, 2026, 1, ["01"])["data_format"] == "netcdf"


def test_standardize_handles_cfgrib_layout():
    """cfgrib gives dims (time, isobaricInhPa, lat, lon) plus a 'valid_time' copy and scalar 'step'/'number'."""
    times = pd.date_range("2026-03-01", periods=3, freq="6h")
    ds = xr.Dataset(
        {"z": (("time", "isobaricInhPa", "latitude", "longitude"), np.ones((3, 2, 2, 2)))},
        coords={"time": times, "isobaricInhPa": [850.0, 500.0], "latitude": [31.0, 30.0], "longitude": [235.0, 236.0],
                "valid_time": ("time", times), "step": pd.Timedelta(0), "number": 0},
    )
    out = era5.standardize(ds)
    assert set(out.dims) == {"time", "level", "latitude", "longitude"}
    assert "geopotential" in out.data_vars and "valid_time" not in out.coords
    assert list(out.longitude.values) == [-125.0, -124.0] and list(out.latitude.values) == [30.0, 31.0]


def test_standardize_handles_new_cds_names_expver_and_longitudes():
    times = pd.date_range("2026-03-01", periods=2, freq="6h")
    lon = np.array([210.0, 211.0, 212.0])       # 0-360 convention
    lat = np.array([32.0, 31.0, 30.0])          # descending, as CDS/ARCO deliver
    data = np.ones((2, 2, 1, 3, 3))
    ds = xr.Dataset(
        {"z": (("expver", "valid_time", "pressure_level", "latitude", "longitude"), data.reshape(2, 2, 1, 3, 3))},
        coords={"expver": [1, 5], "valid_time": times, "pressure_level": [500], "latitude": lat, "longitude": lon},
    )
    ds["z"].loc[dict(expver=1)] = np.nan                       # ERA5 final missing, ERA5T present
    out = era5.standardize(ds)
    assert "geopotential" in out and set(out.dims) == {"time", "level", "latitude", "longitude"}
    assert out["longitude"].values.tolist() == [-150.0, -149.0, -148.0]
    assert out["latitude"].values.tolist() == [30.0, 31.0, 32.0]
    assert not np.isnan(out["geopotential"]).any()


# ------------------------------------------------------------------ SNOTEL parsing
def mock_payload():
    vals = lambda arr: [{"date": d, "value": v, "qcFlag": "V"} for d, v in arr]
    days = ["2026-01-01", "2026-01-02", "2026-01-03"]
    return [{
        "stationTriplet": "578:MT:SNTL",
        "data": [
            {"stationElement": {"elementCode": "WTEQ", "ordinal": 1, "storedUnitCode": "in"},
             "values": vals(zip(days, [10.0, 10.3, None]))},
            {"stationElement": {"elementCode": "TAVG", "ordinal": 1, "storedUnitCode": "degF"},
             "values": vals(zip(days, [32.0, 14.0, 50.0]))},
            {"stationElement": {"elementCode": "PREC", "ordinal": 1, "storedUnitCode": "in"},
             "values": vals(zip(days, [20.0, 20.1, 20.1]))},
            {"stationElement": {"elementCode": "WTEQ", "ordinal": 2, "storedUnitCode": "in"},   # second sensor: ignored
             "values": vals(zip(days, [99.0, 99.0, 99.0]))},
        ]}]


def test_parse_converts_units_and_keeps_primary_sensor():
    w = snotel.long_to_wide(snotel.parse_data_response(mock_payload()))
    assert w.loc["2026-01-01", "swe_mm"] == pytest.approx(254.0)
    assert w.loc["2026-01-02", "swe_mm"] == pytest.approx(261.62)
    assert np.isnan(w.loc["2026-01-03", "swe_mm"])                      # null stays NaN, never filled
    assert w["tavg_c"].round(2).tolist() == [0.0, -10.0, 10.0]
    assert w["prec_mm"].iloc[1] - w["prec_mm"].iloc[0] == pytest.approx(2.54)


def test_unknown_units_raise_instead_of_guessing():
    pl = mock_payload()
    pl[0]["data"][0]["stationElement"]["storedUnitCode"] = "cm"
    with pytest.raises(snotel.AwdbError):
        snotel.long_to_wide(snotel.parse_data_response(pl))


def test_period_ref_check_distinguishes_end_from_start_convention():
    # 14 midnight readings with SWE changing on most days (a stormy window)
    levels = [100, 100, 130, 130, 180, 195, 195, 230, 250, 250, 281, 300, 320, 320]
    start = pd.Timestamp("2026-01-01 00:00")
    midnight = {start + pd.Timedelta(days=i): float(v) for i, v in enumerate(levels)}
    hours = pd.date_range(start, start + pd.Timedelta(days=13), freq="h")
    h = pd.Series([midnight.get(t, np.nan) for t in hours], index=hours).dropna()
    hourly = pd.DataFrame({"element": "WTEQ", "date": h.index, "value": h.values})
    days = pd.date_range("2026-01-01", periods=13)
    end_daily = pd.DataFrame({"element": "WTEQ", "date": days,
                              "value": [midnight[d + pd.Timedelta(days=1)] for d in days]})
    start_daily = pd.DataFrame({"element": "WTEQ", "date": days, "value": [midnight[d] for d in days]})
    assert snotel.check_period_ref(end_daily, hourly)["verdict"] == "END"
    assert snotel.check_period_ref(start_daily, hourly)["verdict"] == "START"
    flat = hourly.assign(value=100.0)
    assert snotel.check_period_ref(end_daily.assign(value=100.0), flat)["verdict"].startswith("UNDETERMINED")


def test_ensure_grib_reader_uses_a_local_eccodes_env(tmp_path, monkeypatch):
    for k in ("ECCODES_DIR", "ECCODES_HOME"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "eccodes-env" / "lib").mkdir(parents=True)
    monkeypatch.setenv("GALLATIN_ROOT", str(tmp_path))
    assert era5.ensure_grib_reader() == str(tmp_path / "eccodes-env")
    import os
    assert os.environ["ECCODES_DIR"] == str(tmp_path / "eccodes-env")
    monkeypatch.setenv("ECCODES_DIR", "/somewhere/else")                # an explicit setting always wins
    assert era5.ensure_grib_reader() == "/somewhere/else"
