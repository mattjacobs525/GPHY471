"""Synthetic ERA5 in the exact file layout the Copernicus CDS returns, with PLANTED circulation regimes.

Used only to test that scripts 04-08 run end to end and recover known structure. Nothing here is
meteorologically realistic beyond giving each regime a distinct, smooth pattern.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

G = 9.80665
# regime -> (name, Z500 bumps [(lat, lon, amplitude m, radius deg)], T850 K, q700 g/kg)
REGIMES = {
    0: ("Pacific trough", [(47, -118, -130, 7), (46, -102, 60, 6)], 1.0, 1.4),
    1: ("NW flow", [(50, -122, 100, 6), (46, -106, -90, 6)], -4.0, 0.3),
    2: ("ridge", [(46, -111, 140, 8)], 2.0, -0.8),
    3: ("zonal warm-wet", [(52, -112, -45, 12), (42, -112, 45, 12)], 4.5, 1.0),
}
# snow probability / amount (gamma shape, scale mm) / temperature offset per regime
SNOW = {0: (0.70, 2.0, 9.0), 1: (0.45, 2.0, 6.0), 2: (0.03, 1.5, 2.0), 3: (0.25, 1.5, 5.0)}
WARM = {0: 0.0, 1: -2.0, 2: 1.0, 3: 5.0}
LEVEL_SCALE = {500: 1.0, 700: 0.65, 850: 0.4}
LEVEL_Z = {500: 5500.0, 700: 3000.0, 850: 1450.0}


def regime_series(first_winter: int, last_winter: int, seed: int = 0) -> pd.Series:
    """Daily regime per date (Nov-Mar of each winter). Frequencies drift: the trough regime declines and
    the ridge regime grows over time; the final winter is ridge-dominated (a planted 'poor snow year')."""
    rng = np.random.default_rng(seed)
    out = {}
    n = last_winter - first_winter
    for w in range(first_winter, last_winter + 1):
        f = (w - first_winter) / max(n, 1)
        wts = np.array([0.34 - 0.18 * f, 0.20, 0.30 + 0.18 * f, 0.16])
        if w == last_winter:
            wts = np.array([0.07, 0.15, 0.70, 0.08])
        wts /= wts.sum()
        days = pd.date_range(f"{w - 1}-11-01", f"{w}-03-31")
        cur = rng.choice(4, p=wts)
        for d in days:
            if rng.random() > 0.65:
                cur = rng.choice(4, p=wts)
            out[d] = cur
    return pd.Series(out, name="regime")


def _smooth_noise(rng, shape, passes=3):
    x = rng.standard_normal(shape)
    for _ in range(passes):
        x = (x + np.roll(x, 1, -1) + np.roll(x, -1, -1) + np.roll(x, 1, -2) + np.roll(x, -1, -2)) / 5.0
    return x / x.std()


def _daily_fields(regime: int, doy_phase: float, lat, lon, rng):
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    _, bumps, dT, dq = REGIMES[regime]
    zan = np.zeros_like(LA)
    for la, lo, amp, rad in bumps:
        zan += amp * np.exp(-(((LA - la) ** 2 + (LO - lo) ** 2) / (2 * rad ** 2)))
    zan += 35 * _smooth_noise(rng, LA.shape)
    # geostrophic-like winds from the height anomaly (scaled; nothing physical beyond consistency)
    dzdy = np.gradient(zan, lat, axis=0); dzdx = np.gradient(zan, lon, axis=1)
    u_an, v_an = -0.35 * dzdy, 0.35 * dzdx
    seasonal_T = -9 * np.cos(doy_phase) - 0.45 * (LA - 47)
    out = {}
    for lev in (500, 700, 850):
        sc = LEVEL_SCALE[lev]
        out[("z", lev)] = (LEVEL_Z[lev] + 40 * (LA - 47) * -1 + sc * zan + 25 * sc * _smooth_noise(rng, LA.shape)) * G
        out[("t", lev)] = 255 + 8 * sc - 20 * (lev == 500) * 0 + seasonal_T + dT * sc + 1.3 * _smooth_noise(rng, LA.shape)
        out[("u", lev)] = 12 + 8 * sc + sc * u_an + 2 * _smooth_noise(rng, LA.shape)
        out[("v", lev)] = sc * v_an + 2 * _smooth_noise(rng, LA.shape)
        out[("q", lev)] = np.maximum(1e-4, (2.0 + 1.5 * sc + 0.4 * seasonal_T / 9 + dq * sc + 0.3 * _smooth_noise(rng, LA.shape)) / 1000.0)
    return out


PARAM_ID = {"z": 129, "t": 130, "u": 131, "v": 132, "q": 133}


def _write_grib(path, times, data, lat, lon):
    """Write GRIB1 messages (as Copernicus returns ERA5 pressure levels): one per time x variable x level."""
    import eccodes as ec

    with open(path, "wb") as f:
        for k, t in enumerate(times):
            for v, pid in PARAM_ID.items():
                for j, lev in enumerate((500, 700, 850)):
                    h = ec.codes_grib_new_from_samples("regular_ll_pl_grib1")
                    ec.codes_set(h, "dataDate", int(t.strftime("%Y%m%d"))); ec.codes_set(h, "dataTime", int(t.hour * 100))
                    ec.codes_set(h, "paramId", pid); ec.codes_set(h, "level", lev)
                    ec.codes_set(h, "Ni", len(lon)); ec.codes_set(h, "Nj", len(lat))
                    ec.codes_set(h, "latitudeOfFirstGridPointInDegrees", float(lat[0]))
                    ec.codes_set(h, "latitudeOfLastGridPointInDegrees", float(lat[-1]))
                    ec.codes_set(h, "longitudeOfFirstGridPointInDegrees", float(lon[0] % 360))
                    ec.codes_set(h, "longitudeOfLastGridPointInDegrees", float(lon[-1] % 360))
                    ec.codes_set(h, "iDirectionIncrementInDegrees", 1.0); ec.codes_set(h, "jDirectionIncrementInDegrees", 1.0)
                    ec.codes_set(h, "bitsPerValue", 24)
                    ec.codes_set_values(h, data[v][k, j].astype("float64").ravel())
                    ec.codes_write(h, f); ec.codes_release(h)


def write_cds_files(cfg: dict, regimes: pd.Series, seed: int = 0, expver_tag: str | None = None) -> list[Path]:
    """Write the files era5.bulk_requests asks for, in the configured format (grib or netcdf).

    Some requests are stored as two pieces (.a/.b), as the downloader does when Copernicus refuses a big
    request; longitudes use 0-360, as CDS returns them; with netcdf the newest month mixes two 'expver'
    versions (final ERA5 and ERA5T)."""
    from gallatin import era5

    rng = np.random.default_rng(seed)
    d = cfg["era5"]["domain"]
    lat = np.arange(d["north"], d["south"] - 0.5, -1.0)          # CDS: north to south
    lon = np.arange(d["west"], d["east"] + 0.5, 1.0)
    era5_dir = Path(cfg["_root"]) / "data" / "raw" / "era5"
    era5_dir.mkdir(parents=True, exist_ok=True)
    reqs = era5.bulk_requests(cfg)
    grib = era5.data_format(cfg) == "grib"
    expver_tag = expver_tag or (None if grib else reqs[1]["tag"])
    files = []
    for i, req in enumerate(reqs):
        times = []
        for y in req["years"]:
            for m in req["months"]:
                for dd in req["days"]:
                    try:
                        day = pd.Timestamp(year=y, month=m, day=int(dd))
                    except ValueError:
                        continue
                    times += [day + pd.Timedelta(hours=h) for h in cfg["era5"]["hours_utc"]]
        times = pd.DatetimeIndex(sorted(times))
        label = (times - pd.Timedelta(hours=8)).floor("D")           # the regime of a snapshot = its SNOTEL day
        data = {v: np.empty((len(times), 3, len(lat), len(lon)), "float32") for v in "ztuvq"}
        for k, (t, lab) in enumerate(zip(times, label)):
            f = _daily_fields(int(regimes.get(lab, 2)), 2 * np.pi * ((t.dayofyear + 10) / 365.25), lat, lon, rng)
            for j, lev in enumerate((500, 700, 850)):
                for v in "ztuvq":
                    data[v][k, j] = f[(v, lev)]
        # pieces: every third request is stored as two files (split by year for multi-year requests, else by day)
        if req["tag"] != "apr01" and i % 3 == 0:
            if len(req["years"]) > 1:
                mid = req["years"][len(req["years"]) // 2]
                first = times.year < mid
            else:
                first = times.day <= 15
            pieces = [(req["tag"] + ".a", first), (req["tag"] + ".b", ~first)]
        else:
            pieces = [(req["tag"], np.ones(len(times), bool))]
        for tag, mask in pieces:
            path = era5.bulk_path(cfg, tag)
            idx = np.where(mask)[0]
            if grib:
                _write_grib(path, times[idx], {v: a[idx] for v, a in data.items()}, lat, lon)
            else:
                ds = xr.Dataset(
                    {v: (("valid_time", "pressure_level", "latitude", "longitude"), a[idx]) for v, a in data.items()},
                    coords={"valid_time": times[idx], "pressure_level": [500, 700, 850], "latitude": lat, "longitude": lon % 360})
                if tag == expver_tag:
                    split = len(idx) // 2
                    exp = np.array(["0001", "0005"])
                    parts = []
                    for e, sl in zip(exp, (slice(0, split), slice(split, None))):
                        full = ds.copy(deep=True)
                        m2 = np.zeros(len(idx), bool); m2[sl] = True
                        for v in full.data_vars:
                            full[v] = full[v].where(xr.DataArray(m2, dims="valid_time"))
                        parts.append(full)
                    ds = xr.concat(parts, dim=xr.DataArray(exp, dims="expver", name="expver")).transpose(
                        "valid_time", "expver", "pressure_level", "latitude", "longitude")
                ds.to_netcdf(path)
            files.append(path)
    return files
