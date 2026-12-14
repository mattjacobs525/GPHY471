"""Synthetic AWDB-style data with KNOWN storm days, to test the pipeline end to end offline.

Model: a regional storm process drives all stations (scaled by a per-station factor);
SWE is recorded in 0.1-inch steps; dry days carry +/-1 quantum jitter; some days are
missing; a few glitches are injected; stations start on their real start dates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

IN = 25.4


def make_payloads(cfg: dict, seed: int = 0, first="1990-10-01", last="2026-04-15", regimes=None, regime_params=None, warm_by_regime=None):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(first, last, freq="D")
    month = dates.month
    in_season = (month >= 11) | (month <= 3)
    # regional storm amounts (mm of SWE at scale 1.0); 0 = no storm
    storm = np.where(in_season & (rng.random(len(dates)) < 0.20), rng.gamma(2.0, 9.0, len(dates)), 0.0)
    if regimes is not None:
        # storms driven by a planted circulation regime per day: {regime: (probability, gamma shape, gamma scale)}
        reg = regimes.reindex(dates).fillna(-1).astype(int).values
        storm = np.zeros(len(dates))
        for r, (pr, shape, scale) in regime_params.items():
            m = in_season & (reg == r)
            storm[m] = np.where(rng.random(m.sum()) < pr, rng.gamma(shape, scale, m.sum()), 0.0)
    warm = rng.normal(-4, 5, len(dates)) + 6 * (month >= 3)          # degC
    if regimes is not None and warm_by_regime:
        warm = warm + np.array([warm_by_regime.get(int(r), 0.0) for r in reg])
    truth = pd.DataFrame({"storm_mm": storm}, index=dates)
    payloads = {}
    for s in cfg["stations"]:
        scale = rng.uniform(0.7, 1.4)
        start = pd.Timestamp(s["start"] + "-01")
        d = dates[dates >= start]
        st = storm[dates >= start] * scale * rng.uniform(0.8, 1.2, len(d))
        t = warm[dates >= start] + rng.normal(0, 1.5, len(d))
        swe_true = np.zeros(len(d)); prec = np.zeros(len(d))
        cur, pacc = 0.0, 0.0
        for i, dt in enumerate(d):
            if dt.month == 10 and dt.day == 1:
                pacc = 0.0                                              # PREC resets each water year
            melt = 0.0
            if t[i] > 0 or dt.month in (4, 5):
                melt = min(cur, rng.uniform(0, 6) + 1.5 * max(t[i], 0))
            if dt.month in (7, 8, 9, 10) and cur > 0:
                melt = cur
            cur = max(cur + st[i] - melt, 0.0)
            pacc += st[i] if st[i] > 0 else 0.0
            swe_true[i], prec[i] = cur, pacc
        jitter = rng.choice([-1, 0, 0, 0, 1], len(d)) * 2.54 * (swe_true > 0)
        swe_obs = np.round((swe_true + jitter) / 2.54) * 2.54
        swe_obs = np.maximum(swe_obs, 0)
        prec_obs = np.round(prec / 2.54) * 2.54
        miss = rng.random(len(d)) < 0.02
        vals = lambda arr, conv: [{"date": x.strftime("%Y-%m-%d"), "value": (None if m else round(float(v) / conv, 2)), "qcFlag": "V"}
                                   for x, v, m in zip(d, arr, miss)]
        pre = {"date": d.strftime("%Y-%m-%d")}
        el = lambda code, unit, arr, conv: {"stationElement": {"elementCode": code, "ordinal": 1, "storedUnitCode": unit},
                                            "values": vals(arr, conv)}
        tf = t * 9 / 5 + 32
        payloads[s["id"]] = [{"stationTriplet": f"{s['id']}:MT:SNTL", "data": [
            el("WTEQ", "in", swe_obs, IN), el("PREC", "in", prec_obs, IN), el("SNWD", "in", swe_obs * 4, IN),
            {"stationElement": {"elementCode": "TAVG", "ordinal": 1, "storedUnitCode": "degF"},
             "values": [{"date": x.strftime("%Y-%m-%d"), "value": round(float(v), 1)} for x, v in zip(d, tf)]},
        ]}]
    return payloads, truth
