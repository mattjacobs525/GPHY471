"""Step 4: link storm types to snow. Winter-block bootstrap for uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import in_season, winter_label


def regional_accumulation(dswe: pd.DataFrame, floor_mm: float) -> pd.Series:
    """Regional snow accumulation per day (mm): mean over REPORTING stations of dSWE counted only
    where it exceeds the measured sensor-noise floor (smaller gains are indistinguishable from noise)."""
    g = dswe.where(dswe >= floor_mm, 0.0).where(dswe.notna())
    return g.mean(axis=1)


def regional_tavg(panel: pd.DataFrame) -> pd.Series:
    t = panel["tavg_c"].unstack("station_id")
    return t.mean(axis=1)


def daily_table(types: pd.Series, gain: pd.DataFrame, dswe: pd.DataFrame, panel: pd.DataFrame, floor_mm: float) -> pd.DataFrame:
    """One row per ERA5 day with its storm type and the SNOTEL outcome."""
    df = pd.DataFrame({"type": types})
    df = df.join(gain[["n_reporting", "mean_dswe_mm", "snow_gain_day"]], how="left")
    df["accum_mm"] = regional_accumulation(dswe, floor_mm).reindex(df.index)
    df.loc[df["snow_gain_day"].isna(), "accum_mm"] = np.nan   # too few stations reporting
    df["tavg_c"] = regional_tavg(panel).reindex(df.index)
    df["winter"] = winter_label(df.index).values
    df = df[in_season(df.index)]
    return df


def type_table(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """The four proposal outputs per storm type + CIs from resampling whole winters."""
    types = sorted(df["type"].unique())
    d = df.copy()
    d["defined"] = d["snow_gain_day"].notna()
    d["gain"] = d["snow_gain_day"].fillna(False).astype(bool)
    wins = np.array(sorted(d["winter"].unique()))
    def table(col, how):
        g = d.groupby(["winter", "type"])[col]
        t = g.size() if how == "size" else g.sum()
        return t.unstack(fill_value=0).reindex(index=wins, columns=types, fill_value=0).values.astype(float)

    N, D, G, A = table("type", "size"), table("defined", "sum"), table("gain", "sum"), table("accum_mm", "sum")

    def stats(idx):
        n, dd, g, a = N[idx].sum(0), D[idx].sum(0), G[idx].sum(0), A[idx].sum(0)
        return n, np.where(dd > 0, g / np.maximum(dd, 1), np.nan), a / a.sum() if a.sum() > 0 else np.full_like(a, np.nan), np.where(n > 0, a / np.maximum(n, 1), np.nan)

    n, p, share, yld = stats(np.arange(len(wins)))
    rng = np.random.default_rng(seed)
    bp, bs, by = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(wins), len(wins))
        _, pp, ss, yy = stats(idx)
        bp.append(pp); bs.append(ss); by.append(yy)
    bp, bs, by = (np.array(x) for x in (bp, bs, by))
    lo = lambda x: np.nanpercentile(x, 2.5, axis=0)
    hi = lambda x: np.nanpercentile(x, 97.5, axis=0)
    out = pd.DataFrame({
        "n_days": n.astype(int), "pct_of_days": 100 * n / n.sum(),
        "mean_gain_per_day_mm": yld, "mean_gain_ci_lo": lo(by), "mean_gain_ci_hi": hi(by),
        "p_snow_gain_day": p, "p_ci_lo": lo(bp), "p_ci_hi": hi(bp),
        "share_of_total_snow_pct": 100 * share, "share_ci_lo": 100 * lo(bs), "share_ci_hi": 100 * hi(bs),
    }, index=pd.Index(types, name="type"))
    mean_t = d.groupby("type")["tavg_c"].mean()
    out["mean_tavg_c"] = mean_t.reindex(types).values
    return out


def per_winter(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(days per type, accumulation per type) with winters as rows."""
    days = df.groupby(["winter", "type"]).size().unstack(fill_value=0)
    acc = df.pivot_table(index="winter", columns="type", values="accum_mm", aggfunc="sum", fill_value=0.0)
    return days, acc
