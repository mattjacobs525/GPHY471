"""Step 6: Mann-Kendall + Theil-Sen trends, FDR control, and the 2025-26 case-study decomposition."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pymannkendall as mk
from scipy import stats


def trend_row(series: pd.Series, name: str, alpha: float = 0.05, min_years: int = 10) -> dict:
    s = series.dropna()
    if len(s) < min_years or s.nunique() < 3:
        return {"series": name, "n": len(s), "note": "too few/constant values"}
    orig = mk.original_test(s.values, alpha=alpha)
    hr = mk.hamed_rao_modification_test(s.values, alpha=alpha)   # allows for winter-to-winter autocorrelation
    ts = stats.theilslopes(s.values, s.index.values.astype(float), 0.95)
    return {
        "series": name, "n": len(s), "mean": float(s.mean()),
        "trend": orig.trend, "tau": float(orig.Tau), "p_mk": float(orig.p),
        "p_mk_hamed_rao": float(hr.p), "trend_hamed_rao": hr.trend,
        "theil_sen_per_winter": float(ts[0]), "ts_ci_lo": float(ts[2]), "ts_ci_hi": float(ts[3]),
        "theil_sen_per_decade": float(10 * ts[0]),
        "pct_of_mean_per_decade": float(100 * 10 * ts[0] / s.mean()) if s.mean() != 0 else np.nan,
    }


def bh_fdr(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (many series are tested at once)."""
    p = p.astype(float)
    ok = p.notna()
    out = pd.Series(np.nan, index=p.index)
    vals = p[ok].values
    order = np.argsort(vals)
    ranked = vals[order] * len(vals) / (np.arange(len(vals)) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty_like(adj)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def case_study(days: pd.DataFrame, acc: pd.DataFrame, winter: int) -> pd.DataFrame:
    """Which storm types were missing, and did frequency or productivity cause the shortfall?

    accumulation(type) = days(type) x yield_per_day(type). Versus the other winters:
      frequency effect = (days - mean days) x pooled yield
      yield effect     = days x (this winter's yield - pooled yield)
    and the two sum exactly to (accumulation - expected accumulation).
    """
    others = days.index != winter
    n_bar = days[others].mean()
    y_bar = acc[others].sum() / days[others].sum().replace(0, np.nan)
    n_c = days.loc[winter]
    a_c = acc.loc[winter]
    y_c = (a_c / n_c.replace(0, np.nan)).fillna(0.0)
    sd = days[others].std(ddof=1).replace(0, np.nan)
    out = pd.DataFrame({
        "days": n_c, "mean_days_other_winters": n_bar, "z_days": (n_c - n_bar) / sd,
        "rank_days_low_to_high": days.rank(method="min").loc[winter].astype(int),
        "yield_mm_per_day": y_c, "pooled_yield_mm_per_day": y_bar,
        "accum_mm": a_c, "expected_accum_mm": n_bar * y_bar,
    })
    out["frequency_effect_mm"] = (n_c - n_bar) * y_bar
    out["yield_effect_mm"] = n_c * (y_c - y_bar)
    out["total_shortfall_mm"] = out["accum_mm"] - out["expected_accum_mm"]
    return out
