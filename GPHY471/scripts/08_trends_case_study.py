#!/usr/bin/env python
"""Analysis step E: trends (Mann-Kendall + Theil-Sen) and the 2025-26 case study.

Snow-side trends use all winters from SNOTEL alone. Storm-type trends and the case study need
the ERA5 outputs of steps 04-06 and are skipped (with a message) if those are not there yet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import link, snowdays, trends, viz  # noqa: E402
from gallatin.config import in_season, load_config, stations_active_for_winter, winter_label, winters  # noqa: E402


def winter_series(cfg, dswe, panel, floor_mm) -> pd.DataFrame:
    """Per-winter SNOTEL series, indexed by winter. 'core' = stations present in every winter."""
    sg, season_days = cfg["snow_gain"], 151
    core = [c for c in dswe.columns if int(c) in stations_active_for_winter(cfg["season"]["first_winter"], cfg)]
    out = {}

    def gain_days(d, thr_in):
        r = snowdays.regional_snow_gain(d, cfg, threshold_in=thr_in)
        defined = r["snow_gain_day"].notna()
        n_gain = r["snow_gain_day"].fillna(False).astype(bool).groupby(r["winter"]).sum()
        n_def = defined.groupby(r["winter"]).sum()
        return (n_gain / n_def.replace(0, np.nan) * season_days)  # scaled to a full 151-day season

    out["snow_gain_days"] = gain_days(dswe, sg["threshold_in"])
    out["snow_gain_days_core"] = gain_days(dswe[core], sg["threshold_in"])
    for thr in (0.2, 0.5):
        out[f"snow_gain_days_{thr}in"] = gain_days(dswe, thr)

    def accum(d):
        a = link.regional_accumulation(d[in_season(d.index)], floor_mm)
        a[d[in_season(d.index)].notna().sum(axis=1) < sg["min_reporting_stations"]] = np.nan
        return a.groupby(winter_label(a.index)).sum(min_count=1)

    out["accumulation_mm"] = accum(dswe)
    out["accumulation_mm_core"] = accum(dswe[core])

    swe = panel["swe_mm"].unstack("station_id")
    swe.columns = [int(c) for c in swe.columns]
    apr1 = swe[[int(c) for c in core]]
    apr1 = apr1[(apr1.index.month == 4) & (apr1.index.day == 1)]
    n_ok = apr1.notna().sum(axis=1)
    a1 = apr1.mean(axis=1)[n_ok >= max(3, int(0.75 * len(core)))]
    out["april1_swe_mm_core"] = pd.Series(a1.values, index=a1.index.year)

    t = panel["tavg_c"].unstack("station_id")
    t = t[[c for c in t.columns if int(c) in [int(x) for x in core]]]
    tm_all = t.mean(axis=1)
    tm = tm_all[in_season(tm_all.index)]
    out["mean_tavg_c_core"] = tm.groupby(winter_label(tm.index)).mean()

    # Snow balance: season totals of SWE gains and SWE losses (mean over core stations of per-station sums of
    # daily rises and drops). Both include sensor noise, but noise is symmetric, so it cancels in the difference.
    dsc = dswe[core]
    dsc = dsc[in_season(dsc.index)]
    wl = winter_label(dsc.index)
    out["swe_gain_all_mm_core"] = dsc.clip(lower=0).groupby(wl).sum(min_count=1).mean(axis=1)
    out["swe_loss_all_mm_core"] = (-dsc.clip(upper=0)).groupby(wl).sum(min_count=1).mean(axis=1)

    # Temperature on snow-gain days: warm snow-gain days are the ones most exposed to rain and quick melt.
    r = snowdays.regional_snow_gain(dswe[core], cfg)
    gd = r.index[r["snow_gain_day"].fillna(False).astype(bool)]
    tg = tm_all.reindex(gd).dropna()
    out["tavg_on_gain_days_c_core"] = tg.groupby(winter_label(tg.index)).mean()
    df = pd.DataFrame(out).reindex(winters(cfg))
    df.index.name = "winter"
    return df


def trend_panel(ax, s, title, ylabel, color, cfg, row, mark_station_changes=False, test_winter=None):
    s = s.dropna()
    ax.plot(s.index, s.values, color=color, lw=1.0, marker="o", ms=3.5, mfc=color, mec="white", mew=0.6)
    if mark_station_changes:
        for yr in (1993, 2000):
            ax.axvline(yr - 0.5, color=viz.GRID, lw=1, ls=":")
    if row and "theil_sen_per_winter" in row and np.isfinite(row.get("theil_sen_per_winter", np.nan)):
        x = np.array([s.index.min(), s.index.max()], float)
        med = np.median(s.values - row["theil_sen_per_winter"] * s.index.values)
        ax.plot(x, med + row["theil_sen_per_winter"] * x, color=viz.INK, lw=1.4, ls="--")
        pf = lambda p: "<0.01" if p < 0.01 else f"{p:.2f}"
        ax.text(0.0, 1.015, f"Theil–Sen {row['theil_sen_per_decade']:+.2f}/decade; p={pf(row['p_mk'])} (Hamed–Rao {pf(row['p_mk_hamed_rao'])})",
                transform=ax.transAxes, va="bottom", fontsize=6.5, color=viz.INK2)
    if test_winter in s.index:
        ax.plot([test_winter], [s[test_winter]], marker="o", ms=8, mfc="none", mec=viz.INK, mew=1.2)
    ax.set_title(title, fontsize=9, pad=14); ax.set_ylabel(ylabel, fontsize=8)


def main():
    cfg = load_config()
    tr = cfg["analysis"]["trend"]
    root = Path(cfg["_root"]); proc, rep = root / "data/processed", root / "reports"
    dswe = pd.read_csv(proc / "station_dswe.csv", index_col=0, parse_dates=True)
    dswe.columns = [int(c) for c in dswe.columns]
    panel = pd.read_csv(proc / "snotel_panel_clean.csv", index_col=[0, 1], parse_dates=[1])
    f = proc / "noise_floor.json"
    floor = json.loads(f.read_text())["floor_mm"] if f.exists() else \
        snowdays.noise_floor_mm(pd.read_csv(proc / "noise_by_station.csv", index_col=0), cfg)["floor_mm"]
    tw = cfg["test_winter"]

    ws = winter_series(cfg, dswe, panel, floor)
    ws.to_csv(proc / "winter_series_snow.csv")
    print("Per-winter SNOTEL series (first/last rows):")
    print(ws.round(1).iloc[[0, 1, 2, -3, -2, -1]].to_string())

    rows = [trends.trend_row(ws[c], c, tr["alpha"], tr["min_years"]) for c in ws.columns]
    snow_tab = pd.DataFrame(rows).set_index("series")
    snow_tab["family"] = "snow"
    snow_tab.loc[snow_tab.index.str.contains("tavg"), "pct_of_mean_per_decade"] = np.nan   # meaningless for deg C
    # ---------------------------------------------------------------- ERA5-dependent part
    type_tab, case = None, None
    daily_f = proc / "daily_storm_snow.csv"
    if daily_f.exists():
        df = pd.read_csv(daily_f, index_col=0, parse_dates=True)
        days, acc = link.per_winter(df)
        names = viz.type_names(cfg, days.shape[1])
        n_season = df.groupby("winter").size()
        full = n_season[n_season >= 0.9 * 151].index          # winters with nearly complete ERA5 coverage
        days, acc = days.loc[days.index.isin(full)], acc.loc[acc.index.isin(full)]
        rows2 = []
        for t in days.columns:
            rows2.append(trends.trend_row(days[t] / n_season.loc[days.index] * 100, f"{names[t]}: % of days", tr["alpha"], tr["min_years"]))
            rows2.append(trends.trend_row(days[t], f"{names[t]}: days", tr["alpha"], tr["min_years"]))
            rows2.append(trends.trend_row(acc[t], f"{names[t]}: snow gained (mm)", tr["alpha"], tr["min_years"]))
        type_tab = pd.DataFrame(rows2).set_index("series")
        type_tab["family"] = "storm types"
        if tw in days.index:
            case = trends.case_study(days, acc, tw)
            case.insert(0, "name", [names[t] for t in case.index])
            case.to_csv(proc / "case_study_type_decomposition.csv")
    else:
        print("\n(No daily_storm_snow.csv yet: storm-type trends and the case study need steps 04-06.)")

    out = pd.concat([snow_tab] + ([type_tab] if type_tab is not None else []))
    # BH-FDR within each family: the many per-type series are tested together
    out["p_mk_fdr"] = np.nan
    out["p_hamed_rao_fdr"] = np.nan
    for fam, idx in out.groupby("family").groups.items():
        out.loc[idx, "p_mk_fdr"] = trends.bh_fdr(out.loc[idx, "p_mk"]).values
        out.loc[idx, "p_hamed_rao_fdr"] = trends.bh_fdr(out.loc[idx, "p_mk_hamed_rao"]).values
    out.to_csv(proc / "trend_table.csv")
    cols = ["n", "mean", "tau", "p_mk", "p_mk_hamed_rao", "p_mk_fdr", "theil_sen_per_decade", "ts_ci_lo", "ts_ci_hi", "pct_of_mean_per_decade"]
    print("\nTrends (Mann-Kendall + Theil-Sen; Theil-Sen CI is per winter):")
    print(out[[c for c in cols if c in out.columns]].round(3).to_string())

    # ---------------------------------------------------------------- 2025-26 snow context
    ctx = []
    for c in ws.columns:
        s = ws[c].dropna()
        if tw in s.index:
            o = s.drop(tw)
            ctx.append({"series": c, "value_2026": s[tw], "mean_other_winters": o.mean(), "z": (s[tw] - o.mean()) / o.std(ddof=1),
                        "rank_low_to_high": int(s.rank(method="min")[tw]), "n_winters": len(s)})
    ctx = pd.DataFrame(ctx).set_index("series")
    ctx.to_csv(proc / "case_study_winter_context.csv")
    print(f"\nWinter {tw - 1}-{str(tw)[2:]} against the other winters:")
    print(ctx.round(2).to_string())
    if case is not None:
        print("\nWhich storm types were missing? (negative = fewer days / less snow than other winters)")
        print(case[["name", "days", "mean_days_other_winters", "z_days", "frequency_effect_mm", "yield_effect_mm", "total_shortfall_mm"]].round(1).to_string())

    # ---------------------------------------------------------------- figures
    viz.style()
    panels = [("snow_gain_days", "Snow-gain days per season", "days"), ("accumulation_mm", "Snow gained (regional mean)", "mm SWE"),
              ("april1_swe_mm_core", "1 April SWE (core stations)", "mm SWE"), ("mean_tavg_c_core", "Mean Nov–Mar temperature (core stations)", "°C"),
              ("snow_gain_days_core", "Snow-gain days, core stations only", "days"), ("accumulation_mm_core", "Snow gained, core stations only", "mm SWE")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.0), sharex=True)
    fig.subplots_adjust(hspace=0.35, wspace=0.28)
    for ax, (c, ttl, yl) in zip(axes.ravel(), panels):
        trend_panel(ax, ws[c], ttl, yl, viz.CATEGORICAL[0], cfg, snow_tab.loc[c].to_dict(), mark_station_changes=("core" not in c and c.startswith(("snow_gain", "accum"))), test_winter=tw)
    fig.text(0.01, -0.01, "Winter labelled by ending year; circled = 2025–26. Dotted lines: stations added (1993, 2000). Dashed: Theil–Sen line; p = Mann–Kendall p-value. "
             "'Core' = the 8 stations reporting in every winter.", fontsize=7.5, color=viz.INK2)
    fig.savefig(rep / "fig_trends_snow.png", bbox_inches="tight"); plt.close(fig)

    if type_tab is not None:
        k = days.shape[1]; ncol = min(4, k); nrow = int(np.ceil(k / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol + 0.6, 2.6 * nrow + 0.6), sharex=True, squeeze=False)
        for ax in axes.ravel()[k:]:
            ax.axis("off")
        for t, ax in zip(days.columns, axes.ravel()):
            s = days[t] / n_season.loc[days.index] * 100
            trend_panel(ax, s, names[t], "% of season's days", viz.type_color(t), cfg, type_tab.loc[f"{names[t]}: % of days"].to_dict(), test_winter=tw)
        fig.text(0.01, -0.01, "Share of each winter's days (Nov–Mar) in each storm type. Circled = 2025–26. Dashed: Theil–Sen line; p = Mann–Kendall p-value.", fontsize=7.5, color=viz.INK2)
        fig.savefig(rep / "fig_trends_storm_types.png", bbox_inches="tight"); plt.close(fig)

    if case is not None:
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
        y = np.arange(k)[::-1]
        ax[0].barh(y, case["z_days"], color=[viz.type_color(t) for t in case.index], height=0.6)
        ax[0].axvline(0, color=viz.INK2, lw=0.8)
        ax[0].set_yticks(y); ax[0].set_yticklabels(case["name"], fontsize=8)
        ax[0].set_xlabel("standard deviations from other winters"); ax[0].set_title(f"{tw - 1}–{str(tw)[2:]} days in each storm type")
        h = 0.36
        ax[1].barh(y + h / 2, case["frequency_effect_mm"], height=h, color=viz.INK, label="more/fewer days (frequency)")
        ax[1].barh(y - h / 2, case["yield_effect_mm"], height=h, color="#b8b8b8", label="more/less snow per day (yield)")
        ax[1].axvline(0, color=viz.INK2, lw=0.8)
        ax[1].plot(case["total_shortfall_mm"], y, "D", mfc="white", mec=viz.INK, mew=1.1, ms=6, label="net effect")
        ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_xlabel("mm SWE vs expected from other winters")
        ax[1].set_title("Where the snow difference came from")
        lo, hi = ax[1].get_xlim(); ax[1].set_xlim(lo, hi + 0.45 * (hi - lo))  # room for the legend at the right, beside the lowest type
        ax[1].legend(loc="lower right", fontsize=7.5, frameon=False)
        fig.savefig(rep / "fig_case_study_2026.png", bbox_inches="tight"); plt.close(fig)
    print(f"\nWrote trend_table.csv, case_study_*.csv and figures in {rep}")


if __name__ == "__main__":
    main()
