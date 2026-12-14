#!/usr/bin/env python
"""Step 9 (extra, from the 4 Dec comment): Daymet cross-checks.

    python scripts/09_daymet_check.py                # download the 10 pixels (needs internet, ~1 minute), then analyse
    python scripts/09_daymet_check.py --skip-fetch   # analyse files already downloaded
    python scripts/09_daymet_check.py --fetch-only

Needs steps 01-02 (SNOTEL). The storm-type part also needs step 05 (storm_types.csv) and is skipped with a message
until that exists, so this script can be run before and after the ERA5 steps.

Daymet's inputs include the SNOTEL stations, so checks 1-2 test consistency, not independent truth. Daymet SWE is not used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import daymet, trends, viz  # noqa: E402
from gallatin.config import in_season, load_config, stations_active_for_winter, winter_label  # noqa: E402


def trend_panel(ax, series: dict, title: str, ylabel: str):
    """series: label -> (pd.Series, colour). Thin line + marker per series, Theil-Sen dashed, slope printed."""
    lines = []
    for label, (s, color) in series.items():
        s = s.dropna()
        if len(s) < 3:
            continue
        ax.plot(s.index, s.values, color=color, lw=1.0, marker="o", ms=3, mfc=color, mec="white", mew=0.5, label=label)
        row = trends.trend_row(s, label)
        if "theil_sen_per_winter" in row:
            x = np.array([s.index.min(), s.index.max()], float)
            med = np.median(s.values - row["theil_sen_per_winter"] * s.index.values)
            ax.plot(x, med + row["theil_sen_per_winter"] * x, color=color, lw=1.3, ls="--")
            p = row["p_mk"]
            lines.append(f"{label}: {row['theil_sen_per_decade']:+.2f}/decade (p={'<0.01' if p < 0.01 else f'{p:.2f}'})")
    ax.text(0.0, -0.17, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=7.2, color=viz.INK2)   # below the axis: never covers data
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    if len(series) > 1:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.3 * (hi - lo))                     # headroom for the legend
        ax.legend(loc="upper left", fontsize=7.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="download again even if files exist")
    a = ap.parse_args()
    cfg = load_config()
    dm = cfg["daymet"]
    root = Path(cfg["_root"]); proc, rep = root / "data/processed", root / "reports"
    min_n = cfg["snow_gain"]["min_reporting_stations"]

    if not a.skip_fetch:
        print("Downloading Daymet daily data for the 10 SNOTEL pixels (one small request each) ...")
        try:
            daymet.download_all(cfg, force=a.force)
        except daymet.DaymetError as e:
            print(f"\nDaymet download problem: {e}\nNothing is broken on your side; copy this message to me.")
            raise SystemExit(1)
        if a.fetch_only:
            print("Downloaded. Run the same command without --fetch-only to analyse.")
            return

    pix, meta = daymet.load_pixels(cfg)
    ids = [int(s["id"]) for s in cfg["stations"]]
    core = [i for i in ids if i in stations_active_for_winter(cfg["season"]["first_winter"], cfg)]
    last = pix["tavg_c"].dropna(how="all").index.max()
    print(f"Daymet pixels loaded: {len(ids)} stations, daily data to {last.date()}.")

    panel = pd.read_csv(proc / "snotel_panel_clean.csv", index_col=[0, 1], parse_dates=[1])
    sn_t = panel["tavg_c"].unstack("station_id")
    sn_t.columns = [int(c) for c in sn_t.columns]

    # ------------------------------------------------------------ 1. agreement at the pixels
    ag = daymet.agreement_by_station(pix["tavg_c"], sn_t, meta)
    ag.insert(0, "name", [next(s["name"] for s in cfg["stations"] if int(s["id"]) == i) for i in ag.index])
    ag.to_csv(proc / "daymet_agreement_by_station.csv")
    print("\n1) Daily mean temperature, Daymet pixel vs SNOTEL sensor (Nov-Mar). Bias = Daymet minus SNOTEL.")
    ag["n_days"] = ag["n_days"].astype(int)
    print(ag[["name", "n_days", "bias_c_daymet_minus_snotel", "rmse_c", "r_daily", "r_anomaly", "elev_diff_m"]].round(2).to_string())
    print("   (Daymet's mean is (Tmax+Tmin)/2 and a 1 km pixel sits at its own mean elevation, so a constant offset is expected;"
          " the anomaly correlation shows whether the day-to-day variation agrees.)")

    gain = pd.read_csv(proc / "snow_gain_days.csv", index_col=0, parse_dates=True)["snow_gain_day"]
    gain = gain.astype(object).map({True: True, False: False, "True": True, "False": False}).astype("boolean")
    prcp_r, tavg_r = daymet.region_mean(pix["prcp_mm"], min_n), daymet.region_mean(pix["tavg_c"], min_n)
    gain_f = gain.map(lambda v: np.nan if pd.isna(v) else float(v)).astype(float)
    surf, skill = daymet.gain_day_surface(prcp_r, tavg_r, gain_f, dm["wet_day_mm"])
    surf.to_csv(proc / "daymet_gain_day_surface.csv")
    (proc / "daymet_gain_day_agreement.json").write_text(json.dumps(skill, indent=1))
    print(f"\n   Daymet regional weather on SNOTEL snow-gain days vs other days (wet day = regional mean >= {dm['wet_day_mm']} mm):")
    print(surf.round(2).to_string())
    print(f"   {100 * skill['share_of_gain_days_that_are_wet']:.0f}% of snow-gain days are wet days in Daymet; "
          f"{100 * skill['share_of_wet_days_that_are_gain_days']:.0f}% of Daymet wet days are snow-gain days "
          f"(light or warm precipitation need not raise the pillow by the threshold, so the second number can sit well below 100%).")

    # ------------------------------------------------------------ 2. winter series and trends
    ws = daymet.winter_series(pix, core, ids, min_n, dm["wet_day_mm"], cfg["analysis"]["min_winter_coverage"])
    tm = sn_t[[c for c in core if c in sn_t.columns]].mean(axis=1)
    tm = tm[in_season(tm.index)]
    ws["snotel_tavg_c_core"] = tm.groupby(winter_label(tm.index)).mean().reindex(ws.index)
    ws.to_csv(proc / "daymet_winter_series.csv")
    tr = cfg["analysis"]["trend"]
    rows = [trends.trend_row(ws[c], c, tr["alpha"], tr["min_years"]) for c in ws.columns]
    tab = pd.DataFrame(rows).set_index("series")
    tab.loc[tab.index.str.contains("tavg"), "pct_of_mean_per_decade"] = np.nan
    dm_rows = tab.index.str.startswith("daymet")
    tab["p_mk_fdr"] = np.nan
    tab.loc[dm_rows, "p_mk_fdr"] = trends.bh_fdr(tab.loc[dm_rows, "p_mk"]).values      # Daymet series tested together
    tab.to_csv(proc / "daymet_trend_table.csv")
    cols = ["n", "mean", "p_mk", "p_mk_hamed_rao", "p_mk_fdr", "theil_sen_per_decade", "ts_ci_lo", "ts_ci_hi"]
    first_w, last_w = ws["daymet_tavg_c_core"].dropna().index.min(), ws["daymet_tavg_c_core"].dropna().index.max()
    print(f"\n2) Trends in the Daymet winter series, winters {first_w}-{last_w} (Mann-Kendall + Theil-Sen; FDR over the Daymet series):")
    print(tab[[c for c in cols if c in tab.columns]].round(3).to_string())
    print("   (ts_ci_lo / ts_ci_hi are per WINTER: multiply by 10 for per decade.)")
    both = ws[["daymet_tavg_c_core", "snotel_tavg_c_core"]].dropna()
    if len(both) >= 10:
        cmp_ = pd.DataFrame({c: trends.trend_row(both[c], c) for c in both.columns}).T
        print(f"\n   Same winters, same 8 core stations: Daymet vs SNOTEL mean Nov-Mar temperature "
              f"(r between winter means = {both.corr().iloc[0, 1]:.2f}; mean difference Daymet-SNOTEL = {(both.iloc[:, 0] - both.iloc[:, 1]).mean():+.2f} C)")
        print(cmp_[["n", "theil_sen_per_decade", "ts_ci_lo", "ts_ci_hi", "p_mk", "p_mk_hamed_rao"]].astype(float).round(3).to_string())
    if cfg["test_winter"] not in ws["daymet_tavg_c_core"].dropna().index:
        print(f"\n   Winter {cfg['test_winter'] - 1}-{str(cfg['test_winter'])[2:]} is not in Daymet yet (the service runs to the last full calendar year),"
              " so the case study stays SNOTEL + ERA5.")

    viz.style()
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9))
    trend_panel(ax[0], {"SNOTEL (8 core stations)": (ws["snotel_tavg_c_core"], viz.CATEGORICAL[0]),
                        "Daymet (same 8 pixels)": (ws["daymet_tavg_c_core"], viz.CATEGORICAL[1])}, "Mean Nov-Mar temperature", "°C")
    trend_panel(ax[1], {"Daymet (10 pixels)": (ws["daymet_prcp_mm_all10"], viz.CATEGORICAL[1])}, "Nov-Mar precipitation (any phase)", "mm")
    trend_panel(ax[2], {"Daymet (10 pixels)": (ws["daymet_pct_prcp_on_days_above_0c_all10"], viz.CATEGORICAL[1])},
                "Share of precipitation on days with mean temperature above 0 °C", "%")
    fig.text(0.01, -0.14, "Winter labelled by ending year. Dashed: Theil-Sen line. Daymet's inputs include the SNOTEL stations: a consistency check, not independent validation.",
             fontsize=7.5, color=viz.INK2)
    fig.savefig(rep / "fig_daymet_trends.png", bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------ 3. storm types at the surface
    tf = proc / "storm_types.csv"
    if not tf.exists():
        print("\n3) Storm-type surface signature: skipped (storm_types.csv not found; run steps 04-05 first, then rerun with --skip-fetch).")
        print(f"\nWrote daymet_*.csv/json in {proc} and fig_daymet_trends.png in {rep}")
        return
    types = pd.read_csv(tf, index_col="date", parse_dates=True)
    d = pd.DataFrame({"type": types["type"], "prcp_mm": prcp_r.reindex(types.index), "tavg_c": tavg_r.reindex(types.index)})
    d = d[in_season(d.index)]
    d["winter"] = winter_label(d.index).values
    d = d.dropna(subset=["prcp_mm", "tavg_c"])
    cov = daymet.winter_coverage(tavg_r)
    d = d[d["winter"].isin(cov[cov >= cfg["analysis"]["min_winter_coverage"]].index)]     # drop winters Daymet only partly covers
    n_lost = int(types["type"].reindex(d.index).isna().sum()) if len(d) else 0
    sig = daymet.type_signature(d, dm["wet_day_mm"])
    names = viz.type_names(cfg, int(sig.index.max()) + 1)
    sig.insert(0, "name", [names[t] for t in sig.index])
    snow_f = proc / "storm_type_snow_table.csv"
    if snow_f.exists():
        snow = pd.read_csv(snow_f, index_col="type")
        sig = sig.join(snow[["p_snow_gain_day", "share_of_total_snow_pct"]], how="left")
    sig.to_csv(proc / "daymet_type_signature.csv")
    print(f"\n3) Surface weather of each ERA5 storm type from Daymet ({len(d)} days, winters {int(d['winter'].min())}-{int(d['winter'].max())}; "
          f"95% intervals from resampling whole winters):")
    show = [c for c in ["name", "n_days", "mean_prcp_mm_per_day", "pct_wet_days", "share_of_total_prcp_pct", "pct_prcp_on_days_above_0c",
                        "mean_tavg_c", "p_snow_gain_day", "share_of_total_snow_pct"] if c in sig.columns]
    print(sig[show].round(2).to_string())
    if n_lost:
        print(f"   ({n_lost} days had no storm type and were skipped)")

    k = len(sig)
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(k)[::-1]; h = 0.36
    share_days = 100 * sig["n_days"] / sig["n_days"].sum()
    ax[0].barh(y + h / 2, share_days, height=h, color=viz.INK2, alpha=0.55)
    ax[0].barh(y - h / 2, sig["share_of_total_prcp_pct"], height=h, color=[viz.type_color(t) for t in sig.index])
    ax[0].errorbar(sig["share_of_total_prcp_pct"], y - h / 2, xerr=[sig["share_of_total_prcp_pct"] - sig["share_ci_lo"], sig["share_ci_hi"] - sig["share_of_total_prcp_pct"]],
                   fmt="none", ecolor=viz.INK, elinewidth=0.8, capsize=2)
    ax[0].set_yticks(y); ax[0].set_yticklabels(sig["name"], fontsize=8)
    ax[0].set_xlabel("% of season total"); ax[0].set_title("Share of days (gray) vs share of Daymet precipitation (colour)")
    ax[1].barh(y, sig["pct_prcp_on_days_above_0c"], color=[viz.type_color(t) for t in sig.index], height=0.55)
    ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_xlabel("% of the type's precipitation")
    ax[1].set_title("Precipitation falling on days with mean temp above 0 °C")
    fig.savefig(rep / "fig_daymet_types.png", bbox_inches="tight"); plt.close(fig)
    print(f"\nWrote daymet_*.csv/json in {proc} and fig_daymet_trends.png, fig_daymet_types.png in {rep}")


if __name__ == "__main__":
    main()
