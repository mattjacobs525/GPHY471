#!/usr/bin/env python
"""Analysis step C: which storm types produce the snow? (proposal objective 2 -> 3 bridge)

Writes data/processed/storm_type_snow_table.csv, daily_storm_snow.csv and reports/fig_type_snow.png.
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

from gallatin import link, snowdays, viz  # noqa: E402
from gallatin.config import load_config  # noqa: E402


def load_inputs(cfg):
    proc = Path(cfg["_root"]) / "data/processed"
    types = pd.read_csv(proc / "storm_types.csv", index_col="date", parse_dates=True)
    gain = pd.read_csv(proc / "snow_gain_days.csv", index_col=0, parse_dates=True)
    gain["snow_gain_day"] = gain["snow_gain_day"].astype(object).map({True: True, False: False, "True": True, "False": False}).astype("boolean")
    dswe = pd.read_csv(proc / "station_dswe.csv", index_col=0, parse_dates=True)
    panel = pd.read_csv(proc / "snotel_panel_clean.csv", index_col=[0, 1], parse_dates=[1])
    f = proc / "noise_floor.json"
    if f.exists():
        floor = json.loads(f.read_text())["floor_mm"]
    else:
        floor = snowdays.noise_floor_mm(pd.read_csv(proc / "noise_by_station.csv", index_col=0), cfg)["floor_mm"]
    return types, gain, dswe, panel, floor


def main():
    cfg = load_config()
    root = Path(cfg["_root"]); proc, rep = root / "data/processed", root / "reports"
    types, gain, dswe, panel, floor = load_inputs(cfg)
    df = link.daily_table(types["type"], gain, dswe, panel, floor)
    df.to_csv(proc / "daily_storm_snow.csv")
    k = int(df["type"].max()) + 1
    names = viz.type_names(cfg, k)

    tab = link.type_table(df)
    tab.insert(0, "name", [names[t] for t in tab.index])
    tab.to_csv(proc / "storm_type_snow_table.csv")
    show = tab[["name", "n_days", "pct_of_days", "mean_gain_per_day_mm", "p_snow_gain_day", "share_of_total_snow_pct", "mean_tavg_c"]]
    print(show.round(2).to_string())
    print("\n(Intervals in the CSV: 95% CI from resampling whole winters, 2000 draws.)")
    undefined = int(df["snow_gain_day"].isna().sum())
    print(f"{len(df)} ERA5 days; {undefined} had too few reporting stations and are excluded from probabilities and totals.")

    # ---- figure: how often vs how much snow; and how reliable
    viz.style()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    y = np.arange(k)[::-1]
    h = 0.36
    ax[0].barh(y + h / 2, tab["pct_of_days"], height=h, color=viz.INK2, alpha=0.55, label="share of days")
    ax[0].barh(y - h / 2, tab["share_of_total_snow_pct"], height=h,
               color=[viz.type_color(t) for t in tab.index], label="share of snow gained")
    ax[0].errorbar(tab["share_of_total_snow_pct"], y - h / 2,
                   xerr=[tab["share_of_total_snow_pct"] - tab["share_ci_lo"], tab["share_ci_hi"] - tab["share_of_total_snow_pct"]],
                   fmt="none", ecolor=viz.INK, elinewidth=0.8, capsize=2)
    ax[0].set_yticks(y); ax[0].set_yticklabels([names[t] for t in tab.index], fontsize=8)
    ax[0].set_xlabel("% of season total"); ax[0].set_title("Share of days vs share of snow gained")
    from matplotlib.patches import Patch
    ax[0].set_xlim(0, 64)  # empty space at the right for the legend, clear of every bar and whisker
    ax[0].legend(handles=[Patch(facecolor=viz.INK2, alpha=0.55, label="share of days"),
                          Patch(facecolor=viz.INK, label="share of snow")],
                 loc="upper right", fontsize=7.5, frameon=False)
    ax[1].barh(y, tab["p_snow_gain_day"] * 100, color=[viz.type_color(t) for t in tab.index], height=0.55)
    ax[1].errorbar(tab["p_snow_gain_day"] * 100, y, xerr=[(tab["p_snow_gain_day"] - tab["p_ci_lo"]) * 100, (tab["p_ci_hi"] - tab["p_snow_gain_day"]) * 100],
                   fmt="none", ecolor=viz.INK, elinewidth=0.8, capsize=2)
    ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_xlabel("% of the type's days")
    ax[1].set_title("Days that were snow-gain days")
    ax[2].barh(y, tab["mean_gain_per_day_mm"], color=[viz.type_color(t) for t in tab.index], height=0.55)
    ax[2].errorbar(tab["mean_gain_per_day_mm"], y, xerr=[tab["mean_gain_per_day_mm"] - tab["mean_gain_ci_lo"], tab["mean_gain_ci_hi"] - tab["mean_gain_per_day_mm"]],
                   fmt="none", ecolor=viz.INK, elinewidth=0.8, capsize=2)
    ax[2].set_yticks(y); ax[2].set_yticklabels([]); ax[2].set_xlabel("mm SWE per day (regional mean)")
    ax[2].set_title("Mean snow gained per day")
    fig.text(0.01, -0.07, "Whiskers: 95% interval from resampling whole winters. Snow gained counts only daily SWE rises above "
             f"the {floor / 25.4:.1f}-in sensor-noise floor.", fontsize=7.5, color=viz.INK2)
    fig.savefig(rep / "fig_type_snow.png", bbox_inches="tight"); plt.close(fig)
    print(f"\nWrote {proc / 'storm_type_snow_table.csv'} and {rep / 'fig_type_snow.png'}")


if __name__ == "__main__":
    main()
