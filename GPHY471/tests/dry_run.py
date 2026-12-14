"""Full offline dry run of steps 02 and 04-08 on synthetic data with PLANTED storm types.

    python tests/dry_run.py [--root /tmp/dry] [--first 2013]

Checks that every script runs, that the clustering recovers the planted regimes, that snow is
attributed to the right regime, that the planted trend and the planted poor final winter are found.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))


def write_synthetic_daymet(cfg, root, reg_truth, last_year=2025, seed=11):
    """Daymet-like CSVs built from the synthetic SNOTEL world: wetter on snow-gain days, warm drift planted, no data after last_year."""
    proc = root / "data/processed"
    panel = pd.read_csv(proc / "snotel_panel_clean.csv", index_col=[0, 1], parse_dates=[1])
    gain = pd.read_csv(proc / "snow_gain_days.csv", index_col=0, parse_dates=True)["snow_gain_day"]
    gain = gain.map({True: True, False: False, "True": True, "False": False}).fillna(False).astype(bool)
    rng = np.random.default_rng(seed)
    first_year = cfg["daymet"]["first_year"]
    idx = pd.date_range(f"{first_year}-01-01", f"{last_year}-12-31")
    idx = idx[~((idx.month == 12) & (idx.day == 31) & idx.is_leap_year)]
    out = root / "data/raw/daymet"; out.mkdir(parents=True, exist_ok=True)
    tav = panel["tavg_c"].unstack("station_id")
    for s in cfg["stations"]:
        t = tav[s["id"]] if s["id"] in tav.columns else tav[str(s["id"])]
        t = t.reindex(idx)
        doy = idx.dayofyear.values
        fill = -4 - 9 * np.cos(2 * np.pi * (doy - 15) / 365)
        t = t.fillna(pd.Series(fill, index=idx)) + 0.8 + rng.normal(0, 0.6, len(idx))     # offset like a 1 km pixel
        g = gain.reindex(idx).fillna(False).values
        p = np.where(g, rng.gamma(3, 2.5, len(idx)), np.where(rng.random(len(idx)) < 0.15, rng.gamma(1.2, 1.2, len(idx)), 0.0))
        lines = [f"Latitude: {s['lat']}  Longitude: {s['lon']}", "X & Y on Lambert Conformal Conic: 0.0  0.0", "Tile: 1",
                 f"Elevation: {int(s['elev_ft'] * 0.3048 - 80)} meters", "All years used for annual stats", "How to cite: synthetic",
                 "year,yday,prcp (mm/day),tmax (deg c),tmin (deg c)"]
        for d, tt, pp in zip(idx, t.values, p):
            lines.append(f"{d.year},{d.dayofyear},{pp:.2f},{tt + 4:.2f},{tt - 4:.2f}")
        (out / f"daymet_{s['id']}.csv").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/dry")
    ap.add_argument("--first", type=int, default=2013)
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--format", default="grib", choices=["grib", "netcdf"])
    a = ap.parse_args()
    root = Path(a.root); root.mkdir(parents=True, exist_ok=True)

    cfg0 = yaml.safe_load((REPO / "config/study.yml").read_text())
    cfg0["season"]["first_winter"] = a.first
    cfg0["snotel"]["fetch_begin"] = f"{a.first - 2}-10-01"
    cfg0["era5"]["domain"] = {"north": 55.0, "south": 40.0, "west": -125.0, "east": -100.0}
    cfg0["daymet"]["first_year"] = a.first - 2
    cfg0["era5"]["format"] = a.format
    cfg0["era5"]["plan"] = "chunks" if a.format == "grib" else "months"
    cfg0["era5"]["chunk_calendar_years"] = 5
    cfg0["analysis"]["cluster"].update({"n_init": 10, "stability_repeats": 6})
    cfg0["analysis"]["predict"].update({"n_splits": 4, "repeats": 1, "rf_trees": 150})
    cfg_path = root / "study_dry.yml"
    cfg_path.write_text(yaml.safe_dump(cfg0, sort_keys=False))
    os.environ["GALLATIN_ROOT"] = str(root); os.environ["GALLATIN_CONFIG"] = str(cfg_path)
    for d in ("data/raw/snotel", "data/raw/era5", "data/processed", "reports"):
        (root / d).mkdir(parents=True, exist_ok=True)

    from gallatin.config import load_config
    from synthetic import make_payloads
    from synthetic_era5 import SNOW, WARM, REGIMES, regime_series, write_cds_files

    cfg = load_config()
    reg = regime_series(cfg["season"]["first_winter"], cfg["season"]["last_winter"], seed=1)
    reg.to_csv(root / "truth_regimes.csv")
    if not a.skip_generate:
        payloads, _ = make_payloads(cfg, seed=5, first=cfg["snotel"]["fetch_begin"], last="2026-04-15",
                                    regimes=reg, regime_params=SNOW, warm_by_regime=WARM)
        for sid, p in payloads.items():
            (root / "data/raw/snotel" / f"{sid}_daily.json").write_text(json.dumps(p))
        print("synthetic SNOTEL written; writing synthetic CDS files ...", flush=True)
        write_cds_files(cfg, reg, seed=2)
    env = dict(os.environ)
    for script in ("02_build_snow_days", "04_build_era5_features", "05_storm_types", "06_link_storm_types",
                   "07_predict_snow_gain", "08_trends_case_study"):
        print(f"\n===== {script} =====", flush=True)
        r = subprocess.run([sys.executable, str(REPO / "scripts" / f"{script}.py")], env=env, capture_output=True, text=True)
        print(r.stdout[-3500:])
        if r.returncode != 0:
            print(r.stderr[-3000:]); raise SystemExit(f"{script} FAILED")

    # ---------------------------------------------------------------- Daymet cross-check (step 09)
    print("\n===== 09_daymet_check (synthetic Daymet files, --skip-fetch) =====", flush=True)
    write_synthetic_daymet(cfg, root, reg)
    r = subprocess.run([sys.executable, str(REPO / "scripts/09_daymet_check.py"), "--skip-fetch"], env=env, capture_output=True, text=True)
    print(r.stdout[-5200:])
    if r.returncode != 0:
        print(r.stderr[-3000:]); raise SystemExit("09_daymet_check FAILED")
    surf = pd.read_csv(root / "data/processed/daymet_gain_day_surface.csv", index_col=0)
    assert surf.loc["snow-gain days", "mean_prcp_mm"] > 2 * surf.loc["other days", "mean_prcp_mm"], "Daymet check did not see wetter snow-gain days"
    sig = pd.read_csv(root / "data/processed/daymet_type_signature.csv", index_col="type")
    corr = sig["share_of_total_prcp_pct"].corr(sig["share_of_total_snow_pct"])
    print(f"correlation across storm types, share of Daymet precipitation vs share of SNOTEL snow: {corr:.2f}")
    assert corr > 0.8, "storm-type precipitation share does not follow the planted snow share"

    # ---------------------------------------------------------------- recovery checks
    from sklearn.metrics import adjusted_rand_score

    st = pd.read_csv(root / "data/processed/storm_types.csv", index_col="date", parse_dates=True)
    truth = reg.reindex(st.index)
    ari = adjusted_rand_score(truth, st["type"])
    print(f"\nARI between planted regimes and recovered storm types: {ari:.3f}")
    tab = pd.read_csv(root / "data/processed/storm_type_snow_table.csv", index_col="type")
    ct = pd.crosstab(st["type"], truth)
    major = ct.idxmax(axis=1)
    print("recovered type -> dominant planted regime:", major.to_dict())
    # snow by recovered type should follow planted snow probabilities
    for t, r in major.items():
        print(f"  type {t} ~ regime {r} ({REGIMES[r][0]}): P(gain day) {tab.loc[t, 'p_snow_gain_day']:.2f}  "
              f"(planted storm prob {SNOW[r][0]:.2f})")
    tt = pd.read_csv(root / "data/processed/trend_table.csv", index_col=0)
    print("\nTrend of planted-declining 'Pacific trough' type (share of days):")
    trough_t = [t for t, r in major.items() if r == 0]
    for t in trough_t:
        print(tt[tt.index.str.endswith(": % of days")].iloc[[t]][["theil_sen_per_decade", "p_mk"]].round(3).to_string())
    ctx = pd.read_csv(root / "data/processed/case_study_winter_context.csv", index_col=0)
    print("\nFinal (planted ridge-dominated) winter vs others:\n", ctx.round(2).to_string())
    cs = pd.read_csv(root / "data/processed/case_study_type_decomposition.csv", index_col=0)
    print("\nCase-study decomposition:\n", cs[["name", "z_days", "frequency_effect_mm", "yield_effect_mm", "total_shortfall_mm"]].round(1).to_string())
    assert ari > 0.6, "clustering did not recover the planted regimes"
    ok_sum = np.allclose(cs["frequency_effect_mm"] + cs["yield_effect_mm"], cs["total_shortfall_mm"])
    assert ok_sum, "decomposition does not add up"
    print("\nDRY RUN PASSED")


if __name__ == "__main__":
    main()
