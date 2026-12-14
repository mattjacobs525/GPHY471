#!/usr/bin/env python
"""Timeline step 2b (Nov 16-22): QC, measure sensor noise, define snow-gain days, test thresholds.

Reads data/raw/snotel/*.json (from 01_download_snotel.py). Writes to data/processed/:
  snotel_panel_clean.csv        station-day metric panel after QC
  station_dswe.csv              date x station daily SWE change (mm)
  noise_by_station.csv          dry-day dSWE noise statistics
  snow_gain_days.csv            region-day classification at the configured threshold
  threshold_sensitivity.csv     snow-gain-day counts across the threshold grid
  threshold_counts_by_winter.csv
  station_count_by_winter.csv   reporting stations per winter (denominator changes!)
and figures to reports/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import snotel, snowdays  # noqa: E402
from gallatin.config import in_season, in_to_mm, load_config, station_table, winter_label  # noqa: E402


def main():
    cfg = load_config()
    root = Path(cfg["_root"])
    raw, proc, rep = root / "data/raw/snotel", root / "data/processed", root / "reports"
    st = station_table(cfg).set_index("id")

    wides = {}
    for sid in st.index:
        f = raw / f"{sid}_daily.json"
        if not f.exists():
            raise SystemExit(f"Missing {f}. Run scripts/01_download_snotel.py first.")
        wides[sid] = snotel.long_to_wide(snotel.parse_data_response(snotel.load_payload(f)))
    panel = snotel.build_panel(wides)

    clean, qc_rep = snowdays.qc_panel(panel, cfg)
    qc_rep.to_csv(proc / "qc_report.csv")
    clean.to_csv(proc / "snotel_panel_clean.csv")

    dswe = snowdays.daily_swe_change(clean)
    dswe.to_csv(proc / "station_dswe.csv")

    noise = snowdays.estimate_noise(clean, cfg)
    noise.insert(0, "name", st.loc[noise.index, "name"])
    noise.to_csv(proc / "noise_by_station.csv")
    floor = snowdays.noise_floor_mm(noise, cfg)
    import json
    (proc / "noise_floor.json").write_text(json.dumps(floor, indent=2))
    thr_in = cfg["snow_gain"]["threshold_in"]
    thr_mm = in_to_mm(thr_in)
    print("Noise (dry, cold, snow-covered Nov-Mar days):")
    print(noise.round(2).to_string())
    q = f"{cfg['noise']['quantile']:.0%}"
    print(f"\nNoise estimate, pooled across stations ({q} quantile):")
    print(f"  falls on dry days (mirror estimate, real snow cannot hide here): {floor['mirror_quantile_mm']:.2f} mm "
          f"({floor['mirror_quantile_mm'] / 25.4:.2f} in)")
    print(f"  rises on dry days (upper bound; the precipitation gauge misses some snow): "
          f"{floor['pooled_quantile_mm']:.2f} mm ({floor['pooled_quantile_mm'] / 25.4:.2f} in)")
    print(f"  sensor step: {floor['quantum_mm']:.2f} mm ({floor['quantum_mm'] / 25.4:.3f} in)")
    print(f"  => noise floor used: {floor['floor_mm']:.2f} mm ({floor['floor_mm'] / 25.4:.2f} in)")
    if abs(floor["quantum_mm"] - 2.54) > 0.2:
        print(f"WARNING: measured sensor step is {floor['quantum_mm']:.2f} mm, not 0.1 in (2.54 mm). The inch "
              "lattice assumption in config/study.yml (threshold_in, sensitivity_in) needs revisiting.")
    fl = floor["floor_mm"]
    if thr_mm > fl + 0.005:
        verdict = "above the noise floor"
    elif thr_mm >= fl - 0.005:
        verdict = ("equal to the noise floor. That is acceptable: a regional snow-gain day needs at least half of the reporting "
                   "stations to rise by this much on the same day, which noise alone almost never does. Do not go lower than this.")
    else:
        verdict = "BELOW the noise floor: reconsider (single-station noise could create false regional days)"
    print(f"Configured threshold: {thr_in} in ({thr_mm} mm) -> {verdict}")

    gain = snowdays.regional_snow_gain(dswe, cfg)
    gain.to_csv(proc / "snow_gain_days.csv")

    summ, by_winter = snowdays.sensitivity(dswe, cfg, floor["quantum_mm"])
    summ.to_csv(proc / "threshold_sensitivity.csv")
    by_winter.to_csv(proc / "threshold_counts_by_winter.csv")
    print("\nThreshold sensitivity:")
    print(summ.round(2).to_string())

    n_rep = gain["n_reporting"].groupby(gain["winter"]).agg(["min", "max"])
    n_rep.columns = ["min_reporting", "max_reporting"]
    n_rep.to_csv(proc / "station_count_by_winter.csv")

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for sid in noise.index:
        d = dswe[sid][in_season(dswe.index)]
        ax[0].hist(d[(d > -15) & (d < 15)].dropna(), bins=60, histtype="step", alpha=0.6, label=st.loc[sid, "name"])
    ax[0].set(xlabel="daily SWE change (mm)", ylabel="station-days", title="All Nov-Mar dSWE (zoomed)")
    ax[0].axvline(thr_mm, color="k", ls="--", lw=1)
    by_winter.plot(ax=ax[1], alpha=0.7, lw=1.2)
    ax[1].legend(title="threshold (in)", fontsize=7, ncol=2)
    ax[1].set(xlabel="winter", ylabel="snow-gain days",
              title="Snow-gain days by threshold (inches)")
    fig.tight_layout()
    fig.savefig(rep / "snow_gain_noise_and_sensitivity.png", dpi=150)
    print(f"\nWrote outputs to {proc} and {rep}")


if __name__ == "__main__":
    main()
