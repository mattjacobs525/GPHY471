#!/usr/bin/env python
"""Analysis step B: PCA -> k-means storm types -> composite maps.

    python scripts/05_storm_types.py            # k chosen by split-half stability
    python scripts/05_storm_types.py --k 5      # force k after looking at the figures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import features, plots, regimes, viz  # noqa: E402
from gallatin.config import load_config, winter_label  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config()
    an = cfg["analysis"]; cl = an["cluster"]
    root = Path(cfg["_root"]); proc, rep = root / "data/processed", root / "reports"

    anom = xr.open_dataset(proc / "era5_anomalies.nc").load()
    dates = pd.DatetimeIndex(anom["date"].values)
    winters = np.asarray(winter_label(dates))
    X, meta, scales = features.feature_matrix(anom, cfg)
    print(f"Feature matrix: {X.shape[0]} days x {X.shape[1]} features")

    n_pc = an["pca_n_components"]
    pca, scores = regimes.fit_pca(X, max(n_pc, 20) if X.shape[0] > 40 else n_pc, cl["seed"])
    ev = pca.explained_variance_ratio_
    pd.DataFrame({"pc": np.arange(1, len(ev) + 1), "explained_pct": 100 * ev, "cumulative_pct": 100 * ev.cumsum()}) \
        .to_csv(proc / "pca_explained_variance.csv", index=False)
    print(f"First {n_pc} PCs explain {100 * ev[:n_pc].sum():.1f}% of daily anomaly variance "
          f"(PC1 {100 * ev[0]:.1f}%, PC2 {100 * ev[1]:.1f}%, PC3 {100 * ev[2]:.1f}%)")
    S = scores[:, :n_pc]
    plots.plot_scree(pca, rep / "fig_pca_scree.png", n_pc)
    plots.plot_pc_maps(pca, meta, cfg, rep / "fig_pc_maps.png")

    ks = list(range(cl["k_min"], cl["k_max"] + 1))
    print("Scanning k ...", flush=True)
    scan = regimes.scan_k(S, ks, cl["n_init"], cl["seed"])
    stab = pd.Series({k: regimes.split_half_stability(S, winters, k, cl["stability_repeats"], cl["n_init"], cl["seed"])
                      for k in ks}, name="split_half_ari")
    table = scan.join(stab)
    table.to_csv(proc / "k_selection.csv")
    print(table.round(3).to_string())
    rec = regimes.choose_k(scan, stab[stab.index >= 3], cl["stability_tolerance"])
    k = a.k or cl["k"] or rec
    print(f"\nRecommended k = {rec} (best silhouette among k whose stability is within {cl['stability_tolerance']} of the best). Using k = {k}.")
    plots.plot_k_selection(scan, stab, k, rep / "fig_k_selection.png")

    labels, _ = regimes.kmeans_labels(S, k, cl["n_init"], cl["seed"])
    labels = regimes.order_by_size(labels)

    # does the answer depend on how many PCs we keep?
    sens = {}
    for n2 in sorted({max(4, n_pc - 4), n_pc + 4}):
        if n2 <= scores.shape[1]:
            l2, _ = regimes.kmeans_labels(scores[:, :n2], k, cl["n_init"], cl["seed"])
            sens[n2] = round(adjusted_rand_score(labels, l2), 3)
    print("Agreement (ARI) with clusterings using other numbers of PCs:", sens)

    out = pd.DataFrame(S, index=dates, columns=[f"PC{i + 1}" for i in range(n_pc)])
    out.insert(0, "type", labels); out.insert(0, "winter", winters); out.index.name = "date"
    out.to_csv(proc / "storm_types.csv")
    counts = {t: int((labels == t).sum()) for t in range(k)}
    print("Days per type:", counts)

    comp = regimes.composites(anom, labels)
    comp.to_netcdf(proc / "storm_type_composites.nc")
    plots.plot_composites(comp, counts, cfg, rep / "fig_storm_type_composites.png", names=viz.type_names(cfg, k))
    (proc / "storm_types_meta.json").write_text(json.dumps(
        {"k": k, "recommended_k": rec, "n_pcs": n_pc, "pca_variance_pct": float(100 * ev[:n_pc].sum()),
         "pc_sensitivity_ari": sens, "counts": counts}, indent=2))
    print(f"\nFigures in {rep}: fig_storm_type_composites.png, fig_pc_maps.png, fig_k_selection.png, fig_pca_scree.png")
    print("LOOK AT THE COMPOSITES before accepting k: each type should be a recognisable weather pattern.")


if __name__ == "__main__":
    main()
