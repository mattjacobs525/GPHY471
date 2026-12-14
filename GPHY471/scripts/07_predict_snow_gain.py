#!/usr/bin/env python
"""Analysis step D: can ERA5 circulation predict snow-gain days? Logistic regression vs random forest.

Evaluation holds out whole winters. Writes data/processed/prediction_*.csv and reports/fig_prediction.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import predict, viz  # noqa: E402
from gallatin.config import load_config  # noqa: E402


def main():
    cfg = load_config()
    root = Path(cfg["_root"]); proc, rep = root / "data/processed", root / "reports"
    t = pd.read_csv(proc / "storm_types.csv", index_col="date", parse_dates=True)
    g = pd.read_csv(proc / "snow_gain_days.csv", index_col=0, parse_dates=True)
    lab = g["snow_gain_day"].astype(object).map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).reindex(t.index)
    keep = lab.notna()
    t, y = t[keep], lab[keep].astype(int).values
    pcs = [c for c in t.columns if c.startswith("PC")]
    X, winters = t[pcs].values, t["winter"].values
    k = int(t["type"].max()) + 1
    onehot = np.eye(k)[t["type"].values]
    print(f"{len(y)} days, {y.mean():.1%} snow-gain days, {len(np.unique(winters))} winters; {len(pcs)} PCs; {k} storm types")

    metrics, oof, imps = predict.evaluate(X, y, winters, cfg, type_onehot=onehot)
    summ = predict.summarize(metrics)
    metrics.to_csv(proc / "prediction_fold_metrics.csv", index=False)
    summ.to_csv(proc / "prediction_summary.csv")
    print("\nWinter-held-out cross-validation (mean ± SD across folds x repeats):")
    print(summ.to_string())

    hw = cfg["test_winter"]
    ho = predict.holdout(X, y, winters, cfg, hw)
    if len(ho):
        ho.to_csv(proc / "prediction_holdout_winter.csv", index=False)
        print(f"\nTrain on all other winters, test on {hw}:")
        print(ho.round(3).to_string(index=False))

    pi = imps.groupby("pc")["importance"].agg(["mean", "std"])
    pi.to_csv(proc / "prediction_pc_importance.csv")

    # ---- figure
    viz.style()
    order = ["baseline (class prior)", "logistic regression (storm type only)", "logistic regression (PCs)", "random forest (PCs)"]
    order = [m for m in order if m in metrics["model"].unique()]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    colors = {"baseline (class prior)": viz.INK2, "logistic regression (storm type only)": viz.CATEGORICAL[3],
              "logistic regression (PCs)": viz.CATEGORICAL[0], "random forest (PCs)": viz.CATEGORICAL[1]}
    for a, met, ttl in [(ax[0], "roc_auc", "ROC AUC (0.5 = chance)"), (ax[1], "pr_auc", "Precision-recall AUC (baseline = base rate)")]:
        for i, m in enumerate(order):
            v = metrics.loc[metrics["model"] == m, met].values
            a.barh(len(order) - 1 - i, v.mean(), xerr=v.std(ddof=1), color=colors[m], height=0.6,
                   error_kw={"ecolor": viz.INK, "elinewidth": 0.8, "capsize": 2})
        a.set_yticks(range(len(order))); a.set_yticklabels([m for m in order][::-1] if a is ax[0] else [], fontsize=8)
        a.set_title(ttl); a.set_xlim(0, 1)
    ax[1].axvline(metrics["base_rate"].mean(), color=viz.INK2, ls="--", lw=1)
    top = pi["mean"].reindex(range(1, len(pcs) + 1))
    ax[2].bar(top.index, top.values, color=viz.CATEGORICAL[1], width=0.7)
    ax[2].set_xlabel("principal component"); ax[2].set_title("Forest: drop in AUC when PC shuffled")
    ax[2].set_xticks(top.index)
    fig.text(0.01, -0.07, "Whole winters held out together; bars = mean across folds and repeats, whiskers = 1 SD. "
             "PCA/k-means were fit on ERA5 only (no snow data) across all winters.", fontsize=7.5, color=viz.INK2)
    fig.savefig(rep / "fig_prediction.png", bbox_inches="tight"); plt.close(fig)
    print(f"\nWrote {rep / 'fig_prediction.png'}")


if __name__ == "__main__":
    main()
