"""Step 5: predict snow-gain days from ERA5 PC scores (logistic regression vs random forest).

Honest evaluation: whole WINTERS are held out together (days within a winter are strongly
autocorrelated, so a random day-level split would leak and flatter every model). Repeated with
different winter-to-fold assignments. PCA and k-means were fit on ERA5 only (no snow labels),
across all winters; that is label-free but still transductive, and is disclosed in the report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_models(cfg: dict, seed: int) -> dict:
    p = cfg["analysis"]["predict"]
    return {
        "baseline (class prior)": lambda: DummyClassifier(strategy="prior"),
        "logistic regression (PCs)": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
        "random forest (PCs)": lambda: RandomForestClassifier(
            n_estimators=p["rf_trees"], min_samples_leaf=p["rf_min_leaf"], max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
    }


def winter_folds(winters: np.ndarray, n_splits: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uw = rng.permutation(np.unique(winters))
    return [np.isin(winters, chunk) for chunk in np.array_split(uw, n_splits)]


def _metrics(y, proba, pred) -> dict:
    return {
        "roc_auc": roc_auc_score(y, proba) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, proba),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "brier": brier_score_loss(y, proba),
    }


def evaluate(X: np.ndarray, y: np.ndarray, winters: np.ndarray, cfg: dict, type_onehot: np.ndarray | None = None):
    """Returns (fold metrics, pooled out-of-fold predictions, permutation importances for the forest)."""
    p = cfg["analysis"]["predict"]
    rows, oof, imps = [], [], []
    feature_sets = {"PCs": X}
    if type_onehot is not None:
        feature_sets["storm type only"] = type_onehot
    for rep in range(p["repeats"]):
        seed = p["seed"] + rep
        folds = winter_folds(winters, p["n_splits"], seed)
        for fi, test in enumerate(folds):
            train = ~test
            for fs_name, F in feature_sets.items():
                models = make_models(cfg, seed)
                for name, ctor in models.items():
                    if fs_name == "storm type only":
                        if not name.startswith("logistic"):
                            continue
                        label = "logistic regression (storm type only)"
                    else:
                        label = name
                    m = ctor()
                    m.fit(F[train], y[train])
                    proba = m.predict_proba(F[test])[:, 1] if hasattr(m, "predict_proba") else np.full(test.sum(), y[train].mean())
                    pred = (proba >= 0.5).astype(int) if label != "baseline (class prior)" else np.zeros(test.sum(), int)
                    rows.append({"model": label, "repeat": rep, "fold": fi, "n_test": int(test.sum()),
                                 "base_rate": float(y[test].mean()), **_metrics(y[test], proba, pred)})
                    if rep == 0:
                        oof.append(pd.DataFrame({"model": label, "idx": np.where(test)[0], "y": y[test], "proba": proba}))
                    if label == "random forest (PCs)":
                        pi = permutation_importance(m, F[test], y[test], scoring="roc_auc", n_repeats=5,
                                                    random_state=seed, n_jobs=-1)
                        imps.append(pd.DataFrame({"pc": np.arange(1, F.shape[1] + 1), "importance": pi.importances_mean,
                                                  "repeat": rep, "fold": fi}))
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True), pd.concat(imps, ignore_index=True)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    g = metrics.groupby("model")
    cols = ["roc_auc", "pr_auc", "balanced_accuracy", "f1", "brier"]
    mean, sd = g[cols].mean(), g[cols].std()
    out = pd.DataFrame(index=mean.index)
    for c in cols:
        out[c] = mean[c].round(3).astype(str) + " ± " + sd[c].round(3).astype(str)
    out["base_rate"] = g["base_rate"].mean().round(3)
    return out


def holdout(X: np.ndarray, y: np.ndarray, winters: np.ndarray, cfg: dict, winter: int) -> pd.DataFrame:
    """Train on every other winter, test on one (the case-study winter): a true out-of-time check."""
    test = winters == winter
    if test.sum() == 0 or y[test].sum() == 0:
        return pd.DataFrame()
    rows = []
    for name, ctor in make_models(cfg, cfg["analysis"]["predict"]["seed"]).items():
        m = ctor().fit(X[~test], y[~test])
        proba = m.predict_proba(X[test])[:, 1]
        pred = (proba >= 0.5).astype(int) if not name.startswith("baseline") else np.zeros(test.sum(), int)
        rows.append({"model": name, "winter": winter, "n_test": int(test.sum()), "base_rate": float(y[test].mean()),
                     **_metrics(y[test], proba, pred)})
    return pd.DataFrame(rows)
