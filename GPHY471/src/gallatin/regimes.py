"""PCA, k-means storm types, choice of k, composites."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score


def fit_pca(X: np.ndarray, n_components: int, seed: int = 0):
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    scores = pca.fit_transform(X)
    return pca, scores


def kmeans_labels(scores: np.ndarray, k: int, n_init: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(scores)
    return km.labels_, km.cluster_centers_


def scan_k(scores: np.ndarray, ks: list[int], n_init: int, seed: int) -> pd.DataFrame:
    rows = []
    for k in ks:
        labels, _ = kmeans_labels(scores, k, n_init, seed)
        km_inertia = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(scores).inertia_
        rows.append({
            "k": k, "inertia": km_inertia,
            "silhouette": silhouette_score(scores, labels, sample_size=min(4000, len(scores)), random_state=seed),
            "calinski_harabasz": calinski_harabasz_score(scores, labels),
            "davies_bouldin": davies_bouldin_score(scores, labels),
            "smallest_cluster_pct": 100 * np.bincount(labels).min() / len(labels),
        })
    return pd.DataFrame(rows).set_index("k")


def split_half_stability(scores: np.ndarray, winters: np.ndarray, k: int, repeats: int, n_init: int, seed: int) -> float:
    """Mean adjusted Rand index between two clusterings fit on random disjoint halves of the WINTERS,
    each then applied to all days. 1 = identical storm-type assignment; ~0 = unrelated."""
    rng = np.random.default_rng(seed)
    uw = np.unique(winters)
    aris = []
    for _ in range(repeats):
        perm = rng.permutation(uw)
        a, b = perm[: len(perm) // 2], perm[len(perm) // 2:]
        ka = KMeans(k, n_init=max(5, n_init // 5), random_state=int(rng.integers(1e9))).fit(scores[np.isin(winters, a)])
        kb = KMeans(k, n_init=max(5, n_init // 5), random_state=int(rng.integers(1e9))).fit(scores[np.isin(winters, b)])
        aris.append(adjusted_rand_score(ka.predict(scores), kb.predict(scores)))
    return float(np.mean(aris))


def choose_k(scan: pd.DataFrame, stability: pd.Series, tol: float) -> int:
    """Among the k whose split-half stability is within `tol` of the best (i.e. the storm types are
    reproducible), take the one with the highest silhouette (best-separated clusters). Using
    stability first stops a high silhouette at a tiny k from winning on its own; using silhouette
    second breaks the common tie when several k are all perfectly stable."""
    ok = stability[stability >= stability.max() - tol].index
    return int(scan.loc[ok, "silhouette"].idxmax())


def order_by_size(labels: np.ndarray) -> np.ndarray:
    """Relabel clusters 0..k-1 by descending size so labels are reproducible and neutral."""
    order = np.argsort(-np.bincount(labels))
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[x] for x in labels])


def composites(anom, labels: np.ndarray):
    """Mean anomaly (physical units) of each storm type."""
    import xarray as xr

    lab = xr.DataArray(labels, dims="date", coords={"date": anom["date"]}, name="type")
    return anom.groupby(lab).mean("date")
