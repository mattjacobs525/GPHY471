"""Report figures. Maps use cartopy coastlines/states if installed, plain axes otherwise."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import viz

BOZEMAN = (-111.04, 45.68)


_USE_CARTOPY = True


def _axes_grid(nrows, ncols, extent, figsize):
    try:
        if not _USE_CARTOPY:
            raise ImportError
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                                 subplot_kw={"projection": ccrs.PlateCarree()},
                                 gridspec_kw={"wspace": 0.3, "hspace": 0.25})
        for ax in axes.ravel():
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            ax.coastlines(linewidth=0.5, color=viz.INK2)
            ax.add_feature(cfeature.STATES, linewidth=0.25, edgecolor=viz.INK2)
        return fig, axes, {"transform": ccrs.PlateCarree()}
    except Exception:
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                                 gridspec_kw={"wspace": 0.3, "hspace": 0.25})
        for ax in axes.ravel():
            ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3]); ax.grid(False)
        return fig, axes, {}


def _plot_composites(comp, counts, cfg, path, names=None):
    """Rows: Z500 anomaly + 700 hPa wind anomaly; T850 anomaly; q700 anomaly. Columns: storm types.
    One symmetric colour scale per row, shared by every type, so types are directly comparable."""
    viz.style()
    d = cfg["era5"]["domain"]
    extent = (d["west"], d["east"], d["south"], d["north"])
    types = list(comp["type"].values)
    n = len(types)
    lon, lat = comp["longitude"].values, comp["latitude"].values
    rows = [
        ("500 hPa height anomaly (m) + 700 hPa wind anomaly", comp["geopotential"].sel(level=500) / 9.80665, "m"),
        ("850 hPa temperature anomaly (K)", comp["temperature"].sel(level=850), "K"),
        ("700 hPa specific humidity anomaly (g/kg)", comp["specific_humidity"].sel(level=700) * 1000, "g/kg"),
    ]
    fig, axes, kw = _axes_grid(3, n, extent, (2.9 * n + 1.2, 8.2))
    total = sum(counts.values())
    for r, (title, field, unit) in enumerate(rows):
        lim = viz.sym_limits([field.values])
        for c, t in enumerate(types):
            ax = axes[r, c]
            im = ax.pcolormesh(lon, lat, field.sel(type=t).values, cmap=viz.DIVERGING, vmin=-lim, vmax=lim,
                               shading="auto", **kw)
            if r == 0:
                u = comp["u_component_of_wind"].sel(level=700, type=t).values
                v = comp["v_component_of_wind"].sel(level=700, type=t).values
                s = 3
                ax.quiver(lon[::s], lat[::s], u[::s, ::s], v[::s, ::s], color=viz.INK, width=0.004,
                          scale=None, **kw)
                nm = names[t] if names else f"Type {t + 1}"
                ax.text(0.0, 1.135, "■", color=viz.type_color(t), transform=ax.transAxes, fontsize=11, va="bottom")
                ax.text(0.07, 1.06, f"{nm}\n(n={counts[t]}, {100 * counts[t] / total:.0f}% of days)",
                        transform=ax.transAxes, fontsize=8.5, va="bottom", color=viz.INK, linespacing=1.25)
            ax.plot(*BOZEMAN, marker="*", color=viz.INK, markersize=8, markeredgecolor="white", **kw)
            if c == 0:
                ax.set_ylabel(title, fontsize=7.5)
        cb = fig.colorbar(im, ax=axes[r, :].tolist(), shrink=0.85, pad=0.01, aspect=22)
        cb.set_label(unit, color=viz.INK2); cb.outline.set_visible(False)
    fig.suptitle("Storm-type composites: mean anomaly on days assigned to each type (star = Bozeman)",
                 x=0.01, ha="left", fontsize=11, color=viz.INK)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def _plot_pc_maps(pca, meta, cfg, path, n=3):
    viz.style()
    d = cfg["era5"]["domain"]
    extent = (d["west"], d["east"], d["south"], d["north"])
    sel = (meta["var"] == "geopotential") & (meta["level"] == 500)
    lat = np.sort(meta.loc[sel, "lat"].unique()); lon = np.sort(meta.loc[sel, "lon"].unique())
    fig, axes, kw = _axes_grid(1, n, extent, (3.6 * n, 3.2))
    for i in range(n):
        load = pca.components_[i][sel.values].reshape(len(lat), len(lon))
        lim = np.nanmax(np.abs(load))
        im = axes[0, i].pcolormesh(lon, lat, load, cmap=viz.DIVERGING, vmin=-lim, vmax=lim, shading="auto", **kw)
        axes[0, i].set_title(f"PC{i + 1}: {100 * pca.explained_variance_ratio_[i]:.1f}% of variance")
        axes[0, i].plot(*BOZEMAN, marker="*", color=viz.INK, markersize=8, markeredgecolor="white", **kw)
    fig.suptitle("Leading patterns (500 hPa height loadings)", x=0.01, ha="left", fontsize=11)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_k_selection(scan, stab, k, path):
    viz.style()
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    ax[0].plot(scan.index, scan["inertia"], marker="o", color=viz.CATEGORICAL[0]); ax[0].set_title("Within-cluster variance")
    ax[1].plot(scan.index, scan["silhouette"], marker="o", color=viz.CATEGORICAL[0]); ax[1].set_title("Silhouette")
    ax[2].plot(stab.index, stab.values, marker="o", color=viz.CATEGORICAL[0]); ax[2].set_title("Split-half stability (ARI)")
    for a in ax:
        a.axvline(k, color=viz.INK2, lw=1, ls="--"); a.set_xlabel("number of storm types (k)")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_scree(pca, path, n_keep):
    viz.style()
    ev = pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(np.arange(1, len(ev) + 1), ev, color=viz.CATEGORICAL[0], width=0.7)
    ax.axvline(n_keep + 0.5, color=viz.INK2, ls="--", lw=1)
    ax.set_xlabel("principal component"); ax.set_ylabel("% of variance")
    ax.set_title(f"First {n_keep} PCs explain {ev[:n_keep].sum():.0f}% of variance")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def _with_fallback(fn):
    """Maps look better with cartopy coastlines, but a missing package or no internet (Natural Earth
    files are fetched on first use) must never stop the analysis: retry with plain axes."""
    def wrapper(*a, **k):
        global _USE_CARTOPY
        try:
            return fn(*a, **k)
        except Exception as exc:  # noqa: BLE001
            plt.close("all")
            print(f"  (map drawn without coastlines: {type(exc).__name__}: {str(exc)[:80]})")
            _USE_CARTOPY = False
            return fn(*a, **k)
    return wrapper


plot_composites = _with_fallback(_plot_composites)
plot_pc_maps = _with_fallback(_plot_pc_maps)
