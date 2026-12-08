"""
2-D cross-section visualisation with borehole overlays & unconformity lines.

Plots:
  (A) East–West vertical section (Y-slice)
  (B) North–South vertical section (X-slice)
  (C) Horizontal plan view (Z-slice)
  (D) 3-D uncertainty map with top-10 infill drill targets
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from scipy.ndimage import maximum_filter


def plot_cross_sections(
    hi_vol: np.ndarray,
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    hi_base_p: np.ndarray,
    comp_df,
    collars_df,
    masked_entropy: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    class_names: List[str],
    class_colors: List[str],
    disc_cmap: ListedColormap,
    disc_norm: BoundaryNorm,
    output_dir: str | Path,
    band_m: float = 300.0,
    focus_xy: Optional[tuple] = None,
) -> None:
    """
    Generate 4-panel publication figure with validated cross-sections.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)
    if focus_xy is not None:
        med_x, med_y = float(focus_xy[0]), float(focus_xy[1])
    else:
        med_x = float(collars_df["Easting"].median())
        med_y = float(collars_df["Northing"].median())
    hi_ix = int(np.argmin(np.abs(hi_gx - med_x)))
    hi_iy = int(np.argmin(np.abs(hi_gy - med_y)))
    hi_iz = int(len(hi_gz) * 0.65)

    cmap_masked = ListedColormap(class_colors)
    cmap_masked.set_bad(color="#f4f6f8")

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # (A) Y-Slice — East–West vertical section
    ax = axes[0, 0]
    sl = np.ma.masked_where(hi_vol[:, hi_iy, :].T < 0, hi_vol[:, hi_iy, :].T)
    ax.imshow(
        sl, origin="lower",
        extent=[hi_gx[0]/1000, hi_gx[-1]/1000, hi_gz[0], hi_gz[-1]],
        aspect="auto", cmap=cmap_masked, norm=disc_norm,
    )
    unconf_y = np.ma.masked_where(
        hi_vol[:, hi_iy, :].T < 0, hi_base_p[:, hi_iy, :].T
    )
    ax.contour(
        hi_gx/1000, hi_gz, unconf_y,
        levels=[0.5], colors=["black"], linewidths=2.2, linestyles="--",
    )
    near_y = comp_df[np.abs(comp_df["Y"] - hi_gy[hi_iy]) <= band_m]
    ax.scatter(
        near_y["X"]/1000, near_y["Z"], c=near_y["y"],
        cmap=disc_cmap, norm=disc_norm, s=16,
        edgecolors="black", linewidths=0.35, zorder=5,
    )
    ax.set_title(
        f"E–W Section (Y = {hi_gy[hi_iy]/1000:.2f} km) + Real Boreholes (±{int(band_m)} m)",
        fontweight="bold",
    )
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Elevation Z (m)")

    # (B) X-Slice — North–South vertical section
    ax = axes[0, 1]
    sl = np.ma.masked_where(hi_vol[hi_ix, :, :].T < 0, hi_vol[hi_ix, :, :].T)
    ax.imshow(
        sl, origin="lower",
        extent=[hi_gy[0]/1000, hi_gy[-1]/1000, hi_gz[0], hi_gz[-1]],
        aspect="auto", cmap=cmap_masked, norm=disc_norm,
    )
    unconf_x = np.ma.masked_where(
        hi_vol[hi_ix, :, :].T < 0, hi_base_p[hi_ix, :, :].T
    )
    ax.contour(
        hi_gy/1000, hi_gz, unconf_x,
        levels=[0.5], colors=["black"], linewidths=2.2, linestyles="--",
    )
    near_x = comp_df[np.abs(comp_df["X"] - hi_gx[hi_ix]) <= band_m]
    ax.scatter(
        near_x["Y"]/1000, near_x["Z"], c=near_x["y"],
        cmap=disc_cmap, norm=disc_norm, s=16,
        edgecolors="black", linewidths=0.35, zorder=5,
    )
    ax.set_title(
        f"N–S Section (X = {hi_gx[hi_ix]/1000:.2f} km) + Real Boreholes (±{int(band_m)} m)",
        fontweight="bold",
    )
    ax.set_xlabel("Northing (km)")
    ax.set_ylabel("Elevation Z (m)")

    # (C) Z-Slice — Horizontal plan view
    ax = axes[1, 0]
    sl = np.ma.masked_where(hi_vol[:, :, hi_iz].T < 0, hi_vol[:, :, hi_iz].T)
    ax.imshow(
        sl, origin="lower",
        extent=[hi_gx[0]/1000, hi_gx[-1]/1000, hi_gy[0]/1000, hi_gy[-1]/1000],
        aspect="auto", cmap=cmap_masked, norm=disc_norm,
    )
    near_z = comp_df[np.abs(comp_df["Z"] - hi_gz[hi_iz]) <= 15.0]
    ax.scatter(
        near_z["X"]/1000, near_z["Y"]/1000, c=near_z["y"],
        cmap=disc_cmap, norm=disc_norm, s=22,
        edgecolors="black", linewidths=0.45, zorder=5,
    )
    ax.set_title(
        f"Horizontal Plan View (Z = {hi_gz[hi_iz]:.0f} m) + Borehole Intersections",
        fontweight="bold",
    )
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")

    # (D) Uncertainty & infill targets
    ax = axes[1, 1]
    xy_unc = np.nanmean(masked_entropy, axis=2)
    im_u = ax.imshow(
        xy_unc.T, origin="lower",
        extent=[gx[0]/1000, gx[-1]/1000, gy[0]/1000, gy[-1]/1000],
        aspect="auto", cmap="inferno", vmin=0.0, vmax=0.85,
    )
    ax.scatter(
        collars_df["Easting"]/1000, collars_df["Northing"]/1000,
        c="white", s=10, edgecolors="black", linewidths=0.3,
        alpha=0.85, label="Existing Boreholes",
    )
    valid_unc = np.where(np.isnan(xy_unc), -1.0, xy_unc)
    loc_max = (valid_unc == maximum_filter(valid_unc, size=5)) & (valid_unc > 0)
    ci, cj = np.where(loc_max)
    top_ord = np.argsort(valid_unc[ci, cj])[::-1][:10]
    ax.scatter(
        gx[ci[top_ord]]/1000, gy[cj[top_ord]]/1000,
        marker="*", s=180, c="#00ffcc", edgecolors="black",
        linewidths=0.8, zorder=6, label="Top 10 Infill Targets",
    )
    plt.colorbar(im_u, ax=ax, label="Mean Normalized Entropy")
    ax.set_title(
        "3D Predictive Uncertainty & Recommended Infill Drilling Targets",
        fontweight="bold",
    )
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.legend(loc="lower left", fontsize=9)

    # Shared legend
    handles = [
        Patch(facecolor=class_colors[i], edgecolor="black", label=class_names[i])
        for i in range(num_classes)
    ]
    handles.append(
        plt.Line2D([0], [0], color="black", lw=2.2, ls="--", label="Cover–Basement Unconformity")
    )
    ncol = min(len(handles), 5)
    n_rows = (len(handles) + ncol - 1) // ncol
    bottom_pad = min(0.22, 0.045 + 0.026 * n_rows)
    fig.legend(
        handles=handles, loc="lower center",
        ncol=ncol, frameon=True, fontsize=9 if n_rows > 2 else 10,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.tight_layout(rect=[0, bottom_pad, 1, 1])
    plt.savefig(
        output_dir / "01_v3_validated_cross_sections_and_uncertainty.png",
        dpi=250, bbox_inches="tight",
    )
    plt.close()
    print(f"Saved cross-section figure to {output_dir}")
