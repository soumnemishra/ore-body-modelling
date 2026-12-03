"""
Independent 3D Cross-Check & Validation Suite
=============================================

Implements Wellmann & Caumon (2018) Section 3.2.4 & 4.3 validation:
  1. Strict Blind-Hole Holdout (20% complete boreholes hidden from training,
     topography fitting, normalization, k-NN, and borehole conditioning).
  2. 3D Voxel & Unconformity Elevation Residuals (MAE / RMSE in meters).
  3. Multi-Baseline Benchmark (3D IDW, Random Forest, HistGradientBoosting,
     Ungated Geo-ResAttnCapsNet+, Hierarchical Geo-ResAttnCapsNet+ v3).
  4. Stratigraphic Adjacency & Cover Thickness Plausibility Audit.
  5. Uncertainty Calibration Check (Error Rate vs. Shannon Entropy quantiles).
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.interpolate import RegularGridInterpolator
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit

from ..data.features import build_knn_context
from ..training.trainer import evaluate


def split_blind_holes(
    holes: np.ndarray,
    test_size: float = 0.20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split composite indices into train/model holes and strictly blind test holes.
    Guarantees zero Hole_ID overlap.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, blind_idx = next(gss.split(np.zeros(len(holes)), groups=holes))
    return tr_idx, blind_idx


def run_classical_baselines(
    tr_coords_4d: np.ndarray,
    tr_tab: np.ndarray,
    tr_y: np.ndarray,
    te_coords_4d: np.ndarray,
    te_tab: np.ndarray,
    te_idw_probs: np.ndarray,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Train and predict classical 3D spatial baselines on identical 4D + k-NN
    features so comparisons with Geo-ResAttnCapsNet+ v3 are strictly fair.

    Returns dict mapping model name -> predicted probability array (N_test, C).
    """
    # Combine 4D coordinates (incl. Depth_Below_Surf) with k-NN summary features
    X_tr = np.hstack([tr_coords_4d[:, 3:4], tr_tab])
    X_te = np.hstack([te_coords_4d[:, 3:4], te_tab])

    results: Dict[str, np.ndarray] = {}
    results["3D Anisotropic IDW"] = te_idw_probs

    rf = RandomForestClassifier(
        n_estimators=250,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_tr, tr_y)
    # Align columns in case a rare class is absent in train split
    rf_full = np.zeros((len(X_te), te_idw_probs.shape[1]), dtype=np.float32)
    rf_full[:, rf.classes_] = rf.predict_proba(X_te)
    results["Random Forest (4D + kNN)"] = rf_full

    hgb = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        random_state=seed,
    )
    hgb.fit(X_tr, tr_y)
    hgb_full = np.zeros((len(X_te), te_idw_probs.shape[1]), dtype=np.float32)
    hgb_full[:, hgb.classes_] = hgb.predict_proba(X_te)
    results["HistGradientBoosting (4D + kNN)"] = hgb_full

    return results


def summarize_benchmarks(
    y_true: np.ndarray,
    prob_dict: Dict[str, np.ndarray],
    class_names: List[str],
) -> pd.DataFrame:
    """Compute standardized accuracy, Macro-F1, Weighted-F1, and Kappa table."""
    rows = []
    for name, probs in prob_dict.items():
        preds = probs.argmax(axis=1)
        m = evaluate(y_true, preds, class_names)
        rows.append({
            "Model": name,
            "Accuracy (%)": round(m["accuracy"] * 100.0, 2),
            "Balanced Acc (%)": round(m["balanced_accuracy"] * 100.0, 2),
            "Macro F1": round(m["macro_f1"], 4),
            "Weighted F1": round(m["weighted_f1"], 4),
            "Cohen Kappa": round(m["kappa"], 4),
        })
    return pd.DataFrame(rows)


def evaluate_blind_3d_volume(
    blind_df: pd.DataFrame,
    blind_collars: pd.DataFrame,
    hi_vol: np.ndarray,
    hi_prob: np.ndarray,
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    unconf_z: np.ndarray,
    topo_2d: np.ndarray,
    class_names: List[str],
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    """
    Evaluate the *unconditioned* 3D voxel model against hidden blind boreholes:
      1. Lithology classification at blind composite (X, Y, Z) locations.
      2. Cover–Basement unconformity elevation residual (meters) at blind holes
         that intersect the Cover/Basement contact.
      3. Ground topography elevation residual (meters) at blind collars.
    """
    in_box = (
        (blind_df["X"] >= hi_gx[0]) & (blind_df["X"] <= hi_gx[-1])
        & (blind_df["Y"] >= hi_gy[0]) & (blind_df["Y"] <= hi_gy[-1])
        & (blind_df["Z"] >= hi_gz[0]) & (blind_df["Z"] <= hi_gz[-1])
    )
    sub = blind_df[in_box].copy()
    ix = np.clip(np.round((sub["X"].values - hi_gx[0]) / (hi_gx[1] - hi_gx[0])).astype(int), 0, len(hi_gx) - 1)
    iy = np.clip(np.round((sub["Y"].values - hi_gy[0]) / (hi_gy[1] - hi_gy[0])).astype(int), 0, len(hi_gy) - 1)
    iz = np.clip(np.round((sub["Z"].values - hi_gz[0]) / (hi_gz[1] - hi_gz[0])).astype(int), 0, len(hi_gz) - 1)

    pred_voxels = hi_vol[ix, iy, iz]
    valid_hit = pred_voxels >= 0
    sub = sub[valid_hit].copy()
    ix, iy, iz = ix[valid_hit], iy[valid_hit], iz[valid_hit]
    pred_voxels = pred_voxels[valid_hit]
    pred_probs = hi_prob[ix, iy, iz]
    pred_probs = pred_probs / np.maximum(pred_probs.sum(axis=1, keepdims=True), 1e-12)
    entropy = -(pred_probs * np.log(np.clip(pred_probs, 1e-8, 1.0))).sum(axis=1) / np.log(len(class_names))

    sub["pred_y"] = pred_voxels
    sub["correct"] = (sub["pred_y"].values == sub["y"].values).astype(int)
    sub["entropy"] = entropy

    voxel_metrics = evaluate(sub["y"].values, sub["pred_y"].values, class_names)

    # Interpolators for continuous 2D surfaces (topo_2d and unconf_z)
    topo_interp = RegularGridInterpolator((gx, gy), topo_2d, bounds_error=False, fill_value=np.nan)
    unconf_interp = RegularGridInterpolator((gx, gy), unconf_z, bounds_error=False, fill_value=np.nan)

    collar_rl_map = dict(zip(blind_collars["Hole_ID"], blind_collars["RL"]))
    collar_xy_map = {
        row.Hole_ID: (float(row.Easting), float(row.Northing))
        for row in blind_collars.itertuples(index=False)
    }

    # True Cover-Basement contact in blind boreholes
    unconf_rows = []
    for hid, grp in blind_df.groupby("Hole_ID"):
        g = grp.sort_values("Depth_m")
        cov = g[g["y_strat"] == 0]
        bas = g[g["y_strat"] == 1]
        if len(cov) > 0 and len(bas) > 0:
            # Contact elevation = midpoint between deepest cover and shallowest basement
            z_cov_bot = float(cov["Z"].min())
            z_bas_top = float(bas["Z"].max())
            z_true = 0.5 * (z_cov_bot + z_bas_top)
            x_h, y_h = collar_xy_map.get(hid, (float(g["X"].iloc[0]), float(g["Y"].iloc[0])))
            z_pred = float(unconf_interp([[x_h, y_h]])[0])
            topo_true = float(collar_rl_map.get(hid, g["Topo_RL"].iloc[0]))
            topo_pred = float(topo_interp([[x_h, y_h]])[0])
            if not np.isnan(z_pred):
                unconf_rows.append({
                    "Hole_ID": hid,
                    "X": x_h,
                    "Y": y_h,
                    "True_Unconf_Z": z_true,
                    "Pred_Unconf_Z": z_pred,
                    "Abs_Error_m": abs(z_pred - z_true),
                    "Signed_Error_m": z_pred - z_true,
                    "Topo_Abs_Error_m": abs(topo_pred - topo_true) if not np.isnan(topo_pred) else np.nan,
                })

    unconf_df = pd.DataFrame(unconf_rows)
    summary = {
        "blind_voxel_n": int(len(sub)),
        "blind_voxel_acc": float(voxel_metrics["accuracy"]),
        "blind_voxel_bal_acc": float(voxel_metrics["balanced_accuracy"]),
        "blind_voxel_macro_f1": float(voxel_metrics["macro_f1"]),
        "blind_voxel_weighted_f1": float(voxel_metrics["weighted_f1"]),
        "blind_voxel_kappa": float(voxel_metrics["kappa"]),
        "unconf_holes_n": int(len(unconf_df)),
        "unconf_mae_m": float(unconf_df["Abs_Error_m"].mean()) if len(unconf_df) else float("nan"),
        "unconf_rmse_m": float(np.sqrt((unconf_df["Signed_Error_m"] ** 2).mean())) if len(unconf_df) else float("nan"),
        "unconf_median_err_m": float(unconf_df["Abs_Error_m"].median()) if len(unconf_df) else float("nan"),
        "unconf_within_15m_pct": float((unconf_df["Abs_Error_m"] <= 15.0).mean() * 100.0) if len(unconf_df) else float("nan"),
        "topo_mae_m": float(unconf_df["Topo_Abs_Error_m"].mean()) if len(unconf_df) else float("nan"),
    }
    return summary, sub, unconf_df


def compute_uncertainty_calibration(blind_eval_df: pd.DataFrame, n_bins: int = 4) -> pd.DataFrame:
    """
    Bin blind-hole predictions by predicted Shannon entropy quantiles and
    compute empirical error rate (%) per bin.
    """
    df = blind_eval_df.copy()
    df["Entropy_Bin"] = pd.qcut(df["entropy"], q=n_bins, duplicates="drop")
    rows = []
    for idx, (b, grp) in enumerate(df.groupby("Entropy_Bin", observed=True)):
        err_rate = (1.0 - grp["correct"].mean()) * 100.0
        rows.append({
            "Quartile": f"Q{idx+1}",
            "Entropy_Range": f"{b.left:.3f}–{b.right:.3f}",
            "Mean_Entropy": round(float(grp["entropy"].mean()), 4),
            "N_Composites": int(len(grp)),
            "Blind_Error_Rate_Pct": round(float(err_rate), 2),
            "Blind_Accuracy_Pct": round(float(100.0 - err_rate), 2),
        })
    return pd.DataFrame(rows)


def audit_stratigraphic_columns(
    hi_vol: np.ndarray,
    cover_mask: np.ndarray,
    basement_mask: np.ndarray,
    topo_2d: np.ndarray,
    unconf_z: np.ndarray,
) -> Dict[str, float]:
    """
    Geological realism check (Wellmann & Caumon Sec. 3.2.4 & 4.3.1):
      - Count vertical transitions in the 3D grid where a pure-Cover voxel
        appears strictly underneath a pure-Basement voxel.
      - Compute Cover thickness statistics (Topo_RL - unconf_z).
    """
    pure_cover = {i for i in range(len(cover_mask)) if cover_mask[i] > 0.5 and basement_mask[i] < 0.5}
    pure_base = {i for i in range(len(basement_mask)) if basement_mask[i] > 0.5 and cover_mask[i] < 0.5}

    nx, ny, nz = hi_vol.shape
    total_cols = 0
    violating_cols = 0
    for i in range(nx):
        for j in range(ny):
            col = hi_vol[i, j, :]
            valid_c = col[col >= 0]
            if len(valid_c) == 0:
                continue
            total_cols += 1
            # valid_c is ordered bottom (z_min) -> top (z_max)
            seen_cover_below = False
            bad = False
            for c in valid_c:
                if int(c) in pure_cover:
                    seen_cover_below = True
                elif int(c) in pure_base and seen_cover_below:
                    bad = True
                    break
            if bad:
                violating_cols += 1

    thickness = topo_2d - unconf_z
    valid_th = thickness[~np.isnan(thickness)]
    return {
        "valid_columns": int(total_cols),
        "strat_inversion_columns": int(violating_cols),
        "strat_inversion_pct": round(100.0 * violating_cols / max(total_cols, 1), 2),
        "cover_thickness_mean_m": round(float(np.mean(valid_th)), 1) if len(valid_th) else 0.0,
        "cover_thickness_median_m": round(float(np.median(valid_th)), 1) if len(valid_th) else 0.0,
        "cover_thickness_p95_m": round(float(np.percentile(valid_th, 95)), 1) if len(valid_th) else 0.0,
    }


def plot_blind_validation_figures(
    hi_vol: np.ndarray,
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    hi_base_p: np.ndarray,
    blind_df: pd.DataFrame,
    blind_collars: pd.DataFrame,
    unconf_df: pd.DataFrame,
    unconf_summary: Dict[str, float],
    bench_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    topo_2d: np.ndarray,
    unconf_z: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    class_names: List[str],
    class_colors: List[str],
    disc_cmap: ListedColormap,
    disc_norm,
    output_dir: Path,
    band_m: float = 350.0,
) -> None:
    """Generate the two validation proof figures for the academic guide."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cmap_masked = ListedColormap(class_colors)
    cmap_masked.set_bad(color="#f4f6f8")

    # Pick slice closest to median blind borehole density
    med_x = float(blind_collars["Easting"].median())
    med_y = float(blind_collars["Northing"].median())
    hi_ix = int(np.argmin(np.abs(hi_gx - med_x)))
    hi_iy = int(np.argmin(np.abs(hi_gy - med_y)))
    hi_iz = int(len(hi_gz) * 0.65)

    # ── Figure 1: Blind-Hole 3D Cross-Sections + Unconformity Scatter ───
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    ax = axes[0, 0]
    sl_y = np.ma.masked_where(hi_vol[:, hi_iy, :].T < 0, hi_vol[:, hi_iy, :].T)
    ax.imshow(
        sl_y, origin="lower",
        extent=[hi_gx[0]/1000, hi_gx[-1]/1000, hi_gz[0], hi_gz[-1]],
        aspect="auto", cmap=cmap_masked, norm=disc_norm,
    )
    uy = np.ma.masked_where(hi_vol[:, hi_iy, :].T < 0, hi_base_p[:, hi_iy, :].T)
    ax.contour(hi_gx/1000, hi_gz, uy, levels=[0.5], colors=["black"], linewidths=2.2, linestyles="--")
    ny_pts = blind_df[np.abs(blind_df["Y"] - hi_gy[hi_iy]) <= band_m]
    ax.scatter(
        ny_pts["X"]/1000, ny_pts["Z"], c=ny_pts["y"],
        cmap=disc_cmap, norm=disc_norm, s=22, edgecolors="black", linewidths=0.5, zorder=5,
    )
    ax.set_title(f"BLIND HOLES ONLY: E–W Section (Y={hi_gy[hi_iy]/1000:.2f} km, ±{int(band_m)} m)", fontweight="bold")
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Elevation Z (m)")

    ax = axes[0, 1]
    sl_x = np.ma.masked_where(hi_vol[hi_ix, :, :].T < 0, hi_vol[hi_ix, :, :].T)
    ax.imshow(
        sl_x, origin="lower",
        extent=[hi_gy[0]/1000, hi_gy[-1]/1000, hi_gz[0], hi_gz[-1]],
        aspect="auto", cmap=cmap_masked, norm=disc_norm,
    )
    ux = np.ma.masked_where(hi_vol[hi_ix, :, :].T < 0, hi_base_p[hi_ix, :, :].T)
    ax.contour(hi_gy/1000, hi_gz, ux, levels=[0.5], colors=["black"], linewidths=2.2, linestyles="--")
    nx_pts = blind_df[np.abs(blind_df["X"] - hi_gx[hi_ix]) <= band_m]
    ax.scatter(
        nx_pts["Y"]/1000, nx_pts["Z"], c=nx_pts["y"],
        cmap=disc_cmap, norm=disc_norm, s=22, edgecolors="black", linewidths=0.5, zorder=5,
    )
    ax.set_title(f"BLIND HOLES ONLY: N–S Section (X={hi_gx[hi_ix]/1000:.2f} km, ±{int(band_m)} m)", fontweight="bold")
    ax.set_xlabel("Northing (km)")
    ax.set_ylabel("Elevation Z (m)")

    ax = axes[1, 0]
    sl_z = np.ma.masked_where(hi_vol[:, :, hi_iz].T < 0, hi_vol[:, :, hi_iz].T)
    ax.imshow(
        sl_z, origin="lower",
        extent=[hi_gx[0]/1000, hi_gx[-1]/1000, hi_gy[0]/1000, hi_gy[-1]/1000],
        aspect="auto", cmap=cmap_masked, norm=disc_norm,
    )
    nz_pts = blind_df[np.abs(blind_df["Z"] - hi_gz[hi_iz]) <= 15.0]
    ax.scatter(
        nz_pts["X"]/1000, nz_pts["Y"]/1000, c=nz_pts["y"],
        cmap=disc_cmap, norm=disc_norm, s=28, edgecolors="black", linewidths=0.6, zorder=5,
    )
    ax.set_title(f"BLIND HOLES ONLY: Plan Slice (Z={hi_gz[hi_iz]:.0f} m)", fontweight="bold")
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")

    # Unconformity predicted vs true elevation on blind wells
    ax = axes[1, 1]
    if len(unconf_df) > 0:
        t_z = unconf_df["True_Unconf_Z"].values
        p_z = unconf_df["Pred_Unconf_Z"].values
        lo = min(t_z.min(), p_z.min()) - 5.0
        hi = max(t_z.max(), p_z.max()) + 5.0
        ax.scatter(t_z, p_z, c="#2b5c8f", edgecolor="black", alpha=0.85, s=55, zorder=4)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.8, label="1:1 Exact Match")
        ax.fill_between([lo, hi], [lo - 15, hi - 15], [lo + 15, hi + 15], color="#3b8c7c", alpha=0.14, label="±15 m Tolerance")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(
            f"Blind-Hole Unconformity Z: MAE={unconf_summary['unconf_mae_m']:.1f} m, "
            f"RMSE={unconf_summary['unconf_rmse_m']:.1f} m (n={len(unconf_df)} wells)",
            fontweight="bold",
        )
        ax.set_xlabel("Logged Unconformity Elevation Z (m)")
        ax.set_ylabel("Predicted 3D Unconformity Z (m)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.35)

    handles = [Patch(facecolor=class_colors[i], edgecolor="black", label=class_names[i]) for i in range(len(class_names))]
    handles.append(plt.Line2D([0], [0], color="black", lw=2.2, ls="--", label="Predicted Unconformity (80% Model)"))
    ncol = min(len(handles), 5)
    n_rows = (len(handles) + ncol - 1) // ncol
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0, 0.05 + 0.025 * n_rows, 1, 1])
    plt.savefig(output_dir / "01_blind_hole_3d_validation_slices.png", dpi=250, bbox_inches="tight")
    plt.close()

    # ── Figure 2: Benchmark + Calibration + Cover Thickness Map ─────────
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))

    # (A) Baseline comparison
    ax = axes[0]
    y_pos = np.arange(len(bench_df))
    h = 0.36
    ax.barh(y_pos - h/2, bench_df["Accuracy (%)"], height=h, color="#2b5c8f", label="Accuracy (%)")
    ax.barh(y_pos + h/2, bench_df["Macro F1"] * 100.0, height=h, color="#d97736", label="Macro-F1 × 100")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bench_df["Model"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Score (%)")
    ax.set_title("Blind-Hole Model Benchmark", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)

    # (B) Uncertainty calibration
    ax = axes[1]
    if len(calib_df) > 0:
        ax.plot(calib_df["Mean_Entropy"], calib_df["Blind_Error_Rate_Pct"], "o-", color="#c7544f", lw=2.4, ms=8)
        for _, r in calib_df.iterrows():
            ax.annotate(
                f"{r['Quartile']} ({r['Blind_Error_Rate_Pct']:.1f}%)",
                (r["Mean_Entropy"], r["Blind_Error_Rate_Pct"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5,
            )
    ax.set_title("Uncertainty Calibration on Blind Holes", fontweight="bold")
    ax.set_xlabel("Mean Predicted Normalized Entropy")
    ax.set_ylabel("Empirical Blind-Hole Error Rate (%)")
    ax.grid(True, alpha=0.35)

    # (C) Cover thickness map
    ax = axes[2]
    thickness = topo_2d - unconf_z
    im = ax.imshow(
        thickness.T, origin="lower",
        extent=[gx[0]/1000, gx[-1]/1000, gy[0]/1000, gy[-1]/1000],
        aspect="auto", cmap="viridis", vmin=0,
    )
    if len(unconf_df) > 0:
        sc = ax.scatter(
            unconf_df["X"]/1000, unconf_df["Y"]/1000,
            c=unconf_df["Abs_Error_m"], cmap="coolwarm", s=38, edgecolors="black", linewidths=0.5,
            label="Blind Well (color = Unconf |err|)",
        )
    plt.colorbar(im, ax=ax, label="Predicted Cover Thickness (m)")
    ax.set_title("Cover Thickness (Topo − Unconformity)", fontweight="bold")
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    if len(unconf_df) > 0:
        ax.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_dir / "02_benchmark_and_uncertainty_calibration.png", dpi=250, bbox_inches="tight")
    plt.close()
