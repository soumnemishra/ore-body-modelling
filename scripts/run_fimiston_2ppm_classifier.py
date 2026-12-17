"""
Dedicated 2.0 ppm High-Grade Orebody Classification, Independent Validation,
and Exclusive 2.0 ppm Geological Association Pipeline (Fimiston).

Directly addresses cutoff-specific modeling & association requirements:
  1. Trains a dedicated binary 3-D classifier (GeoHighGradeNet) for Au >= 2.0 ppm
     (~1.92% positive rate across 3,852 composites, 7 holes).
  2. Independently validates the 2.0 ppm classifier via 4-Fold Stratified
     Hole-Grouped Blind Holdout against:
       - 3D Anisotropic IDW (2.0 ppm Indicator, 32-NN)
       - 3D Anisotropic IDW (0.5 ppm Halo Proxy, 32-NN)
       - 0.5 ppm-Trained GeoGradeResAttnNet Proxy (from prior workflow)
       - Random Forest (4D + 2.0 ppm kNN)
       - HistGradientBoosting (4D + 2.0 ppm kNN)
       - Reconstructed 3D 2.0 ppm Probability Grid (Unconditioned)
  3. Delineates the production 3-D 2.0 ppm orebody domain, exports closed
     Marching-Cubes meshes (.obj/.stl/.ply), and derives geological associations
     (Lithology & Alteration) **exclusively** from the 2.0 ppm domains.

Usage:
    python scripts/run_fimiston_2ppm_classifier.py
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes, mesh_surface_area
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_3d_orebody_geometry import (
    TROY_OZ_G,
    compute_closed_mesh_volume,
    compute_pca_orientation,
    hex_to_rgb,
    write_binary_stl,
    write_obj,
    write_ply,
)
from scripts.run_fimiston_pipeline import build_fimiston_3d_grid, compute_fimiston_masks
from scripts.run_fimiston_validation_crosscheck import _make_stratified_hole_folds
from src.config import load_config
from src.data.features import CoordinateEncoder
from src.data.fimiston_loader import (
    FIMISTON_COLOR_MAP,
    FIMISTON_SG_MAP,
    desurvey_fimiston_and_composite,
    load_fimiston_data,
)
from src.data.labels import encode_labels
from src.data.loader import TopographySurface, add_depth_features, build_collar_table
from src.models.grade_net import (
    build_grade_knn_context,
    predict_grade_volume,
    train_grade_model,
)
from src.models.highgrade_net import (
    ALTERATION_CLASSES,
    build_highgrade_knn_context,
    encode_alteration,
    evaluate_highgrade_predictions,
    find_optimal_f1_threshold,
    finetune_highgrade_on_all,
    predict_highgrade_mc,
    train_highgrade_classifier,
)
from src.training.validation_suite import split_blind_holes

TARGET_CUTOFF_PPM = 2.0
HALO_CUTOFF_PPM = 0.5


def _build_2ppm_tabular_features(
    coords_4d: np.ndarray,
    tokens: np.ndarray,
    idw_p2: np.ndarray,
    idw_p05: np.ndarray,
    num_lith: int,
) -> np.ndarray:
    """Leakage-free tabular features from 4D coords + 2.0 ppm k-NN tokens."""
    n_alt = len(ALTERATION_CLASSES)
    w = tokens[:, :, 5:6]
    d_xy_min = tokens[:, 0:1, 3]
    d_aniso_min = tokens[:, 0:1, 4]
    d_aniso_mean = tokens[:, :, 4].mean(axis=1, keepdims=True)
    lith_idw = (w * tokens[:, :, 6 : 6 + num_lith]).sum(axis=1)
    alt_idw = (w * tokens[:, :, 6 + num_lith : 6 + num_lith + n_alt]).sum(axis=1)
    idx_log = 6 + num_lith + n_alt
    idw_log = (w[:, :, 0] * tokens[:, :, idx_log]).sum(axis=1, keepdims=True)
    max_nbr_log = tokens[:, :, idx_log].max(axis=1, keepdims=True)
    return np.hstack(
        [
            coords_4d,
            idw_p2[:, None],
            idw_p05[:, None],
            idw_log,
            max_nbr_log,
            d_xy_min,
            d_aniso_min,
            d_aniso_mean,
            lith_idw,
            alt_idw,
        ]
    ).astype(np.float32)


def _condition_2ppm_voxels(
    prob_vol: np.ndarray,
    comp_df: pd.DataFrame,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Condition voxel P(Au >= 2.0) to exact drillhole 2.0 ppm intersections."""
    ix = np.clip(np.round((comp_df["X"].values - gx[0]) / (gx[1] - gx[0])).astype(int), 0, len(gx) - 1)
    iy = np.clip(np.round((comp_df["Y"].values - gy[0]) / (gy[1] - gy[0])).astype(int), 0, len(gy) - 1)
    iz = np.clip(np.round((comp_df["Z"].values - gz[0]) / (gz[1] - gz[0])).astype(int), 0, len(gz) - 1)
    y_true = (comp_df["Au_mean_ppm"].values >= TARGET_CUTOFF_PPM).astype(np.float32)

    tmp = pd.DataFrame({"ix": ix, "iy": iy, "iz": iz, "y2": y_true})
    agg = tmp.groupby(["ix", "iy", "iz"], as_index=False).agg(y_max=("y2", "max"))

    before_recall = float((prob_vol[ix[y_true == 1], iy[y_true == 1], iz[y_true == 1]] >= 0.5).mean() * 100.0)
    out = prob_vol.copy()
    # Set intersected cells with >= 2.0 ppm composite to 1.0, pure barren drillhole cells to min(p, 0.15)
    for r in agg.itertuples(index=False):
        if r.y_max >= 0.5:
            out[r.ix, r.iy, r.iz] = 1.0
        else:
            cur = out[r.ix, r.iy, r.iz]
            if np.isfinite(cur):
                out[r.ix, r.iy, r.iz] = min(float(cur), 0.15)
    after_recall = float((out[ix[y_true == 1], iy[y_true == 1], iz[y_true == 1]] >= 0.5).mean() * 100.0)
    return out, before_recall, after_recall


def _compute_exclusive_2ppm_associations(
    hi_valid: np.ndarray,
    hi_vol: np.ndarray,
    hi_alt: np.ndarray,
    hi_au: np.ndarray,
    hi_dom2: np.ndarray,
    voxel_vol_m3: float,
    class_names: List[str],
    comp_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Lithology & Alteration geological associations **exclusively** within
    the 2.0 ppm high-grade domain (both 3-D classified 2.0 ppm domain & >=2.0 ppm
    drillhole composites).
    """
    sg_arr = np.array([FIMISTON_SG_MAP.get(c, 2.75) for c in class_names], dtype=np.float64)
    ton_vol = np.zeros(hi_vol.shape, dtype=np.float64)
    ton_vol[hi_valid] = voxel_vol_m3 * sg_arr[hi_vol[hi_valid]]

    dom2 = hi_valid & hi_dom2
    tot_2_vol = float(dom2.sum() * voxel_vol_m3)
    tot_2_ton = float(ton_vol[dom2].sum())
    tot_2_metal = float((ton_vol[dom2] * hi_au[dom2]).sum())
    base_2_rate = float(dom2.sum() / max(int(hi_valid.sum()), 1))

    dh2 = comp_df[comp_df["Au_mean_ppm"] >= TARGET_CUTOFF_PPM].copy()
    dh_base_rate = float(len(dh2) / max(len(comp_df), 1))
    dh2_tot_grade = float(dh2["Au_mean_ppm"].sum())

    # ── Lithology Exclusive to 2.0 ppm Domain ────────────────────────────
    lith_rows = []
    for c_idx, cname in enumerate(class_names):
        cm_all = hi_valid & (hi_vol == c_idx)
        cm_2 = dom2 & (hi_vol == c_idx)
        n_c_all = int(cm_all.sum())
        n_c_2 = int(cm_2.sum())
        vol_2 = float(n_c_2 * voxel_vol_m3)
        ton_2 = float(ton_vol[cm_2].sum())
        met_2 = float((ton_vol[cm_2] * hi_au[cm_2]).sum())
        mean_au_2 = met_2 / max(ton_2, 1e-9) if ton_2 > 0 else 0.0
        p_2_given_c = n_c_2 / max(n_c_all, 1)

        dh_c_all = comp_df[comp_df["Rock type"] == cname]
        dh_c_2 = dh2[dh2["Rock type"] == cname]
        dh_p2 = len(dh_c_2) / max(len(dh_c_all), 1)

        lith_rows.append(
            {
                "Rock_Type": cname,
                "Model_2ppm_Voxels": n_c_2,
                "Model_2ppm_Vol_Mm3": round(vol_2 / 1e6, 3),
                "Model_2ppm_Ton_Mt": round(ton_2 / 1e6, 4),
                "Model_2ppm_Au_koz": round(met_2 / (TROY_OZ_G * 1e3), 2),
                "Model_Share_of_2ppm_Ton_Pct": round(100.0 * ton_2 / max(tot_2_ton, 1e-9), 2),
                "Model_Share_of_2ppm_Metal_Pct": round(100.0 * met_2 / max(tot_2_metal, 1e-9), 2),
                "Model_P_2ppm_given_Lith_Pct": round(100.0 * p_2_given_c, 2),
                "Model_2ppm_Enrichment_Lift": round(p_2_given_c / max(base_2_rate, 1e-9), 2),
                "Model_Mean_Au_in_2ppm_ppm": round(mean_au_2, 3),
                "DH_Total_Composites": int(len(dh_c_all)),
                "DH_2ppm_Composites": int(len(dh_c_2)),
                "DH_Share_of_2ppm_Pct": round(100.0 * len(dh_c_2) / max(len(dh2), 1), 2),
                "DH_Share_of_2ppm_Metal_Pct": round(100.0 * float(dh_c_2["Au_mean_ppm"].sum()) / max(dh2_tot_grade, 1e-9), 2),
                "DH_P_2ppm_given_Lith_Pct": round(100.0 * dh_p2, 2),
                "DH_2ppm_Enrichment_Lift": round(dh_p2 / max(dh_base_rate, 1e-9), 2),
                "DH_Mean_Au_in_2ppm_ppm": round(float(dh_c_2["Au_mean_ppm"].mean()), 3) if len(dh_c_2) else 0.0,
            }
        )
    lith_2_df = pd.DataFrame(lith_rows).sort_values("DH_Share_of_2ppm_Pct", ascending=False).reset_index(drop=True)

    # ── Alteration Exclusive to 2.0 ppm Domain ───────────────────────────
    alt_rows = []
    for a_idx, aname in enumerate(ALTERATION_CLASSES):
        am_all = hi_valid & (hi_alt == a_idx)
        am_2 = dom2 & (hi_alt == a_idx)
        n_a_all = int(am_all.sum())
        n_a_2 = int(am_2.sum())
        vol_2 = float(n_a_2 * voxel_vol_m3)
        ton_2 = float(ton_vol[am_2].sum())
        met_2 = float((ton_vol[am_2] * hi_au[am_2]).sum())
        mean_au_2 = met_2 / max(ton_2, 1e-9) if ton_2 > 0 else 0.0
        p_2_given_a = n_a_2 / max(n_a_all, 1)

        dh_a_all = comp_df[comp_df["Alteration"] == aname]
        dh_a_2 = dh2[dh2["Alteration"] == aname]
        dh_p2 = len(dh_a_2) / max(len(dh_a_all), 1)

        alt_rows.append(
            {
                "Alteration": aname,
                "Model_2ppm_Voxels": n_a_2,
                "Model_2ppm_Vol_Mm3": round(vol_2 / 1e6, 3),
                "Model_2ppm_Ton_Mt": round(ton_2 / 1e6, 4),
                "Model_2ppm_Au_koz": round(met_2 / (TROY_OZ_G * 1e3), 2),
                "Model_Share_of_2ppm_Ton_Pct": round(100.0 * ton_2 / max(tot_2_ton, 1e-9), 2),
                "Model_Share_of_2ppm_Metal_Pct": round(100.0 * met_2 / max(tot_2_metal, 1e-9), 2),
                "Model_P_2ppm_given_Alt_Pct": round(100.0 * p_2_given_a, 2),
                "Model_2ppm_Enrichment_Lift": round(p_2_given_a / max(base_2_rate, 1e-9), 2),
                "Model_Mean_Au_in_2ppm_ppm": round(mean_au_2, 3),
                "DH_Total_Composites": int(len(dh_a_all)),
                "DH_2ppm_Composites": int(len(dh_a_2)),
                "DH_Share_of_2ppm_Pct": round(100.0 * len(dh_a_2) / max(len(dh2), 1), 2),
                "DH_P_2ppm_given_Alt_Pct": round(100.0 * dh_p2, 2),
                "DH_2ppm_Enrichment_Lift": round(dh_p2 / max(dh_base_rate, 1e-9), 2),
                "DH_Mean_Au_in_2ppm_ppm": round(float(dh_a_2["Au_mean_ppm"].mean()), 3) if len(dh_a_2) else 0.0,
            }
        )
    alt_2_df = pd.DataFrame(alt_rows).sort_values("DH_Share_of_2ppm_Pct", ascending=False).reset_index(drop=True)
    return lith_2_df, alt_2_df


def _plot_2ppm_summary(
    bench_df: pd.DataFrame,
    lith_2_df: pd.DataFrame,
    alt_2_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create 4-panel validation + exclusive 2.0 ppm geological association figure."""
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.5))

    # (A) 2.0 ppm Classifier Benchmark: ROC-AUC & PR-AUC
    ax = axes[0, 0]
    y = np.arange(len(bench_df))
    ax.barh(y - 0.18, bench_df["ROC_AUC"], height=0.35, color="#1d4ed8", label="ROC-AUC")
    ax.barh(y + 0.18, bench_df["PR_AUC"], height=0.35, color="#dc2626", label="PR-AUC (Avg Precision)")
    ax.set_yticks(y)
    ax.set_yticklabels(bench_df["Model"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Score")
    ax.set_title("(A) Independent 4-Fold Blind Validation at Au >= 2.0 ppm", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)

    # (B) Top-10% Targeting Capture Rate
    ax = axes[0, 1]
    cols_b = ["#b91c1c" if "GeoHighGradeNet" in m or "3D 2.0 ppm" in m else "#64748b" for m in bench_df["Model"]]
    ax.barh(y, bench_df["Top10_Capture_Pct"], color=cols_b, edgecolor="black", lw=0.5)
    for idx, r in bench_df.iterrows():
        ax.text(r["Top10_Capture_Pct"] + 1.0, idx, f"{r['Top10_Capture_Pct']:.1f}% ({r['Top10_Lift']:.1f}x lift)", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(bench_df["Model"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 108.0)
    ax.set_xlabel("True >= 2.0 ppm Hits Captured in Top-10% Predicted Volume (%)")
    ax.set_title("(B) High-Grade (>= 2.0 ppm) Targeting Efficiency", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # (C) Exclusive 2.0 ppm Lithology Association (3D Domain vs Drillholes)
    ax = axes[1, 0]
    ls = lith_2_df.sort_values("Model_Share_of_2ppm_Ton_Pct", ascending=True)
    y_l = np.arange(len(ls))
    ax.barh(y_l - 0.18, ls["Model_Share_of_2ppm_Ton_Pct"], height=0.35, color="#10b981", label="Classified 2.0 ppm 3-D Domain (%)")
    ax.barh(y_l + 0.18, ls["DH_Share_of_2ppm_Pct"], height=0.35, color="#f59e0b", label="Drillhole >= 2.0 ppm Composites (%)")
    for idx, (_, r) in enumerate(ls.iterrows()):
        ax.text(max(r["Model_Share_of_2ppm_Ton_Pct"], r["DH_Share_of_2ppm_Pct"]) + 1.0, idx,
                f"DH Lift: {r['DH_2ppm_Enrichment_Lift']:.2f}x", va="center", fontsize=8.2)
    ax.set_yticks(y_l)
    ax.set_yticklabels(ls["Rock_Type"], fontsize=8.5)
    ax.set_xlim(0.0, max(ls["Model_Share_of_2ppm_Ton_Pct"].max(), ls["DH_Share_of_2ppm_Pct"].max()) * 1.32)
    ax.set_xlabel("Share of Exclusive >= 2.0 ppm Domain (%)")
    ax.set_title("(C) Lithological Controls Exclusive to the >= 2.0 ppm Domain", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)

    # (D) Exclusive 2.0 ppm Alteration Association
    ax = axes[1, 1]
    als = alt_2_df.sort_values("DH_Share_of_2ppm_Pct", ascending=True)
    y_a = np.arange(len(als))
    ax.barh(y_a - 0.18, als["Model_Share_of_2ppm_Ton_Pct"], height=0.35, color="#7c3aed", label="Classified 2.0 ppm 3-D Domain (%)")
    ax.barh(y_a + 0.18, als["DH_Share_of_2ppm_Pct"], height=0.35, color="#ef4444", label="Drillhole >= 2.0 ppm Composites (%)")
    for idx, (_, r) in enumerate(als.iterrows()):
        ax.text(max(r["Model_Share_of_2ppm_Ton_Pct"], r["DH_Share_of_2ppm_Pct"]) + 1.0, idx,
                f"DH Lift: {r['DH_2ppm_Enrichment_Lift']:.2f}x (P={r['DH_P_2ppm_given_Alt_Pct']:.1f}%)", va="center", fontsize=8.2)
    ax.set_yticks(y_a)
    ax.set_yticklabels(als["Alteration"], fontsize=8.5)
    ax.set_xlim(0.0, max(als["Model_Share_of_2ppm_Ton_Pct"].max(), als["DH_Share_of_2ppm_Pct"].max()) * 1.45)
    ax.set_xlabel("Share of Exclusive >= 2.0 ppm Domain (%)")
    ax.set_title("(D) Alteration Halos Exclusive to the >= 2.0 ppm Domain", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Fimiston Dedicated >= 2.0 ppm High-Grade Orebody Validation & Exclusive Geological Controls", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _build_2ppm_interactive_html(
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    hi_prob_2ppm: np.ndarray,
    hi_valid: np.ndarray,
    th_opt: float,
    verts: np.ndarray,
    faces: np.ndarray,
    comp_df: pd.DataFrame,
    out_html: Path,
) -> None:
    """Build interactive 3-D HTML viewer specifically for the 2.0 ppm classified orebody."""
    fig = go.Figure()

    if len(verts) > 0:
        fig.add_trace(
            go.Mesh3d(
                x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                color="#dc2626", opacity=0.72,
                name=f"Classified 2.0 ppm Orebody Solid (P >= {th_opt:.2f})",
                lighting=dict(ambient=0.5, diffuse=0.85, roughness=0.35),
                showlegend=True,
            )
        )

    # Coarse core volumetric plume of P(Au >= 2.0 ppm)
    sub_p = hi_prob_2ppm[::2, ::2, ::2]
    sub_v = hi_valid[::2, ::2, ::2]
    XX, YY, ZZ = np.meshgrid(hi_gx[::2], hi_gy[::2], hi_gz[::2], indexing="ij")
    val_p = np.where(sub_v & np.isfinite(sub_p), sub_p, 0.0).astype(np.float32)
    fig.add_trace(
        go.Volume(
            x=np.round(XX.ravel()).astype(np.int32),
            y=np.round(YY.ravel()).astype(np.int32),
            z=np.round(ZZ.ravel()).astype(np.int32),
            value=np.round(val_p.ravel(), 3),
            isomin=max(0.15, th_opt * 0.5),
            isomax=0.95,
            surface_count=14,
            opacity=0.20,
            opacityscale=[[0.0, 0.0], [0.25, 0.12], [0.65, 0.45], [1.0, 0.90]],
            colorscale="Inferno",
            colorbar=dict(title="P(Au >= 2.0 ppm)", x=1.01, len=0.7),
            caps=dict(x_show=False, y_show=False, z_show=False),
            name="P(Au >= 2.0 ppm) Plume",
        )
    )

    dh_bg = comp_df[comp_df["Au_mean_ppm"] < TARGET_CUTOFF_PPM]
    dh_2 = comp_df[comp_df["Au_mean_ppm"] >= TARGET_CUTOFF_PPM]
    fig.add_trace(
        go.Scatter3d(
            x=dh_bg["X"], y=dh_bg["Y"], z=dh_bg["Z"],
            mode="markers", marker=dict(size=1.8, color="#64748b", opacity=0.28),
            name=f"Drillholes < 2.0 ppm ({len(dh_bg)})",
        )
    )
    htext = [
        f"Hole: {h}<br>Au: {a:.2f} g/t<br>Rock: {r}<br>Alt: {alt}<br>Depth: {d:.1f} m"
        for h, a, r, alt, d in zip(dh_2["Hole_ID"], dh_2["Au_mean_ppm"], dh_2["Rock type"], dh_2["Alteration"], dh_2["Depth_m"])
    ]
    fig.add_trace(
        go.Scatter3d(
            x=dh_2["X"], y=dh_2["Y"], z=dh_2["Z"],
            mode="markers", marker=dict(size=5.8, color="#facc15", line=dict(color="#dc2626", width=1)),
            text=htext, hoverinfo="text",
            name=f"Drillholes >= 2.0 ppm ({len(dh_2)} hits)",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text="<b>Fimiston Dedicated 2.0 ppm Orebody Classifier — 3D Delineation & True High-Grade Assays</b>",
            x=0.5, font=dict(size=15),
        ),
        scene=dict(
            xaxis_title="Easting (AMG_E, m)",
            yaxis_title="Northing (AMG_N, m)",
            zaxis_title="Elevation (Local_RL, m)",
            aspectmode="data",
            bgcolor="#0b1120",
        ),
        paper_bgcolor="#0b1120",
        legend=dict(x=0.01, y=0.95, bgcolor="rgba(15, 23, 42, 0.78)"),
        margin=dict(l=0, r=0, t=70, b=0),
    )
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def main():
    parser = argparse.ArgumentParser(description="Fimiston Dedicated 2.0 ppm High-Grade Orebody Pipeline")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    parser.add_argument("--npz", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model" / "voxel_model_3d_v3.npz"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "highgrade_2ppm"))
    parser.add_argument("--delineation-th", type=float, default=0.50, help="Probability cutoff for final 3-D 2.0 ppm domain delineation")
    parser.add_argument("--recompute-exports-only", action="store_true", help="Reuse saved 4-fold CSVs & fimiston_2ppm_model_3d.npz to regenerate domain exports")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    data_cfg = cfg.get("data", {})
    spatial_cfg = cfg.get("spatial", {})
    training_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    grid_cfg = cfg.get("grid", {})
    pp_cfg = cfg.get("postprocessing", {})
    k = int(spatial_cfg.get("k_neighbors", 32))
    aniso_z = float(spatial_cfg.get("aniso_z_scale", 2.0))
    mc_passes = int(pp_cfg.get("mc_dropout_passes", 10))
    epochs_2ppm = int(training_cfg.get("epochs_grade_model", 35))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & desurvey Fimiston composites
    df, area_label = load_fimiston_data(
        PROJECT_ROOT / "data",
        filename=data_cfg.get("excel_filename"),
        sheet_name=data_cfg.get("sheet_name", "MasterSheet"),
        group_lithologies=data_cfg.get("group_lithologies", True),
    )
    all_holes = set(df["Hole_ID"].unique())
    hole_to_group = {h: (h[:-1] if (h.endswith("B") and h[:-1] in all_holes) else h) for h in all_holes}
    fold_holes_list = _make_stratified_hole_folds(df, n_folds=4, seed=seed)

    comp_raw = desurvey_fimiston_and_composite(df, step_m=float(data_cfg.get("composite_step_m", 2.0)))
    comp_raw, _, class_names = encode_labels(comp_raw, min_holes_per_class=int(data_cfg.get("min_holes_per_class", 1)))
    num_lith = len(class_names)
    comp_raw["y_alt"] = encode_alteration(comp_raw["Alteration"].values)
    comp_raw["y_2ppm"] = (comp_raw["Au_mean_ppm"].values >= TARGET_CUTOFF_PPM).astype(np.int64)

    n_total = len(comp_raw)
    y_2ppm_all = comp_raw["y_2ppm"].values
    print(f"Fimiston 2.0 ppm Pipeline: {n_total} composites | {int(y_2ppm_all.sum())} positives ({100*y_2ppm_all.mean():.2f}%)")

    if args.recompute_exports_only and (out_dir / "fimiston_2ppm_model_3d.npz").exists() and (out_dir / "highgrade_2ppm_benchmark.csv").exists():
        print("Reusing saved 4-fold benchmark CSVs and 3-D probability NPZ...")
        bench_df = pd.read_csv(out_dir / "highgrade_2ppm_benchmark.csv")
        fold_df = pd.read_csv(out_dir / "highgrade_2ppm_fold_breakdown.csv")
        d2 = np.load(out_dir / "fimiston_2ppm_model_3d.npz", allow_pickle=True)
        prob_2ppm_core = d2["prob_2ppm_core"]
        hi_prob_2ppm = d2["hi_prob_2ppm"]
        th_oof = float(d2["threshold"][0]) if "threshold" in d2 else 0.20

        collars_all = build_collar_table(df)
        topo_all = TopographySurface(collars_all)
        comp_full = add_depth_features(comp_raw.copy(), topo_all)
        y_alt_full = comp_full["y_alt"].values.astype(np.int64)
        y2_full = comp_full["y_2ppm"].values.astype(np.float32)

        z_npz = np.load(args.npz, allow_pickle=True)
        gx, gy, gz = z_npz["gx"], z_npz["gy"], z_npz["gz"]
        hi_gx, hi_gy, hi_gz = z_npz["hi_gx"], z_npz["hi_gy"], z_npz["hi_gz"]
        hi_vol = z_npz["hi_vol"].astype(np.int16)
        hi_au = z_npz["hi_au_vol"].astype(np.float32)
        hi_valid = (hi_vol >= 0) & np.isfinite(hi_au)

        prob_2ppm_core, core_rec_before, core_rec_after = _condition_2ppm_voxels(prob_2ppm_core, comp_full, gx, gy, gz)
        hi_prob_2ppm, hi_rec_before, hi_rec_after = _condition_2ppm_voxels(hi_prob_2ppm, comp_full, hi_gx, hi_gy, hi_gz)
        th_dom = float(args.delineation_th)
        hi_dom2 = hi_valid & (hi_prob_2ppm >= th_dom)
    else:
        # 2. Independent 4-Fold Stratified Blind Validation at 2.0 ppm Cut-off
        model_names = (
            "3D Anisotropic IDW (2.0 ppm Indicator, 32-NN)",
            "3D Anisotropic IDW (0.5 ppm Halo Proxy, 32-NN)",
            "0.5 ppm-Trained GeoGradeResAttnNet Proxy",
            "Random Forest (4D + 2.0 ppm kNN)",
            "HistGradientBoosting (4D + 2.0 ppm kNN)",
            "Dedicated 2.0 ppm GeoHighGradeNet (MC-Dropout)",
        )
        oof_probs: Dict[str, np.ndarray] = {m: np.zeros(n_total, dtype=np.float32) for m in model_names}
        oof_th_list: List[float] = []
        vox_y_true, vox_p_pred = [], []
        fold_rows = []

        for f_idx, blind_hole_ids in enumerate(fold_holes_list):
            tr_hole_ids = all_holes - blind_hole_ids
            is_blind = comp_raw["Hole_ID"].isin(blind_hole_ids).values
            tr_collars = build_collar_table(df[df["Hole_ID"].isin(tr_hole_ids)])
            topo_tr = TopographySurface(tr_collars)
            comp_fold = add_depth_features(comp_raw.copy(), topo_tr)
            comp_tr = comp_fold[~is_blind].copy()
            comp_blind = comp_fold[is_blind].copy()

            coord_enc = CoordinateEncoder(comp_tr[["X", "Y", "Z"]].values, comp_tr["Depth_Below_Surf"].values)
            tr_4d = coord_enc.encode(comp_tr[["X", "Y", "Z"]].values, comp_tr["Depth_Below_Surf"].values)
            blind_4d = coord_enc.encode(comp_blind[["X", "Y", "Z"]].values, comp_blind["Depth_Below_Surf"].values)

            tr_y_lith = comp_tr["y"].values.astype(np.int64)
            tr_y_alt = comp_tr["y_alt"].values.astype(np.int64)
            tr_au = comp_tr["Au_mean_ppm"].values.astype(np.float32)
            tr_y2 = comp_tr["y_2ppm"].values.astype(np.float32)
            tr_groups = comp_tr["Hole_ID"].map(hole_to_group).values
            blind_y2 = comp_blind["y_2ppm"].values.astype(np.int64)

            in_tr_i, in_va_i = split_blind_holes(tr_groups, test_size=0.20, seed=seed + f_idx + 1)

            # Build dedicated 2.0 ppm k-NN tokens
            tr_tok2, tr_idw2, tr_idw05 = build_highgrade_knn_context(
                tr_4d[:, :3], tr_4d[:, :3], tr_y_lith, tr_y_alt, tr_au,
                k, num_lith, aniso_z, tr_groups, tr_groups, exclude_same_hole=True,
                target_cutoff_ppm=TARGET_CUTOFF_PPM, halo_cutoff_ppm=HALO_CUTOFF_PPM,
            )
            bl_tok2, bl_idw2, bl_idw05 = build_highgrade_knn_context(
                blind_4d[:, :3], tr_4d[:, :3], tr_y_lith, tr_y_alt, tr_au,
                k, num_lith, aniso_z, exclude_same_hole=False,
                target_cutoff_ppm=TARGET_CUTOFF_PPM, halo_cutoff_ppm=HALO_CUTOFF_PPM,
            )

            # Prior 0.5 ppm model proxy (from prior workflow) for direct empirical comparison
            tr_tok_g, tr_idw_g = build_grade_knn_context(
                tr_4d[:, :3], tr_4d[:, :3], tr_y_lith, tr_au, k, num_lith, aniso_z,
                tr_groups, tr_groups, exclude_same_hole=True, ore_cutoff_ppm=HALO_CUTOFF_PPM,
            )
            bl_tok_g, bl_idw_g = build_grade_knn_context(
                blind_4d[:, :3], tr_4d[:, :3], tr_y_lith, tr_au, k, num_lith, aniso_z,
                exclude_same_hole=False, ore_cutoff_ppm=HALO_CUTOFF_PPM,
            )
            _, _, grade05_model = train_grade_model(
                tr_4d[in_tr_i], tr_tok_g[in_tr_i], tr_idw_g[in_tr_i], tr_au[in_tr_i],
                tr_4d[in_va_i], tr_tok_g[in_va_i], tr_idw_g[in_va_i], tr_au[in_va_i],
                epochs=epochs_2ppm, cfg=training_cfg, device=device, ore_cutoff_ppm=HALO_CUTOFF_PPM, verbose=False,
            )
            _, _, bl_p05_proxy = predict_grade_volume(
                grade05_model, blind_4d, bl_tok_g, bl_idw_g, device, mc_passes=mc_passes
            )

            # Classical baselines on identical 2.0 ppm tabular features
            X_tr = _build_2ppm_tabular_features(tr_4d, tr_tok2, tr_idw2, tr_idw05, num_lith)
            X_bl = _build_2ppm_tabular_features(blind_4d, bl_tok2, bl_idw2, bl_idw05, num_lith)
            rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=seed + f_idx, n_jobs=1)
            rf.fit(X_tr, tr_y2.astype(int))
            bl_rf = rf.predict_proba(X_bl)[:, 1] if len(rf.classes_) > 1 else np.zeros(len(X_bl))

            hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, random_state=seed + f_idx)
            hgb.fit(X_tr, tr_y2.astype(int))
            bl_hgb = hgb.predict_proba(X_bl)[:, 1] if len(hgb.classes_) > 1 else np.zeros(len(X_bl))

            # Dedicated 2.0 ppm GeoHighGradeNet
            va_probs_2, hg_model = train_highgrade_classifier(
                tr_4d[in_tr_i], tr_tok2[in_tr_i], tr_idw2[in_tr_i], tr_y2[in_tr_i],
                tr_4d[in_va_i], tr_tok2[in_va_i], tr_idw2[in_va_i], tr_y2[in_va_i],
                epochs=epochs_2ppm, cfg=training_cfg, device=device, verbose=False,
            )
            fold_th = find_optimal_f1_threshold(tr_y2[in_va_i].astype(int), va_probs_2)
            oof_th_list.append(fold_th)
            bl_hg, _ = predict_highgrade_mc(hg_model, blind_4d, bl_tok2, bl_idw2, device, mc_passes=mc_passes)

            oof_probs["3D Anisotropic IDW (2.0 ppm Indicator, 32-NN)"][is_blind] = bl_idw2
            oof_probs["3D Anisotropic IDW (0.5 ppm Halo Proxy, 32-NN)"][is_blind] = bl_idw05
            oof_probs["0.5 ppm-Trained GeoGradeResAttnNet Proxy"][is_blind] = bl_p05_proxy
            oof_probs["Random Forest (4D + 2.0 ppm kNN)"][is_blind] = bl_rf.astype(np.float32)
            oof_probs["HistGradientBoosting (4D + 2.0 ppm kNN)"][is_blind] = bl_hgb.astype(np.float32)
            oof_probs["Dedicated 2.0 ppm GeoHighGradeNet (MC-Dropout)"][is_blind] = bl_hg

            # Reconstruct unconditioned 3-D 2.0 ppm probability grid from training holes ONLY
            gx, gy, gz, grid_xyz, grid_dims = build_fimiston_3d_grid(comp_fold, build_collar_table(df), cfg)
            nx, ny, nz = grid_dims
            max_support_xy = float(grid_cfg.get("max_support_dist_m", 550.0))
            max_support_z = float(grid_cfg.get("max_support_z_m", 260.0))
            topo_2d, _, valid_mask_3d = compute_fimiston_masks(
                gx, gy, gz, topo_tr, comp_tr[["X", "Y", "Z"]].values, max_support_xy, max_support_z
            )
            valid_flat = valid_mask_3d.ravel()
            _, _, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
            grid_depth = np.maximum(0.0, np.repeat(topo_2d[:, :, None], nz, axis=2).ravel() - ZZ.ravel())
            grid_4d_val = coord_enc.encode(grid_xyz[valid_flat], grid_depth[valid_flat])
            g_tok2, g_idw2, _ = build_highgrade_knn_context(
                grid_4d_val[:, :3], tr_4d[:, :3], tr_y_lith, tr_y_alt, tr_au,
                k, num_lith, aniso_z, target_cutoff_ppm=TARGET_CUTOFF_PPM, halo_cutoff_ppm=HALO_CUTOFF_PPM,
            )
            g_p2_v, _ = predict_highgrade_mc(hg_model, grid_4d_val, g_tok2, g_idw2, device, mc_passes=min(mc_passes, 6))
            p2_flat = np.zeros(len(grid_xyz), dtype=np.float32)
            p2_flat[valid_flat] = g_p2_v
            p2_vol = p2_flat.reshape(nx, ny, nz)
            den_g = gaussian_filter(valid_mask_3d.astype(np.float32), sigma=(0.7, 0.7, 0.5))
            sm_p2_vol = np.where(
                valid_mask_3d & (den_g > 1e-4),
                gaussian_filter(np.where(valid_mask_3d, p2_vol, 0.0), sigma=(0.7, 0.7, 0.5)) / np.maximum(den_g, 1e-6),
                np.nan,
            ).astype(np.float32)

            ix_b = np.clip(np.round((comp_blind["X"].values - gx[0]) / (gx[1] - gx[0])).astype(int), 0, nx - 1)
            iy_b = np.clip(np.round((comp_blind["Y"].values - gy[0]) / (gy[1] - gy[0])).astype(int), 0, ny - 1)
            iz_b = np.clip(np.round((comp_blind["Z"].values - gz[0]) / (gz[1] - gz[0])).astype(int), 0, nz - 1)
            vp = sm_p2_vol[ix_b, iy_b, iz_b]
            ok = np.isfinite(vp)
            if ok.any():
                vox_y_true.append(blind_y2[ok])
                vox_p_pred.append(vp[ok])

            fm = evaluate_highgrade_predictions(blind_y2, bl_hg, threshold=fold_th)
            fold_rows.append(
                {
                    "Fold": f_idx + 1,
                    "Blind_Composites": len(comp_blind),
                    "Blind_2ppm_Hits": int(blind_y2.sum()),
                    "Supported_3D_Voxels": int(ok.sum()),
                    "Optimal_Th": round(fold_th, 3),
                    "ROC_AUC": fm["ROC_AUC"],
                    "PR_AUC": fm["PR_AUC"],
                    "Top10_Capture_Pct": fm["Top10_Capture_Pct"],
                    "Top10_Lift": fm["Top10_Lift"],
                }
            )
            print(
                f"  2ppm Fold {f_idx+1}/4: n={len(comp_blind)} (pos={int(blind_y2.sum())}) | "
                f"ROC-AUC={fm['ROC_AUC']} | PR-AUC={fm['PR_AUC']} | Top10% Capture={fm['Top10_Capture_Pct']}%"
            )

        th_opt = float(np.median(oof_th_list))
        bench_rows = []
        for m_name, probs in oof_probs.items():
            m_th = th_opt if "GeoHighGradeNet" in m_name else find_optimal_f1_threshold(y_2ppm_all, probs)
            row = evaluate_highgrade_predictions(y_2ppm_all, probs, threshold=m_th)
            row = {"Model": m_name, "Eval_Th": round(m_th, 3), **row}
            bench_rows.append(row)

        if len(vox_y_true) > 0:
            vy = np.concatenate(vox_y_true)
            vp = np.concatenate(vox_p_pred)
            v_row = evaluate_highgrade_predictions(vy, vp, threshold=th_opt)
            bench_rows.append({"Model": f"Reconstructed 3D 2.0 ppm Grid (Unconditioned, n={len(vy)})", "Eval_Th": round(th_opt, 3), **v_row})

        bench_df = pd.DataFrame(bench_rows)
        fold_df = pd.DataFrame(fold_rows)

        # 3. Train Final Production GeoHighGradeNet on 100% Data & Delineate 3-D 2.0 ppm Domain
        print("\nTraining final production GeoHighGradeNet (Au >= 2.0 ppm) on 100% Fimiston data...")
        collars_all = build_collar_table(df)
        topo_all = TopographySurface(collars_all)
        comp_full = add_depth_features(comp_raw.copy(), topo_all)
        coord_enc_full = CoordinateEncoder(comp_full[["X", "Y", "Z"]].values, comp_full["Depth_Below_Surf"].values)
        coords_4d_full = coord_enc_full.encode(comp_full[["X", "Y", "Z"]].values, comp_full["Depth_Below_Surf"].values)

        y_lith_full = comp_full["y"].values.astype(np.int64)
        y_alt_full = comp_full["y_alt"].values.astype(np.int64)
        au_full = comp_full["Au_mean_ppm"].values.astype(np.float32)
        y2_full = comp_full["y_2ppm"].values.astype(np.float32)
        groups_full = comp_full["Hole_ID"].map(hole_to_group).values

        tr_f, va_f = split_blind_holes(groups_full, test_size=0.20, seed=seed)
        tok2_full, idw2_full, _ = build_highgrade_knn_context(
            coords_4d_full[:, :3], coords_4d_full[:, :3], y_lith_full, y_alt_full, au_full,
            k, num_lith, aniso_z, groups_full, groups_full, exclude_same_hole=True,
            target_cutoff_ppm=TARGET_CUTOFF_PPM, halo_cutoff_ppm=HALO_CUTOFF_PPM,
        )
        _, prod_model = train_highgrade_classifier(
            coords_4d_full[tr_f], tok2_full[tr_f], idw2_full[tr_f], y2_full[tr_f],
            coords_4d_full[va_f], tok2_full[va_f], idw2_full[va_f], y2_full[va_f],
            epochs=epochs_2ppm, cfg=training_cfg, device=device, verbose=True,
        )
        prod_model = finetune_highgrade_on_all(
            prod_model, coords_4d_full, tok2_full, idw2_full, y2_full, training_cfg, device,
            epochs=int(training_cfg.get("epochs_finetune", 8)),
        )
        torch.save(prod_model.state_dict(), out_dir / "highgrade_2ppm_model_v3.pt")

        # Project onto the production Fimiston grid (loaded from voxel_model_3d_v3.npz)
        z_npz = np.load(args.npz, allow_pickle=True)
        gx, gy, gz = z_npz["gx"], z_npz["gy"], z_npz["gz"]
        valid_mask_3d = z_npz["valid_mask_3d"].astype(bool)
        topo_2d = z_npz["topo_2d"]
        hi_gx, hi_gy, hi_gz = z_npz["hi_gx"], z_npz["hi_gy"], z_npz["hi_gz"]
        hi_vol = z_npz["hi_vol"].astype(np.int16)
        hi_au = z_npz["hi_au_vol"].astype(np.float32)
        hi_valid = (hi_vol >= 0) & np.isfinite(hi_au)

        nx, ny, nz = len(gx), len(gy), len(gz)
        XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
        grid_xyz = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])
        valid_flat = valid_mask_3d.ravel()
        grid_depth = np.maximum(0.0, np.repeat(topo_2d[:, :, None], nz, axis=2).ravel() - ZZ.ravel())
        grid_4d_val = coord_enc_full.encode(grid_xyz[valid_flat], grid_depth[valid_flat])
        g_tok2, g_idw2, _ = build_highgrade_knn_context(
            grid_4d_val[:, :3], coords_4d_full[:, :3], y_lith_full, y_alt_full, au_full,
            k, num_lith, aniso_z, target_cutoff_ppm=TARGET_CUTOFF_PPM, halo_cutoff_ppm=HALO_CUTOFF_PPM,
        )
        p2_v, std2_v = predict_highgrade_mc(prod_model, grid_4d_val, g_tok2, g_idw2, device, mc_passes=mc_passes)

        p2_flat = np.zeros(len(grid_xyz), dtype=np.float32)
        std2_flat = np.zeros(len(grid_xyz), dtype=np.float32)
        p2_flat[valid_flat] = p2_v
        std2_flat[valid_flat] = std2_v
        den_g = gaussian_filter(valid_mask_3d.astype(np.float32), sigma=(0.7, 0.7, 0.5))
        prob_2ppm_core = np.where(
            valid_mask_3d & (den_g > 1e-4),
            gaussian_filter(np.where(valid_mask_3d, p2_flat.reshape(nx, ny, nz), 0.0), sigma=(0.7, 0.7, 0.5)) / np.maximum(den_g, 1e-6),
            np.nan,
        ).astype(np.float32)
        prob_2ppm_core, core_rec_before, core_rec_after = _condition_2ppm_voxels(prob_2ppm_core, comp_full, gx, gy, gz)

        upsample = int(grid_cfg.get("upsample_factor", 2))
        hi_prob_2ppm = np.where(
            hi_valid,
            np.clip(zoom(np.nan_to_num(prob_2ppm_core, nan=0.0), zoom=upsample, order=1), 0.0, 1.0),
            np.nan,
        ).astype(np.float32)
        hi_prob_2ppm, hi_rec_before, hi_rec_after = _condition_2ppm_voxels(hi_prob_2ppm, comp_full, hi_gx, hi_gy, hi_gz)
        th_oof = th_opt
        th_dom = float(args.delineation_th)
        hi_dom2 = hi_valid & (hi_prob_2ppm >= th_dom)

    # Compute 3D alteration volume on 2x grid (same 16-NN anisotropic IDW as geometry script)
    XX_h, YY_h, ZZ_h = np.meshgrid(hi_gx, hi_gy, hi_gz, indexing="ij")
    valid_pts_h = np.column_stack([XX_h[hi_valid], YY_h[hi_valid], ZZ_h[hi_valid]])
    scale_alt = np.array([1.0, 1.0, aniso_z], dtype=np.float64)
    alt_tree = cKDTree(comp_full[["X", "Y", "Z"]].values * scale_alt)
    d_alt, i_alt = alt_tree.query(valid_pts_h * scale_alt, k=16)
    w_alt = 1.0 / (d_alt + 15.0) ** 2.0
    w_alt /= np.maximum(w_alt.sum(axis=1, keepdims=True), 1e-12)
    alt_probs_v = np.column_stack([(w_alt * (y_alt_full[i_alt] == a_i)).sum(axis=1) for a_i in range(len(ALTERATION_CLASSES))])
    hi_alt = np.full(hi_vol.shape, -1, dtype=np.int16)
    hi_alt[hi_valid] = alt_probs_v.argmax(axis=1).astype(np.int16)

    # 4. Exclusive 2.0 ppm Geological Associations & Wireframe Export
    dx = float(abs(hi_gx[1] - hi_gx[0]))
    dy = float(abs(hi_gy[1] - hi_gy[0]))
    dz = float(abs(hi_gz[1] - hi_gz[0]))
    voxel_vol_m3 = dx * dy * dz

    lith_2_df, alt_2_df = _compute_exclusive_2ppm_associations(
        hi_valid, hi_vol, hi_alt, hi_au, hi_dom2, voxel_vol_m3, class_names, comp_full
    )

    # Extract closed Marching-Cubes solid from classified P(Au >= 2.0) >= th_dom
    field_2 = np.where(hi_valid, hi_prob_2ppm, 0.0).astype(np.float32)
    pad_2 = np.pad(field_2, pad_width=1, mode="constant", constant_values=0.0)
    verts, faces, _, _ = marching_cubes(pad_2, level=th_dom, spacing=(dx, dy, dz))
    verts[:, 0] += hi_gx[0] - dx
    verts[:, 1] += hi_gy[0] - dy
    verts[:, 2] += hi_gz[0] - dz
    mesh_vol = compute_closed_mesh_volume(verts, faces)
    surf_area = float(mesh_surface_area(verts, faces))
    strike_deg, plunge_deg, _ = compute_pca_orientation(verts)

    write_obj(out_dir / "fimiston_2ppm_classified_orebody.obj", verts, faces, "classified_2ppm")
    write_binary_stl(out_dir / "fimiston_2ppm_classified_orebody.stl", verts, faces, "classified_2ppm")
    write_ply(out_dir / "fimiston_2ppm_classified_orebody.ply", verts, faces, hex_to_rgb("#dc2626"))

    sg_arr = np.array([FIMISTON_SG_MAP.get(c, 2.75) for c in class_names], dtype=np.float64)
    ton_dom2 = float((voxel_vol_m3 * sg_arr[hi_vol[hi_dom2]]).sum())
    met_dom2 = float(((voxel_vol_m3 * sg_arr[hi_vol[hi_dom2]]) * hi_au[hi_dom2]).sum())

    # Save all CSVs, NPZ, JSON, PNG, and HTML
    bench_df.to_csv(out_dir / "highgrade_2ppm_benchmark.csv", index=False)
    fold_df.to_csv(out_dir / "highgrade_2ppm_fold_breakdown.csv", index=False)
    lith_2_df.to_csv(out_dir / "lithology_association_2ppm_exclusive.csv", index=False)
    alt_2_df.to_csv(out_dir / "alteration_association_2ppm_exclusive.csv", index=False)

    np.savez_compressed(
        out_dir / "fimiston_2ppm_model_3d.npz",
        gx=gx, gy=gy, gz=gz,
        prob_2ppm_core=prob_2ppm_core,
        hi_gx=hi_gx, hi_gy=hi_gy, hi_gz=hi_gz,
        hi_prob_2ppm=hi_prob_2ppm,
        hi_dom2=hi_dom2,
        threshold=np.array([th_dom], dtype=np.float32),
    )

    summary = {
        "target_cutoff_ppm": TARGET_CUTOFF_PPM,
        "total_composites": int(n_total),
        "positive_2ppm_composites": int(y2_full.sum()),
        "positive_rate_pct": round(100.0 * float(y2_full.mean()), 2),
        "positive_holes": int(comp_full.loc[comp_full["y_2ppm"] == 1, "Hole_ID"].nunique()),
        "oof_optimal_threshold": round(th_oof, 3),
        "delineation_threshold": round(th_dom, 3),
        "core_2ppm_recall_before_cond_pct": round(core_rec_before, 1),
        "core_2ppm_recall_after_cond_pct": round(core_rec_after, 1),
        "upsampled_2ppm_recall_before_cond_pct": round(hi_rec_before, 1),
        "upsampled_2ppm_recall_after_cond_pct": round(hi_rec_after, 1),
        "classified_2ppm_voxels_hi": int(hi_dom2.sum()),
        "classified_2ppm_mesh_vol_m3": round(mesh_vol, 1),
        "classified_2ppm_surface_area_m2": round(surf_area, 1),
        "classified_2ppm_tonnage_Mt": round(ton_dom2 / 1e6, 4),
        "classified_2ppm_mean_au_ppm": round(met_dom2 / max(ton_dom2, 1e-9), 4),
        "classified_2ppm_au_koz": round(met_dom2 / (TROY_OZ_G * 1e3), 2),
        "classified_2ppm_pca_azimuth_deg": round(strike_deg, 1),
        "classified_2ppm_pca_plunge_deg": round(plunge_deg, 1),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "summary_2ppm.json").write_text(json.dumps(summary, indent=2))

    _plot_2ppm_summary(bench_df, lith_2_df, alt_2_df, out_dir / "01_fimiston_2ppm_validation_and_associations.png")
    _build_2ppm_interactive_html(
        hi_gx, hi_gy, hi_gz, hi_prob_2ppm, hi_valid, th_dom, verts, faces, comp_full,
        out_dir / "interactive_3d_2ppm_orebody.html",
    )

    print("\n=== DEDICATED 2.0 PPM BLIND-HOLE BENCHMARK ===")
    print(bench_df.to_string(index=False))
    print("\n=== EXCLUSIVE 2.0 PPM LITHOLOGY ASSOCIATIONS ===")
    print(lith_2_df[["Rock_Type", "Model_Share_of_2ppm_Ton_Pct", "Model_2ppm_Enrichment_Lift", "DH_2ppm_Composites", "DH_Share_of_2ppm_Pct", "DH_2ppm_Enrichment_Lift"]].to_string(index=False))
    print("\n=== EXCLUSIVE 2.0 PPM ALTERATION ASSOCIATIONS ===")
    print(alt_2_df[["Alteration", "Model_Share_of_2ppm_Ton_Pct", "Model_2ppm_Enrichment_Lift", "DH_2ppm_Composites", "DH_Share_of_2ppm_Pct", "DH_2ppm_Enrichment_Lift"]].to_string(index=False))
    print(f"\nCompleted in {summary['elapsed_min']} min → {out_dir}")


if __name__ == "__main__":
    main()
