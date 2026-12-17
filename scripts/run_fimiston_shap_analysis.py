"""
SHAP Interpretability & Uncertainty Quantification for Fimiston Gold Modelling.

Computes Shapley attributions across both Gold Grade / Prospectivity AND
MC-Dropout Epistemic Model Uncertainty directly on the deployed PyTorch models:

  1. Exact Coalition Shapley on ``GeoGradeResAttnNet`` (``au_grade_model_v3.pt``):
       - Continuous Au grade: ``log10(Au + 0.005)``
       - Mineralized Ore Probability: ``P(Au >= ore_cutoff_ppm)``
       - MC-Dropout Epistemic Grade Uncertainty: ``std(log10 Au)`` across stochastic passes
     across semantic input groups (including Alteration, Veins & Shear when present).

  2. Exact Coalition Shapley on ``GeoResAttnCapsNetPlus`` (``lith_model_v3.pt``):
       - MC-Dropout Lithology Uncertainty (normalized Shannon Entropy) across 6 spatial/lith groups.

  3. Optional ``GeoHighGradeNet`` (if ``--hg-ckpt`` exists).

  4. Pure-Geology KernelSHAP (zero neighbor Au assay leakage) across all individual
     geological parameters (4D spatial + 2 neighbor geometry + 8 host lithologies
     + 5 hydrothermal alterations + 4 vein indicators + shear intensity) for:
       (a) Pure-geology Au >= ore_cutoff_ppm prospectivity
       (b) Pure-geology & spatial drivers of neural grade uncertainty (``au_std``)

  5. Stratified 3D Voxel Uncertainty Audit from ``voxel_model_3d_v3.npz`` grouped by
     host lithology, vein type, and horizontal distance to nearest drillhole.

Usage:
    python scripts/run_fimiston_shap_analysis.py ^
        --config configs/fimiston_modelling_config.yaml ^
        --models-dir work_fimiston_modelling/outputs ^
        --output-dir work_fimiston_modelling/shap
"""

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.features import CoordinateEncoder, build_knn_context
from src.data.fimiston_loader import (
    VEIN_TYPE_NAMES,
    desurvey_fimiston_and_composite,
    load_fimiston_data,
)
from src.data.labels import encode_labels
from src.data.loader import TopographySurface, add_depth_features, build_collar_table
from src.models.capsnet import GeoResAttnCapsNetPlus
from src.models.grade_net import GeoGradeResAttnNet, build_grade_knn_context
from src.models.highgrade_net import (
    ALTERATION_CLASSES,
    GeoHighGradeNet,
    build_highgrade_knn_context,
    encode_alteration,
)
from src.postprocessing.volume import compute_entropy


def _select_stratified_queries_and_bg(
    comp_df: pd.DataFrame,
    ore_cutoff: float = 2.0,
    n_pos: int = 35,
    n_neg: int = 35,
    n_bg: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pick stratified query indices (high-grade, halo, barren) and background medoids."""
    rng = np.random.RandomState(seed)
    au = comp_df["Au_mean_ppm"].values
    pos_idx = np.where(au >= ore_cutoff)[0]
    halo_idx = np.where((au >= 0.5) & (au < ore_cutoff))[0]
    barren_idx = np.where(au < 0.5)[0]

    q_pos = rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False) if len(pos_idx) else np.array([], dtype=int)
    q_halo = rng.choice(halo_idx, size=min(n_neg // 2, len(halo_idx)), replace=False) if len(halo_idx) else np.array([], dtype=int)
    q_bar = rng.choice(barren_idx, size=min(n_neg - len(q_halo), len(barren_idx)), replace=False)
    q_idx = np.concatenate([q_pos, q_halo, q_bar])

    bg_pos = rng.choice(pos_idx, size=min(2, len(pos_idx)), replace=False) if len(pos_idx) else np.array([], dtype=int)
    bg_halo = rng.choice(halo_idx, size=min(4, len(halo_idx)), replace=False) if len(halo_idx) else np.array([], dtype=int)
    bg_bar = rng.choice(barren_idx, size=min(n_bg - len(bg_pos) - len(bg_halo), len(barren_idx)), replace=False)
    bg_idx = np.concatenate([bg_pos, bg_halo, bg_bar])
    return q_idx, bg_idx


def _enable_mc_dropout(model: nn.Module) -> None:
    """Keep LayerNorm/attention eval while activating Dropout layers for MC sampling."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()


def _exact_coalition_shapley_pytorch(
    predict_fn,
    q_coords: np.ndarray,
    q_tokens: np.ndarray,
    q_scalar: Optional[np.ndarray],
    bg_coords: np.ndarray,
    bg_tokens: np.ndarray,
    bg_scalar: Optional[np.ndarray],
    group_slices: List[Tuple[str, str, slice]],
    batch_size: int = 8192,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute exact Shapley values across M semantic feature groups via all 2^M coalitions."""
    m_groups = len(group_slices)
    n_coal = 1 << m_groups
    n_q = len(q_coords)
    n_bg = len(bg_coords)

    masks = np.array([[(c >> i) & 1 for i in range(m_groups)] for c in range(n_coal)], dtype=bool)
    fact = [math.factorial(i) for i in range(m_groups + 1)]
    shap_weights = np.zeros((m_groups, n_coal), dtype=np.float64)
    for i in range(m_groups):
        for c in range(n_coal):
            if not masks[c, i]:
                s_len = int(masks[c].sum())
                shap_weights[i, c] = fact[s_len] * fact[m_groups - s_len - 1] / fact[m_groups]

    f_coal = np.zeros((n_q, n_coal), dtype=np.float64)
    base_preds = predict_fn(q_coords, q_tokens, q_scalar)
    bg_preds = predict_fn(bg_coords, bg_tokens, bg_scalar)
    base_val = float(bg_preds.mean())

    for qi in range(n_q):
        c_arr = np.repeat(bg_coords[None, :, :], n_coal, axis=0).copy()
        t_arr = np.repeat(bg_tokens[None, :, :, :], n_coal, axis=0).copy()
        s_arr = np.repeat(bg_scalar[None, :], n_coal, axis=0).copy() if bg_scalar is not None else None

        for g_idx, (_, kind, slc) in enumerate(group_slices):
            active = masks[:, g_idx]
            if kind == "coord":
                c_arr[active, :, slc] = q_coords[qi, slc]
            elif kind == "token":
                t_arr[active, :, :, slc] = q_tokens[qi, :, slc]
            elif kind == "token_plus_scalar":
                t_arr[active, :, :, slc] = q_tokens[qi, :, slc]
                if s_arr is not None and q_scalar is not None:
                    s_arr[active, :] = q_scalar[qi]

        flat_c = c_arr.reshape(n_coal * n_bg, -1)
        flat_t = t_arr.reshape(n_coal * n_bg, q_tokens.shape[1], q_tokens.shape[2])
        flat_s = s_arr.reshape(n_coal * n_bg) if s_arr is not None else None

        preds_list = []
        for start in range(0, len(flat_c), batch_size):
            end = start + batch_size
            preds_list.append(
                predict_fn(
                    flat_c[start:end],
                    flat_t[start:end],
                    None if flat_s is None else flat_s[start:end],
                )
            )
        preds = np.concatenate(preds_list).reshape(n_coal, n_bg)
        f_coal[qi] = preds.mean(axis=1)

    shap_vals = np.zeros((n_q, m_groups), dtype=np.float64)
    for i in range(m_groups):
        bit = 1 << i
        for c in range(n_coal):
            if not masks[c, i]:
                shap_vals[:, i] += shap_weights[i, c] * (f_coal[:, c | bit] - f_coal[:, c])

    return shap_vals, base_preds, base_val


def _kernel_shap_tabular(
    predict_fn,
    X_explain: np.ndarray,
    X_bg: np.ndarray,
    n_coalitions: int = 260,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """KernelSHAP with paired antithetic coalition sampling over M tabular features."""
    rng = np.random.RandomState(seed)
    n_exp, m_feat = X_explain.shape
    n_bg = len(X_bg)
    base_val = float(predict_fn(X_bg).mean())

    half = n_coalitions // 2
    Z = np.zeros((half * 2, m_feat), dtype=np.float64)
    weights = np.zeros(half * 2, dtype=np.float64)
    for idx in range(half):
        s_size = rng.randint(1, m_feat)
        chosen = rng.choice(m_feat, size=s_size, replace=False)
        z = np.zeros(m_feat, dtype=np.float64)
        z[chosen] = 1.0
        z_comp = 1.0 - z
        s_comp = m_feat - s_size
        Z[2 * idx] = z
        Z[2 * idx + 1] = z_comp
        weights[2 * idx] = (m_feat - 1) / (math.comb(m_feat, s_size) * s_size * (m_feat - s_size))
        weights[2 * idx + 1] = (m_feat - 1) / (math.comb(m_feat, s_comp) * s_comp * (m_feat - s_comp))

    W = np.diag(weights)
    Z_aug = np.hstack([np.ones((len(Z), 1)), Z])
    XtWX = Z_aug.T @ W @ Z_aug + 1e-8 * np.eye(m_feat + 1)
    proj = np.linalg.solve(XtWX, Z_aug.T @ W)

    shap_vals = np.zeros((n_exp, m_feat), dtype=np.float64)
    Z_bool = Z.astype(bool)
    for qi in range(n_exp):
        X_masked = np.repeat(X_bg[None, :, :], len(Z), axis=0).copy()
        for m in range(m_feat):
            X_masked[Z_bool[:, m], :, m] = X_explain[qi, m]
        y_coal = predict_fn(X_masked.reshape(len(Z) * n_bg, m_feat)).reshape(len(Z), n_bg).mean(axis=1)
        phi = (proj @ y_coal)[1:]
        fx = float(predict_fn(X_explain[qi : qi + 1])[0])
        shap_vals[qi] = phi + ((fx - base_val) - phi.sum()) / m_feat

    return shap_vals, base_val


def _summarize_neural_shap(shap_arr: np.ndarray, groups: List[Tuple[str, str, slice]], is_pos: np.ndarray) -> pd.DataFrame:
    """Aggregate exact Shapley values into mean |SHAP|, percentage share, and high-grade/barren splits."""
    mean_abs = np.abs(shap_arr).mean(axis=0)
    tot = max(float(mean_abs.sum()), 1e-12)
    mean_pos = shap_arr[is_pos].mean(axis=0) if is_pos.any() else np.zeros(len(groups))
    mean_neg = shap_arr[~is_pos].mean(axis=0) if (~is_pos).any() else np.zeros(len(groups))
    rows = []
    for idx, (gname, _, _) in enumerate(groups):
        rows.append(
            {
                "Feature_Group": gname,
                "Mean_Abs_SHAP": round(float(mean_abs[idx]), 5),
                "Share_Pct": round(100.0 * float(mean_abs[idx]) / tot, 2),
                "Mean_SHAP_HighGrade": round(float(mean_pos[idx]), 5),
                "Mean_SHAP_Background": round(float(mean_neg[idx]), 5),
            }
        )
    return pd.DataFrame(rows).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)


def _summarize_tabular_shap(
    shap_tab: np.ndarray,
    X_tab: np.ndarray,
    feat_names: List[str],
    n_pos: int,
) -> pd.DataFrame:
    """Summarize KernelSHAP attributions across pure-geology features."""
    mean_abs = np.abs(shap_tab).mean(axis=0)
    tot = max(float(mean_abs.sum()), 1e-12)
    rows = []
    for fi, fname in enumerate(feat_names):
        corr = float(np.corrcoef(X_tab[:, fi], shap_tab[:, fi])[0, 1]) if np.std(X_tab[:, fi]) > 1e-9 else 0.0
        rows.append(
            {
                "Parameter": fname,
                "Mean_Abs_SHAP": round(float(mean_abs[fi]), 5),
                "Share_Pct": round(100.0 * float(mean_abs[fi]) / tot, 2),
                "Corr_Value_vs_SHAP": round(corr if np.isfinite(corr) else 0.0, 3),
                "Mean_SHAP_HighGrade": round(float(shap_tab[:n_pos, fi].mean()), 5) if n_pos > 0 else 0.0,
                "Mean_SHAP_Barren": round(float(shap_tab[n_pos:, fi].mean()), 5) if n_pos < len(shap_tab) else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)


def _color_for_group(name: str) -> str:
    if "Au" in name:
        return "#dc2626"
    if "Vein" in name or "Shear" in name:
        return "#9333ea"
    if "Alteration" in name or "Lithology" in name:
        return "#f59e0b"
    return "#2563eb"


def _plot_shap_suite(
    df_ore: pd.DataFrame,
    df_au: pd.DataFrame,
    shap_tab: np.ndarray,
    X_tab: np.ndarray,
    feat_names: List[str],
    ore_cutoff: float,
    out_path: Path,
) -> None:
    """Save 4-panel SHAP interpretability figure for Au grade & prospectivity."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    for ax, df_s, xlabel, title in [
        (axes[0, 0], df_ore, f"Mean |SHAP| (Impact on P(Au >= {ore_cutoff:g} ppm))", f"(A) Exact Shapley: P(Au >= {ore_cutoff:g} ppm) Ore Head"),
        (axes[0, 1], df_au, "Mean |SHAP| (Impact on log10(Au + 0.005))", "(B) Exact Shapley: Continuous Au GeoGradeResAttnNet"),
    ]:
        s = df_s.sort_values("Mean_Abs_SHAP", ascending=True)
        y = np.arange(len(s))
        cols = [_color_for_group(f) for f in s["Feature_Group"]]
        ax.barh(y, s["Mean_Abs_SHAP"], color=cols, edgecolor="black", lw=0.5)
        mx = max(float(s["Mean_Abs_SHAP"].max()), 1e-6)
        for i, (_, r) in enumerate(s.iterrows()):
            ax.text(r["Mean_Abs_SHAP"] + mx * 0.02, i, f"{r['Mean_Abs_SHAP']:.4f} ({r['Share_Pct']:.1f}%)", va="center", fontsize=8.5)
        ax.set_yticks(y)
        ax.set_yticklabels(s["Feature_Group"], fontsize=9)
        ax.set_xlim(0, mx * 1.38)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    ax = axes[1, 0]
    mean_abs = np.abs(shap_tab).mean(axis=0)
    top_n = min(15, len(feat_names))
    top_idx = np.argsort(mean_abs)[-top_n:]
    y3 = np.arange(len(top_idx))
    cols_geo = [
        "#9333ea" if feat_names[i].startswith("Vein:") or "Shear" in feat_names[i]
        else ("#d97706" if feat_names[i].startswith("Alt:") else ("#0d9488" if feat_names[i].startswith("Lith:") else "#2563eb"))
        for i in top_idx
    ]
    ax.barh(y3, mean_abs[top_idx], color=cols_geo, edgecolor="black", lw=0.5)
    mx3 = max(float(mean_abs[top_idx].max()), 1e-6)
    for pos, fi in enumerate(top_idx):
        ax.text(mean_abs[fi] + mx3 * 0.02, pos, f"{mean_abs[fi]:.4f}", va="center", fontsize=8.5)
    ax.set_yticks(y3)
    ax.set_yticklabels([feat_names[i] for i in top_idx], fontsize=8.6)
    ax.set_xlim(0, mx3 * 1.25)
    ax.set_xlabel(f"Mean |SHAP| (Impact on P(Au >= {ore_cutoff:g} ppm) from Pure Geology & Veins)")
    ax.set_title("(C) Pure-Geology Feature Ranking (8 Lithologies, Alteration & Veins)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1, 1]
    top12 = np.argsort(mean_abs)[-12:]
    rng = np.random.RandomState(42)
    sc = None
    for pos, fi in enumerate(top12):
        vals = X_tab[:, fi]
        vmin, vmax = np.percentile(vals, 2), np.percentile(vals, 98)
        norm_v = np.clip((vals - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
        jitter = pos + rng.uniform(-0.22, 0.22, size=len(vals))
        sc = ax.scatter(shap_tab[:, fi], jitter, c=norm_v, cmap="coolwarm", s=16, alpha=0.75, edgecolors="none")
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.set_yticks(np.arange(len(top12)))
    ax.set_yticklabels([feat_names[i] for i in top12], fontsize=8.6)
    ax.set_xlabel(f"SHAP Value (- Lower P(>={ore_cutoff:g} ppm) | + Higher P(>={ore_cutoff:g} ppm))")
    ax.set_title("(D) Directional SHAP Beeswarm (Red = High Value, Blue = Low)", fontweight="bold")
    if sc is not None:
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("Normalized Feature Value", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        f"Fimiston SHAP Interpretability (Au >= {ore_cutoff:g} ppm): Spatial, 8 Host Lithologies, Alteration & Veins",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_uncertainty_shap_suite(
    df_u_grade: pd.DataFrame,
    df_u_lith: pd.DataFrame,
    df_u_tab: pd.DataFrame,
    vox_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save 4-panel SHAP Uncertainty Quantification figure."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # (A) Exact SHAP on MC-Dropout Grade Std
    ax = axes[0, 0]
    s1 = df_u_grade.sort_values("Mean_Abs_SHAP", ascending=True)
    y1 = np.arange(len(s1))
    cols1 = [_color_for_group(f) for f in s1["Feature_Group"]]
    ax.barh(y1, s1["Mean_Abs_SHAP"], color=cols1, edgecolor="black", lw=0.5)
    mx1 = max(float(s1["Mean_Abs_SHAP"].max()), 1e-6)
    for i, (_, r) in enumerate(s1.iterrows()):
        ax.text(r["Mean_Abs_SHAP"] + mx1 * 0.02, i, f"{r['Mean_Abs_SHAP']:.4f} ({r['Share_Pct']:.1f}%)", va="center", fontsize=8.5)
    ax.set_yticks(y1)
    ax.set_yticklabels(s1["Feature_Group"], fontsize=9)
    ax.set_xlim(0, mx1 * 1.38)
    ax.set_xlabel("Mean |SHAP| on MC-Dropout std(log10 Au)")
    ax.set_title("(A) Exact Shapley: Epistemic Au Grade Uncertainty (au_std)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # (B) Exact SHAP on MC-Dropout Lithology Entropy
    ax = axes[0, 1]
    s2 = df_u_lith.sort_values("Mean_Abs_SHAP", ascending=True)
    y2 = np.arange(len(s2))
    cols2 = [_color_for_group(f) for f in s2["Feature_Group"]]
    ax.barh(y2, s2["Mean_Abs_SHAP"], color=cols2, edgecolor="black", lw=0.5)
    mx2 = max(float(s2["Mean_Abs_SHAP"].max()), 1e-6)
    for i, (_, r) in enumerate(s2.iterrows()):
        ax.text(r["Mean_Abs_SHAP"] + mx2 * 0.02, i, f"{r['Mean_Abs_SHAP']:.4f} ({r['Share_Pct']:.1f}%)", va="center", fontsize=8.5)
    ax.set_yticks(y2)
    ax.set_yticklabels(s2["Feature_Group"], fontsize=9)
    ax.set_xlim(0, mx2 * 1.38)
    ax.set_xlabel("Mean |SHAP| on Normalized Shannon Entropy (MC-Dropout)")
    ax.set_title("(B) Exact Shapley: Epistemic Lithology Uncertainty (Entropy)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # (C) Pure-Geology KernelSHAP Drivers of Grade Uncertainty
    ax = axes[1, 0]
    s3 = df_u_tab.head(14).iloc[::-1]
    y3 = np.arange(len(s3))
    cols3 = ["#dc2626" if c > 0 else "#0284c7" for c in s3["Corr_Value_vs_SHAP"]]
    ax.barh(y3, s3["Mean_Abs_SHAP"], color=cols3, edgecolor="black", lw=0.5)
    mx3 = max(float(s3["Mean_Abs_SHAP"].max()), 1e-6)
    for i, (_, r) in enumerate(s3.iterrows()):
        sign = "+" if r["Corr_Value_vs_SHAP"] >= 0 else "-"
        ax.text(r["Mean_Abs_SHAP"] + mx3 * 0.02, i, f"{r['Mean_Abs_SHAP']:.4f} ({sign} r={r['Corr_Value_vs_SHAP']:.2f})", va="center", fontsize=8.2)
    ax.set_yticks(y3)
    ax.set_yticklabels(s3["Parameter"], fontsize=8.5)
    ax.set_xlim(0, mx3 * 1.42)
    ax.set_xlabel("Mean |SHAP| Driving Neural au_std (Red = Increases Unc., Blue = Reduces Unc.)")
    ax.set_title("(C) Geological & Drill-Spacing Drivers of Grade Uncertainty", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # (D) 3D Voxel Uncertainty by Distance Band & Vein Type
    ax = axes[1, 1]
    if len(vox_summary) > 0:
        sub = vox_summary[vox_summary["Group_Type"].isin(["Distance_Band", "Vein_Type"])].copy()
        labels = [f"{r['Group_Type']}: {r['Category']}" for _, r in sub.iterrows()]
        y4 = np.arange(len(sub))
        w = 0.36
        ax.barh(y4 + w / 2, sub["Mean_Au_Std"], height=w, color="#f59e0b", edgecolor="black", lw=0.5, label="Au Grade Std (log10)")
        ax.barh(y4 - w / 2, sub["Mean_Lith_Entropy"], height=w, color="#0ea5e9", edgecolor="black", lw=0.5, label="Lithology Entropy")
        ax.set_yticks(y4)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Mean 3D Epistemic Uncertainty (voxel_model_3d_v3.npz)")
        ax.set_title("(D) 3D Block Model Uncertainty by Vein Type & Drillhole Spacing", fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="x", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No 3D voxel NPZ provided", ha="center", va="center")
        ax.axis("off")

    fig.suptitle(
        "Fimiston SHAP Uncertainty Quantification: Drivers of Epistemic Grade Std & Lithology Entropy",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _compute_voxel_uncertainty_audit(npz_path: Path, class_names: List[str]) -> pd.DataFrame:
    """Summarize 3D block uncertainty (au_std_vol & entropy_vol) by lithology, vein type, and distance."""
    if not npz_path.exists():
        return pd.DataFrame()
    z = np.load(npz_path, allow_pickle=True)
    m = z["valid_mask_3d"].astype(bool)
    au_std = z["au_std_vol"]
    ent = z["entropy_vol"]
    m_ok = m & np.isfinite(au_std) & np.isfinite(ent)
    if not m_ok.any():
        return pd.DataFrame()

    rows = []
    # Distance bands from nearest collar (broadcast 2D dist_xy_2d across Z)
    if "dist_xy_2d" in z:
        dist_3d = np.broadcast_to(z["dist_xy_2d"][:, :, None], m_ok.shape)
        for label, lo, hi in [("0-100 m", 0.0, 100.0), ("100-250 m", 100.0, 250.0), ("250-550 m", 250.0, 600.0)]:
            sel = m_ok & (dist_3d >= lo) & (dist_3d < hi)
            if sel.any():
                rows.append({
                    "Group_Type": "Distance_Band", "Category": label, "Voxels": int(sel.sum()),
                    "Mean_Au_Std": round(float(au_std[sel].mean()), 4),
                    "Mean_Lith_Entropy": round(float(ent[sel].mean()), 4),
                })

    if "vein_type_vol" in z:
        vt = z["vein_type_vol"]
        for v_code, v_name in VEIN_TYPE_NAMES.items():
            sel = m_ok & (vt == v_code)
            if sel.any():
                rows.append({
                    "Group_Type": "Vein_Type", "Category": v_name, "Voxels": int(sel.sum()),
                    "Mean_Au_Std": round(float(au_std[sel].mean()), 4),
                    "Mean_Lith_Entropy": round(float(ent[sel].mean()), 4),
                })

    if "masked_vol" in z:
        lith = z["masked_vol"]
        for c_i, c_name in enumerate(class_names):
            sel = m_ok & (lith == c_i)
            if sel.any():
                rows.append({
                    "Group_Type": "Host_Lithology", "Category": c_name, "Voxels": int(sel.sum()),
                    "Mean_Au_Std": round(float(au_std[sel].mean()), 4),
                    "Mean_Lith_Entropy": round(float(ent[sel].mean()), 4),
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Fimiston SHAP Interpretability & Uncertainty Quantification")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    parser.add_argument("--models-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model"))
    parser.add_argument("--hg-ckpt", type=str, default="")
    parser.add_argument("--npz", type=str, default="")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "shap"))
    parser.add_argument("--mc-passes", type=int, default=5)
    parser.add_argument("--n-pos", type=int, default=20)
    parser.add_argument("--n-neg", type=int, default=20)
    parser.add_argument("--n-bg", type=int, default=8)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    t0 = time.time()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    data_cfg = cfg.get("data", {})
    spatial_cfg = cfg.get("spatial", {})
    model_cfg = cfg.get("model", {})
    training_cfg = cfg.get("training", {})
    k = int(spatial_cfg.get("k_neighbors", 32))
    aniso_z = float(spatial_cfg.get("aniso_z_scale", 2.0))
    ore_cutoff = float(training_cfg.get("ore_cutoff_ppm", 0.5))
    use_geo_grade = bool(
        training_cfg.get("use_geological_grade_context", data_cfg.get("remove_shear_from_lithology", False))
    )

    models_dir = Path(args.models_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = Path(args.npz) if args.npz else (models_dir / "voxel_model_3d_v3.npz")

    # 1. Load & prepare Fimiston data matching pipeline settings
    df, area_label = load_fimiston_data(
        PROJECT_ROOT / "data",
        filename=data_cfg.get("excel_filename"),
        sheet_name=data_cfg.get("sheet_name", "MasterSheet"),
        group_lithologies=data_cfg.get("group_lithologies", True),
        remove_shear_from_lithology=data_cfg.get("remove_shear_from_lithology", False),
        separate_felsic_volcano_sed=data_cfg.get("separate_felsic_volcano_sed", False),
    )
    all_holes = set(df["Hole_ID"].unique())
    hole_to_group = {h: (h[:-1] if (h.endswith("B") and h[:-1] in all_holes) else h) for h in all_holes}

    collars = build_collar_table(df)
    topo = TopographySurface(collars)
    comp = add_depth_features(
        desurvey_fimiston_and_composite(df, step_m=float(data_cfg.get("composite_step_m", 2.0))),
        topo,
    )
    comp, _, class_names = encode_labels(comp, min_holes_per_class=int(data_cfg.get("min_holes_per_class", 1)))
    num_lith = len(class_names)
    comp["y_alt"] = encode_alteration(comp["Alteration"].values) if "Alteration" in comp.columns else 0

    coord_enc = CoordinateEncoder(comp[["X", "Y", "Z"]].values, comp["Depth_Below_Surf"].values)
    coords_4d = coord_enc.encode(comp[["X", "Y", "Z"]].values, comp["Depth_Below_Surf"].values)
    y_lith = comp["y"].values.astype(np.int64)
    y_alt = comp["y_alt"].values.astype(np.int64)
    vein_type = comp["Vein_type"].values.astype(np.int64) if "Vein_type" in comp.columns else np.zeros(len(comp), dtype=np.int64)
    vein_occ = comp["Vein_occurrence"].values.astype(np.float32) if "Vein_occurrence" in comp.columns else np.zeros(len(comp), dtype=np.float32)
    shear_int = comp["Shear_intensity"].values.astype(np.float32) if "Shear_intensity" in comp.columns else np.zeros(len(comp), dtype=np.float32)
    au_ppm = comp["Au_mean_ppm"].values.astype(np.float32)
    groups = comp["Hole_ID"].map(hole_to_group).values
    holes = comp["Hole_ID"].values

    print(f"Loaded {area_label} | {len(comp)} composites | {num_lith} host lithologies: {class_names}")

    # Contexts for Lithology CapsNet, GradeNet, and GeoHighGradeNet (pure geo extraction)
    tok_lith, _, _ = build_knn_context(
        coords_4d[:, :3], coords_4d[:, :3], y_lith,
        k, num_lith, aniso_z, holes, holes, exclude_same_hole=True,
    )
    grade_extra = dict(ref_alt=y_alt, ref_vein_type=vein_type, ref_shear=shear_int) if use_geo_grade else {}
    tok_au, idw_log = build_grade_knn_context(
        coords_4d[:, :3], coords_4d[:, :3], y_lith, au_ppm,
        k, num_lith, aniso_z, holes, holes, exclude_same_hole=True,
        ore_cutoff_ppm=ore_cutoff, **grade_extra,
    )

    q_idx, bg_idx = _select_stratified_queries_and_bg(
        comp, ore_cutoff=ore_cutoff, n_pos=args.n_pos, n_neg=args.n_neg, n_bg=args.n_bg, seed=seed
    )
    print(f"Selected {len(q_idx)} stratified query composites & {len(bg_idx)} background composites.")

    m_kwargs = dict(
        coord_dim=4,
        d_model=int(model_cfg.get("d_model", 128)),
        n_heads=int(model_cfg.get("n_heads", 4)),
        rff_dim=int(model_cfg.get("rff_dim", 64)),
        rff_scale=float(model_cfg.get("rff_scale", 2.0)),
        dropout=float(model_cfg.get("dropout", 0.15)),
    )

    # 2. Load deployed PyTorch checkpoints from models_dir
    au_ckpt = models_dir / "au_grade_model_v3.pt"
    au_model = GeoGradeResAttnNet(token_dim=tok_au.shape[-1], **m_kwargs).to(device)
    au_model.load_state_dict(torch.load(au_ckpt, map_location=device))
    au_model.eval()

    lith_ckpt = models_dir / "lith_model_v3.pt"
    lith_model = GeoResAttnCapsNetPlus(
        coord_dim=4,
        token_dim=tok_lith.shape[-1],
        num_classes=num_lith,
        caps_dim=int(model_cfg.get("caps_dim", 16)),
        routing_iters=int(model_cfg.get("routing_iters", 3)),
        d_model=m_kwargs["d_model"],
        n_heads=m_kwargs["n_heads"],
        rff_dim=m_kwargs["rff_dim"],
        rff_scale=m_kwargs["rff_scale"],
        dropout=m_kwargs["dropout"],
    ).to(device)
    lith_model.load_state_dict(torch.load(lith_ckpt, map_location=device))
    lith_model.eval()

    def _pred_au_log(c, t, s):
        au_model.eval()
        with torch.no_grad():
            p_log, _ = au_model(
                torch.tensor(c, dtype=torch.float32, device=device),
                torch.tensor(t, dtype=torch.float32, device=device),
                torch.tensor(s, dtype=torch.float32, device=device),
            )
            return p_log.cpu().numpy()

    def _pred_au_ore_prob(c, t, s):
        au_model.eval()
        with torch.no_grad():
            _, p_ore = au_model(
                torch.tensor(c, dtype=torch.float32, device=device),
                torch.tensor(t, dtype=torch.float32, device=device),
                torch.tensor(s, dtype=torch.float32, device=device),
            )
            return torch.sigmoid(p_ore).cpu().numpy()

    mc_passes = int(args.mc_passes)

    def _pred_au_mc_std(c, t, s):
        """Deterministic CRN MC-Dropout grade uncertainty std(log10 Au)."""
        _enable_mc_dropout(au_model)
        ct = torch.tensor(c, dtype=torch.float32, device=device)
        tt = torch.tensor(t, dtype=torch.float32, device=device)
        st = torch.tensor(s, dtype=torch.float32, device=device)
        logs = np.zeros((mc_passes, len(c)), dtype=np.float32)
        with torch.no_grad():
            for pi in range(mc_passes):
                torch.manual_seed(seed + 1000 + pi)
                p_log, _ = au_model(ct, tt, st)
                logs[pi] = p_log.cpu().numpy()
        au_model.eval()
        return logs.std(axis=0)

    def _pred_lith_mc_entropy(c, t, _s):
        """Deterministic CRN MC-Dropout lithology uncertainty (normalized Shannon entropy)."""
        _enable_mc_dropout(lith_model)
        ct = torch.tensor(c, dtype=torch.float32, device=device)
        tt = torch.tensor(t, dtype=torch.float32, device=device)
        prob_sum = np.zeros((len(c), num_lith), dtype=np.float64)
        with torch.no_grad():
            for pi in range(mc_passes):
                torch.manual_seed(seed + 2000 + pi)
                prob_sum += lith_model.predict_probs(ct, tt).cpu().numpy()
        lith_model.eval()
        p_mean = (prob_sum / mc_passes).astype(np.float32)
        return compute_entropy(p_mean[:, None, None, :], num_lith)[:, 0, 0]

    # 3. Exact Coalition Shapley on GeoGradeResAttnNet (Grade + Ore Prob + MC-Dropout Uncertainty)
    n_alt = len(ALTERATION_CLASSES)
    idx_grade = 6 + num_lith
    au_groups = [
        ("Easting (X)", "coord", slice(0, 1)),
        ("Northing (Y)", "coord", slice(1, 2)),
        ("Elevation (Z)", "coord", slice(2, 3)),
        ("Depth Below Surface", "coord", slice(3, 4)),
        ("3D Neighbor Geometry", "token", slice(0, 6)),
        ("Neighbor Lithology", "token", slice(6, idx_grade)),
        ("Neighbor Au Grade & Halo", "token_plus_scalar", slice(idx_grade, idx_grade + 2)),
    ]
    if use_geo_grade:
        au_groups.extend([
            ("Neighbor Alteration", "token", slice(idx_grade + 2, idx_grade + 2 + n_alt)),
            ("Neighbor Veins & Shear", "token", slice(idx_grade + 2 + n_alt, tok_au.shape[-1])),
        ])

    n_coal_au = 1 << len(au_groups)
    print(f"Computing Exact {n_coal_au}-coalition Shapley on GeoGradeResAttnNet (log10 Au)...")
    shap_au, preds_au, base_au = _exact_coalition_shapley_pytorch(
        _pred_au_log,
        coords_4d[q_idx], tok_au[q_idx], idw_log[q_idx],
        coords_4d[bg_idx], tok_au[bg_idx], idw_log[bg_idx],
        au_groups,
    )
    print(f"Computing Exact {n_coal_au}-coalition Shapley on GeoGradeResAttnNet P(Au >= {ore_cutoff:g} ppm)...")
    shap_ore, preds_ore, base_ore = _exact_coalition_shapley_pytorch(
        _pred_au_ore_prob,
        coords_4d[q_idx], tok_au[q_idx], idw_log[q_idx],
        coords_4d[bg_idx], tok_au[bg_idx], idw_log[bg_idx],
        au_groups,
    )
    print(f"Computing Exact {n_coal_au}-coalition Shapley on MC-Dropout Grade Uncertainty (au_std, {mc_passes} passes)...")
    shap_u_grade, preds_u_grade, base_u_grade = _exact_coalition_shapley_pytorch(
        _pred_au_mc_std,
        coords_4d[q_idx], tok_au[q_idx], idw_log[q_idx],
        coords_4d[bg_idx], tok_au[bg_idx], idw_log[bg_idx],
        au_groups,
    )

    lith_groups = [
        ("Easting (X)", "coord", slice(0, 1)),
        ("Northing (Y)", "coord", slice(1, 2)),
        ("Elevation (Z)", "coord", slice(2, 3)),
        ("Depth Below Surface", "coord", slice(3, 4)),
        ("3D Neighbor Geometry", "token", slice(0, 6)),
        ("Neighbor Lithology", "token", slice(6, 6 + num_lith)),
    ]
    print(f"Computing Exact 64-coalition Shapley on MC-Dropout Lithology Uncertainty (Entropy, {mc_passes} passes)...")
    shap_u_lith, preds_u_lith, base_u_lith = _exact_coalition_shapley_pytorch(
        _pred_lith_mc_entropy,
        coords_4d[q_idx], tok_lith[q_idx], None,
        coords_4d[bg_idx], tok_lith[bg_idx], None,
        lith_groups,
    )

    is_q_pos = comp["Au_mean_ppm"].values[q_idx] >= ore_cutoff
    df_au = _summarize_neural_shap(shap_au, au_groups, is_q_pos)
    df_ore = _summarize_neural_shap(shap_ore, au_groups, is_q_pos)
    df_u_grade = _summarize_neural_shap(shap_u_grade, au_groups, is_q_pos)
    df_u_lith = _summarize_neural_shap(shap_u_lith, lith_groups, is_q_pos)

    # Optional dedicated GeoHighGradeNet if provided & present
    hg_ckpt = Path(args.hg_ckpt) if args.hg_ckpt else None
    df_hg_opt = None
    if hg_ckpt is not None and hg_ckpt.exists():
        tok_hg, idw_2ppm, _ = build_highgrade_knn_context(
            coords_4d[:, :3], coords_4d[:, :3], y_lith, y_alt, au_ppm,
            k, num_lith, aniso_z, groups, groups, exclude_same_hole=True,
            target_cutoff_ppm=ore_cutoff, halo_cutoff_ppm=0.5,
        )
        hg_model = GeoHighGradeNet(token_dim=tok_hg.shape[-1], **{**m_kwargs, "dropout": 0.20}).to(device)
        hg_model.load_state_dict(torch.load(hg_ckpt, map_location=device))
        hg_model.eval()
        hg_groups = [
            ("Easting (X)", "coord", slice(0, 1)),
            ("Northing (Y)", "coord", slice(1, 2)),
            ("Elevation (Z)", "coord", slice(2, 3)),
            ("Depth Below Surface", "coord", slice(3, 4)),
            ("3D Neighbor Geometry", "token", slice(0, 6)),
            ("Neighbor Lithology", "token", slice(6, 6 + num_lith)),
            ("Neighbor Alteration", "token", slice(6 + num_lith, 6 + num_lith + n_alt)),
            ("Neighbor Au Grade & Halo", "token_plus_scalar", slice(6 + num_lith + n_alt, 6 + num_lith + n_alt + 3)),
        ]
        shap_hg, _, _ = _exact_coalition_shapley_pytorch(
            lambda c, t, s: torch.sigmoid(hg_model(torch.tensor(c, dtype=torch.float32), torch.tensor(t, dtype=torch.float32), torch.tensor(s, dtype=torch.float32))).detach().numpy(),
            coords_4d[q_idx], tok_hg[q_idx], idw_2ppm[q_idx],
            coords_4d[bg_idx], tok_hg[bg_idx], idw_2ppm[bg_idx],
            hg_groups,
        )
        df_hg_opt = _summarize_neural_shap(shap_hg, hg_groups, is_q_pos)
        df_hg_opt.to_csv(out_dir / "shap_exact_2ppm_geohighgradenet.csv", index=False)

    # Save local explanations (both Ore Prob and Grade Uncertainty au_std!)
    local_rows = []
    for qi_pos, r_idx in enumerate(q_idx):
        d = {
            "Hole_ID": comp.iloc[r_idx]["Hole_ID"],
            "Depth_m": round(float(comp.iloc[r_idx]["Depth_m"]), 1),
            "Rock_Type": comp.iloc[r_idx]["Rock type"],
            "Alteration": comp.iloc[r_idx]["Alteration"],
            "Vein_Type": VEIN_TYPE_NAMES.get(int(vein_type[r_idx]), "No Vein"),
            "True_Au_ppm": round(float(comp.iloc[r_idx]["Au_mean_ppm"]), 3),
            "Pred_Ore_Prob": round(float(preds_ore[qi_pos]), 4),
            "Pred_MC_Au_Std": round(float(preds_u_grade[qi_pos]), 4),
            "Pred_MC_Lith_Entropy": round(float(preds_u_lith[qi_pos]), 4),
        }
        for gi, (gname, _, _) in enumerate(au_groups):
            d[f"SHAP_Ore_{gname}"] = round(float(shap_ore[qi_pos, gi]), 5)
            d[f"SHAP_AuStd_{gname}"] = round(float(shap_u_grade[qi_pos, gi]), 5)
        local_rows.append(d)
    pd.DataFrame(local_rows).to_csv(out_dir / "shap_local_explanations.csv", index=False)

    # 4. Pure-Geology Fine-Grained KernelSHAP (0 neighbor Au leakage)
    # Compute 32-NN IDW-weighted geology + alteration + vein + shear indicators
    w_idw = tok_au[:, :, 5]
    scale = np.array([1.0, 1.0, aniso_z], dtype=np.float64)
    tree = cKDTree(coords_4d[:, :3] * scale)
    _, idxs_all = tree.query(coords_4d[:, :3] * scale, k=min(len(comp), k * 4))
    sel_idxs = np.zeros((len(comp), k), dtype=np.int64)
    for i in range(len(comp)):
        mask = holes[idxs_all[i]] != holes[i]
        vi = idxs_all[i][mask]
        sel_idxs[i] = vi[:k] if len(vi) >= k else (np.concatenate([vi, np.repeat(vi[-1], k - len(vi))]) if len(vi) > 0 else idxs_all[i][:k])

    lith_idw = (w_idw[..., None] * np.eye(num_lith, dtype=np.float32)[y_lith[sel_idxs]]).sum(axis=1)
    alt_idw = (w_idw[..., None] * np.eye(n_alt, dtype=np.float32)[y_alt[sel_idxs]]).sum(axis=1)
    vein_occ_idw = (w_idw * vein_occ[sel_idxs]).sum(axis=1, keepdims=True)
    vein_t_idw = (w_idw[..., None] * np.eye(4, dtype=np.float32)[vein_type[sel_idxs]]).sum(axis=1)[:, 1:4]  # Quartz, Carb, Q-Carb
    shear_idw = (w_idw * shear_int[sel_idxs]).sum(axis=1, keepdims=True)

    X_geo = np.hstack([
        comp[["X", "Y", "Z", "Depth_Below_Surf"]].values,
        tok_au[:, 0:1, 3],
        tok_au[:, 0:1, 4],
        lith_idw,
        alt_idw,
        vein_occ_idw,
        vein_t_idw,
        shear_idw,
    ]).astype(np.float32)

    geo_names = (
        ["Easting (m)", "Northing (m)", "Elevation (RL m)", "Depth Below Surface (m)", "Nearest Hole XY (norm)", "Nearest Aniso Dist (norm)"]
        + [f"Lith: {c}" for c in class_names]
        + [f"Alt: {a}" for a in ALTERATION_CLASSES]
        + ["Vein: Any Occurrence", "Vein: Quartz Veins", "Vein: Carbonate Veins", "Vein: Quartz-Carbonate Veins", "Shear Intensity"]
    )

    y_ore_all = (au_ppm >= ore_cutoff).astype(int)
    rf_geo = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
    rf_geo.fit(X_geo, y_ore_all)

    # Also compute MC-Dropout grade uncertainty for all composites so RF Regressor explains uncertainty drivers
    print(f"Computing MC-Dropout au_std across all {len(comp)} composites for pure-geology uncertainty SHAP...")
    all_au_std = []
    for s in range(0, len(comp), 512):
        all_au_std.append(_pred_au_mc_std(coords_4d[s:s + 512], tok_au[s:s + 512], idw_log[s:s + 512]))
    all_au_std = np.concatenate(all_au_std)

    rf_unc = RandomForestRegressor(n_estimators=250, min_samples_leaf=4, random_state=seed, n_jobs=1)
    rf_unc.fit(X_geo, all_au_std)

    rng = np.random.RandomState(seed)
    pos_all = np.where(y_ore_all == 1)[0]
    neg_pool = np.where(y_ore_all == 0)[0]
    neg_pick = rng.choice(neg_pool, size=min(max(160, 240 - len(pos_all)), len(neg_pool)), replace=False)
    exp_idx = np.concatenate([pos_all, neg_pick])
    bg_tab_idx = np.concatenate([
        rng.choice(pos_all, min(4, len(pos_all)), replace=False),
        rng.choice(neg_pick, min(16, len(neg_pick)), replace=False),
    ])

    print(f"Computing fine-grained pure-geology KernelSHAP across {len(geo_names)} features (Ore + Uncertainty)...")
    shap_tab_ore, _ = _kernel_shap_tabular(
        lambda X: rf_geo.predict_proba(X)[:, 1],
        X_geo[exp_idx], X_geo[bg_tab_idx], n_coalitions=260, seed=seed,
    )
    shap_tab_unc, base_tab_unc = _kernel_shap_tabular(
        lambda X: rf_unc.predict(X),
        X_geo[exp_idx], X_geo[bg_tab_idx], n_coalitions=260, seed=seed + 7,
    )

    df_tab_ore = _summarize_tabular_shap(shap_tab_ore, X_geo[exp_idx], geo_names, len(pos_all))
    df_tab_unc = _summarize_tabular_shap(shap_tab_unc, X_geo[exp_idx], geo_names, len(pos_all))

    # 5. 3D Voxel Uncertainty Audit
    vox_unc_df = _compute_voxel_uncertainty_audit(npz_path, class_names)

    # Save CSVs & JSON summary
    df_ore.to_csv(out_dir / "shap_exact_ore_prob_geograderesattnnet.csv", index=False)
    df_au.to_csv(out_dir / "shap_exact_au_geograderesattnnet.csv", index=False)
    df_u_grade.to_csv(out_dir / "shap_exact_uncertainty_au_std.csv", index=False)
    df_u_lith.to_csv(out_dir / "shap_exact_uncertainty_lith_entropy.csv", index=False)
    df_tab_ore.to_csv(out_dir / "shap_pure_geology_features.csv", index=False)
    df_tab_unc.to_csv(out_dir / "shap_uncertainty_geology_drivers.csv", index=False)
    if len(vox_unc_df) > 0:
        vox_unc_df.to_csv(out_dir / "uncertainty_by_geology_summary.csv", index=False)

    eff_err_au = float(np.max(np.abs(shap_au.sum(axis=1) - (preds_au - base_au))))
    eff_err_ore = float(np.max(np.abs(shap_ore.sum(axis=1) - (preds_ore - base_ore))))
    eff_err_u_grade = float(np.max(np.abs(shap_u_grade.sum(axis=1) - (preds_u_grade - base_u_grade))))
    eff_err_u_lith = float(np.max(np.abs(shap_u_lith.sum(axis=1) - (preds_u_lith - base_u_lith))))

    summary = {
        "ore_cutoff_ppm": ore_cutoff,
        "num_host_lithologies": num_lith,
        "use_geological_grade_context": use_geo_grade,
        "mc_dropout_passes": mc_passes,
        "query_samples_neural": int(len(q_idx)),
        "background_samples_neural": int(len(bg_idx)),
        "explain_samples_geology": int(len(exp_idx)),
        "pure_geology_feature_count": int(len(geo_names)),
        "base_value_log10_au": round(base_au, 4),
        "base_value_ore_prob": round(base_ore, 4),
        "base_value_mc_au_std": round(base_u_grade, 4),
        "base_value_mc_lith_entropy": round(base_u_lith, 4),
        "mean_mc_au_std_all_composites": round(float(all_au_std.mean()), 4),
        "max_efficiency_error_au": round(eff_err_au, 8),
        "max_efficiency_error_ore": round(eff_err_ore, 8),
        "max_efficiency_error_unc_grade": round(eff_err_u_grade, 8),
        "max_efficiency_error_unc_lith": round(eff_err_u_lith, 8),
        "top_driver_au_grade_neural": df_au.iloc[0]["Feature_Group"],
        "top_driver_ore_prob_neural": df_ore.iloc[0]["Feature_Group"],
        "top_driver_grade_uncertainty": df_u_grade.iloc[0]["Feature_Group"],
        "top_driver_lith_uncertainty": df_u_lith.iloc[0]["Feature_Group"],
        "top_driver_pure_geology_ore": df_tab_ore.iloc[0]["Parameter"],
        "top_driver_geology_uncertainty": df_tab_unc.iloc[0]["Parameter"],
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "interpretation_caveat": "SHAP explains predictive model behavior and epistemic uncertainty sensitivity; it does not independently prove causal hydrothermal mechanisms.",
    }
    (out_dir / "shap_summary.json").write_text(json.dumps(summary, indent=2))

    _plot_shap_suite(df_ore, df_au, shap_tab_ore, X_geo[exp_idx], geo_names, ore_cutoff, out_dir / "01_fimiston_shap_analysis.png")
    _plot_uncertainty_shap_suite(df_u_grade, df_u_lith, df_tab_unc, vox_unc_df, out_dir / "02_fimiston_shap_uncertainty_quantification.png")

    print(f"\n=== EXACT SHAP: GeoGradeResAttnNet P(Au >= {ore_cutoff:g} ppm) ===")
    print(df_ore.to_string(index=False))
    print("\n=== EXACT SHAP: GeoGradeResAttnNet (Continuous log10 Au) ===")
    print(df_au.to_string(index=False))
    print("\n=== EXACT SHAP UNCERTAINTY: MC-Dropout Grade Std (au_std) ===")
    print(df_u_grade.to_string(index=False))
    print("\n=== EXACT SHAP UNCERTAINTY: MC-Dropout Lithology Entropy ===")
    print(df_u_lith.to_string(index=False))
    print("\n=== PURE-GEOLOGY KERNELSHAP (Top 12 Drivers of Grade Uncertainty) ===")
    print(df_tab_unc.head(12).to_string(index=False))
    print(f"\nEfficiency errors: logAu={eff_err_au:.2e}, ore={eff_err_ore:.2e}, au_std={eff_err_u_grade:.2e}, lith_ent={eff_err_u_lith:.2e} | Saved to {out_dir} in {summary['elapsed_min']} min")


if __name__ == "__main__":
    main()
