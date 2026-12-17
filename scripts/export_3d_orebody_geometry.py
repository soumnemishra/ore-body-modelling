"""
scripts/export_3d_orebody_geometry.py
======================================

Extract smooth, closed 3-D orebody solid wireframe geometry AND host-lithology
3-D solids from the generated 3-D voxel block model
(`outputs_fimiston/voxel_model_3d_v3.npz`), quantify Au concentration and ore
probability associated with every lithology (both 3-D model and empirical
drillholes across grouped and raw 19 lithologies), export `.obj`/`.stl`/`.ply`
meshes, generate a 4-panel Lithology–Gold Association chart, and build an
interactive 3-D Lithology + Orebody Geometry HTML viewer.

Usage:
    python scripts/export_3d_orebody_geometry.py
"""

import argparse
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes, mesh_surface_area

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.fimiston_loader import (
    FIMISTON_COLOR_MAP,
    FIMISTON_SG_MAP,
    STRUCTURAL_VEIN_LITHOLOGIES,
    VEIN_TYPE_NAMES,
    desurvey_fimiston_and_composite,
    load_fimiston_data,
)
from src.data.labels import make_colormap
from src.data.loader import build_collar_table


TROY_OZ_G = 31.1034768


def compute_closed_mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """
    Compute closed triangulated mesh volume (m^3) via the Divergence Theorem.
    Subtracts vertex mean first to avoid floating-point cancellation on UTM coords.
    """
    vc = verts - verts.mean(axis=0, keepdims=True)
    v0 = vc[faces[:, 0]]
    v1 = vc[faces[:, 1]]
    v2 = vc[faces[:, 2]]
    signed_vol = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0
    return float(abs(signed_vol))


def compute_pca_orientation(pts: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """
    Compute principal orebody axis strike azimuth (deg clockwise from North)
    and plunge (deg below horizontal) via PCA on 3-D coordinates.
    """
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmax(eigvals)]
    if axis[2] > 0:
        axis = -axis
    horiz = float(np.hypot(axis[0], axis[1]))
    plunge_deg = float(np.degrees(np.arctan2(-axis[2], max(horiz, 1e-9))))
    strike_deg = float((np.degrees(np.arctan2(axis[0], axis[1])) + 360.0) % 360.0)
    return strike_deg, plunge_deg, axis


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, name: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Fimiston 3D Solid: {name}\n")
        f.write(f"o {name}\n")
        for x, y, z in verts:
            f.write(f"v {x:.3f} {y:.3f} {z:.3f}\n")
        for a, b, c in faces + 1:
            f.write(f"f {a} {b} {c}\n")


def write_binary_stl(path: Path, verts: np.ndarray, faces: np.ndarray, name: str) -> None:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-12, normals / np.maximum(norms, 1e-12), 0.0)

    header = f"Fimiston {name}".encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(faces)))
        for idx in range(len(faces)):
            f.write(struct.pack(
                "<12fH",
                float(normals[idx, 0]), float(normals[idx, 1]), float(normals[idx, 2]),
                float(v0[idx, 0]), float(v0[idx, 1]), float(v0[idx, 2]),
                float(v1[idx, 0]), float(v1[idx, 1]), float(v1[idx, 2]),
                float(v2[idx, 0]), float(v2[idx, 1]), float(v2[idx, 2]),
                0,
            ))


def write_ply(path: Path, verts: np.ndarray, faces: np.ndarray, rgb: Tuple[int, int, int]) -> None:
    r, g, b = rgb
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\nend_header\n")
        for x, y, z in verts:
            f.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")
        for i, j, k in faces:
            f.write(f"3 {i} {j} {k}\n")


def hex_to_rgb(hex_col: str) -> Tuple[int, int, int]:
    h = hex_col.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))  # type: ignore


def compute_model_lithology_gold_table(
    masked_vol: np.ndarray,
    au_vol: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    class_names: List[str],
) -> pd.DataFrame:
    """Quantify Au concentration, ore probability P(Ore|Lith), lift & endowment in 3-D model."""
    dx, dy, dz = float(abs(gx[1] - gx[0])), float(abs(gy[1] - gy[0])), float(abs(gz[1] - gz[0]))
    vvol = dx * dy * dz
    sg_arr = np.array([FIMISTON_SG_MAP.get(c, 2.75) for c in class_names], dtype=np.float64)

    valid = (masked_vol >= 0) & (~np.isnan(au_vol))
    ton_vol = np.where(valid, vvol * sg_arr[np.maximum(masked_vol, 0)], 0.0)
    tot_ton = float(ton_vol[valid].sum())
    tot_metal_g = float((ton_vol[valid] * au_vol[valid]).sum())
    base_mean_au = tot_metal_g / max(tot_ton, 1e-9)

    ore_m = valid & (au_vol >= 0.5)
    tot_ore_ton = float(ton_vol[ore_m].sum())
    tot_ore_met = float((ton_vol[ore_m] * au_vol[ore_m]).sum())
    base_p_ore = tot_ore_ton / max(tot_ton, 1e-9)

    rows = []
    for c_idx, cname in enumerate(class_names):
        m = valid & (masked_vol == c_idx)
        ton_c = float(ton_vol[m].sum())
        met_c = float((ton_vol[m] * au_vol[m]).sum())
        mean_au = met_c / max(ton_c, 1e-9) if ton_c > 0 else 0.0
        p90_au = float(np.percentile(au_vol[m], 90)) if m.any() else 0.0
        max_au = float(np.max(au_vol[m])) if m.any() else 0.0

        om = m & (au_vol >= 0.5)
        oton_c = float(ton_vol[om].sum())
        omet_c = float((ton_vol[om] * au_vol[om]).sum())
        om10 = m & (au_vol >= 1.0)
        oton10_c = float(ton_vol[om10].sum())

        p_ore_given_lith = oton_c / max(ton_c, 1e-9) if ton_c > 0 else 0.0
        p_hi_given_lith = oton10_c / max(ton_c, 1e-9) if ton_c > 0 else 0.0
        om20 = m & (au_vol >= 2.0)
        oton20_c = float(ton_vol[om20].sum())
        p_20_given_lith = oton20_c / max(ton_c, 1e-9) if ton_c > 0 else 0.0
        p_lith_given_ore_ton = oton_c / max(tot_ore_ton, 1e-9)
        p_lith_given_ore_met = omet_c / max(tot_ore_met, 1e-9)

        rows.append({
            "Class_ID": c_idx,
            "Rock_Type": cname,
            "Volume_Mm3": round(float(m.sum() * vvol) / 1e6, 3),
            "Tonnage_Mt": round(ton_c / 1e6, 3),
            "Mean_Au_ppm": round(mean_au, 4),
            "P90_Au_ppm": round(p90_au, 4),
            "Max_Au_ppm": round(max_au, 3),
            "Ore_ge_0.5ppm_Mt": round(oton_c / 1e6, 3),
            "Ore_ge_0.5ppm_Grade_ppm": round(omet_c / max(oton_c, 1e-9), 4) if oton_c > 0 else 0.0,
            "Ore_ge_0.5ppm_Au_koz": round(omet_c / (TROY_OZ_G * 1e3), 2),
            "P_Ore_ge_0.5_given_Lith_Pct": round(100.0 * p_ore_given_lith, 2),
            "P_Ore_ge_1.0_given_Lith_Pct": round(100.0 * p_hi_given_lith, 2),
            "P_Ore_ge_2.0_given_Lith_Pct": round(100.0 * p_20_given_lith, 2),
            "Enrichment_Lift_vs_Avg": round(p_ore_given_lith / max(base_p_ore, 1e-9), 2),
            "Grade_Ratio_vs_Avg": round(mean_au / max(base_mean_au, 1e-9), 2),
            "P_Lith_given_Ore_Ton_Pct": round(100.0 * p_lith_given_ore_ton, 2),
            "P_Lith_given_Ore_Metal_Pct": round(100.0 * p_lith_given_ore_met, 2),
            "Share_of_Total_Metal_Pct": round(100.0 * met_c / max(tot_metal_g, 1e-9), 2),
        })
    return pd.DataFrame(rows).sort_values("P_Lith_given_Ore_Metal_Pct", ascending=False).reset_index(drop=True)


def compute_drillhole_lithology_gold_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute length-weighted empirical Au concentration & ore probabilities from drillholes."""
    lengths = df["Interval_Length_m"].values if "Interval_Length_m" in df.columns else (df["To"] - df["From"]).values
    df = df.copy()
    df["_len"] = np.maximum(lengths, 0.01)
    df["_metal"] = df["Au_mean_ppm"] * df["_len"]

    tot_len = float(df["_len"].sum())
    tot_met = float(df["_metal"].sum())
    tot_ore_len = float(df.loc[df["Au_mean_ppm"] >= 0.5, "_len"].sum())
    base_p_ore = tot_ore_len / max(tot_len, 1e-9)
    base_mean_au = tot_met / max(tot_len, 1e-9)

    rows = []
    for name, grp in df.groupby(group_col):
        L = float(grp["_len"].sum())
        met = float(grp["_metal"].sum())
        mean_au = met / max(L, 1e-9)
        ore05 = float(grp.loc[grp["Au_mean_ppm"] >= 0.5, "_len"].sum())
        ore10 = float(grp.loc[grp["Au_mean_ppm"] >= 1.0, "_len"].sum())
        ore20 = float(grp.loc[grp["Au_mean_ppm"] >= 2.0, "_len"].sum())
        p05 = ore05 / max(L, 1e-9)
        rows.append({
            group_col: name,
            "Holes": int(grp["Hole_ID"].nunique()),
            "Samples": int(len(grp)),
            "Drilled_m": round(L, 1),
            "Mean_Au_ppm": round(mean_au, 4),
            "Median_Au_ppm": round(float(grp["Au_mean_ppm"].median()), 4),
            "P90_Au_ppm": round(float(np.percentile(grp["Au_mean_ppm"], 90)), 4),
            "Max_Au_ppm": round(float(grp["Au_mean_ppm"].max()), 3),
            "P_Au_ge_0.5_Pct": round(100.0 * p05, 2),
            "P_Au_ge_1.0_Pct": round(100.0 * (ore10 / max(L, 1e-9)), 2),
            "P_Au_ge_2.0_Pct": round(100.0 * (ore20 / max(L, 1e-9)), 2),
            "Enrichment_Lift_vs_Avg": round(p05 / max(base_p_ore, 1e-9), 2),
            "Grade_Ratio_vs_Avg": round(mean_au / max(base_mean_au, 1e-9), 2),
            "Share_of_Ore_Len_Pct": round(100.0 * ore05 / max(tot_ore_len, 1e-9), 2),
            "Share_of_Drilled_Metal_Pct": round(100.0 * met / max(tot_met, 1e-9), 2),
        })
    return pd.DataFrame(rows).sort_values("Share_of_Drilled_Metal_Pct", ascending=False).reset_index(drop=True)


def plot_lithology_gold_association(
    model_df: pd.DataFrame,
    dh_grp_df: pd.DataFrame,
    dh_raw_df: pd.DataFrame,
    class_names: List[str],
    class_colors: List[str],
    out_path: Path,
) -> None:
    """4-panel chart explaining Au concentration and probable host lithologies."""
    col_map = dict(zip(class_names, class_colors))
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.5))

    # (A) Mean Au Concentration (g/t): Drillhole vs 3-D Model
    ax = axes[0, 0]
    merged = model_df.merge(
        dh_grp_df[["Rock type", "Mean_Au_ppm", "P_Au_ge_0.5_Pct", "P_Au_ge_2.0_Pct", "Enrichment_Lift_vs_Avg", "Share_of_Drilled_Metal_Pct"]],
        left_on="Rock_Type", right_on="Rock type", suffixes=("_Model", "_Drillhole"),
    ).sort_values("Mean_Au_ppm_Model", ascending=True)
    y = np.arange(len(merged))
    h = 0.36
    ax.barh(y - h / 2, merged["Mean_Au_ppm_Model"], height=h, color="#2b5c8f", edgecolor="black", lw=0.5, label="3-D Model Mean Au (g/t)")
    ax.barh(y + h / 2, merged["Mean_Au_ppm_Drillhole"], height=h, color="#e6a12e", edgecolor="black", lw=0.5, label="Drillhole Mean Au (g/t)")
    for i, (_, r) in enumerate(merged.iterrows()):
        ax.text(max(r["Mean_Au_ppm_Model"], r["Mean_Au_ppm_Drillhole"]) + 0.015, i,
                f"3D: {r['Mean_Au_ppm_Model']:.3f} | DH: {r['Mean_Au_ppm_Drillhole']:.3f} g/t", va="center", fontsize=8.3)
    ax.set_yticks(y)
    ax.set_yticklabels(merged["Rock_Type"])
    ax.set_xlim(0, max(merged["Mean_Au_ppm_Drillhole"].max(), merged["Mean_Au_ppm_Model"].max()) * 1.48)
    ax.set_xlabel("Mean Au Concentration (g/t = ppm)")
    ax.set_title("(A) Mean Gold Concentration by Lithology (3-D Model vs Drillholes)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.8)
    ax.grid(axis="x", alpha=0.3)

    # (B) Mineralization Probability P(Au >= 2.0 g/t | Lithology) & Hit Rate
    ax = axes[0, 1]
    m_sort = merged.sort_values("P_Ore_ge_2.0_given_Lith_Pct", ascending=True)
    y2 = np.arange(len(m_sort))
    ax.barh(y2 - h / 2, m_sort["P_Ore_ge_2.0_given_Lith_Pct"], height=h, color="#d62828", edgecolor="black", lw=0.5, label="3-D Model P(Au>=2.0 | Lith) %")
    ax.barh(y2 + h / 2, m_sort["P_Au_ge_2.0_Pct"], height=h, color="#f59e0b", edgecolor="black", lw=0.5, label="Drillhole P(Au>=2.0 | Lith) %")
    for i, (_, r) in enumerate(m_sort.iterrows()):
        ax.text(max(r["P_Ore_ge_2.0_given_Lith_Pct"], r["P_Au_ge_2.0_Pct"]) + 0.15, i,
                f"3D: {r['P_Ore_ge_2.0_given_Lith_Pct']:.2f}% | DH: {r['P_Au_ge_2.0_Pct']:.2f}%", va="center", fontsize=8.2)
    ax.set_yticks(y2)
    ax.set_yticklabels(m_sort["Rock_Type"])
    ax.set_xlim(0, max(m_sort["P_Ore_ge_2.0_given_Lith_Pct"].max(), m_sort["P_Au_ge_2.0_Pct"].max(), 1.0) * 1.52)
    ax.set_xlabel("Probability of Prospect Ore >= 2.0 g/t Au (%)")
    ax.set_title("(B) Probable Ore-Hosting Lithologies: >= 2.0 g/t Hit Rate", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.8)
    ax.grid(axis="x", alpha=0.3)

    # (C) Share of Total Ore Gold Endowment P(Lithology | Ore >= 0.5 g/t)
    ax = axes[1, 0]
    m_endow = merged.sort_values("P_Lith_given_Ore_Metal_Pct", ascending=True)
    y3 = np.arange(len(m_endow))
    bar_cols = [col_map.get(rt, "#64748b") for rt in m_endow["Rock_Type"]]
    ax.barh(y3, m_endow["P_Lith_given_Ore_Metal_Pct"], color=bar_cols, edgecolor="black", lw=0.6)
    for i, (_, r) in enumerate(m_endow.iterrows()):
        ax.text(r["P_Lith_given_Ore_Metal_Pct"] + 0.8, i,
                f"{r['P_Lith_given_Ore_Metal_Pct']:.1f}% ({r['Ore_ge_0.5ppm_Au_koz']:,.1f} koz | DH: {r['Share_of_Drilled_Metal_Pct']:.1f}%)",
                va="center", fontsize=8.5)
    ax.set_yticks(y3)
    ax.set_yticklabels(m_endow["Rock_Type"])
    ax.set_xlim(0, max(m_endow["P_Lith_given_Ore_Metal_Pct"].max() * 1.48, 10.0))
    ax.set_xlabel("Share of Modeled >= 0.5 g/t Ore Gold (%)")
    ax.set_title("(C) Total Gold Endowment Share by Host Lithology P(Lith | Ore)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # (D) Raw Lithologies Ranking (ALL raw lithologies — not clipped to top 5/12!)
    ax = axes[1, 1]
    top_raw = dh_raw_df.sort_values("Mean_Au_ppm", ascending=False).iloc[::-1]
    y4 = np.arange(len(top_raw))
    colors_raw = ["#b83b5e" if x >= 1.5 else ("#d97736" if x >= 1.0 else "#64748b") for x in top_raw["Enrichment_Lift_vs_Avg"]]
    ax.barh(y4, top_raw["Mean_Au_ppm"], color=colors_raw, edgecolor="black", lw=0.5)
    for i, (_, r) in enumerate(top_raw.iterrows()):
        ax.text(r["Mean_Au_ppm"] + 0.015, i,
                f"{r['Mean_Au_ppm']:.3f} g/t | >=2ppm: {r['P_Au_ge_2.0_Pct']:.1f}% | Metal: {r['Share_of_Drilled_Metal_Pct']:.1f}%",
                va="center", fontsize=7.2)
    ax.set_yticks(y4)
    ax.set_yticklabels(top_raw["Raw_Lithology"], fontsize=7.8)
    ax.set_xlim(0, top_raw["Mean_Au_ppm"].max() * 1.80)
    ax.set_xlabel("Drillhole Length-Weighted Mean Au (g/t)")
    ax.set_title(f"(D) All {len(top_raw)} Raw Lithologies — Mean Au & >=2.0 ppm Hit Rate", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Fimiston Gold Deposit: Lithology–Au Concentration & Probable Host Rock Analysis", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_all_42_drillholes_map(collars_df: pd.DataFrame, comp_df: pd.DataFrame, out_path: Path) -> None:
    """Plot full deposit collar + trajectory plan map and zoomed 37-hole IAC inset."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.0))

    # Left: Full deposit plan view showing all 42 collars + 3D borehole traces
    for hid, grp in comp_df.groupby("Hole_ID"):
        gs = grp.sort_values("Depth_m")
        ax1.plot(gs["X"], gs["Y"], color="#475569", lw=1.2, alpha=0.8)
    sc1 = ax1.scatter(
        collars_df["Easting"], collars_df["Northing"],
        c=np.log10(np.clip(collars_df["Max_Depth"], 1.0, None)),
        cmap="viridis", s=55, edgecolors="black", linewidths=0.7, zorder=5,
    )
    plt.colorbar(sc1, ax=ax1, label="log10(Hole Max Depth m)")
    label_offsets = {
        "BAGD001": (-75, 25),
        "GGGD053": (25, 35),
        "GGGD053B": (75, -35),
        "CSGD016": (25, 28),
        "CSGD017": (25, -28),
    }
    for _, r in collars_df.iterrows():
        hid = r["Hole_ID"]
        if hid in label_offsets:
            dx_o, dy_o = label_offsets[hid]
            ax1.annotate(
                f"{hid} ({r['Max_Depth']:.0f}m)",
                (r["Easting"], r["Northing"]),
                xytext=(dx_o, dy_o), textcoords="offset points",
                fontsize=8.5, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="black", lw=0.7),
            )
    ax1.add_patch(plt.Rectangle((355480, 6594990), 120, 120, fill=False, edgecolor="#dc2626", lw=1.8, ls="--"))
    ax1.annotate("37 IAC Holes\n(see right zoom)", (355540, 6595110), xytext=(45, 25),
                 textcoords="offset points", color="#dc2626", fontweight="bold", fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax1.set_xlim(355350, 358180)
    ax1.set_ylim(6593350, 6595550)
    ax1.set_title(f"Full Deposit Plan View — All {len(collars_df)} Unique Drillholes + Traces", fontweight="bold")
    ax1.set_xlabel("Easting AMG_E (m)")
    ax1.set_ylabel("Northing AMG_N (m)")
    ax1.grid(alpha=0.3)

    # Right: Zoomed-in view of the 37 tightly clustered shallow IAC holes
    iac = collars_df[collars_df["Hole_ID"].str.startswith("IAC")].copy()
    ax2.scatter(iac["Easting"], iac["Northing"], c="#06b6d4", s=70, edgecolors="black", linewidths=0.8, zorder=5)
    for _, r in iac.iterrows():
        ax2.annotate(
            f"{r['Hole_ID']} ({r['Max_Depth']:.0f}m)",
            (r["Easting"], r["Northing"]),
            xytext=(4, 4), textcoords="offset points", fontsize=7.5,
        )
    ax2.set_title(f"Zoomed View: All {len(iac)} Shallow IAC Holes (91m x 97m Cluster)", fontweight="bold")
    ax2.set_xlabel("Easting AMG_E (m)")
    ax2.set_ylabel("Northing AMG_N (m)")
    ax2.set_xlim(iac["Easting"].min() - 12, iac["Easting"].max() + 22)
    ax2.set_ylim(iac["Northing"].min() - 10, iac["Northing"].max() + 12)
    ax2.grid(alpha=0.3)

    fig.suptitle("Fimiston Drillhole Collar Verification (42 Unique Holes = 5 Deep + 37 IAC)", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Export 3D orebody solid meshes integrated with Lithology-Au associations")
    parser.add_argument("--npz", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model" / "voxel_model_3d_v3.npz"))
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model" / "orebody_geometry"))
    parser.add_argument("--smooth-sigma", type=float, default=0.55)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    z_data = np.load(args.npz, allow_pickle=True)
    gx, gy, gz = z_data["gx"], z_data["gy"], z_data["gz"]
    masked_vol, au_vol = z_data["masked_vol"], z_data["au_grade_vol"]
    unconf_z = z_data["unconf_z"]
    hi_gx, hi_gy, hi_gz = z_data["hi_gx"], z_data["hi_gy"], z_data["hi_gz"]
    hi_vol, hi_au = z_data["hi_vol"], z_data["hi_au_vol"]
    class_names = [str(c) for c in z_data["class_names"]]

    color_map = {**FIMISTON_COLOR_MAP, **cfg.get("colors", {})}
    class_colors, _, _ = make_colormap(class_names, color_map=color_map)

    # 1. Compute Lithology-Gold Association tables (3-D Model + Drillholes)
    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    ore_cutoff = float(training_cfg.get("ore_cutoff_ppm", 2.0))
    pot_cutoff = float(training_cfg.get("potential_cutoff_ppm", 1.0))

    df_raw, _ = load_fimiston_data(
        args.data_dir,
        filename=data_cfg.get("excel_filename"),
        sheet_name=data_cfg.get("sheet_name", "MasterSheet"),
        group_lithologies=data_cfg.get("group_lithologies", True),
        remove_shear_from_lithology=data_cfg.get("remove_shear_from_lithology", False),
        separate_felsic_volcano_sed=data_cfg.get("separate_felsic_volcano_sed", False),
    )
    comp_df = desurvey_fimiston_and_composite(df_raw, step_m=data_cfg.get("composite_step_m", 2.0))

    model_assoc_df = compute_model_lithology_gold_table(masked_vol, au_vol, gx, gy, gz, class_names)
    dh_grp_df = compute_drillhole_lithology_gold_table(df_raw, "Rock type")
    dh_raw_src = df_raw[~df_raw["Raw_Lithology"].isin(STRUCTURAL_VEIN_LITHOLOGIES)] if data_cfg.get("remove_shear_from_lithology", False) else df_raw
    dh_raw_df = compute_drillhole_lithology_gold_table(dh_raw_src, "Raw_Lithology")

    model_assoc_df.to_csv(out_dir / "lithology_gold_association_3d_model.csv", index=False)
    dh_grp_df.to_csv(out_dir / "lithology_gold_association_drillholes_grouped.csv", index=False)
    dh_raw_df.to_csv(out_dir / "lithology_gold_association_drillholes_raw19.csv", index=False)
    plot_lithology_gold_association(
        model_assoc_df, dh_grp_df, dh_raw_df, class_names, class_colors,
        out_dir / "lithology_gold_association_chart.png",
    )

    # Lookup dict for fast annotations
    assoc_lookup: Dict[str, pd.Series] = {r["Rock_Type"]: r for _, r in model_assoc_df.iterrows()}

    # 2. Extract 3-D Orebody Solids (by Au Cutoff) on 2x Hi-Res Grid
    dx, dy, dz = float(abs(hi_gx[1] - hi_gx[0])), float(abs(hi_gy[1] - hi_gy[0])), float(abs(hi_gz[1] - hi_gz[0]))
    voxel_vol_m3 = dx * dy * dz
    sg_arr = np.array([FIMISTON_SG_MAP.get(c, 2.75) for c in class_names], dtype=np.float64)
    valid = (hi_vol >= 0) & (~np.isnan(hi_au))
    ton_vol = np.zeros(hi_vol.shape, dtype=np.float64)
    ton_vol[valid] = voxel_vol_m3 * sg_arr[hi_vol[valid]]

    field_raw = np.where(valid, hi_au, 0.0).astype(np.float32)
    if args.smooth_sigma > 0:
        den = gaussian_filter(valid.astype(np.float32), sigma=args.smooth_sigma)
        num = gaussian_filter(field_raw, sigma=args.smooth_sigma)
        field_smooth = np.where(valid & (den > 1e-4), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    else:
        field_smooth = field_raw

    pad_au = np.pad(field_smooth, pad_width=1, mode="constant", constant_values=0.0)

    shells = [
        (0.3, "au_0.3gpt", "#fde047", 0.24),
        (0.5, "au_0.5gpt", "#f97316", 0.50),
        (1.0, "au_1.0gpt", "#ef4444", 0.78),
        (2.0, "au_2.0gpt", "#991b1b", 0.95),
    ]

    metrics_rows = []
    ore_meshes = []
    for cutoff, slug, hex_col, opacity in shells:
        verts, faces, _, _ = marching_cubes(pad_au, level=cutoff, spacing=(dx, dy, dz))
        verts[:, 0] += hi_gx[0] - dx
        verts[:, 1] += hi_gy[0] - dy
        verts[:, 2] += hi_gz[0] - dz

        mesh_vol = compute_closed_mesh_volume(verts, faces)
        surf_area = float(mesh_surface_area(verts, faces))
        strike_deg, plunge_deg, axis = compute_pca_orientation(verts)

        sub = valid & (hi_au >= cutoff)
        ton_t = float(ton_vol[sub].sum())
        metal_g = float((ton_vol[sub] * hi_au[sub]).sum())
        mean_grade = metal_g / max(ton_t, 1e-9)
        koz = metal_g / (TROY_OZ_G * 1e3)
        centroid = verts.mean(axis=0)
        bmin, bmax = verts.min(axis=0), verts.max(axis=0)

        write_obj(out_dir / f"fimiston_orebody_{slug}.obj", verts, faces, slug)
        write_binary_stl(out_dir / f"fimiston_orebody_{slug}.stl", verts, faces, slug)
        write_ply(out_dir / f"fimiston_orebody_{slug}.ply", verts, faces, hex_to_rgb(hex_col))

        metrics_rows.append({
            "Shell_Name": slug,
            "Cutoff_Au_ppm": cutoff,
            "Vertices": int(len(verts)),
            "Triangles": int(len(faces)),
            "Closed_Mesh_Volume_m3": round(mesh_vol, 1),
            "Block_Model_Volume_m3": round(float(sub.sum() * voxel_vol_m3), 1),
            "Surface_Area_m2": round(surf_area, 1),
            "Tonnage_Mt": round(ton_t / 1e6, 4),
            "Mean_Au_Grade_ppm": round(mean_grade, 4),
            "Contained_Au_koz": round(koz, 2),
            "Centroid_E_m": round(float(centroid[0]), 1),
            "Centroid_N_m": round(float(centroid[1]), 1),
            "Centroid_Z_m": round(float(centroid[2]), 1),
            "Span_EW_m": round(float(bmax[0] - bmin[0]), 1),
            "Span_NS_m": round(float(bmax[1] - bmin[1]), 1),
            "Span_Vert_m": round(float(bmax[2] - bmin[2]), 1),
            "PCA_Azimuth_deg": round(strike_deg, 1),
            "PCA_Plunge_deg": round(plunge_deg, 1),
        })
        ore_meshes.append((cutoff, slug, hex_col, opacity, verts, faces, centroid, axis, ton_t / 1e6, mean_grade, koz))

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / "orebody_geometry_metrics.csv", index=False)

    # 3. Extract 3-D Host Lithology Solids AND Ore (>= ore_cutoff g/t) Partitioned by Host Lithology
    # Use low voxel floor (>= 3) so ALL lithologies (including minor units) are shown
    lith_meshes = []
    ore_by_lith_meshes = []
    for c_idx, cname in enumerate(class_names):
        cm = valid & (hi_vol == c_idx)
        if int(cm.sum()) >= 3:
            cm_sm = gaussian_filter(cm.astype(np.float32), sigma=0.55)
            pad_c = np.pad(cm_sm, pad_width=1, mode="constant", constant_values=0.0)
            try:
                iso_l = 0.45 if float(cm_sm.max()) >= 0.50 else float(cm_sm.max()) * 0.65
                v_l, f_l, _, _ = marching_cubes(pad_c, level=iso_l, spacing=(dx, dy, dz))
                v_l[:, 0] += hi_gx[0] - dx
                v_l[:, 1] += hi_gy[0] - dy
                v_l[:, 2] += hi_gz[0] - dz
                lith_meshes.append((c_idx, cname, class_colors[c_idx], v_l, f_l))
            except Exception:
                pass

        # Ore >= ore_cutoff g/t (2.0 ppm) specifically inside this host lithology
        om_c = valid & (hi_vol == c_idx) & (hi_au >= ore_cutoff)
        if int(om_c.sum()) >= 3:
            om_sm = gaussian_filter(om_c.astype(np.float32), sigma=0.45)
            if float(om_sm.max()) >= 0.30:
                pad_oc = np.pad(om_sm, pad_width=1, mode="constant", constant_values=0.0)
                try:
                    iso_o = 0.45 if float(om_sm.max()) >= 0.50 else float(om_sm.max()) * 0.65
                    v_o, f_o, _, _ = marching_cubes(pad_oc, level=iso_o, spacing=(dx, dy, dz))
                    v_o[:, 0] += hi_gx[0] - dx
                    v_o[:, 1] += hi_gy[0] - dy
                    v_o[:, 2] += hi_gz[0] - dz
                    slug_c = _slugify(cname)
                    write_obj(out_dir / f"fimiston_ore_{ore_cutoff:g}gpt_in_{slug_c}.obj", v_o, f_o, f"ore_in_{slug_c}")
                    write_binary_stl(out_dir / f"fimiston_ore_{ore_cutoff:g}gpt_in_{slug_c}.stl", v_o, f_o, f"ore_in_{slug_c}")

                    ton_oc = float(ton_vol[om_c].sum()) / 1e6
                    met_oc = float((ton_vol[om_c] * hi_au[om_c]).sum())
                    g_oc = met_oc / max(ton_oc * 1e6, 1e-9)
                    koz_oc = met_oc / (TROY_OZ_G * 1e3)
                    ore_by_lith_meshes.append((c_idx, cname, class_colors[c_idx], v_o, f_o, ton_oc, g_oc, koz_oc))
                except Exception:
                    pass

    # 3B. Model 3-D Alteration Zones on the 2x supported grid via anisotropic 3-D k-NN
    alt_order = ["Pyrite zone", "Carbonate zone", "Chlorite zone", "Actinolite zone", "Unaltered"]
    alt_colors = {
        "Pyrite zone": "#fde047",
        "Carbonate zone": "#fb923c",
        "Chlorite zone": "#22c55e",
        "Actinolite zone": "#14b8a6",
        "Unaltered": "#cbd5e1",
    }
    alt_opacity = {
        "Pyrite zone": 0.80,
        "Carbonate zone": 0.36,
        "Chlorite zone": 0.30,
        "Actinolite zone": 0.42,
        "Unaltered": 0.14,
    }
    alt_to_id = {a: i for i, a in enumerate(alt_order)}
    comp_alt_ids = np.array([alt_to_id.get(str(a), 4) for a in comp_df["Alteration"].values], dtype=np.int64)

    XX_h, YY_h, ZZ_h = np.meshgrid(hi_gx, hi_gy, hi_gz, indexing="ij")
    valid_pts = np.column_stack([XX_h[valid], YY_h[valid], ZZ_h[valid]])
    aniso_z = float(cfg.get("spatial", {}).get("aniso_z_scale", 2.0))
    scale_alt = np.array([1.0, 1.0, aniso_z], dtype=np.float64)
    alt_tree = cKDTree(comp_df[["X", "Y", "Z"]].values * scale_alt)
    d_alt, i_alt = alt_tree.query(valid_pts * scale_alt, k=16)
    w_alt = 1.0 / (d_alt + 15.0) ** 2.0
    w_alt /= np.maximum(w_alt.sum(axis=1, keepdims=True), 1e-12)

    alt_probs_v = np.zeros((len(valid_pts), len(alt_order)), dtype=np.float32)
    for a_i in range(len(alt_order)):
        alt_probs_v[:, a_i] = (w_alt * (comp_alt_ids[i_alt] == a_i)).sum(axis=1)

    alt_vol = np.full(hi_vol.shape, -1, dtype=np.int16)
    alt_vol[valid] = alt_probs_v.argmax(axis=1).astype(np.int16)

    # Save Alteration–Gold association table (3-D model + drillholes)
    alt_assoc_rows = []
    alt_meshes = []
    for a_i, aname in enumerate(alt_order):
        am = valid & (alt_vol == a_i)
        ton_a = float(ton_vol[am].sum()) / 1e6
        met_a = float((ton_vol[am] * hi_au[am]).sum())
        mean_au_a = met_a / max(ton_a * 1e6, 1e-9) if ton_a > 0 else 0.0
        om_a = am & (hi_au >= 0.5)
        oton_a = float(ton_vol[om_a].sum()) / 1e6
        omet_a = float((ton_vol[om_a] * hi_au[om_a]).sum())
        koz_a = omet_a / (TROY_OZ_G * 1e3)

        dh_sub = df_raw[df_raw["Alteration"] == aname]
        dh_len = float(dh_sub["Interval_Length_m"].sum()) if len(dh_sub) else 0.0
        dh_mean = float((dh_sub["Au_mean_ppm"] * dh_sub["Interval_Length_m"]).sum() / max(dh_len, 1e-9)) if dh_len > 0 else 0.0
        dh_hit = float(100.0 * (dh_sub["Au_mean_ppm"] >= 0.5).mean()) if len(dh_sub) else 0.0

        alt_assoc_rows.append({
            "Alteration": aname,
            "Model_Tonnage_Mt": round(ton_a, 3),
            "Model_Mean_Au_ppm": round(mean_au_a, 4),
            "Model_Ore_ge_0.5ppm_Mt": round(oton_a, 3),
            "Model_Ore_ge_0.5ppm_Au_koz": round(koz_a, 2),
            "Drillhole_Samples": int(len(dh_sub)),
            "Drillhole_Mean_Au_ppm": round(dh_mean, 4),
            "Drillhole_Hit_ge_0.5ppm_Pct": round(dh_hit, 2),
        })

        if int(am.sum()) >= 15:
            am_sm = gaussian_filter(am.astype(np.float32), sigma=0.60)
            if float(am_sm.max()) >= 0.42:
                pad_a = np.pad(am_sm, pad_width=1, mode="constant", constant_values=0.0)
                try:
                    va, fa, _, _ = marching_cubes(pad_a, level=0.45 if float(am_sm.max()) >= 0.50 else float(am_sm.max()) * 0.75, spacing=(dx, dy, dz))
                    va[:, 0] += hi_gx[0] - dx
                    va[:, 1] += hi_gy[0] - dy
                    va[:, 2] += hi_gz[0] - dz
                    alt_meshes.append((aname, alt_colors[aname], alt_opacity[aname], va, fa, ton_a, mean_au_a, dh_hit))
                except Exception:
                    pass

    alt_assoc_df = pd.DataFrame(alt_assoc_rows)
    alt_assoc_df.to_csv(out_dir / "alteration_gold_association.csv", index=False)

    # 3C. Model 3-D Vein Occurrence & Vein-Type (Quartz, Quartz-Carbonate, Carbonate) + Potential/Prospect Au
    vein_order = [1, 3, 2, 0]
    vein_colors = {
        1: "#f43f5e",   # Quartz Veins (bright rose-red)
        3: "#f59e0b",   # Quartz-Carbonate Veins (amber-gold)
        2: "#38bdf8",   # Carbonate Veins (cool sky blue)
        0: "#64748b",   # No Vein
    }
    if "hi_vein_type" in z_data:
        hi_vt = z_data["hi_vein_type"].astype(np.int16)
    elif "Vein_type" in comp_df.columns:
        comp_vt = comp_df["Vein_type"].values.astype(np.int64)
        _, i_vt = alt_tree.query(valid_pts * scale_alt, k=16)
        # Re-use w_alt weights from the same alt_tree query coordinates
        vt_probs_v = np.column_stack([(w_alt * (comp_vt[i_vt] == vt)).sum(axis=1) for vt in range(4)])
        hi_vt = np.full(hi_vol.shape, -1, dtype=np.int16)
        hi_vt[valid] = vt_probs_v.argmax(axis=1).astype(np.int16)
    else:
        hi_vt = np.full(hi_vol.shape, -1, dtype=np.int16)

    vein_assoc_rows = []
    vein_meshes = []
    vein_mineralized_meshes = []
    for vt in vein_order:
        vname = VEIN_TYPE_NAMES.get(vt, f"Vein_{vt}")
        vm = valid & (hi_vt == vt)
        ton_v = float(ton_vol[vm].sum()) / 1e6
        met_v = float((ton_vol[vm] * hi_au[vm]).sum())
        mean_au_v = met_v / max(ton_v * 1e6, 1e-9) if ton_v > 0 else 0.0
        vm_pot = vm & (hi_au >= pot_cutoff) & (hi_au < ore_cutoff)
        vm_pros = vm & (hi_au >= ore_cutoff)
        ton_pot = float(ton_vol[vm_pot].sum()) / 1e6
        ton_pros = float(ton_vol[vm_pros].sum()) / 1e6
        koz_pros = float((ton_vol[vm_pros] * hi_au[vm_pros]).sum()) / (TROY_OZ_G * 1e3)

        dh_v = df_raw[df_raw["Vein_type"] == vt] if "Vein_type" in df_raw.columns else df_raw.iloc[0:0]
        dh_len = float(dh_v["Interval_Length_m"].sum()) if len(dh_v) else 0.0
        dh_mean = float((dh_v["Au_mean_ppm"] * dh_v["Interval_Length_m"]).sum() / max(dh_len, 1e-9)) if dh_len > 0 else 0.0
        dh_pot = int(((dh_v["Au_mean_ppm"] >= pot_cutoff) & (dh_v["Au_mean_ppm"] < ore_cutoff)).sum()) if len(dh_v) else 0
        dh_pros = int((dh_v["Au_mean_ppm"] >= ore_cutoff).sum()) if len(dh_v) else 0

        vein_assoc_rows.append({
            "Vein_Type_Code": vt,
            "Vein_Type": vname,
            "Vein_Occurrence": 1 if vt > 0 else 0,
            "Model_Tonnage_Mt": round(ton_v, 3),
            "Model_Mean_Au_ppm": round(mean_au_v, 4),
            "Model_Potential_1to2ppm_Mt": round(ton_pot, 3),
            "Model_Prospect_ge2ppm_Mt": round(ton_pros, 3),
            "Model_Prospect_ge2ppm_Au_koz": round(koz_pros, 2),
            "DH_Intervals": int(len(dh_v)),
            "DH_Mean_Au_ppm": round(dh_mean, 4),
            "DH_Potential_Count": dh_pot,
            "DH_Prospect_Count": dh_pros,
        })

        if vt in (1, 3) and int(vm.sum()) >= 5:
            vm_sm = gaussian_filter(vm.astype(np.float32), sigma=0.55)
            if float(vm_sm.max()) >= 0.30:
                pad_v = np.pad(vm_sm, pad_width=1, mode="constant", constant_values=0.0)
                try:
                    iso_v = 0.45 if float(vm_sm.max()) >= 0.50 else float(vm_sm.max()) * 0.65
                    vv, fv, _, _ = marching_cubes(pad_v, level=iso_v, spacing=(dx, dy, dz))
                    vv[:, 0] += hi_gx[0] - dx
                    vv[:, 1] += hi_gy[0] - dy
                    vv[:, 2] += hi_gz[0] - dz
                    vein_meshes.append((vt, vname, vein_colors[vt], vv, fv, ton_v, mean_au_v, dh_pot, dh_pros))
                except Exception:
                    pass

        if vt in (1, 3) and int((vm & (hi_au >= pot_cutoff)).sum()) >= 3:
            vmm = vm & (hi_au >= pot_cutoff)
            vmm_sm = gaussian_filter(vmm.astype(np.float32), sigma=0.45)
            if float(vmm_sm.max()) >= 0.25:
                pad_vm = np.pad(vmm_sm, pad_width=1, mode="constant", constant_values=0.0)
                try:
                    iso_vm = 0.42 if float(vmm_sm.max()) >= 0.48 else float(vmm_sm.max()) * 0.62
                    vvm, fvm, _, _ = marching_cubes(pad_vm, level=iso_vm, spacing=(dx, dy, dz))
                    vvm[:, 0] += hi_gx[0] - dx
                    vvm[:, 1] += hi_gy[0] - dy
                    vvm[:, 2] += hi_gz[0] - dz
                    vein_mineralized_meshes.append((vt, vname, "#fde047" if vt == 1 else "#fb923c", vvm, fvm, ton_pot + ton_pros, koz_pros))
                except Exception:
                    pass

    vein_assoc_df = pd.DataFrame(vein_assoc_rows)
    vein_assoc_df.to_csv(out_dir / "vein_gold_association.csv", index=False)

    # Plot Vein Occurrence & Quartz / Quartz-Carbonate Potential+Prospect Gold chart
    fig_v, (ax_v1, ax_v2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    v_plot = vein_assoc_df.iloc[::-1]
    yv = np.arange(len(v_plot))
    ax_v1.barh(yv - 0.17, v_plot["DH_Potential_Count"], height=0.33, color="#f59e0b", edgecolor="black", lw=0.6, label="Potential (1.0–2.0 ppm Au)")
    ax_v1.barh(yv + 0.17, v_plot["DH_Prospect_Count"], height=0.33, color="#dc2626", edgecolor="black", lw=0.6, label="Prospect (>= 2.0 ppm Au)")
    for i, (_, r) in enumerate(v_plot.iterrows()):
        mx = max(r["DH_Potential_Count"], r["DH_Prospect_Count"])
        ax_v1.text(mx + 0.8, i, f"Mean: {r['DH_Mean_Au_ppm']:.3f} g/t (n={int(r['DH_Intervals'])})", va="center", fontsize=8.5)
    ax_v1.set_yticks(yv)
    ax_v1.set_yticklabels(v_plot["Vein_Type"], fontsize=9.5)
    ax_v1.set_xlim(0, max(v_plot["DH_Potential_Count"].max(), v_plot["DH_Prospect_Count"].max(), 5) * 1.48)
    ax_v1.set_xlabel("Drillhole Mineralized Interval Count")
    ax_v1.set_title("(A) Vein Occurrence vs. Potential (1-2 ppm) & Prospect (>=2 ppm)", fontweight="bold")
    ax_v1.legend(loc="lower right", fontsize=8.8)
    ax_v1.grid(axis="x", alpha=0.3)

    v_cols = [vein_colors.get(int(c), "#64748b") for c in v_plot["Vein_Type_Code"]]
    ax_v2.barh(yv, v_plot["Model_Mean_Au_ppm"], color=v_cols, edgecolor="black", lw=0.6)
    for i, (_, r) in enumerate(v_plot.iterrows()):
        ax_v2.text(r["Model_Mean_Au_ppm"] + 0.008, i, f"{r['Model_Mean_Au_ppm']:.3f} g/t | >=2ppm: {r['Model_Prospect_ge2ppm_Au_koz']:,.1f} koz", va="center", fontsize=8.5)
    ax_v2.set_yticks(yv)
    ax_v2.set_yticklabels(v_plot["Vein_Type"], fontsize=9.5)
    ax_v2.set_xlim(0, max(v_plot["Model_Mean_Au_ppm"].max() * 1.55, 0.2))
    ax_v2.set_xlabel("3-D Modeled Mean Au Grade (g/t)")
    ax_v2.set_title("(B) 3-D Vein Domains — Mean Au & Prospect (>=2.0 ppm) Gold", fontweight="bold")
    ax_v2.grid(axis="x", alpha=0.3)
    fig_v.suptitle("Fimiston Vein Occurrence Analysis: Quartz & Quartz-Carbonate Veins Hosting Potential/Prospect Au", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_v.savefig(out_dir / "vein_gold_association_chart.png", dpi=220, bbox_inches="tight")
    plt.close(fig_v)

    # 4. Interactive 3-D Au-Assay Orebody Geometry + Distinct Host Lithology + Vein & Alteration Viewer
    if HAS_PLOTLY:
        fig = go.Figure()
        view_groups: Dict[str, List[int]] = {
            "ore_shells": [],
            "lith_solids": [],
            "ore_by_lith": [],
            "vein_solids": [],
            "alt_solids": [],
            "common": [],
        }

        # A. Nested 3-D Au-Assay Orebody Shells (purely from Au_mean_ppm) — Default Visible
        for cutoff, slug, hex_col, opacity, verts, faces, centroid, axis, ton_mt, mean_g, koz in ore_meshes:
            fig.add_trace(go.Mesh3d(
                x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                name=f"Au >= {cutoff:.1f} g/t ({ton_mt:.1f} Mt @ {mean_g:.2f} g/t | {koz:,.1f} koz)",
                color=hex_col, opacity=opacity, flatshading=False,
                lighting=dict(ambient=0.55, diffuse=0.85, roughness=0.35, specular=0.35),
                visible=True, showlegend=True,
            ))
            view_groups["ore_shells"].append(len(fig.data) - 1)

            if cutoff == 0.5:
                p1 = centroid - 550.0 * axis
                p2 = centroid + 550.0 * axis
                fig.add_trace(go.Scatter3d(
                    x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]],
                    mode="lines+markers",
                    line=dict(color="#111827", width=5, dash="dash"),
                    marker=dict(size=4, color="#111827"),
                    name="Orebody Principal Axis (PCA)",
                    visible=True, showlegend=True,
                ))
                view_groups["common"].append(len(fig.data) - 1)

        # B. 3-D Host Lithology Solids (Distinct High-Contrast Colors)
        for c_idx, cname, col, v_l, f_l in lith_meshes:
            row_a = assoc_lookup.get(cname)
            if row_a is not None:
                lbl = f"Lithology: {cname} ({row_a['Mean_Au_ppm']:.3f} g/t | {row_a['P_Lith_given_Ore_Metal_Pct']:.1f}% ore Au)"
            else:
                lbl = f"Lithology: {cname}"
            fig.add_trace(go.Mesh3d(
                x=v_l[:, 0], y=v_l[:, 1], z=v_l[:, 2],
                i=f_l[:, 0], j=f_l[:, 1], k=f_l[:, 2],
                name=lbl, color=col,
                opacity=0.22 if cname in ("Basalt", "Dolerite") else (0.75 if cname == "Shear / Vein Zone" else 0.45),
                flatshading=False,
                lighting=dict(ambient=0.55, diffuse=0.80, roughness=0.45, specular=0.20),
                visible=True, showlegend=True,
            ))
            tr_idx = len(fig.data) - 1
            view_groups["lith_solids"].append(tr_idx)
            if cname == "Shear / Vein Zone":
                view_groups["shear_only"].append(tr_idx)

        # C. Orebody (Au >= 0.5 g/t) Partitioned by Distinct Host Lithology
        for c_idx, cname, col, v_o, f_o, ton_oc, g_oc, koz_oc in ore_by_lith_meshes:
            fig.add_trace(go.Mesh3d(
                x=v_o[:, 0], y=v_o[:, 1], z=v_o[:, 2],
                i=f_o[:, 0], j=f_o[:, 1], k=f_o[:, 2],
                name=f"Au >=0.5 g/t in {cname}: {ton_oc:.1f} Mt @ {g_oc:.2f} g/t ({koz_oc:,.1f} koz)",
                color="#f97316" if cname == "Shear / Vein Zone" else col,
                opacity=0.88, flatshading=False,
                lighting=dict(ambient=0.55, diffuse=0.85, roughness=0.35, specular=0.30),
                visible=False, showlegend=True,
            ))
            tr_idx = len(fig.data) - 1
            view_groups["ore_by_lith"].append(tr_idx)
            if cname == "Shear / Vein Zone":
                view_groups["shear_only"].append(tr_idx)

        # C2. 3-D Alteration Zone Solids (Pyrite, Carbonate, Chlorite, Actinolite, Unaltered)
        for aname, acol, aop, va, fa, ton_a, mean_au_a, dh_hit in alt_meshes:
            fig.add_trace(go.Mesh3d(
                x=va[:, 0], y=va[:, 1], z=va[:, 2],
                i=fa[:, 0], j=fa[:, 1], k=fa[:, 2],
                name=f"Alteration: {aname} ({ton_a:.1f} Mt | {mean_au_a:.3f} g/t | DH >=0.5: {dh_hit:.1f}%)",
                color=acol, opacity=aop, flatshading=False,
                lighting=dict(ambient=0.55, diffuse=0.82, roughness=0.40, specular=0.25),
                visible=False, showlegend=True,
            ))
            view_groups["alt_solids"].append(len(fig.data) - 1)

        # C3. 3-D Quartz & Quartz-Carbonate Vein Volumes + Mineralized (>=1.0 & >=2.0 ppm) Vein Zones
        for vt, vname, vcol, vv, fv, ton_v, mean_au_v, dh_pot, dh_pros in vein_meshes:
            fig.add_trace(go.Mesh3d(
                x=vv[:, 0], y=vv[:, 1], z=vv[:, 2],
                i=fv[:, 0], j=fv[:, 1], k=fv[:, 2],
                name=f"Vein Envelope: {vname} ({ton_v:.1f} Mt | DH Pot={dh_pot}, Pros={dh_pros})",
                color=vcol, opacity=0.34, flatshading=False,
                lighting=dict(ambient=0.55, diffuse=0.82, roughness=0.40, specular=0.25),
                visible=False, showlegend=True,
            ))
            view_groups["vein_solids"].append(len(fig.data) - 1)

        for vt, vname, vcol, vvm, fvm, ton_m, koz_m in vein_mineralized_meshes:
            fig.add_trace(go.Mesh3d(
                x=vvm[:, 0], y=vvm[:, 1], z=vvm[:, 2],
                i=fvm[:, 0], j=fvm[:, 1], k=fvm[:, 2],
                name=f"Au >=1.0 ppm in {vname} ({ton_m:.1f} Mt | >=2ppm: {koz_m:,.1f} koz)",
                color=vcol, opacity=0.88, flatshading=False,
                lighting=dict(ambient=0.50, diffuse=0.88, roughness=0.30, specular=0.35),
                visible=False, showlegend=True,
            ))
            view_groups["vein_solids"].append(len(fig.data) - 1)

        # D. Common Context: Unconformity + All 42 Borehole Collars, Trajectories & Continuous Au_mean_ppm Assays
        XX2, YY2 = np.meshgrid(gx, gy, indexing="ij")
        fig.add_trace(go.Surface(
            x=XX2, y=YY2, z=unconf_z,
            colorscale="Greys", showscale=False, opacity=0.25,
            name="Regolith-Basement Unconformity", visible=True, showlegend=True,
        ))
        view_groups["surface"] = [len(fig.data) - 1]

        collars_df = build_collar_table(df_raw)
        hole_stats = df_raw.groupby("Hole_ID", as_index=False).agg(
            Max_Au=("Au_mean_ppm", "max"),
            Mean_Au=("Au_mean_ppm", "mean"),
            Main_Lith=("Raw_Lithology", lambda s: s.value_counts().index[0]),
        )
        collars_df = collars_df.merge(hole_stats, on="Hole_ID", how="left")

        traj_x, traj_y, traj_z = [], [], []
        for hid, grp in comp_df.groupby("Hole_ID"):
            gs = grp.sort_values("Depth_m")
            c_row = collars_df.loc[collars_df["Hole_ID"] == hid].iloc[0]
            if hid != "GGGD053B":
                traj_x.append(float(c_row["Easting"]))
                traj_y.append(float(c_row["Northing"]))
                traj_z.append(float(c_row["RL"]))
            traj_x.extend(gs["X"].tolist() + [None])
            traj_y.extend(gs["Y"].tolist() + [None])
            traj_z.extend(gs["Z"].tolist() + [None])

        fig.add_trace(go.Scatter3d(
            x=traj_x, y=traj_y, z=traj_z,
            mode="lines",
            line=dict(color="#0f172a", width=2.8),
            name=f"Drillhole Traces ({len(collars_df)} Holes)",
            hoverinfo="skip", visible=True, showlegend=True,
        ))
        view_groups["common"].append(len(fig.data) - 1)

        collar_e = collars_df["Easting"].values.copy()
        collar_n = collars_df["Northing"].values.copy()
        collar_z = collars_df["RL"].values + 6.0
        collar_z[collars_df["Hole_ID"].values == "GGGD053B"] += 18.0

        deep_set = {"BAGD001", "CSGD016", "CSGD017", "GGGD053", "GGGD053B", "IAC0129"}
        collar_text = [hid if hid in deep_set else "" for hid in collars_df["Hole_ID"]]
        collar_hover = [
            f"<b>{hid}</b><br>E: {e:.1f} m | N: {n:.1f} m | RL: {rl:.2f} m<br>"
            f"Max Depth: {md:.1f} m<br>Main Lith: {ml}<br>"
            f"Mean Au: {ma:.3f} g/t | Max Au: {mx:.2f} g/t"
            for hid, e, n, rl, md, ml, ma, mx in zip(
                collars_df["Hole_ID"], collars_df["Easting"], collars_df["Northing"],
                collars_df["RL"], collars_df["Max_Depth"], collars_df["Main_Lith"],
                collars_df["Mean_Au"], collars_df["Max_Au"],
            )
        ]
        fig.add_trace(go.Scatter3d(
            x=collar_e, y=collar_n, z=collar_z,
            mode="markers+text",
            text=collar_text,
            textposition="top center",
            textfont=dict(size=10, color="#0f172a"),
            marker=dict(size=5.0, color="#06b6d4", symbol="diamond", line=dict(color="#0f172a", width=1.0)),
            name=f"Drillhole Collars ({len(collars_df)} Unique Holes)",
            hovertext=collar_hover, hoverinfo="text",
            visible=True, showlegend=True,
        ))
        view_groups["common"].append(len(fig.data) - 1)

        # Distinct drillhole assay groups: Below 2.0 ppm vs Above 2.0 ppm (+ Vein tags!)
        au_vals = comp_df["Au_mean_ppm"].values
        vdata_vals = comp_df["Vein_data"].values if "Vein_data" in comp_df.columns else np.array(["N/A"] * len(comp_df))
        vtype_vals = comp_df["Vein_type"].values if "Vein_type" in comp_df.columns else np.zeros(len(comp_df), dtype=int)

        assay_groups = [
            ("Assays: Below 1.0 g/t (Barren)", au_vals < pot_cutoff, "#38bdf8", 2.0, 0.35),
            ("Assays: Potential (1.0-2.0 g/t)", (au_vals >= pot_cutoff) & (au_vals < ore_cutoff), "#f59e0b", 4.6, 0.95),
            ("Assays: Prospect (>= 2.0 g/t)", au_vals >= ore_cutoff, "#ff1e56", 6.4, 1.00),
        ]
        for ag_name, ag_mask, ag_col, ag_sz, ag_op in assay_groups:
            sub_a = comp_df[ag_mask]
            if len(sub_a) == 0:
                continue
            htext_a = [
                f"Hole: {h}<br>Au: {a:.3f} g/t<br>Host Lith: {r}<br>Raw: {rl}<br>Vein: {vd}<br>Alteration: {al}<br>Depth: {d:.1f} m"
                for h, a, r, rl, vd, al, d in zip(
                    sub_a["Hole_ID"], sub_a["Au_mean_ppm"], sub_a["Rock type"],
                    sub_a["Raw_Lithology"], vdata_vals[ag_mask], sub_a["Alteration"], sub_a["Depth_m"],
                )
            ]
            fig.add_trace(go.Scatter3d(
                x=sub_a["X"], y=sub_a["Y"], z=sub_a["Z"],
                mode="markers",
                name=f"{ag_name} ({len(sub_a)})",
                marker=dict(size=ag_sz, color=ag_col, opacity=ag_op),
                text=htext_a, hoverinfo="text",
                visible=True, showlegend=True,
            ))
            view_groups["common"].append(len(fig.data) - 1)

        # Dedicated Quartz & Quartz-Carbonate Vein-hosted Potential + Prospect traces
        for vt_id, vt_lbl, vt_col in [
            (1, "Quartz Veins (Potential/Prospect >=1.0 g/t)", "#fde047"),
            (3, "Quartz-Carbonate Veins (Potential/Prospect >=1.0 g/t)", "#fb923c"),
        ]:
            vm_dh = (vtype_vals == vt_id) & (au_vals >= pot_cutoff)
            sub_v = comp_df[vm_dh]
            if len(sub_v) > 0:
                htext_v = [
                    f"<b>{vt_lbl}</b><br>Hole: {h}<br>Au: {a:.3f} g/t ({gz})<br>Host Lith: {r}<br>Alt: {al}<br>Depth: {d:.1f} m"
                    for h, a, gz, r, al, d in zip(
                        sub_v["Hole_ID"], sub_v["Au_mean_ppm"], sub_v["Gold_Zone"],
                        sub_v["Rock type"], sub_v["Alteration"], sub_v["Depth_m"],
                    )
                ]
                fig.add_trace(go.Scatter3d(
                    x=sub_v["X"], y=sub_v["Y"], z=sub_v["Z"],
                    mode="markers",
                    name=f"DH: {vt_lbl} ({len(sub_v)})",
                    marker=dict(size=6.0, color=vt_col, symbol="diamond", line=dict(color="#111827", width=1.0), opacity=1.0),
                    text=htext_v, hoverinfo="text",
                    visible=False, showlegend=True,
                ))
                view_groups["vein_solids"].append(len(fig.data) - 1)

        # Interactive View Mode Switcher
        n_tr = len(fig.data)
        def _vis(
            show_ore_shells: bool,
            show_lith: bool,
            show_ore_by_lith: bool,
            only_hi_grade: bool = False,
            show_surface: bool = True,
            show_veins: bool = False,
            show_alt: bool = False,
        ):
            v = [False] * n_tr
            for i in view_groups["common"]:
                v[i] = True
            if show_surface:
                for i in view_groups["surface"]:
                    v[i] = True
            if show_ore_shells:
                for pos_i, tr_i in enumerate(view_groups["ore_shells"]):
                    if only_hi_grade and pos_i < 2:
                        continue
                    v[tr_i] = True
            if show_lith:
                for tr_i in view_groups["lith_solids"]:
                    v[tr_i] = True
            if show_ore_by_lith:
                for tr_i in view_groups["ore_by_lith"]:
                    v[tr_i] = True
            if show_veins:
                for tr_i in view_groups["vein_solids"]:
                    v[tr_i] = True
            if show_alt:
                for tr_i in view_groups["alt_solids"]:
                    v[tr_i] = True
            return v

        buttons = [
            dict(label=f"1. Orebody Shells + All {len(class_names)} Host Lithologies", method="update",
                 args=[{"visible": _vis(True, True, False, False, True)}]),
            dict(label=f"2. Au >= {ore_cutoff:g} g/t Orebody by Host Lithology", method="update",
                 args=[{"visible": _vis(False, False, True, False, True)}]),
            dict(label="3. Au Assay Orebody Shells Only (0.3 / 0.5 / 1.0 / 2.0 g/t)", method="update",
                 args=[{"visible": _vis(True, False, False, False, True)}]),
            dict(label=f"4. All {len(class_names)} Lithologies + High-Grade Au (>= 1.0 / 2.0 g/t)", method="update",
                 args=[{"visible": _vis(True, True, False, True, True)}]),
            dict(label="5. All 42 Drillholes (<2.0 vs >=2.0 ppm Au)", method="update",
                 args=[{"visible": _vis(False, False, False, False, False)}]),
            dict(label="6. Quartz & Quartz-Carbonate Veins + Potential/Prospect Au", method="update",
                 args=[{"visible": _vis(False, False, False, False, True, show_veins=True)}]),
            dict(label="7. Alteration Zones + Au Assay Values", method="update",
                 args=[{"visible": _vis(False, False, False, False, True, show_alt=True)}]),
        ]

        cam_buttons = [
            dict(
                label="Camera: Full Deposit 3D",
                method="relayout",
                args=[{"scene.camera": dict(eye=dict(x=1.45, y=-1.55, z=0.95), center=dict(x=0.0, y=0.0, z=0.0))}],
            ),
            dict(
                label="Camera: Top-Down Plan (See All 42 Collars)",
                method="relayout",
                args=[{"scene.camera": dict(eye=dict(x=0.0, y=-0.01, z=2.2), center=dict(x=0.0, y=0.0, z=0.0))}],
            ),
            dict(
                label="Camera: Zoom to 37 Shallow IAC Holes",
                method="relayout",
                args=[{"scene.camera": dict(eye=dict(x=-0.52, y=0.26, z=0.58), center=dict(x=-0.38, y=0.22, z=0.35))}],
            ),
        ]

        fig.update_layout(
            title=dict(
                text="Fimiston 3D Orebody Geometry (Au Mean Assay) & High-Contrast Host Lithology",
                x=0.5, y=0.98, xanchor="center", yanchor="top", yref="container",
                font=dict(size=15),
            ),
            updatemenus=[
                dict(
                    buttons=buttons, direction="down", showactive=True,
                    x=0.01, y=1.045, xanchor="left", yanchor="top",
                    bgcolor="rgba(255,255,255,0.95)", font=dict(color="#0f172a", size=11),
                ),
                dict(
                    buttons=cam_buttons, direction="down", showactive=True,
                    x=0.42, y=1.045, xanchor="left", yanchor="top",
                    bgcolor="rgba(224,242,254,0.95)", font=dict(color="#0f172a", size=11),
                ),
            ],
            scene=dict(
                xaxis_title="Easting (m)",
                yaxis_title="Northing (m)",
                zaxis_title="Elevation Z (m)",
                aspectmode="manual",
                aspectratio=dict(x=1.25, y=1.0, z=0.85),
            ),
            legend=dict(itemsizing="constant", x=0.66, y=0.98, font=dict(size=10.5)),
            height=870,
            margin=dict(t=120, b=20, l=20, r=20),
        )
        html_path = out_dir / "interactive_3d_orebody_geometry.html"
        fig.write_html(str(html_path))
        print(f"Saved interactive 3D Lithology + Orebody Geometry viewer to {html_path}")

    collars_map_df = build_collar_table(df_raw)
    plot_all_42_drillholes_map(collars_map_df, comp_df, out_dir / "all_42_drillholes_collar_map.png")
    print(f"Saved 42-hole collar verification map to {out_dir / 'all_42_drillholes_collar_map.png'}")

    print("\n=== 3-D MODEL LITHOLOGY–GOLD ASSOCIATION ===")
    print(model_assoc_df[[
        "Rock_Type", "Tonnage_Mt", "Mean_Au_ppm", "Ore_ge_0.5ppm_Mt",
        "Ore_ge_0.5ppm_Grade_ppm", "Ore_ge_0.5ppm_Au_koz",
        "P_Ore_ge_0.5_given_Lith_Pct", "Enrichment_Lift_vs_Avg", "P_Lith_given_Ore_Metal_Pct",
    ]].to_string(index=False))
    print("\n=== DRILLHOLE EMPIRICAL LITHOLOGY–GOLD ASSOCIATION (GROUPED) ===")
    print(dh_grp_df[[
        "Rock type", "Drilled_m", "Mean_Au_ppm", "Max_Au_ppm",
        "P_Au_ge_0.5_Pct", "Enrichment_Lift_vs_Avg", "Share_of_Drilled_Metal_Pct",
    ]].to_string(index=False))
    print("\n=== ALTERATION ZONES – GOLD ASSOCIATION ===")
    print(alt_assoc_df.to_string(index=False))
    print("\n=== VEIN OCCURRENCE & VEIN TYPE – POTENTIAL (1-2 ppm) & PROSPECT (>=2 ppm) ===")
    print(vein_assoc_df.to_string(index=False))


if __name__ == "__main__":
    main()
