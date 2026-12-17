"""
scripts/generate_fimiston_sections_tonnage.py
=============================================

Reads the ALREADY-GENERATED 3D voxel model (`outputs_fimiston/voxel_model_3d_v3.npz`),
generates Horizontal (Z-Bench) and Vertical (E-W & N-S) sections for BOTH
Lithology and Gold Grade (Au_mean_ppm), calculates exact Ore Grade & Tonnage
across slices, rock types, Gold_Zone categories, and cut-off grades, and builds
an interactive 3D Ore Grade, Tonnage & Multi-Section HTML viewer.

Usage:
    python scripts/generate_fimiston_sections_tonnage.py
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    from skimage.measure import marching_cubes
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.fimiston_loader import (
    FIMISTON_COLOR_MAP,
    FIMISTON_SG_MAP,
    desurvey_fimiston_and_composite,
    load_fimiston_data,
)
from src.data.labels import make_colormap


TROY_OZ_G = 31.1034768
CUTOFFS_PPM = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]
KEY_SLICE_CUTOFFS = [0.3, 0.5, 1.0, 2.0]


def get_sg_array(class_names: List[str], default_sg: float = 2.75) -> np.ndarray:
    return np.array([FIMISTON_SG_MAP.get(c, default_sg) for c in class_names], dtype=np.float64)


def compute_voxel_tonnage(masked_vol: np.ndarray, sg_arr: np.ndarray, voxel_vol_m3: float) -> np.ndarray:
    """Return (nx, ny, nz) tonnage array in metric tonnes (0 where masked)."""
    ton = np.zeros(masked_vol.shape, dtype=np.float64)
    valid = masked_vol >= 0
    ton[valid] = voxel_vol_m3 * sg_arr[masked_vol[valid]]
    return ton


def compute_slice_grade_tonnage(
    masked_vol: np.ndarray,
    au_vol: np.ndarray,
    ton_vol: np.ndarray,
    axis_coords: np.ndarray,
    axis_name: str,
    axis_idx: int,
    slice_area_m2: float,
    voxel_vol_m3: float,
    class_names: List[str],
) -> pd.DataFrame:
    """Compute per-slice Lithology + Ore Grade & Tonnage along X, Y, or Z."""
    rows = []
    n_slices = masked_vol.shape[axis_idx]
    for s in range(n_slices):
        if axis_idx == 0:
            sl_lith = masked_vol[s, :, :]
            sl_au = au_vol[s, :, :]
            sl_ton = ton_vol[s, :, :]
        elif axis_idx == 1:
            sl_lith = masked_vol[:, s, :]
            sl_au = au_vol[:, s, :]
            sl_ton = ton_vol[:, s, :]
        else:
            sl_lith = masked_vol[:, :, s]
            sl_au = au_vol[:, :, s]
            sl_ton = ton_vol[:, :, s]

        valid = (sl_lith >= 0) & (~np.isnan(sl_au))
        n_valid = int(valid.sum())
        tot_vol = n_valid * voxel_vol_m3
        tot_ton = float(sl_ton[valid].sum()) if n_valid > 0 else 0.0
        tot_metal_g = float((sl_ton[valid] * sl_au[valid]).sum()) if n_valid > 0 else 0.0
        mean_au = (tot_metal_g / tot_ton) if tot_ton > 0 else 0.0

        row: Dict[str, object] = {
            "Slice_Index": s,
            axis_name: round(float(axis_coords[s]), 2),
            "Valid_Voxels": n_valid,
            "Supported_Area_m2": round(n_valid * slice_area_m2, 1),
            "Total_Volume_m3": round(tot_vol, 1),
            "Total_Tonnage_t": round(tot_ton, 1),
            "Mean_Au_Grade_ppm": round(mean_au, 4),
            "Contained_Au_kg": round(tot_metal_g / 1e3, 3),
            "Contained_Au_oz": round(tot_metal_g / TROY_OZ_G, 2),
        }

        for co in KEY_SLICE_CUTOFFS:
            om = valid & (sl_au >= co)
            oton = float(sl_ton[om].sum()) if om.any() else 0.0
            omet_g = float((sl_ton[om] * sl_au[om]).sum()) if om.any() else 0.0
            ograde = (omet_g / oton) if oton > 0 else 0.0
            tag = f"ge_{co:.1f}ppm"
            row[f"Ore_Ton_t__{tag}"] = round(oton, 1)
            row[f"Ore_Grade_ppm__{tag}"] = round(ograde, 4)
            row[f"Ore_Au_oz__{tag}"] = round(omet_g / TROY_OZ_G, 2)

        for c_idx, cname in enumerate(class_names):
            cm = valid & (sl_lith == c_idx)
            cnt = int(cm.sum())
            vol_c = cnt * voxel_vol_m3
            ton_c = float(sl_ton[cm].sum()) if cnt > 0 else 0.0
            au_c = float((sl_ton[cm] * sl_au[cm]).sum() / ton_c) if ton_c > 0 else 0.0
            row[f"Vol_m3__{cname}"] = round(vol_c, 1)
            row[f"Ton_t__{cname}"] = round(ton_c, 1)
            row[f"Mean_Au_ppm__{cname}"] = round(au_c, 4)

        rows.append(row)
    return pd.DataFrame(rows)


def compute_grade_tonnage_curve(
    masked_vol: np.ndarray,
    au_vol: np.ndarray,
    ton_vol: np.ndarray,
    voxel_vol_m3: float,
    cutoffs: List[float] = CUTOFFS_PPM,
) -> pd.DataFrame:
    """Compute global Grade-Tonnage table across Au cut-off grades."""
    valid = (masked_vol >= 0) & (~np.isnan(au_vol))
    tot_ton = float(ton_vol[valid].sum())
    tot_metal_g = float((ton_vol[valid] * au_vol[valid]).sum())

    rows = []
    for co in cutoffs:
        m = valid & (au_vol >= co)
        cnt = int(m.sum())
        vol_m3 = cnt * voxel_vol_m3
        ton_t = float(ton_vol[m].sum()) if cnt > 0 else 0.0
        metal_g = float((ton_vol[m] * au_vol[m]).sum()) if cnt > 0 else 0.0
        mean_grade = (metal_g / ton_t) if ton_t > 0 else 0.0
        rows.append({
            "Cutoff_Au_ppm": co,
            "Voxel_Count": cnt,
            "Ore_Volume_m3": round(vol_m3, 1),
            "Ore_Tonnage_t": round(ton_t, 1),
            "Ore_Tonnage_Mt": round(ton_t / 1e6, 4),
            "Mean_Au_Grade_ppm": round(mean_grade, 4),
            "Contained_Au_kg": round(metal_g / 1e3, 2),
            "Contained_Au_oz": round(metal_g / TROY_OZ_G, 1),
            "Contained_Au_koz": round(metal_g / (TROY_OZ_G * 1e3), 3),
            "Pct_of_Total_Tonnage": round(100.0 * ton_t / max(tot_ton, 1e-9), 2),
            "Pct_of_Total_Metal": round(100.0 * metal_g / max(tot_metal_g, 1e-9), 2),
        })
    return pd.DataFrame(rows)


def _make_au_threshold_cmap(cutoff_ppm: float = 2.0, vmin: float = 0.005, vmax: float = 5.0):
    """Build a high-contrast colormap with distinct visual break at *cutoff_ppm* (2.0 ppm)."""
    l_min, l_max = np.log10(vmin), np.log10(vmax)
    def pos(v: float) -> float:
        return float(np.clip((np.log10(v) - l_min) / max(l_max - l_min, 1e-6), 0.0, 1.0))

    p_05 = pos(min(0.5, cutoff_ppm * 0.45))
    p_pot = pos(min(1.0, cutoff_ppm * 0.75))
    p_cut_lo = max(0.01, pos(cutoff_ppm) - 0.005)
    p_cut_hi = min(0.99, pos(cutoff_ppm) + 0.005)
    p_hi = min(0.995, p_cut_hi + (1.0 - p_cut_hi) * 0.5)

    stops = [
        (0.0, "#0b1120"),
        (p_05 * 0.6, "#1e3a8a"),
        (p_05, "#0284c7"),
        (p_pot, "#14b8a6"),
        (p_cut_lo, "#f59e0b"),     # Amber/orange right up to 2.0 ppm (Potential)
        (p_cut_hi, "#ef4444"),     # Sharp visual jump to crimson at >= 2.0 ppm (Prospect)
        (p_hi, "#f43f5e"),
        (1.0, "#fde047"),
    ]
    # Ensure strictly increasing positions
    clean_stops = []
    last_p = -1.0
    for p, col in stops:
        p_c = max(p, last_p + 1e-4)
        clean_stops.append((min(p_c, 1.0), col))
        last_p = min(p_c, 1.0)
    clean_stops[0] = (0.0, clean_stops[0][1])
    clean_stops[-1] = (1.0, clean_stops[-1][1])
    return LinearSegmentedColormap.from_list("au_2ppm_split", clean_stops)


def _make_plotly_au_colorscale(cutoff_ppm: float = 2.0, vmin: float = 0.005, vmax: float = 5.0):
    l_min, l_max = np.log10(vmin), np.log10(vmax)
    def pos(v: float) -> float:
        return float(np.clip((np.log10(v) - l_min) / max(l_max - l_min, 1e-6), 0.0, 1.0))

    p_cut = pos(cutoff_ppm)
    return [
        [0.0, "#0b1120"],
        [round(pos(0.1), 4), "#1e3a8a"],
        [round(pos(0.5), 4), "#06b6d4"],
        [round(max(0.01, p_cut - 0.01), 4), "#f59e0b"],
        [round(min(0.99, p_cut + 0.01), 4), "#ef4444"],
        [1.0, "#fde047"],
    ]


def compute_rock_type_grade_tonnage(
    masked_vol: np.ndarray,
    au_vol: np.ndarray,
    ton_vol: np.ndarray,
    entropy_vol: np.ndarray,
    voxel_vol_m3: float,
    class_names: List[str],
    sg_arr: np.ndarray,
    ore_cutoff: float = 2.0,
) -> pd.DataFrame:
    """Compute per-lithology Volume, Tonnage, Mean Au Grade, Contained Gold & Ore (>=ore_cutoff ppm)."""
    valid = (masked_vol >= 0) & (~np.isnan(au_vol))
    tot_valid = int(valid.sum())
    co_tag = f"{ore_cutoff:g}ppm"
    rows = []

    for c_idx, cname in enumerate(class_names):
        cm = valid & (masked_vol == c_idx)
        cnt = int(cm.sum())
        vol_c = cnt * voxel_vol_m3
        ton_c = float(ton_vol[cm].sum()) if cnt > 0 else 0.0
        metal_g = float((ton_vol[cm] * au_vol[cm]).sum()) if cnt > 0 else 0.0
        mean_au = (metal_g / ton_c) if ton_c > 0 else 0.0

        ore_m = cm & (au_vol >= ore_cutoff)
        ore_ton = float(ton_vol[ore_m].sum()) if ore_m.any() else 0.0
        ore_metal_g = float((ton_vol[ore_m] * au_vol[ore_m]).sum()) if ore_m.any() else 0.0
        ore_grade = (ore_metal_g / ore_ton) if ore_ton > 0 else 0.0

        mean_ent = float(np.nanmean(entropy_vol[cm])) if cnt > 0 else float("nan")
        rows.append({
            "Class_ID": c_idx,
            "Rock_Type": cname,
            "Voxel_Count": cnt,
            "Volume_m3": round(vol_c, 1),
            "Assumed_SG_t_per_m3": float(sg_arr[c_idx]),
            "Tonnage_t": round(ton_c, 1),
            "Tonnage_Mt": round(ton_c / 1e6, 4),
            "Mean_Au_Grade_ppm": round(mean_au, 4),
            "Contained_Au_kg": round(metal_g / 1e3, 2),
            "Contained_Au_oz": round(metal_g / TROY_OZ_G, 1),
            f"Ore_ge_{co_tag}_Mt": round(ore_ton / 1e6, 4),
            f"Ore_ge_{co_tag}_Grade_ppm": round(ore_grade, 4),
            f"Ore_ge_{co_tag}_Au_oz": round(ore_metal_g / TROY_OZ_G, 1),
            "Mean_Norm_Entropy": round(mean_ent, 4) if not np.isnan(mean_ent) else np.nan,
        })

    df = pd.DataFrame(rows)
    tot_ton = float(df["Tonnage_t"].sum())
    tot_metal_oz = float(df["Contained_Au_oz"].sum())
    df["Tonnage_Pct"] = (100.0 * df["Tonnage_t"] / max(tot_ton, 1e-9)).round(2)
    df["Metal_Pct"] = (100.0 * df["Contained_Au_oz"] / max(tot_metal_oz, 1e-9)).round(2)

    tot_ore_t = float((ton_vol[valid & (au_vol >= ore_cutoff)]).sum())
    tot_ore_g = float((ton_vol[valid & (au_vol >= ore_cutoff)] * au_vol[valid & (au_vol >= ore_cutoff)]).sum())
    total_row = pd.DataFrame([{
        "Class_ID": -1,
        "Rock_Type": "TOTAL_SUPPORTED",
        "Voxel_Count": tot_valid,
        "Volume_m3": round(float(df["Volume_m3"].sum()), 1),
        "Assumed_SG_t_per_m3": round(tot_ton / max(float(df["Volume_m3"].sum()), 1e-9), 3),
        "Tonnage_t": round(tot_ton, 1),
        "Tonnage_Mt": round(tot_ton / 1e6, 4),
        "Mean_Au_Grade_ppm": round((float((ton_vol[valid] * au_vol[valid]).sum()) / max(tot_ton, 1e-9)), 4),
        "Contained_Au_kg": round(float(df["Contained_Au_kg"].sum()), 2),
        "Contained_Au_oz": round(tot_metal_oz, 1),
        f"Ore_ge_{co_tag}_Mt": round(tot_ore_t / 1e6, 4),
        f"Ore_ge_{co_tag}_Grade_ppm": round(tot_ore_g / max(tot_ore_t, 1e-9), 4),
        f"Ore_ge_{co_tag}_Au_oz": round(tot_ore_g / TROY_OZ_G, 1),
        "Mean_Norm_Entropy": round(float(np.nanmean(entropy_vol[valid])), 4) if tot_valid > 0 else np.nan,
        "Tonnage_Pct": 100.0,
        "Metal_Pct": 100.0,
    }])
    return pd.concat([df, total_row], ignore_index=True)


def compute_gold_zone_summary(
    gold_zone_vol: np.ndarray,
    au_vol: np.ndarray,
    ton_vol: np.ndarray,
    voxel_vol_m3: float,
    gold_zone_names: List[str],
) -> pd.DataFrame:
    """Summarize Tonnage, Mean Au Grade, and Contained Gold by Gold_Zone."""
    valid = (gold_zone_vol >= 0) & (~np.isnan(au_vol))
    tot_ton = float(ton_vol[valid].sum())
    tot_metal_g = float((ton_vol[valid] * au_vol[valid]).sum())
    rows = []
    for z_idx, zname in enumerate(gold_zone_names):
        zm = valid & (gold_zone_vol == z_idx)
        cnt = int(zm.sum())
        ton_z = float(ton_vol[zm].sum()) if cnt > 0 else 0.0
        metal_g = float((ton_vol[zm] * au_vol[zm]).sum()) if cnt > 0 else 0.0
        rows.append({
            "Zone_ID": z_idx,
            "Gold_Zone": zname,
            "Voxel_Count": cnt,
            "Volume_m3": round(cnt * voxel_vol_m3, 1),
            "Tonnage_Mt": round(ton_z / 1e6, 4),
            "Tonnage_Pct": round(100.0 * ton_z / max(tot_ton, 1e-9), 2),
            "Mean_Au_Grade_ppm": round(metal_g / max(ton_z, 1e-9), 4) if ton_z > 0 else 0.0,
            "Contained_Au_kg": round(metal_g / 1e3, 2),
            "Contained_Au_oz": round(metal_g / TROY_OZ_G, 1),
            "Metal_Pct": round(100.0 * metal_g / max(tot_metal_g, 1e-9), 2),
        })
    return pd.DataFrame(rows)


def _pick_rich_indices(slice_df: pd.DataFrame, n_panels: int = 5) -> List[int]:
    """Pick evenly spaced active slices biased toward slices with valid voxels (including mineralized zones)."""
    active = slice_df[slice_df["Valid_Voxels"] > 0]["Slice_Index"].tolist()
    if len(active) <= n_panels:
        return active
    pos = np.linspace(0, len(active) - 1, n_panels, dtype=int)
    return [active[p] for p in pos]


def plot_paired_lith_and_grade_sections(
    masked_vol: np.ndarray,
    au_vol: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    unconf_z: np.ndarray,
    slice_df: pd.DataFrame,
    mode: str,
    class_names: List[str],
    class_colors: List[str],
    disc_norm,
    out_path: Path,
    ore_cutoff: float = 2.0,
) -> None:
    """
    Plot 5 representative sections with Top Row = Lithology, Bottom Row = Au Grade (ppm),
    with a distinct visual color break at *ore_cutoff* (2.0 ppm) and contour overlay.
    """
    indices = _pick_rich_indices(slice_df, n_panels=5)
    if not indices:
        return

    au_vmax = max(5.0, float(np.nanpercentile(au_vol, 99.5)))
    cmap_lith = ListedColormap(class_colors)
    cmap_lith.set_bad(color="#f4f6f8")
    cmap_au = _make_au_threshold_cmap(ore_cutoff, vmin=0.005, vmax=au_vmax)
    cmap_au.set_bad(color="#f4f6f8")
    au_norm = LogNorm(vmin=0.005, vmax=au_vmax)

    ore_col_key = f"Ore_Au_oz__ge_{ore_cutoff:.1f}ppm"
    if ore_col_key not in slice_df.columns:
        ore_col_key = "Ore_Au_oz__ge_0.5ppm"

    n_cols = len(indices)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.3 * n_cols, 9.2))
    if n_cols == 1:
        axes = axes[:, None]

    for c_i, s_idx in enumerate(indices):
        row = slice_df.loc[slice_df["Slice_Index"] == s_idx].iloc[0]
        ton_mt = row["Total_Tonnage_t"] / 1e6
        mean_au = row["Mean_Au_Grade_ppm"]
        ore_oz = row[ore_col_key]

        if mode == "horizontal":
            l_arr = np.ma.masked_where(masked_vol[:, :, s_idx].T < 0, masked_vol[:, :, s_idx].T)
            g_arr = np.ma.masked_invalid(au_vol[:, :, s_idx].T)
            extent = [gx[0] / 1000, gx[-1] / 1000, gy[0] / 1000, gy[-1] / 1000]
            cx_grid, cy_grid = gx / 1000, gy / 1000
            header = f"Z = {gz[s_idx]:.0f} m"
            xl, yl = "Easting (km)", "Northing (km)"
            unconf_line = None
        elif mode == "vertical_ew":
            l_arr = np.ma.masked_where(masked_vol[:, s_idx, :].T < 0, masked_vol[:, s_idx, :].T)
            g_arr = np.ma.masked_invalid(au_vol[:, s_idx, :].T)
            extent = [gx[0] / 1000, gx[-1] / 1000, gz[0], gz[-1]]
            cx_grid, cy_grid = gx / 1000, gz
            header = f"E-W | Y = {gy[s_idx]/1000:.2f} km"
            xl, yl = "Easting (km)", "Elevation Z (m)"
            unconf_line = (gx / 1000, unconf_z[:, s_idx])
        else:
            l_arr = np.ma.masked_where(masked_vol[s_idx, :, :].T < 0, masked_vol[s_idx, :, :].T)
            g_arr = np.ma.masked_invalid(au_vol[s_idx, :, :].T)
            extent = [gy[0] / 1000, gy[-1] / 1000, gz[0], gz[-1]]
            cx_grid, cy_grid = gy / 1000, gz
            header = f"N-S | X = {gx[s_idx]/1000:.2f} km"
            xl, yl = "Northing (km)", "Elevation Z (m)"
            unconf_line = (gy / 1000, unconf_z[s_idx, :])

        ax_top = axes[0, c_i]
        ax_top.imshow(l_arr, origin="lower", extent=extent, aspect="auto", cmap=cmap_lith, norm=disc_norm)
        if unconf_line is not None:
            ax_top.plot(unconf_line[0], unconf_line[1], "k--", lw=1.4)
        ax_top.set_title(
            f"{header}\nTon={ton_mt:.1f} Mt | Au={mean_au:.3f} g/t",
            fontsize=9.5, fontweight="bold",
        )
        if c_i == 0:
            ax_top.set_ylabel(f"Lithology\n{yl}", fontsize=9)

        ax_bot = axes[1, c_i]
        im_au = ax_bot.imshow(
            np.ma.masked_where(g_arr.mask, np.clip(g_arr, 0.005, None)),
            origin="lower", extent=extent, aspect="auto", cmap=cmap_au, norm=au_norm,
        )
        g_raw = np.where(g_arr.mask, 0.0, g_arr.data)
        if float(g_raw.max()) >= ore_cutoff:
            ax_bot.contour(cx_grid, cy_grid, g_raw, levels=[ore_cutoff], colors=["#ffffff"], linewidths=1.3)
        if unconf_line is not None:
            ax_bot.plot(unconf_line[0], unconf_line[1], "w--", lw=1.1, alpha=0.75)
        ax_bot.set_title(f"Prospect (>={ore_cutoff:g} g/t): {ore_oz:,.0f} oz Au", fontsize=9.0)
        ax_bot.set_xlabel(xl, fontsize=9)
        if c_i == 0:
            ax_bot.set_ylabel(f"Au Grade (g/t)\n{yl}", fontsize=9)

    cbar_ax = fig.add_axes([0.92, 0.14, 0.015, 0.32])
    cbar = fig.colorbar(im_au, cax=cbar_ax, label=f"Au Grade (g/t, <{ore_cutoff:g}=Blue/Amber | >={ore_cutoff:g}=Red/Gold)")
    cbar.ax.axhline(ore_cutoff, color="white", lw=1.8)

    handles = [Patch(facecolor=class_colors[i], edgecolor="black", label=class_names[i]) for i in range(len(class_names))]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4), frameon=True, fontsize=9, bbox_to_anchor=(0.48, 0.01))
    title_map = {
        "horizontal": "Fimiston Horizontal (Z-Bench) Sections — Lithology & Au Grade / Tonnage",
        "vertical_ew": "Fimiston Vertical E-W Sections — Lithology & Au Grade / Tonnage",
        "vertical_ns": "Fimiston Vertical N-S Sections — Lithology & Au Grade / Tonnage",
    }
    fig.suptitle(title_map[mode], fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.90, top=0.89, bottom=0.14, wspace=0.24, hspace=0.30)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_grade_tonnage_summary(
    gt_df: pd.DataFrame,
    rock_df: pd.DataFrame,
    horiz_df: pd.DataFrame,
    class_colors: List[str],
    out_path: Path,
    ore_cutoff: float = 2.0,
) -> None:
    """Plot Grade-Tonnage curves, Tonnage & Metal by Lithology, and Z-Bench Ore profile."""
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8))

    # 1. Classic Mining Grade-Tonnage Curve
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    l1 = ax1.plot(gt_df["Cutoff_Au_ppm"], gt_df["Ore_Tonnage_Mt"], "o-", color="#2b5c8f", lw=2.3, label="Ore Tonnage (Mt)")
    l2 = ax1_r.plot(gt_df["Cutoff_Au_ppm"], gt_df["Mean_Au_Grade_ppm"], "s--", color="#d97736", lw=2.3, label="Mean Au Grade (g/t)")
    ax1.set_xlabel("Cut-off Grade (g/t Au)")
    ax1.set_ylabel("Ore Tonnage (Mt)", color="#2b5c8f")
    ax1_r.set_ylabel("Mean Ore Grade (g/t Au)", color="#d97736")
    ax1.set_title("Fimiston Grade-Tonnage Curve", fontweight="bold")
    ax1.grid(alpha=0.3)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9)

    # 2. Contained Gold (koz) by Rock Type
    ax2 = axes[1]
    sub = rock_df[rock_df["Rock_Type"] != "TOTAL_SUPPORTED"].sort_values("Contained_Au_oz", ascending=True)
    bar_cols = [class_colors[int(cid)] for cid in sub["Class_ID"]]
    ax2.barh(sub["Rock_Type"], sub["Contained_Au_oz"] / 1e3, color=bar_cols, edgecolor="black", lw=0.6)
    for idx_r, (_, r) in enumerate(sub.iterrows()):
        koz = r["Contained_Au_oz"] / 1e3
        ax2.text(koz + max(sub["Contained_Au_oz"].max() / 1e3 * 0.02, 0.5), idx_r,
                 f"{koz:,.1f} koz ({r['Mean_Au_Grade_ppm']:.2f} g/t)", va="center", fontsize=8.5)
    ax2.set_xlim(0, max(sub["Contained_Au_oz"].max() / 1e3 * 1.42, 1.0))
    ax2.set_xlabel("Contained Gold (koz)")
    ax2.set_title("Contained Gold & Mean Grade by Lithology", fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    # 3. Z-Bench Ore (>= ore_cutoff g/t) Tonnage & Contained Gold Profile
    ax3 = axes[2]
    act = horiz_df[horiz_df["Valid_Voxels"] > 0]
    dz = float(np.median(np.diff(np.sort(horiz_df["Elevation_Z_m"].values)))) * 0.85
    ton_col = f"Ore_Ton_t__ge_{ore_cutoff:.1f}ppm"
    if ton_col not in act.columns:
        ton_col = "Ore_Ton_t__ge_0.5ppm"
    ax3.barh(act["Elevation_Z_m"], act[ton_col] / 1e6, height=dz, color="#ef4444" if ore_cutoff >= 2.0 else "#e6a12e", edgecolor="none", label=f"Prospect >= {ore_cutoff:g} g/t (Mt)")
    ax3.set_xlabel(f"Bench Ore Tonnage >= {ore_cutoff:g} g/t Au (Mt)")
    ax3.set_ylabel("Elevation Z (m)")
    ax3.set_title(f"Z-Bench Ore Distribution (>= {ore_cutoff:g} g/t Au)", fontweight="bold")
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def build_interactive_3d_grade_tonnage(
    masked_vol: np.ndarray,
    au_vol: np.ndarray,
    ton_vol: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    unconf_z: np.ndarray,
    comp_df: pd.DataFrame,
    class_names: List[str],
    class_colors: List[str],
    gt_df: pd.DataFrame,
    horiz_df: pd.DataFrame,
    ew_df: pd.DataFrame,
    ns_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    Build comprehensive Interactive 3D Ore Grade, Tonnage & Multi-Section HTML Explorer.
    """
    if not HAS_PLOTLY:
        print("Plotly unavailable; skipping interactive 3D grade-tonnage HTML.")
        return

    fig = go.Figure()
    dx, dy, dz = float(gx[1] - gx[0]), float(gy[1] - gy[0]), float(gz[1] - gz[0])
    valid = (masked_vol >= 0) & (~np.isnan(au_vol))

    # 1. 3D Ore Grade Shells by Cutoff (with Tonnage, Mean Grade, & Contained koz in Legend!)
    shell_specs = [
        (0.3, "#f6c945", 0.35, True),
        (0.5, "#f07b22", 0.55, True),
        (1.0, "#d62828", 0.78, True),
        (2.0, "#7b002c", 0.92, True),
    ]
    if HAS_SKIMAGE:
        for cutoff, col, op, vis in shell_specs:
            sub = valid & (au_vol >= cutoff)
            if int(sub.sum()) < 8:
                continue
            ton_mt = float(ton_vol[sub].sum()) / 1e6
            metal_g = float((ton_vol[sub] * au_vol[sub]).sum())
            mean_g = metal_g / max(ton_mt * 1e6, 1e-9)
            koz = metal_g / (TROY_OZ_G * 1e3)

            field = np.where(valid, au_vol, 0.0).astype(np.float32)
            pad = np.pad(field, pad_width=1, mode="constant", constant_values=0.0)
            try:
                verts, faces, _, _ = marching_cubes(pad, level=cutoff, spacing=(dx, dy, dz))
                vx = verts[:, 0] + gx[0] - dx
                vy = verts[:, 1] + gy[0] - dy
                vz = verts[:, 2] + gz[0] - dz
                label = (
                    f"Ore >= {cutoff:.1f} g/t | {ton_mt:.1f} Mt @ {mean_g:.2f} g/t "
                    f"({koz:,.1f} koz)"
                )
                fig.add_trace(go.Mesh3d(
                    x=vx, y=vy, z=vz,
                    i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                    name=label,
                    color=col,
                    opacity=op,
                    flatshading=False,
                    lighting=dict(ambient=0.55, diffuse=0.85, roughness=0.4, specular=0.25),
                    visible=vis,
                    showlegend=True,
                ))
            except Exception as e:
                print(f"Skipping grade shell >= {cutoff}: {e}")

    # 2. Translucent Host Lithology Context Shells (legendonly by default so user can toggle)
    if HAS_SKIMAGE:
        for c_idx, cname in enumerate(class_names):
            cm = valid & (masked_vol == c_idx)
            if int(cm.sum()) < 15:
                continue
            field = np.pad(cm.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
            try:
                verts, faces, _, _ = marching_cubes(field, level=0.5, spacing=(dx, dy, dz))
                fig.add_trace(go.Mesh3d(
                    x=verts[:, 0] + gx[0] - dx,
                    y=verts[:, 1] + gy[0] - dy,
                    z=verts[:, 2] + gz[0] - dz,
                    i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                    name=f"Host Rock: {cname}",
                    color=class_colors[c_idx],
                    opacity=0.28,
                    visible="legendonly",
                    showlegend=True,
                ))
            except Exception:
                pass

    # 3. Interactive Multi-Section Slices (Horizontal Z-Benches, Vertical E-W, Vertical N-S)
    # Use log10(Au) with distinct break at 2.0 ppm (below = cool blue/amber, above = bright red/gold)
    cmin_log, cmax_log = np.log10(0.005), np.log10(5.0)
    au_colorscale = _make_plotly_au_colorscale(2.0, vmin=0.005, vmax=5.0)

    def _slice_log(arr2d):
        return np.where(np.isnan(arr2d), np.nan, np.log10(np.clip(arr2d, 0.005, 5.0)))

    # Pick 5 Horizontal Z benches, 5 E-W Y sections, 5 N-S X sections for smooth interactive dropdown/buttons
    z_idxs = _pick_rich_indices(horiz_df, n_panels=5)
    y_idxs = _pick_rich_indices(ew_df, n_panels=5)
    x_idxs = _pick_rich_indices(ns_df, n_panels=5)

    # Default visible cross-sections centered on mineralized zone
    ore_pts = comp_df[comp_df["Au_mean_ppm"] >= 0.5]
    mid_x = int(np.argmin(np.abs(gx - (float(ore_pts["X"].median()) if len(ore_pts) else gx.mean()))))
    mid_y = int(np.argmin(np.abs(gy - (float(ore_pts["Y"].median()) if len(ore_pts) else gy.mean()))))
    mid_z = z_idxs[len(z_idxs) // 2] if z_idxs else len(gz) // 2

    sec_trace_meta = []  # (trace_idx, group, label)
    X_z, Y_z = np.meshgrid(gx, gy, indexing="ij")
    for s in sorted(set(z_idxs + [mid_z])):
        r = horiz_df.loc[horiz_df["Slice_Index"] == s].iloc[0]
        is_def = (s == mid_z)
        lbl = f"Z-Bench {gz[s]:.0f}m | {r['Total_Tonnage_t']/1e6:.1f}Mt @ {r['Mean_Au_Grade_ppm']:.3f} g/t | Ore>=0.5: {r['Ore_Au_oz__ge_0.5ppm']:,.0f} oz"
        fig.add_trace(go.Surface(
            x=X_z, y=Y_z, z=np.full_like(X_z, gz[s]),
            surfacecolor=_slice_log(au_vol[:, :, s]),
            customdata=np.round(au_vol[:, :, s], 3),
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>Au=%{customdata} g/t<extra></extra>",
            colorscale=au_colorscale, cmin=cmin_log, cmax=cmax_log,
            showscale=is_def,
            colorbar=dict(title="Au Grade (log10 g/t)", x=0.01, len=0.45) if is_def else None,
            opacity=0.88, visible=is_def,
            name=f"H-Bench Z={gz[s]:.0f}m",
        ))
        sec_trace_meta.append((len(fig.data) - 1, "H", lbl))

    X_ew, Z_ew = np.meshgrid(gx, gz, indexing="ij")
    for s in sorted(set(y_idxs + [mid_y])):
        r = ew_df.loc[ew_df["Slice_Index"] == s].iloc[0]
        is_def = (s == mid_y)
        lbl = f"E-W Y={gy[s]/1000:.2f}km | {r['Total_Tonnage_t']/1e6:.1f}Mt @ {r['Mean_Au_Grade_ppm']:.3f} g/t | Ore>=0.5: {r['Ore_Au_oz__ge_0.5ppm']:,.0f} oz"
        fig.add_trace(go.Surface(
            x=X_ew, y=np.full_like(X_ew, gy[s]), z=Z_ew,
            surfacecolor=_slice_log(au_vol[:, s, :]),
            customdata=np.round(au_vol[:, s, :], 3),
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>Au=%{customdata} g/t<extra></extra>",
            colorscale=au_colorscale, cmin=cmin_log, cmax=cmax_log,
            showscale=False, opacity=0.90, visible=is_def,
            name=f"E-W Y={gy[s]/1000:.2f}km",
        ))
        sec_trace_meta.append((len(fig.data) - 1, "EW", lbl))

    Y_ns, Z_ns = np.meshgrid(gy, gz, indexing="ij")
    for s in sorted(set(x_idxs + [mid_x])):
        r = ns_df.loc[ns_df["Slice_Index"] == s].iloc[0]
        is_def = (s == mid_x)
        lbl = f"N-S X={gx[s]/1000:.2f}km | {r['Total_Tonnage_t']/1e6:.1f}Mt @ {r['Mean_Au_Grade_ppm']:.3f} g/t | Ore>=0.5: {r['Ore_Au_oz__ge_0.5ppm']:,.0f} oz"
        fig.add_trace(go.Surface(
            x=np.full_like(Y_ns, gx[s]), y=Y_ns, z=Z_ns,
            surfacecolor=_slice_log(au_vol[s, :, :]),
            customdata=np.round(au_vol[s, :, :], 3),
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>Au=%{customdata} g/t<extra></extra>",
            colorscale=au_colorscale, cmin=cmin_log, cmax=cmax_log,
            showscale=False, opacity=0.90, visible=is_def,
            name=f"N-S X={gx[s]/1000:.2f}km",
        ))
        sec_trace_meta.append((len(fig.data) - 1, "NS", lbl))

    # 4. Cover-Basement Unconformity Surface
    XX2, YY2 = np.meshgrid(gx, gy, indexing="ij")
    fig.add_trace(go.Surface(
        x=XX2, y=YY2, z=unconf_z,
        colorscale="Greys", showscale=False, opacity=0.35,
        name="Regolith-Basement Unconformity", showlegend=True,
    ))

    # 5. Real Borehole Assay Traces colored clearly below vs above 2.0 ppm (+ Veins!)
    zone_styles = [
        ("Below Cutoff (<1.0 g/t)", comp_df[comp_df["Au_mean_ppm"] < 1.0], "#38bdf8", 1.8, 0.35),
        ("Potential (1.0-2.0 g/t)", comp_df[(comp_df["Au_mean_ppm"] >= 1.0) & (comp_df["Au_mean_ppm"] < 2.0)], "#f59e0b", 4.6, 0.95),
        ("Prospect (>=2.0 g/t)", comp_df[comp_df["Au_mean_ppm"] >= 2.0], "#ff1e56", 6.2, 1.00),
    ]
    for z_lbl, sub_df, z_col, z_sz, z_op in zone_styles:
        if len(sub_df) == 0:
            continue
        vdata_col = sub_df["Vein_data"] if "Vein_data" in sub_df.columns else ["N/A"] * len(sub_df)
        htext = [
            f"Hole: {h}<br>Rock: {r}<br>Au: {a:.3f} g/t<br>Zone: {gz_s}<br>Vein: {vd}<br>Depth: {d:.1f} m"
            for h, r, a, gz_s, vd, d in zip(
                sub_df["Hole_ID"], sub_df["Rock type"], sub_df["Au_mean_ppm"],
                sub_df["Gold_Zone"], vdata_col, sub_df["Depth_m"],
            )
        ]
        fig.add_trace(go.Scatter3d(
            x=sub_df["X"], y=sub_df["Y"], z=sub_df["Z"],
            mode="markers", name=f"Assays: {z_lbl}",
            marker=dict(size=z_sz, color=z_col, opacity=z_op),
            text=htext, hoverinfo="text",
        ))

    # Build interactive dropdown buttons to switch active sections cleanly
    n_total = len(fig.data)
    all_sec_idxs = {idx for idx, _, _ in sec_trace_meta}
    default_vis = [tr.visible for tr in fig.data]

    buttons = [dict(label="Default 3D Fence + Ore Shells", method="update", args=[{"visible": default_vis}])]
    for idx, grp, lbl in sec_trace_meta:
        vis = list(default_vis)
        for s_i in all_sec_idxs:
            vis[s_i] = (s_i == idx)
        buttons.append(dict(label=lbl, method="update", args=[{"visible": vis}]))

    # Summary Resource Card annotation
    r0 = gt_df.loc[gt_df["Cutoff_Au_ppm"] == 0.0].iloc[0]
    r05 = gt_df.loc[gt_df["Cutoff_Au_ppm"] == 0.5].iloc[0]
    r10 = gt_df.loc[gt_df["Cutoff_Au_ppm"] == 1.0].iloc[0]
    r20 = gt_df.loc[gt_df["Cutoff_Au_ppm"] == 2.0].iloc[0]
    summary_text = (
        f"<b>Fimiston 3D Resource Summary</b><br>"
        f"Total Modeled: {r0['Ore_Tonnage_Mt']:.1f} Mt @ {r0['Mean_Au_Grade_ppm']:.3f} g/t ({r0['Contained_Au_koz']:,.1f} koz)<br>"
        f"Ore >= 0.5 g/t: {r05['Ore_Tonnage_Mt']:.1f} Mt @ {r05['Mean_Au_Grade_ppm']:.2f} g/t ({r05['Contained_Au_koz']:,.1f} koz)<br>"
        f"Potential >= 1.0 g/t: {r10['Ore_Tonnage_Mt']:.1f} Mt @ {r10['Mean_Au_Grade_ppm']:.2f} g/t ({r10['Contained_Au_koz']:,.1f} koz)<br>"
        f"Prospect >= 2.0 g/t: {r20['Ore_Tonnage_Mt']:.1f} Mt @ {r20['Mean_Au_Grade_ppm']:.2f} g/t ({r20['Contained_Au_koz']:,.1f} koz)"
    )

    fig.update_layout(
        title=dict(
            text="Fimiston 3D Interactive Orebody, Gold Grade Shells & Multi-Direction Sections",
            x=0.5, y=0.98, xanchor="center", yanchor="top", yref="container",
            font=dict(size=15),
        ),
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            showactive=True,
            x=0.01, y=1.045, xanchor="left", yanchor="top",
            bgcolor="rgba(255,255,255,0.95)", font=dict(color="#0f172a", size=11),
        )],
        annotations=[dict(
            text=summary_text,
            x=0.01, y=0.96, xref="paper", yref="paper",
            xanchor="left", yanchor="top", showarrow=False,
            align="left", bgcolor="rgba(255,255,255,0.88)",
            bordercolor="#cbd5e1", borderwidth=1, font=dict(size=11.5),
        )],
        scene=dict(
            xaxis_title="Easting (m)",
            yaxis_title="Northing (m)",
            zaxis_title="Elevation Z (m)",
            aspectmode="manual",
            aspectratio=dict(x=1.25, y=1.05, z=0.85),
        ),
        legend=dict(itemsizing="constant", x=0.72, y=0.98),
        height=850,
        margin=dict(t=120, b=20, l=20, r=20),
    )
    fig.write_html(str(out_path))
    print(f"Saved interactive 3D Grade-Tonnage viewer to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Fimiston Sections, Ore Grade & Tonnage + Interactive 3D Viewer")
    parser.add_argument("--npz", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model" / "voxel_model_3d_v3.npz"))
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model" / "sections_tonnage"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    ore_cutoff = float(training_cfg.get("ore_cutoff_ppm", 0.5))
    co_tag = f"{ore_cutoff:g}ppm"

    z_data = np.load(args.npz, allow_pickle=True)
    gx = z_data["gx"]
    gy = z_data["gy"]
    gz = z_data["gz"]
    masked_vol = z_data["masked_vol"]
    entropy_vol = z_data["entropy_vol"]
    unconf_z = z_data["unconf_z"]
    au_vol = z_data["au_grade_vol"]
    gold_zone_vol = z_data["gold_zone_vol"]
    class_names = [str(c) for c in z_data["class_names"]]
    gold_zone_names = [str(z) for z in z_data["gold_zone_names"]]

    dx = float(abs(gx[1] - gx[0]))
    dy = float(abs(gy[1] - gy[0]))
    dz = float(abs(gz[1] - gz[0]))
    voxel_vol_m3 = dx * dy * dz

    sg_arr = get_sg_array(class_names)
    ton_vol = compute_voxel_tonnage(masked_vol, sg_arr, voxel_vol_m3)
    color_map = {**FIMISTON_COLOR_MAP, **cfg.get("colors", {})}
    class_colors, _, disc_norm = make_colormap(class_names, color_map=color_map)

    # 1. Section CSV tables (Horizontal Z-bench, Vertical E-W, Vertical N-S)
    horiz_df = compute_slice_grade_tonnage(masked_vol, au_vol, ton_vol, gz, "Elevation_Z_m", 2, dx * dy, voxel_vol_m3, class_names)
    ew_df = compute_slice_grade_tonnage(masked_vol, au_vol, ton_vol, gy, "Northing_Y_m", 1, dx * dz, voxel_vol_m3, class_names)
    ns_df = compute_slice_grade_tonnage(masked_vol, au_vol, ton_vol, gx, "Easting_X_m", 0, dy * dz, voxel_vol_m3, class_names)

    horiz_df.to_csv(out_dir / "horizontal_sections_grade_tonnage.csv", index=False)
    ew_df.to_csv(out_dir / "vertical_ew_sections_grade_tonnage.csv", index=False)
    ns_df.to_csv(out_dir / "vertical_ns_sections_grade_tonnage.csv", index=False)

    # 2. Global Grade-Tonnage Curve, Rock Type Summary, and Gold_Zone Summary
    gt_df = compute_grade_tonnage_curve(masked_vol, au_vol, ton_vol, voxel_vol_m3)
    rock_df = compute_rock_type_grade_tonnage(
        masked_vol, au_vol, ton_vol, entropy_vol, voxel_vol_m3, class_names, sg_arr, ore_cutoff=ore_cutoff
    )
    gz_df = compute_gold_zone_summary(gold_zone_vol, au_vol, ton_vol, voxel_vol_m3, gold_zone_names)

    gt_df.to_csv(out_dir / "grade_tonnage_curve.csv", index=False)
    rock_df.to_csv(out_dir / "total_rock_type_grade_tonnage_summary.csv", index=False)
    gz_df.to_csv(out_dir / "gold_zone_tonnage_summary.csv", index=False)

    # 3. Section & Summary Figures
    plot_paired_lith_and_grade_sections(
        masked_vol, au_vol, gx, gy, gz, unconf_z, horiz_df, "horizontal",
        class_names, class_colors, disc_norm, out_dir / "horizontal_z_sections_lithology_and_grade.png",
        ore_cutoff=ore_cutoff,
    )
    plot_paired_lith_and_grade_sections(
        masked_vol, au_vol, gx, gy, gz, unconf_z, ew_df, "vertical_ew",
        class_names, class_colors, disc_norm, out_dir / "vertical_ew_sections_lithology_and_grade.png",
        ore_cutoff=ore_cutoff,
    )
    plot_paired_lith_and_grade_sections(
        masked_vol, au_vol, gx, gy, gz, unconf_z, ns_df, "vertical_ns",
        class_names, class_colors, disc_norm, out_dir / "vertical_ns_sections_lithology_and_grade.png",
        ore_cutoff=ore_cutoff,
    )
    plot_grade_tonnage_summary(
        gt_df, rock_df, horiz_df, class_colors, out_dir / "grade_tonnage_curves_and_summary.png",
        ore_cutoff=ore_cutoff,
    )

    # 4. Interactive 3D Orebody, Sections & Grade-Tonnage HTML Viewer
    df_raw, _ = load_fimiston_data(
        args.data_dir,
        filename=data_cfg.get("excel_filename"),
        sheet_name=data_cfg.get("sheet_name", "MasterSheet"),
        group_lithologies=data_cfg.get("group_lithologies", True),
        remove_shear_from_lithology=data_cfg.get("remove_shear_from_lithology", False),
        separate_felsic_volcano_sed=data_cfg.get("separate_felsic_volcano_sed", False),
    )
    comp_df = desurvey_fimiston_and_composite(df_raw, step_m=data_cfg.get("composite_step_m", 2.0))
    build_interactive_3d_grade_tonnage(
        masked_vol, au_vol, ton_vol, gx, gy, gz, unconf_z,
        comp_df, class_names, class_colors, gt_df, horiz_df, ew_df, ns_df,
        out_dir / "interactive_3d_ore_grade_tonnage.html",
    )

    print(f"Voxel dimensions: dx={dx:.2f} m, dy={dy:.2f} m, dz={dz:.2f} m (vol={voxel_vol_m3:,.1f} m^3/voxel)")
    print(f"Saved Fimiston section & grade-tonnage outputs to: {out_dir}")
    print("\n=== GRADE-TONNAGE CURVE (BY AU CUT-OFF) ===")
    print(gt_df[["Cutoff_Au_ppm", "Ore_Tonnage_Mt", "Mean_Au_Grade_ppm", "Contained_Au_koz", "Pct_of_Total_Tonnage", "Pct_of_Total_Metal"]].to_string(index=False))
    print(f"\n=== ALL {len(class_names)} ROCK-TYPES GRADE & TONNAGE SUMMARY (CUTOFF={ore_cutoff:g} ppm) ===")
    print(rock_df[["Rock_Type", "Tonnage_Mt", "Mean_Au_Grade_ppm", "Contained_Au_oz", f"Ore_ge_{co_tag}_Mt", f"Ore_ge_{co_tag}_Grade_ppm", f"Ore_ge_{co_tag}_Au_oz"]].to_string(index=False))
    print("\n=== GOLD ZONE SUMMARY ===")
    print(gz_df[["Gold_Zone", "Tonnage_Mt", "Tonnage_Pct", "Mean_Au_Grade_ppm", "Contained_Au_oz", "Metal_Pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
