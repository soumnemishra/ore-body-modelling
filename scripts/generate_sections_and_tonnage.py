"""
Generate Horizontal (Z-Bench) and Vertical (E-W & N-S) Sections and
Calculate Volume & Tonnage by Rock Type from an Already-Generated 3D Model.

Usage:
    python scripts/generate_sections_and_tonnage.py
    python scripts/generate_sections_and_tonnage.py \
        --npz outputs/voxel_model_3d_v3.npz \
        --config configs/default_config.yaml \
        --output-dir outputs/sections_tonnage

Note on Ore Grade:
    The current Mt Sears / Paterson geology datasets and voxel_model_3d_v3.npz
    contain lithology classifications only (no assay/grade columns). Therefore,
    this script computes exact voxel Geometry, Volume (m^3), and Tonnage (t)
    using standard lithological Specific Gravity (SG, t/m^3) defaults without
    fabricating ore grades.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.labels import make_colormap

# Standard lithological Specific Gravity (SG in t / m^3)
DEFAULT_SG_MAP: Dict[str, float] = {
    "Quaternary sediments": 1.90,
    "Quaternary soil cover (Officer Basin)": 1.90,
    "Calcrete": 2.20,
    "Silcrete": 2.45,
    "Ferricrete / laterite": 2.50,
    "Sandstone": 2.55,
    "Sandstone (Throssell Range Group)": 2.55,
    "Permian sediments (Officer Basin)": 2.45,
    "Shale / mudstone": 2.50,
    "Dolostone": 2.80,
    "Limestone": 2.70,
    "Carbonate rocks": 2.75,
    "Quartzite": 2.65,
    "Schist": 2.75,
    "Metasediment (Rudall Complex)": 2.75,
    "Gneiss": 2.75,
    "Orthogneiss (Rudall Complex)": 2.75,
    "Quartzofeldspathic rock": 2.68,
    "Mylonite": 2.72,
    "Granite": 2.65,
    "Pegmatite": 2.62,
    "Quartz vein / quartz": 2.65,
    "BIF": 3.40,
    "Amphibolite": 2.95,
    "Mafic igneous rocks": 2.95,
    "Basalt": 2.90,
    "Dolerite": 2.95,
    "Breccia": 2.65,
    "Other": 2.65,
}


def get_sg_array(class_names: List[str], default_sg: float = 2.65) -> np.ndarray:
    """Return Specific Gravity (t/m^3) array aligned with class_names."""
    return np.array([DEFAULT_SG_MAP.get(c, default_sg) for c in class_names], dtype=np.float64)


def compute_slice_table(
    masked_vol: np.ndarray,
    axis_coords: np.ndarray,
    axis_name: str,
    axis_idx: int,
    slice_area_m2: float,
    voxel_vol_m3: float,
    class_names: List[str],
    sg_arr: np.ndarray,
) -> pd.DataFrame:
    """
    Compute per-slice Volume (m^3) and Tonnage (t) across all classes along one axis.
    axis_idx: 0 -> X (N-S vertical sections), 1 -> Y (E-W vertical sections), 2 -> Z (Horizontal benches).
    """
    rows = []
    n_slices = masked_vol.shape[axis_idx]
    for s in range(n_slices):
        if axis_idx == 0:
            sl = masked_vol[s, :, :]
        elif axis_idx == 1:
            sl = masked_vol[:, s, :]
        else:
            sl = masked_vol[:, :, s]

        valid_vals = sl[sl >= 0]
        n_valid = int(len(valid_vals))
        row: Dict[str, object] = {
            "Slice_Index": s,
            axis_name: round(float(axis_coords[s]), 2),
            "Valid_Voxels": n_valid,
            "Supported_Area_m2": round(n_valid * slice_area_m2, 1),
        }

        total_vol = 0.0
        total_ton = 0.0
        for c_idx, cname in enumerate(class_names):
            cnt = int((valid_vals == c_idx).sum())
            vol_c = cnt * voxel_vol_m3
            ton_c = vol_c * float(sg_arr[c_idx])
            total_vol += vol_c
            total_ton += ton_c
            row[f"Vol_m3__{cname}"] = round(vol_c, 1)
            row[f"Ton_t__{cname}"] = round(ton_c, 1)

        row["Total_Volume_m3"] = round(total_vol, 1)
        row["Total_Tonnage_t"] = round(total_ton, 1)
        rows.append(row)

    return pd.DataFrame(rows)


def compute_total_summary(
    masked_vol: np.ndarray,
    entropy_vol: np.ndarray,
    voxel_vol_m3: float,
    class_names: List[str],
    sg_arr: np.ndarray,
) -> pd.DataFrame:
    """Compute overall 3D volume and tonnage summary per rock type."""
    valid_mask = masked_vol >= 0
    total_valid = int(valid_mask.sum())
    rows = []

    for c_idx, cname in enumerate(class_names):
        c_mask = masked_vol == c_idx
        cnt = int(c_mask.sum())
        vol_c = cnt * voxel_vol_m3
        sg_c = float(sg_arr[c_idx])
        ton_c = vol_c * sg_c
        mean_ent = float(np.nanmean(entropy_vol[c_mask])) if cnt > 0 else float("nan")
        rows.append({
            "Class_ID": c_idx,
            "Rock_Type": cname,
            "Voxel_Count": cnt,
            "Volume_m3": round(vol_c, 1),
            "Volume_Pct": round(100.0 * cnt / max(total_valid, 1), 2),
            "Assumed_SG_t_per_m3": sg_c,
            "Tonnage_t": round(ton_c, 1),
            "Tonnage_Mt": round(ton_c / 1e6, 4),
            "Mean_Norm_Entropy": round(mean_ent, 4) if not np.isnan(mean_ent) else np.nan,
        })

    df = pd.DataFrame(rows)
    tot_ton = float(df["Tonnage_t"].sum())
    df["Tonnage_Pct"] = (100.0 * df["Tonnage_t"] / max(tot_ton, 1e-9)).round(2)

    total_row = pd.DataFrame([{
        "Class_ID": -1,
        "Rock_Type": "TOTAL_SUPPORTED",
        "Voxel_Count": total_valid,
        "Volume_m3": round(float(df["Volume_m3"].sum()), 1),
        "Volume_Pct": 100.0 if total_valid > 0 else 0.0,
        "Assumed_SG_t_per_m3": round(tot_ton / max(float(df["Volume_m3"].sum()), 1e-9), 3),
        "Tonnage_t": round(tot_ton, 1),
        "Tonnage_Mt": round(tot_ton / 1e6, 4),
        "Mean_Norm_Entropy": round(float(np.nanmean(entropy_vol[valid_mask])), 4) if total_valid > 0 else np.nan,
        "Tonnage_Pct": 100.0 if tot_ton > 0 else 0.0,
    }])
    return pd.concat([df, total_row], ignore_index=True)


def _pick_valid_indices(slice_df: pd.DataFrame, n_panels: int = 6) -> List[int]:
    """Pick evenly spaced slice indices among slices that contain valid voxels."""
    active = slice_df[slice_df["Valid_Voxels"] > 0]["Slice_Index"].tolist()
    if len(active) <= n_panels:
        return active
    pos = np.linspace(0, len(active) - 1, n_panels, dtype=int)
    return [active[p] for p in pos]


def plot_section_grid(
    masked_vol: np.ndarray,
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
) -> None:
    """
    Plot a 2x3 grid of 6 sections in Horizontal (Z), Vertical E-W (Y), or Vertical N-S (X) direction.
    """
    indices = _pick_valid_indices(slice_df, n_panels=6)
    if not indices:
        return

    cmap_masked = ListedColormap(class_colors)
    cmap_masked.set_bad(color="#f4f6f8")

    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))
    axes_flat = axes.ravel()

    for ax_i, ax in enumerate(axes_flat):
        if ax_i >= len(indices):
            ax.axis("off")
            continue

        s_idx = indices[ax_i]
        row = slice_df.loc[slice_df["Slice_Index"] == s_idx].iloc[0]
        vol_mm3 = row["Total_Volume_m3"] / 1e6
        ton_mt = row["Total_Tonnage_t"] / 1e6

        if mode == "horizontal":
            arr = np.ma.masked_where(masked_vol[:, :, s_idx].T < 0, masked_vol[:, :, s_idx].T)
            ax.imshow(
                arr, origin="lower",
                extent=[gx[0] / 1000, gx[-1] / 1000, gy[0] / 1000, gy[-1] / 1000],
                aspect="auto", cmap=cmap_masked, norm=disc_norm,
            )
            ax.set_title(
                f"Plan Bench Z = {gz[s_idx]:.1f} m\nVol = {vol_mm3:.2f} Mm³ | Ton = {ton_mt:.2f} Mt",
                fontweight="bold", fontsize=10,
            )
            ax.set_xlabel("Easting (km)")
            ax.set_ylabel("Northing (km)")

        elif mode == "vertical_ew":
            arr = np.ma.masked_where(masked_vol[:, s_idx, :].T < 0, masked_vol[:, s_idx, :].T)
            ax.imshow(
                arr, origin="lower",
                extent=[gx[0] / 1000, gx[-1] / 1000, gz[0], gz[-1]],
                aspect="auto", cmap=cmap_masked, norm=disc_norm,
            )
            ax.plot(gx / 1000, unconf_z[:, s_idx], "k--", lw=1.8, label="Unconformity")
            ax.set_title(
                f"E–W Section (Northing Y = {gy[s_idx]/1000:.2f} km)\nVol = {vol_mm3:.2f} Mm³ | Ton = {ton_mt:.2f} Mt",
                fontweight="bold", fontsize=10,
            )
            ax.set_xlabel("Easting (km)")
            ax.set_ylabel("Elevation Z (m)")

        elif mode == "vertical_ns":
            arr = np.ma.masked_where(masked_vol[s_idx, :, :].T < 0, masked_vol[s_idx, :, :].T)
            ax.imshow(
                arr, origin="lower",
                extent=[gy[0] / 1000, gy[-1] / 1000, gz[0], gz[-1]],
                aspect="auto", cmap=cmap_masked, norm=disc_norm,
            )
            ax.plot(gy / 1000, unconf_z[s_idx, :], "k--", lw=1.8, label="Unconformity")
            ax.set_title(
                f"N–S Section (Easting X = {gx[s_idx]/1000:.2f} km)\nVol = {vol_mm3:.2f} Mm³ | Ton = {ton_mt:.2f} Mt",
                fontweight="bold", fontsize=10,
            )
            ax.set_xlabel("Northing (km)")
            ax.set_ylabel("Elevation Z (m)")

    handles = [
        Patch(facecolor=class_colors[i], edgecolor="black", label=class_names[i])
        for i in range(len(class_names))
    ]
    if mode != "horizontal":
        handles.append(
            plt.Line2D([0], [0], color="black", lw=1.8, ls="--", label="Cover–Basement Unconformity")
        )

    ncol = min(len(handles), 5)
    n_rows = (len(handles) + ncol - 1) // ncol
    bottom_pad = min(0.20, 0.05 + 0.028 * n_rows)
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.01))
    title_map = {
        "horizontal": "Multi-Level Horizontal (Z-Bench) Sections — Volume & Tonnage",
        "vertical_ew": "Multi-Slice Vertical E–W Sections — Volume & Tonnage",
        "vertical_ns": "Multi-Slice Vertical N–S Sections — Volume & Tonnage",
    }
    fig.suptitle(title_map[mode], fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, bottom_pad, 1, 0.96])
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_tonnage_summary(
    summary_df: pd.DataFrame,
    horiz_df: pd.DataFrame,
    class_names: List[str],
    class_colors: List[str],
    out_path: Path,
) -> None:
    """Plot total tonnage by rock type and stacked tonnage by elevation Z bench."""
    rock_df = summary_df[summary_df["Rock_Type"] != "TOTAL_SUPPORTED"].copy()
    rock_df = rock_df.sort_values("Tonnage_Mt", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))

    # Left: Horizontal bar chart of Tonnage (Mt) by rock type
    ax = axes[0]
    bar_colors = [class_colors[int(cid)] for cid in rock_df["Class_ID"]]
    ax.barh(rock_df["Rock_Type"], rock_df["Tonnage_Mt"], color=bar_colors, edgecolor="black", linewidth=0.6)
    for idx_r, (_, r) in enumerate(rock_df.iterrows()):
        ax.text(
            r["Tonnage_Mt"] + max(rock_df["Tonnage_Mt"].max() * 0.015, 0.2),
            idx_r,
            f"{r['Tonnage_Mt']:.2f} Mt ({r['Tonnage_Pct']:.1f}%)",
            va="center", fontsize=8.8,
        )
    ax.set_xlim(0, rock_df["Tonnage_Mt"].max() * 1.28 if len(rock_df) else 1.0)
    ax.set_xlabel("Tonnage (Million Tonnes, Mt)")
    ax.set_title("Total 3D Tonnage by Rock Type (Standard Lithology SG)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # Right: Stacked tonnage by Z-bench elevation
    ax = axes[1]
    active_h = horiz_df[horiz_df["Valid_Voxels"] > 0].copy()
    z_vals = active_h["Elevation_Z_m"].values
    dz = float(np.median(np.diff(np.sort(horiz_df["Elevation_Z_m"].values)))) * 0.85
    bottom = np.zeros(len(active_h))
    for c_idx, cname in enumerate(class_names):
        vals_mt = active_h[f"Ton_t__{cname}"].values / 1e6
        ax.barh(
            z_vals, vals_mt, left=bottom, height=dz,
            color=class_colors[c_idx], edgecolor="none", label=cname,
        )
        bottom += vals_mt

    ax.set_xlabel("Bench Tonnage (Million Tonnes, Mt)")
    ax.set_ylabel("Elevation Z (m)")
    ax.set_title("Horizontal Bench (Z-Level) Tonnage Distribution", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate Horizontal & Vertical Sections + Volume/Tonnage from 3D NPZ Model")
    parser.add_argument("--npz", type=str, default=str(PROJECT_ROOT / "outputs" / "paterson" / "mt_sears" / "voxel_model_3d_v3.npz"))
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "paterson" / "mt_sears" / "sections_tonnage"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    z_data = np.load(args.npz, allow_pickle=True)
    gx = z_data["gx"]
    gy = z_data["gy"]
    gz = z_data["gz"]
    masked_vol = z_data["masked_vol"]
    entropy_vol = z_data["entropy_vol"]
    unconf_z = z_data["unconf_z"]
    class_names = [str(c) for c in z_data["class_names"]]

    dx = float(abs(gx[1] - gx[0]))
    dy = float(abs(gy[1] - gy[0]))
    dz = float(abs(gz[1] - gz[0]))
    voxel_vol_m3 = dx * dy * dz

    sg_arr = get_sg_array(class_names)
    class_colors, _, disc_norm = make_colormap(class_names, color_map=cfg.get("colors"))

    horiz_df = compute_slice_table(masked_vol, gz, "Elevation_Z_m", 2, dx * dy, voxel_vol_m3, class_names, sg_arr)
    ew_df = compute_slice_table(masked_vol, gy, "Northing_Y_m", 1, dx * dz, voxel_vol_m3, class_names, sg_arr)
    ns_df = compute_slice_table(masked_vol, gx, "Easting_X_m", 0, dy * dz, voxel_vol_m3, class_names, sg_arr)
    summary_df = compute_total_summary(masked_vol, entropy_vol, voxel_vol_m3, class_names, sg_arr)

    horiz_df.to_csv(out_dir / "horizontal_sections_tonnage.csv", index=False)
    ew_df.to_csv(out_dir / "vertical_ew_sections_tonnage.csv", index=False)
    ns_df.to_csv(out_dir / "vertical_ns_sections_tonnage.csv", index=False)
    summary_df.to_csv(out_dir / "total_rock_type_tonnage_summary.csv", index=False)

    plot_section_grid(masked_vol, gx, gy, gz, unconf_z, horiz_df, "horizontal", class_names, class_colors, disc_norm, out_dir / "horizontal_z_sections_grid.png")
    plot_section_grid(masked_vol, gx, gy, gz, unconf_z, ew_df, "vertical_ew", class_names, class_colors, disc_norm, out_dir / "vertical_ew_sections_grid.png")
    plot_section_grid(masked_vol, gx, gy, gz, unconf_z, ns_df, "vertical_ns", class_names, class_colors, disc_norm, out_dir / "vertical_ns_sections_grid.png")
    plot_tonnage_summary(summary_df, horiz_df, class_names, class_colors, out_dir / "tonnage_by_rock_and_bench.png")

    print(f"Voxel dimensions: dx={dx:.2f} m, dy={dy:.2f} m, dz={dz:.2f} m (vol={voxel_vol_m3:,.1f} m^3/voxel)")
    print(f"Saved section CSVs and PNGs to: {out_dir}")
    print("\n=== TOTAL 3D VOLUME & TONNAGE SUMMARY ===")
    print(summary_df[["Rock_Type", "Voxel_Count", "Volume_m3", "Assumed_SG_t_per_m3", "Tonnage_Mt", "Tonnage_Pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
