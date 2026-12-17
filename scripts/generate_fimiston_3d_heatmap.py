"""
Generate an Interactive 3D Volumetric Heatmap Viewer for the Fimiston Gold Orebody.

Builds ``outputs_fimiston/orebody_geometry/interactive_3d_orebody_heatmap.html``
using Plotly ``go.Volume`` ray-cast volumetric rendering + orthogonal 3D slice
planes + drillhole assay traces + top-10 infill targets across 4 interactive modes:
  1. 3D Gold Grade Volumetric Heatmap (Au_mean_ppm, 0.15 - 2.50+ g/t)
  2. 3D Ore-Zone Probability Heatmap (P(Au >= 0.5 g/t))
  3. 3D Epistemic Uncertainty Heatmap (Shannon Entropy + Infill Targets)
  4. 3D Orthogonal Heatmap Slices (E-W, N-S, and Z-Bench planes)

Usage:
    python scripts/generate_fimiston_3d_heatmap.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.fimiston_loader import desurvey_fimiston_and_composite, load_fimiston_data


def _clean_volume(arr: np.ndarray, valid: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Replace masked/NaN voxels with a finite baseline so WebGL Volume renders cleanly."""
    out = np.where(valid & np.isfinite(arr), arr, fill).astype(np.float32)
    return out


def build_interactive_3d_heatmap(
    npz_path: Path,
    comp_df: pd.DataFrame,
    infill_csv: Path | None,
    out_html: Path,
) -> Path:
    data = np.load(npz_path, allow_pickle=True)
    gx = data["gx"]
    gy = data["gy"]
    gz = data["gz"]
    valid = data["valid_mask_3d"].astype(bool)

    au_vol = _clean_volume(data["au_grade_vol"], valid, fill=0.0)
    ore_vol = _clean_volume(data["ore_prob_vol"], valid, fill=0.0)
    ent_vol = _clean_volume(data["entropy_vol"], valid, fill=0.0)
    topo_2d = data["topo_2d"]
    unconf_z = data["unconf_z"]

    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    xf = np.round(XX.ravel()).astype(np.int32)
    yf = np.round(YY.ravel()).astype(np.int32)
    zf = np.round(ZZ.ravel()).astype(np.int32)

    ore_pts = comp_df[comp_df["Au_mean_ppm"] >= 0.5]
    cx = float(ore_pts["X"].median()) if len(ore_pts) else float(gx.mean())
    cy = float(ore_pts["Y"].median()) if len(ore_pts) else float(gy.mean())
    cz = float(ore_pts["Z"].median()) if len(ore_pts) else float(gz.mean())

    fig = go.Figure()

    # ── Mode 1: 3D Gold Grade Volumetric Heatmap (Au g/t) ────────────────
    fig.add_trace(
        go.Volume(
            x=xf,
            y=yf,
            z=zf,
            value=np.round(au_vol.ravel(), 3),
            isomin=0.15,
            isomax=2.20,
            surface_count=20,
            opacity=0.22,
            opacityscale=[
                [0.00, 0.00],
                [0.12, 0.05],
                [0.35, 0.25],
                [0.65, 0.60],
                [1.00, 0.95],
            ],
            colorscale="Inferno",
            colorbar=dict(title="Au (g/t)", x=1.01, len=0.72),
            caps=dict(x_show=False, y_show=False, z_show=False),
            name="3D Au Grade Heatmap",
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>Au=%{value:.3f} g/t<extra></extra>",
            visible=True,
        )
    )

    # ── Mode 2: 3D Ore-Zone Probability Heatmap P(Au >= 0.5 g/t) ─────────
    fig.add_trace(
        go.Volume(
            x=xf,
            y=yf,
            z=zf,
            value=np.round(ore_vol.ravel(), 3),
            isomin=0.22,
            isomax=0.85,
            surface_count=18,
            opacity=0.24,
            opacityscale=[
                [0.00, 0.00],
                [0.20, 0.08],
                [0.55, 0.42],
                [1.00, 0.92],
            ],
            colorscale="Turbo",
            colorbar=dict(title="P(Au >= 0.5)", x=1.01, len=0.72),
            caps=dict(x_show=False, y_show=False, z_show=False),
            name="3D Ore Probability Heatmap",
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>P(Ore)=%{value:.3f}<extra></extra>",
            visible=False,
        )
    )

    # ── Mode 3: 3D Uncertainty Heatmap (Shannon Entropy) ─────────────────
    fig.add_trace(
        go.Volume(
            x=xf,
            y=yf,
            z=zf,
            value=np.round(ent_vol.ravel(), 3),
            isomin=0.35,
            isomax=0.95,
            surface_count=16,
            opacity=0.20,
            opacityscale=[
                [0.00, 0.00],
                [0.25, 0.10],
                [0.65, 0.45],
                [1.00, 0.90],
            ],
            colorscale="Plasma",
            colorbar=dict(title="Entropy (0-1)", x=1.01, len=0.72),
            caps=dict(x_show=False, y_show=False, z_show=False),
            name="3D Uncertainty Heatmap",
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>Entropy=%{value:.3f}<extra></extra>",
            visible=False,
        )
    )

    # ── Mode 4: Orthogonal Intersecting 3D Heatmap Slices (lightweight Surfaces) ──
    log_au = np.log10(np.clip(au_vol, 0.005, 5.0))
    log_au = np.where(valid, log_au, np.nan)
    ix_c = int(np.argmin(np.abs(gx - cx)))
    iy_c = int(np.argmin(np.abs(gy - cy)))
    iz_c = int(np.argmin(np.abs(gz - cz)))
    cmin_l, cmax_l = float(np.log10(0.005)), float(np.log10(3.5))

    X_z, Y_z = np.meshgrid(gx, gy, indexing="ij")
    fig.add_trace(
        go.Surface(
            x=X_z,
            y=Y_z,
            z=np.full_like(X_z, gz[iz_c]),
            surfacecolor=log_au[:, :, iz_c],
            customdata=np.round(au_vol[:, :, iz_c], 3),
            colorscale="Inferno",
            cmin=cmin_l,
            cmax=cmax_l,
            colorbar=dict(title="log10(Au g/t)", x=1.01, len=0.72),
            opacity=0.92,
            name=f"Z-Bench Slice ({gz[iz_c]:.0f}m)",
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>Au=%{customdata} g/t<extra></extra>",
            visible=False,
        )
    )
    X_ew, Z_ew = np.meshgrid(gx, gz, indexing="ij")
    fig.add_trace(
        go.Surface(
            x=X_ew,
            y=np.full_like(X_ew, gy[iy_c]),
            z=Z_ew,
            surfacecolor=log_au[:, iy_c, :],
            customdata=np.round(au_vol[:, iy_c, :], 3),
            colorscale="Inferno",
            cmin=cmin_l,
            cmax=cmax_l,
            showscale=False,
            opacity=0.92,
            name=f"E-W Slice ({gy[iy_c]:.0f}m)",
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>Au=%{customdata} g/t<extra></extra>",
            visible=False,
        )
    )
    Y_ns, Z_ns = np.meshgrid(gy, gz, indexing="ij")
    fig.add_trace(
        go.Surface(
            x=np.full_like(Y_ns, gx[ix_c]),
            y=Y_ns,
            z=Z_ns,
            surfacecolor=log_au[ix_c, :, :],
            customdata=np.round(au_vol[ix_c, :, :], 3),
            colorscale="Inferno",
            cmin=cmin_l,
            cmax=cmax_l,
            showscale=False,
            opacity=0.92,
            name=f"N-S Slice ({gx[ix_c]:.0f}m)",
            hovertemplate="E=%{x:.0f}m<br>N=%{y:.0f}m<br>Z=%{z:.0f}m<br>Au=%{customdata} g/t<extra></extra>",
            visible=False,
        )
    )

    # ── Overlay: Regolith-Basement Unconformity Surface ──────────────────
    XX2, YY2 = np.meshgrid(gx, gy, indexing="ij")
    fig.add_trace(
        go.Surface(
            x=XX2,
            y=YY2,
            z=unconf_z,
            colorscale=[[0, "#64748b"], [1, "#94a3b8"]],
            showscale=False,
            opacity=0.25,
            name="Regolith-Basement Unconformity",
            showlegend=True,
            visible=True,
        )
    )

    # ── Overlay: Real Drillhole Assay Traces (42 Holes) ──────────────────
    zone_specs = [
        ("Drillholes: Barren (<0.5 g/t)", comp_df[comp_df["Au_mean_ppm"] < 0.5], "#64748b", 1.8, 0.35),
        ("Drillholes: Mineralized (0.5-1.0 g/t)", comp_df[(comp_df["Au_mean_ppm"] >= 0.5) & (comp_df["Au_mean_ppm"] < 1.0)], "#fbbf24", 3.4, 0.85),
        ("Drillholes: Potential (1.0-2.0 g/t)", comp_df[(comp_df["Au_mean_ppm"] >= 1.0) & (comp_df["Au_mean_ppm"] < 2.0)], "#f97316", 4.5, 0.95),
        ("Drillholes: High-Grade (>=2.0 g/t)", comp_df[comp_df["Au_mean_ppm"] >= 2.0], "#ef4444", 5.8, 1.00),
    ]
    for name, sub, col, sz, op in zone_specs:
        if len(sub) == 0:
            continue
        htext = [
            f"Hole: {h}<br>Lith: {r}<br>Au: {a:.3f} g/t<br>Alt: {alt}<br>Depth: {d:.1f} m"
            for h, r, a, alt, d in zip(
                sub["Hole_ID"], sub["Rock type"], sub["Au_mean_ppm"], sub["Alteration"], sub["Depth_m"]
            )
        ]
        fig.add_trace(
            go.Scatter3d(
                x=sub["X"],
                y=sub["Y"],
                z=sub["Z"],
                mode="markers",
                name=name,
                marker=dict(size=sz, color=col, opacity=op),
                text=htext,
                hoverinfo="text",
                visible=True,
            )
        )

    # ── Overlay: Top-10 Entropy Infill Drill Targets ─────────────────────
    infill_idx = None
    if infill_csv is not None and infill_csv.exists():
        inf_df = pd.read_csv(infill_csv)
        if len(inf_df) > 0:
            ix_t = np.clip(np.round((inf_df["Recommended_Easting"].values - gx[0]) / (gx[1] - gx[0])).astype(int), 0, len(gx) - 1)
            iy_t = np.clip(np.round((inf_df["Recommended_Northing"].values - gy[0]) / (gy[1] - gy[0])).astype(int), 0, len(gy) - 1)
            z_t = topo_2d[ix_t, iy_t] + 20.0
            fig.add_trace(
                go.Scatter3d(
                    x=inf_df["Recommended_Easting"],
                    y=inf_df["Recommended_Northing"],
                    z=z_t,
                    mode="markers+text",
                    text=[f"T{int(r)}" for r in inf_df["Priority_Rank"]],
                    customdata=np.round(inf_df["Mean_Normalized_Entropy"].values, 3),
                    textposition="top center",
                    marker=dict(size=7, color="#22d3ee", symbol="diamond", line=dict(color="white", width=1)),
                    name="Top-10 Infill Targets",
                    hovertemplate="Infill Target %{text}<br>E=%{x:.0f}m<br>N=%{y:.0f}m<br>Mean Entropy=%{customdata:.3f}<extra></extra>",
                    visible="legendonly",
                )
            )
            infill_idx = len(fig.data) - 1

    # ── Mode Switcher Buttons ────────────────────────────────────────────
    n_traces = len(fig.data)

    def _vis(mode_idx: int, show_infill: bool = False):
        # traces 0, 1, 2 = Volume modes; traces 3, 4, 5 = Orthogonal Surface slices
        v = [True] * n_traces
        for idx in range(3):
            v[idx] = idx == mode_idx
        for idx in range(3, 6):
            v[idx] = mode_idx == 3
        if infill_idx is not None:
            v[infill_idx] = True if show_infill else "legendonly"
        return v

    buttons = [
        dict(label="1. 3D Au Grade Heatmap (g/t)", method="update", args=[{"visible": _vis(0, False)}]),
        dict(label="2. 3D Ore Probability P(Au>=0.5)", method="update", args=[{"visible": _vis(1, False)}]),
        dict(label="3. 3D Uncertainty Heatmap + Infill", method="update", args=[{"visible": _vis(2, True)}]),
        dict(label="4. 3D Orthogonal Slice Heatmaps", method="update", args=[{"visible": _vis(3, False)}]),
    ]

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text="<b>Fimiston Gold Deposit — Interactive 3D Volumetric Orebody Heatmap</b><br>"
            "<sup>Ray-cast 3D grade plume, ore probability, epistemic uncertainty, orthogonal slices & 42 drillholes</sup>",
            x=0.5,
            font=dict(size=16),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                active=0,
                x=0.02,
                y=1.08,
                xanchor="left",
                yanchor="top",
                bgcolor="#1e293b",
                bordercolor="#475569",
                font=dict(color="#f8fafc", size=11),
                buttons=buttons,
            )
        ],
        scene=dict(
            xaxis_title="Easting (AMG_E, m)",
            yaxis_title="Northing (AMG_N, m)",
            zaxis_title="Elevation (Local_RL, m)",
            aspectmode="data",
            bgcolor="#0b1120",
        ),
        paper_bgcolor="#0b1120",
        legend=dict(x=0.01, y=0.92, bgcolor="rgba(15, 23, 42, 0.78)", font=dict(size=10)),
        margin=dict(l=0, r=0, t=95, b=0),
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")
    return out_html


def main():
    parser = argparse.ArgumentParser(description="Build interactive 3D volumetric orebody heatmap HTML")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    out_dir = Path(args.output_dir)
    npz_path = out_dir / "voxel_model_3d_v3.npz"
    infill_csv = out_dir / "infill_drill_targets_v3.csv"
    out_html = out_dir / "orebody_geometry" / "interactive_3d_orebody_heatmap.html"

    df, _ = load_fimiston_data(
        PROJECT_ROOT / "data",
        filename=data_cfg.get("excel_filename"),
        sheet_name=data_cfg.get("sheet_name", "MasterSheet"),
        group_lithologies=data_cfg.get("group_lithologies", True),
    )
    comp_df = desurvey_fimiston_and_composite(df, step_m=float(data_cfg.get("composite_step_m", 2.0)))

    saved = build_interactive_3d_heatmap(npz_path, comp_df, infill_csv, out_html)
    size_mb = saved.stat().st_size / (1024 * 1024)
    print(f"Saved interactive 3D heatmap: {saved} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
