"""
Studio-Grade 3D Geological Block & Orebody Renderer.

Generates:
  1. High-resolution 4-view 3D shaded PNG render (cutaway geological block,
     3D gold-grade block, sculpted Marching-Cubes orebody shoots, and full solid)
  2. Self-contained interactive Plotly 3D HTML studio viewer with cutaway block,
     lit Marching-Cubes orebody shells, 3D drillholes, and camera presets.

Supports both Fimiston (lithology + Au grade + Shear/Vein) and Paterson
(stratigraphic lithology + unconformity surface) ``voxel_model_3d_v3.npz`` models.

Usage:
    python scripts/render_3d_block_model.py
    python scripts/render_3d_block_model.py --npz outputs/voxel_model_3d_v3.npz --output-dir outputs/3d_render
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, ListedColormap, Normalize, to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.fimiston_loader import FIMISTON_COLOR_MAP, desurvey_fimiston_and_composite, load_fimiston_data
from src.data.labels import make_colormap
from src.data.loader import desurvey_and_composite, load_and_clean


# ══════════════════════════════════════════════════════════════════════════
# Fast Vectorized Exposed-Voxel-Face Extractor (with 3D Shading Normals)
# ══════════════════════════════════════════════════════════════════════════

_FACE_SPECS = [
    # (axis, step, corner offsets in unit cube [0..1]^3, outward normal)
    (0, +1, np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=np.float32), np.array([1.0, 0.0, 0.0])),
    (0, -1, np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]], dtype=np.float32), np.array([-1.0, 0.0, 0.0])),
    (1, +1, np.array([[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]], dtype=np.float32), np.array([0.0, 1.0, 0.0])),
    (1, -1, np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], dtype=np.float32), np.array([0.0, -1.0, 0.0])),
    (2, +1, np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32), np.array([0.0, 0.0, 1.0])),
    (2, -1, np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]], dtype=np.float32), np.array([0.0, 0.0, -1.0])),
]


def _grid_edges(centers: np.ndarray) -> np.ndarray:
    """Convert 1D voxel center coordinates (N,) to cell edges (N+1,)."""
    d = float(centers[1] - centers[0])
    edges = np.empty(len(centers) + 1, dtype=np.float64)
    edges[:-1] = centers - 0.5 * d
    edges[-1] = centers[-1] + 0.5 * d
    return edges


def extract_exposed_voxel_quads(
    active_mask: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    values: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Extract all exposed outer/cutaway boundary quad faces of ``active_mask``.

    Returns
    -------
    quads : (F, 4, 3) float32   World coordinates of each quad's 4 vertices
    normals : (F, 3) float32    Unit outward normal of each quad
    ijk : (F, 3) int32          Source voxel indices ``(i, j, k)``
    face_vals : (F,) or None    Optional scalar/class value at ``(i, j, k)``
    """
    nx, ny, nz = active_mask.shape
    ex = _grid_edges(gx)
    ey = _grid_edges(gy)
    ez = _grid_edges(gz)

    quad_parts = []
    norm_parts = []
    ijk_parts = []
    val_parts = []

    for axis, step, corners, normal in _FACE_SPECS:
        neighbor = np.zeros_like(active_mask, dtype=bool)
        if axis == 0:
            if step == 1:
                neighbor[:-1, :, :] = active_mask[1:, :, :]
            else:
                neighbor[1:, :, :] = active_mask[:-1, :, :]
        elif axis == 1:
            if step == 1:
                neighbor[:, :-1, :] = active_mask[:, 1:, :]
            else:
                neighbor[:, 1:, :] = active_mask[:, :-1, :]
        else:
            if step == 1:
                neighbor[:, :, :-1] = active_mask[:, :, 1:]
            else:
                neighbor[:, :, 1:] = active_mask[:, :, :-1]

        exposed = active_mask & (~neighbor)
        ii, jj, kk = np.where(exposed)
        if len(ii) == 0:
            continue

        # Map unit-cube corner offsets to exact cell edges
        x0, x1 = ex[ii], ex[ii + 1]
        y0, y1 = ey[jj], ey[jj + 1]
        z0, z1 = ez[kk], ez[kk + 1]

        cx = corners[None, :, 0]
        cy = corners[None, :, 1]
        cz = corners[None, :, 2]

        qx = x0[:, None] * (1.0 - cx) + x1[:, None] * cx
        qy = y0[:, None] * (1.0 - cy) + y1[:, None] * cy
        qz = z0[:, None] * (1.0 - cz) + z1[:, None] * cz

        quads = np.stack([qx, qy, qz], axis=-1).astype(np.float32)
        quad_parts.append(quads)
        norm_parts.append(np.tile(normal.astype(np.float32), (len(ii), 1)))
        ijk_parts.append(np.column_stack([ii, jj, kk]).astype(np.int32))
        if values is not None:
            val_parts.append(values[ii, jj, kk])

    if not quad_parts:
        empty_q = np.zeros((0, 4, 3), dtype=np.float32)
        empty_n = np.zeros((0, 3), dtype=np.float32)
        empty_i = np.zeros((0, 3), dtype=np.int32)
        return empty_q, empty_n, empty_i, (np.zeros((0,)) if values is not None else None)

    all_q = np.concatenate(quad_parts, axis=0)
    all_n = np.concatenate(norm_parts, axis=0)
    all_i = np.concatenate(ijk_parts, axis=0)
    all_v = np.concatenate(val_parts, axis=0) if values is not None else None
    return all_q, all_n, all_i, all_v


def quads_to_plotly_mesh(
    quads: np.ndarray,
    face_hex_or_rgb: np.ndarray,
    name: str,
    opacity: float = 1.0,
    visible: bool | str = True,
) -> "go.Mesh3d":
    """
    Convert ``(F, 4, 3)`` quads into a crisp ``go.Mesh3d`` trace with exact
    per-triangle face colors (2 triangles per quad).
    """
    n_f = len(quads)
    verts = quads.reshape(n_f * 4, 3)
    base = np.arange(n_f, dtype=np.int32) * 4
    tri1 = np.column_stack([base, base + 1, base + 2])
    tri2 = np.column_stack([base, base + 2, base + 3])
    faces = np.vstack([tri1, tri2])

    if isinstance(face_hex_or_rgb[0], str):
        tri_cols = np.concatenate([face_hex_or_rgb, face_hex_or_rgb])
    else:
        # RGB uint8 or float [0..1]
        arr = np.asarray(face_hex_or_rgb)
        if arr.max() <= 1.0:
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        hex_cols = np.array([f"rgb({r},{g},{b})" for r, g, b in arr[:, :3]])
        tri_cols = np.concatenate([hex_cols, hex_cols])

    return go.Mesh3d(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        facecolor=tri_cols,
        flatshading=True,
        lighting=dict(ambient=0.52, diffuse=0.82, roughness=0.55, specular=0.18, fresnel=0.12),
        lightposition=dict(x=1200, y=-1500, z=2500),
        opacity=opacity,
        name=name,
        visible=visible,
        showlegend=True,
    )


def shade_rgba(base_rgb: np.ndarray, normals: np.ndarray, light_dir: np.ndarray) -> np.ndarray:
    """Apply directional Lambertian + hemisphere shading to ``(F, 3)`` RGB colors."""
    ld = light_dir / np.linalg.norm(light_dir)
    lambert = np.clip((normals @ ld), -1.0, 1.0)
    # Hemisphere ambient + key light + subtle rim
    intensity = np.clip(0.46 + 0.42 * np.maximum(lambert, 0.0) + 0.14 * (normals[:, 2] * 0.5 + 0.5), 0.28, 1.08)
    shaded = np.clip(base_rgb[:, :3] * intensity[:, None], 0.0, 1.0)
    rgba = np.ones((len(shaded), 4), dtype=np.float32)
    rgba[:, :3] = shaded
    return rgba


def shade_mesh_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    hex_color: str,
    light_dir: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Compute per-triangle shaded RGBA for Marching-Cubes surfaces."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    normals = cross / np.maximum(norms, 1e-12)
    rgb = np.tile(np.array(to_rgb(hex_color), dtype=np.float32), (len(faces), 1))
    rgba = shade_rgba(rgb, normals, light_dir)
    rgba[:, 3] = alpha
    return rgba


# ══════════════════════════════════════════════════════════════════════════
# Static 4-Panel Studio 3D Render (Matplotlib Poly3DCollection)
# ══════════════════════════════════════════════════════════════════════════

def _style_3d_axis(
    ax,
    title: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    zlim: Tuple[float, float],
    box_aspect: Tuple[float, float, float],
    elev: float,
    azim: float,
    km_xy: bool = True,
) -> None:
    ax.set_facecolor("#0f172a")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.08, 0.12, 0.22, 0.85))
        axis.pane.set_edgecolor((0.28, 0.36, 0.50, 0.6))
        axis._axinfo["grid"]["color"] = (0.25, 0.33, 0.48, 0.35)
        axis._axinfo["grid"]["linewidth"] = 0.5
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.set_xlabel("Easting (km)" if km_xy else "Easting (m)", color="#e2e8f0", fontsize=8.5, labelpad=6)
    ax.set_ylabel("Northing (km)" if km_xy else "Northing (m)", color="#e2e8f0", fontsize=8.5, labelpad=6)
    ax.set_zlabel("Elevation Z (m)", color="#e2e8f0", fontsize=8.5, labelpad=6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_box_aspect(box_aspect)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=10)


def _make_au_2ppm_cmap():
    """High-contrast colormap splitting <2.0 ppm (cool blue/amber) vs >=2.0 ppm (crimson/gold)."""
    stops = [
        (0.00, "#0b1120"),
        (0.30, "#1d4ed8"),
        (0.55, "#06b6d4"),
        (0.84, "#f59e0b"),
        (0.86, "#ef4444"),
        (0.93, "#f43f5e"),
        (1.00, "#fde047"),
    ]
    return LinearSegmentedColormap.from_list("au_2ppm_3d", stops)


def _add_drillholes_mpl(ax, comp_df: pd.DataFrame, has_au: bool, high_only: bool = False) -> None:
    for _, grp in comp_df.groupby("Hole_ID"):
        gs = grp.sort_values("Depth_m")
        ax.plot(
            gs["X"] / 1000.0, gs["Y"] / 1000.0, gs["Z"],
            color="#e2e8f0" if high_only else "#94a3b8",
            lw=0.75 if high_only else 0.6,
            alpha=0.55 if high_only else 0.45,
            zorder=8,
        )
    if has_au:
        sub = comp_df[comp_df["Au_mean_ppm"] >= 1.0]
        if len(sub) > 0:
            # Distinct color split: Potential (1.0-2.0) = amber-blue/orange vs Prospect (>=2.0) = glowing yellow/crimson
            cols = np.where(sub["Au_mean_ppm"].values >= 2.0, "#ff1e56", "#38bdf8")
            sizes = np.where(sub["Au_mean_ppm"].values >= 2.0, 18.0, 8.0)
            ax.scatter(
                sub["X"] / 1000.0, sub["Y"] / 1000.0, sub["Z"],
                c=cols, s=sizes, depthshade=False, alpha=0.98, zorder=10,
            )


def _quads_to_tris(quads: np.ndarray, rgba: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split ``(F, 4, 3)`` quads into ``(2*F, 3, 3)`` triangles and matching RGBA."""
    if len(quads) == 0:
        return np.zeros((0, 3, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
    t1 = quads[:, [0, 1, 2], :]
    t2 = quads[:, [0, 2, 3], :]
    tris = np.concatenate([t1, t2], axis=0)
    tri_rgba = np.concatenate([rgba, rgba], axis=0)
    return tris, tri_rgba


def _add_merged_mesh(
    ax,
    tri_batches: List[Tuple[np.ndarray, np.ndarray, Optional[Tuple[float, float, float, float]], float]],
) -> None:
    """
    Merge multiple triangle batches into one ``Poly3DCollection`` so Matplotlib
    performs true per-triangle depth sorting across rock walls and ore shoots.
    """
    all_tris = []
    all_fc = []
    all_ec = []
    all_lw = []
    for tris, rgba, ec, lw in tri_batches:
        if len(tris) == 0:
            continue
        all_tris.append(tris)
        all_fc.append(rgba)
        if ec is None:
            all_ec.append(np.zeros((len(tris), 4), dtype=np.float32))
            all_lw.append(np.zeros(len(tris), dtype=np.float32))
        else:
            all_ec.append(np.tile(np.array(ec, dtype=np.float32), (len(tris), 1)))
            all_lw.append(np.full(len(tris), lw, dtype=np.float32))

    if not all_tris:
        return
    tris_cat = np.concatenate(all_tris, axis=0)
    fc_cat = np.concatenate(all_fc, axis=0)
    ec_cat = np.concatenate(all_ec, axis=0)
    lw_cat = np.concatenate(all_lw, axis=0)
    poly = Poly3DCollection(tris_cat, facecolors=fc_cat, edgecolors=ec_cat, linewidths=lw_cat, zsort="average")
    ax.add_collection3d(poly)


def render_static_studio_png(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    vol_core: np.ndarray,
    au_core: Optional[np.ndarray],
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    hi_vol: np.ndarray,
    hi_au: Optional[np.ndarray],
    unconf_z: np.ndarray,
    comp_df: pd.DataFrame,
    class_names: List[str],
    class_colors: List[str],
    ore_meshes: List[Tuple[float, str, np.ndarray, np.ndarray]],
    shear_mesh: Optional[Tuple[np.ndarray, np.ndarray]],
    out_png: Path,
    title_prefix: str,
) -> None:
    """Create a 2x2 dark-studio multi-angle 3D block & orebody PNG render."""
    valid_core = vol_core >= 0
    ix_v, iy_v, iz_v = np.where(valid_core)
    x_span = float(gx[ix_v.max()] - gx[ix_v.min()])
    y_span = float(gy[iy_v.max()] - gy[iy_v.min()])
    z_span = float(gz[iz_v.max()] - gz[iz_v.min()])
    # Keep true 1:1:1 for steep deposits (like Fimiston); clamp thin sedimentary basins >= 0.42
    z_ratio = max(z_span / max(x_span, y_span, 1.0), 0.42)
    box_aspect = (1.0, y_span / max(x_span, 1.0), z_ratio)

    xlim = (gx[ix_v.min()] / 1000.0 - 0.05, gx[ix_v.max()] / 1000.0 + 0.05)
    ylim = (gy[iy_v.min()] / 1000.0 - 0.05, gy[iy_v.max()] / 1000.0 + 0.05)
    zlim = (float(gz[iz_v.min()]) - 30.0, float(gz[iz_v.max()]) + 30.0)

    # Smart cutaway corner centered on the mineralized core (or grid midpoint)
    if au_core is not None and (valid_core & (au_core >= 0.5)).any():
        ox, oy, oz = np.where(valid_core & (au_core >= 0.5))
        cut_x = float(gx[int(np.percentile(ox, 72))])
        cut_y = float(gy[int(np.percentile(oy, 72))])
        cut_z = float(gz[int(np.percentile(oz, 12))])
    else:
        cut_x = float(np.median(gx[ix_v]))
        cut_y = float(np.median(gy[iy_v]))
        cut_z = float(np.percentile(gz[iz_v], 28))

    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    cut_pocket = (XX <= cut_x) & (YY <= cut_y) & (ZZ >= cut_z)
    cut_mask = valid_core & (~cut_pocket)

    light_sw = np.array([-0.55, -0.65, 0.85], dtype=np.float32)
    light_se = np.array([0.65, -0.55, 0.85], dtype=np.float32)

    # Extract cutaway lithology faces
    q_cut, n_cut, _, v_cut = extract_exposed_voxel_quads(cut_mask, gx / 1000.0, gy / 1000.0, gz, vol_core)
    rgb_table = np.array([to_rgb(c) for c in class_colors], dtype=np.float32)
    rgba_cut = shade_rgba(rgb_table[v_cut.astype(int)], n_cut, light_sw)

    # Extract full solid block faces
    q_full, n_full, _, v_full = extract_exposed_voxel_quads(valid_core, gx / 1000.0, gy / 1000.0, gz, vol_core)
    rgba_full = shade_rgba(rgb_table[v_full.astype(int)], n_full, light_se)

    fig = plt.figure(figsize=(18.5, 14.5), facecolor="#0b1120")

    # ── Panel 1: SW Isometric 3D Cutaway Lithology Block + Glowing Orebody ──
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    t_cut, tc_rgba = _quads_to_tris(q_cut, rgba_cut)
    batches1: List[Tuple[np.ndarray, np.ndarray, Optional[Tuple[float, float, float, float]], float]] = [
        (t_cut, tc_rgba, (0.04, 0.07, 0.14, 0.16), 0.12),
    ]
    for cutoff, col, verts, faces in ore_meshes:
        if cutoff < 0.5:
            continue
        v_km = verts.copy()
        v_km[:, 0] /= 1000.0
        v_km[:, 1] /= 1000.0
        alpha = 0.86 if cutoff == 0.5 else (0.94 if cutoff == 1.0 else 1.0)
        m_rgba = shade_mesh_faces(v_km, faces, col, light_sw, alpha=alpha)
        batches1.append((v_km[faces], m_rgba, None, 0.0))
    _add_merged_mesh(ax1, batches1)

    _add_drillholes_mpl(ax1, comp_df, has_au=(au_core is not None), high_only=False)
    p1_title = (
        "(A) 3D Cutaway Geological Block + Sculpted Au Orebody (>= 0.5 / 1.0 / 2.0 g/t)"
        if ore_meshes
        else "(A) 3D Cutaway Geological Block + Drillholes"
    )
    _style_3d_axis(
        ax1,
        p1_title,
        xlim, ylim, zlim, box_aspect, elev=26, azim=-132,
    )

    # ── Panel 2: 3D Gold Grade Block Model (Cutaway) OR Unconformity Cutaway ──
    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    if au_core is not None:
        _, _, _, au_vals = extract_exposed_voxel_quads(cut_mask, gx / 1000.0, gy / 1000.0, gz, au_core)
        log_au = np.log10(np.clip(au_vals, 0.01, 3.0))
        norm_au = Normalize(vmin=np.log10(0.01), vmax=np.log10(3.0))
        cmap_au = _make_au_2ppm_cmap()
        au_rgb = cmap_au(norm_au(log_au))[:, :3].astype(np.float32)
        rgba_au = shade_rgba(au_rgb, n_cut, light_sw)
        t_au, tau_rgba = _quads_to_tris(q_cut, rgba_au)
        _add_merged_mesh(ax2, [(t_au, tau_rgba, (0.04, 0.04, 0.08, 0.14), 0.10)])
        _add_drillholes_mpl(ax2, comp_df, has_au=True, high_only=True)
        sm = plt.cm.ScalarMappable(cmap=cmap_au, norm=norm_au)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax2, shrink=0.55, pad=0.04, aspect=18)
        cbar.set_label("Au (g/t: <2=Blue/Cyan | >=2=Red/Gold)", color="#e2e8f0", fontsize=8.2)
        cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=7.5)
        t_vals = [0.02, 0.1, 0.5, 1.0, 2.0, 3.0]
        cbar.set_ticks([np.log10(v) for v in t_vals])
        cbar.set_ticklabels([f"{v:g}" for v in t_vals])
        p2_title = "(B) 3D Au Grade Cutaway (<2.0 vs >=2.0 ppm Distinct Split)"
    else:
        _add_merged_mesh(ax2, [(t_cut, tc_rgba, (0.04, 0.07, 0.14, 0.16), 0.12)])
        XX2, YY2 = np.meshgrid(gx / 1000.0, gy / 1000.0, indexing="ij")
        ax2.plot_surface(XX2, YY2, unconf_z, color="#e2e8f0", alpha=0.45, edgecolor="none")
        p2_title = "(B) 3D Cutaway Block + Cover-Basement Unconformity Surface"
    _style_3d_axis(ax2, p2_title, xlim, ylim, zlim, box_aspect, elev=26, azim=-132)

    # ── Panel 3: X-Ray View — Sculpted 3D Orebody Shoots & Shear Structure ──
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    batches3: List[Tuple[np.ndarray, np.ndarray, Optional[Tuple[float, float, float, float]], float]] = []
    if shear_mesh is not None:
        sv, sf = shear_mesh
        sv_km = sv.copy()
        sv_km[:, 0] /= 1000.0
        sv_km[:, 1] /= 1000.0
        s_rgba = shade_mesh_faces(sv_km, sf, "#38bdf8", light_se, alpha=0.28)
        batches3.append((sv_km[sf], s_rgba, None, 0.0))

    for cutoff, col, verts, faces in ore_meshes:
        v_km = verts.copy()
        v_km[:, 0] /= 1000.0
        v_km[:, 1] /= 1000.0
        alpha = 0.22 if cutoff == 0.3 else (0.42 if cutoff == 0.5 else (0.78 if cutoff == 1.0 else 0.99))
        m_rgba = shade_mesh_faces(v_km, faces, col, light_se, alpha=alpha)
        batches3.append((v_km[faces], m_rgba, None, 0.0))

    if len(ore_meshes) == 0:
        batches3.append((t_cut, tc_rgba, (0.04, 0.07, 0.14, 0.16), 0.12))
    _add_merged_mesh(ax3, batches3)

    _add_drillholes_mpl(ax3, comp_df, has_au=(au_core is not None), high_only=True)
    p3_title = (
        "(C) Potential (1.0 g/t) & Prospect (>=2.0 g/t) Au Shells + Quartz/Q-Carb Veins"
        if ore_meshes
        else "(C) Opposite-Angle 3D Cutaway View"
    )
    _style_3d_axis(ax3, p3_title, xlim, ylim, zlim, box_aspect, elev=22, azim=-45)

    # ── Panel 4: Full Un-Cut Solid 3D Block Model (SE Oblique View) ──
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    t_full, tf_rgba = _quads_to_tris(q_full, rgba_full)
    _add_merged_mesh(ax4, [(t_full, tf_rgba, (0.04, 0.07, 0.12, 0.16), 0.12)])
    _add_drillholes_mpl(ax4, comp_df, has_au=(au_core is not None), high_only=False)
    _style_3d_axis(
        ax4,
        "(D) Complete Solid 3D Lithology Block Volume + Drillhole Collars",
        xlim, ylim, zlim, box_aspect, elev=34, azim=-48,
    )

    handles = [Patch(facecolor=class_colors[i], edgecolor="#94a3b8", label=class_names[i]) for i in range(len(class_names))]
    if ore_meshes:
        handles.extend([
            Patch(facecolor="#38bdf8", edgecolor="#e2e8f0", label="Assays Potential (1.0-2.0 g/t)"),
            Patch(facecolor="#ff1e56", edgecolor="#fde047", label="Assays Prospect (>= 2.0 g/t)"),
            Patch(facecolor="#f59e0b", edgecolor="#fde047", label="3D Shell >= 1.0 g/t"),
            Patch(facecolor="#dc2626", edgecolor="#fde047", label="3D Prospect >= 2.0 g/t"),
            Patch(facecolor="#38bdf8", edgecolor="#e2e8f0", alpha=0.5, label="Quartz / Q-Carb Vein Envelope"),
        ])

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 6),
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#475569",
        labelcolor="#f8fafc",
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        f"{title_prefix} — True 3D Shaded Geological Block & Orebody Render",
        color="#f8fafc",
        fontsize=14.5,
        fontweight="bold",
        y=0.975,
    )
    plt.tight_layout(rect=[0.01, 0.07, 0.99, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor="#0b1120", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3D studio PNG render to {out_png}")


# ══════════════════════════════════════════════════════════════════════════
# Self-Contained Interactive 3D Studio HTML (Plotly WebGL)
# ══════════════════════════════════════════════════════════════════════════

def render_interactive_studio_html(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    vol_core: np.ndarray,
    au_core: Optional[np.ndarray],
    unconf_z: np.ndarray,
    comp_df: pd.DataFrame,
    class_names: List[str],
    class_colors: List[str],
    ore_meshes: List[Tuple[float, str, np.ndarray, np.ndarray]],
    shear_mesh: Optional[Tuple[np.ndarray, np.ndarray]],
    out_html: Path,
    title_prefix: str,
) -> None:
    if not HAS_PLOTLY:
        print("Plotly unavailable; skipping HTML studio export.")
        return

    valid_core = vol_core >= 0
    ix_v, iy_v, iz_v = np.where(valid_core)
    if au_core is not None and (valid_core & (au_core >= 0.5)).any():
        ox, oy, oz = np.where(valid_core & (au_core >= 0.5))
        cut_x = float(gx[int(np.percentile(ox, 72))])
        cut_y = float(gy[int(np.percentile(oy, 72))])
        cut_z = float(gz[int(np.percentile(oz, 12))])
    else:
        cut_x = float(np.median(gx[ix_v]))
        cut_y = float(np.median(gy[iy_v]))
        cut_z = float(np.percentile(gz[iz_v], 28))

    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    cut_pocket = (XX <= cut_x) & (YY <= cut_y) & (ZZ >= cut_z)
    cut_mask = valid_core & (~cut_pocket)

    rgb_table = np.array([to_rgb(c) for c in class_colors], dtype=np.float32)

    fig = go.Figure()
    groups: Dict[str, List[int]] = {
        "cut_lith": [],
        "full_lith": [],
        "cut_au": [],
        "ore_shells": [],
        "shear": [],
        "unconf": [],
        "drillholes": [],
    }

    # 1. Cutaway Lithology Solid Block (Default ON)
    q_cut, _, _, v_cut = extract_exposed_voxel_quads(cut_mask, gx, gy, gz, vol_core)
    fig.add_trace(
        quads_to_plotly_mesh(
            q_cut,
            rgb_table[v_cut.astype(int)],
            name="3D Cutaway Lithology Block",
            opacity=1.0,
            visible=True,
        )
    )
    groups["cut_lith"].append(len(fig.data) - 1)

    # 2. Full Solid Lithology Block (Mode 2)
    q_full, _, _, v_full = extract_exposed_voxel_quads(valid_core, gx, gy, gz, vol_core)
    fig.add_trace(
        quads_to_plotly_mesh(
            q_full,
            rgb_table[v_full.astype(int)],
            name="Full 3D Lithology Block",
            opacity=1.0,
            visible=False,
        )
    )
    groups["full_lith"].append(len(fig.data) - 1)

    # 3. Cutaway 3D Gold Grade Block (Mode 3 — distinct <2.0 vs >=2.0 ppm colormap)
    if au_core is not None:
        _, _, _, au_vals = extract_exposed_voxel_quads(cut_mask, gx, gy, gz, au_core)
        log_au = np.log10(np.clip(au_vals, 0.01, 3.0))
        norm_au = Normalize(vmin=np.log10(0.01), vmax=np.log10(3.0))
        au_rgb = _make_au_2ppm_cmap()(norm_au(log_au))[:, :3]
        fig.add_trace(
            quads_to_plotly_mesh(
                q_cut,
                au_rgb,
                name="3D Cutaway Au Grade Block",
                opacity=1.0,
                visible=False,
            )
        )
        groups["cut_au"].append(len(fig.data) - 1)

    # 4. Sculpted 3D Orebody Shells (Marching Cubes)
    for cutoff, col, verts, faces in ore_meshes:
        op = 0.25 if cutoff == 0.3 else (0.62 if cutoff == 0.5 else (0.85 if cutoff == 1.0 else 0.98))
        fig.add_trace(
            go.Mesh3d(
                x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                color=col,
                opacity=op,
                flatshading=False,
                lighting=dict(ambient=0.45, diffuse=0.88, roughness=0.30, specular=0.40),
                lightposition=dict(x=1200, y=-1500, z=2500),
                name=f"Orebody Au >= {cutoff:.1f} g/t",
                visible=(cutoff >= 0.5),
                showlegend=True,
            )
        )
        groups["ore_shells"].append(len(fig.data) - 1)

    # 5. Shear / Vein Zone
    if shear_mesh is not None:
        sv, sf = shear_mesh
        fig.add_trace(
            go.Mesh3d(
                x=sv[:, 0], y=sv[:, 1], z=sv[:, 2],
                i=sf[:, 0], j=sf[:, 1], k=sf[:, 2],
                color="#38bdf8",
                opacity=0.38,
                flatshading=False,
                lighting=dict(ambient=0.5, diffuse=0.8, roughness=0.4),
                name="Quartz / Q-Carb Veins & Structural Envelope",
                visible=False,
                showlegend=True,
            )
        )
        groups["shear"].append(len(fig.data) - 1)

    # 6. Unconformity surface
    XX2, YY2 = np.meshgrid(gx, gy, indexing="ij")
    fig.add_trace(
        go.Surface(
            x=XX2, y=YY2, z=unconf_z,
            colorscale=[[0, "#94a3b8"], [1, "#e2e8f0"]],
            showscale=False, opacity=0.35,
            name="Cover-Basement Unconformity",
            visible=False, showlegend=True,
        )
    )
    groups["unconf"].append(len(fig.data) - 1)

    # 7. Drillholes
    bh_x, bh_y, bh_z = [], [], []
    for _, grp in comp_df.groupby("Hole_ID"):
        gs = grp.sort_values("Depth_m")
        bh_x.extend(gs["X"].tolist() + [None])
        bh_y.extend(gs["Y"].tolist() + [None])
        bh_z.extend(gs["Z"].tolist() + [None])
    fig.add_trace(
        go.Scatter3d(
            x=bh_x, y=bh_y, z=bh_z,
            mode="lines",
            line=dict(color="#e2e8f0", width=2.2),
            name="Drillhole Trajectories",
            hoverinfo="skip",
            visible=True,
        )
    )
    groups["drillholes"].append(len(fig.data) - 1)

    if au_core is not None:
        pot_pts = comp_df[(comp_df["Au_mean_ppm"] >= 1.0) & (comp_df["Au_mean_ppm"] < 2.0)]
        if len(pot_pts) > 0:
            vcol_p = pot_pts["Vein_data"] if "Vein_data" in pot_pts.columns else ["N/A"] * len(pot_pts)
            fig.add_trace(
                go.Scatter3d(
                    x=pot_pts["X"], y=pot_pts["Y"], z=pot_pts["Z"],
                    mode="markers",
                    marker=dict(size=4.2, color="#38bdf8", opacity=0.92),
                    text=[f"{h} | {a:.2f} g/t (Potential) | {r} | Vein: {vd}" for h, a, r, vd in zip(pot_pts["Hole_ID"], pot_pts["Au_mean_ppm"], pot_pts["Rock type"], vcol_p)],
                    hoverinfo="text",
                    name=f"Drillhole Potential (1.0-2.0 g/t, n={len(pot_pts)})",
                    visible=True,
                )
            )
            groups["drillholes"].append(len(fig.data) - 1)

        pros_pts = comp_df[comp_df["Au_mean_ppm"] >= 2.0]
        if len(pros_pts) > 0:
            vcol_h = pros_pts["Vein_data"] if "Vein_data" in pros_pts.columns else ["N/A"] * len(pros_pts)
            fig.add_trace(
                go.Scatter3d(
                    x=pros_pts["X"], y=pros_pts["Y"], z=pros_pts["Z"],
                    mode="markers",
                    marker=dict(size=6.2, color="#ff1e56", line=dict(color="#fde047", width=1.0), opacity=1.0),
                    text=[f"{h} | {a:.2f} g/t (PROSPECT >=2.0) | {r} | Vein: {vd}" for h, a, r, vd in zip(pros_pts["Hole_ID"], pros_pts["Au_mean_ppm"], pros_pts["Rock type"], vcol_h)],
                    hoverinfo="text",
                    name=f"Drillhole Prospect (>=2.0 g/t, n={len(pros_pts)})",
                    visible=True,
                )
            )
            groups["drillholes"].append(len(fig.data) - 1)

    # Legend swatches for rock classes
    for cname, col in zip(class_names, class_colors):
        fig.add_trace(
            go.Scatter3d(
                x=[None], y=[None], z=[None],
                mode="markers",
                marker=dict(size=7, color=col),
                name=f"Rock: {cname}",
                visible=True,
            )
        )
        groups["drillholes"].append(len(fig.data) - 1)

    n_tr = len(fig.data)

    def _vis(cut_lith=False, full_lith=False, cut_au=False, ore=False, shear=False, unconf=False):
        v = [False] * n_tr
        for i in groups["drillholes"]:
            v[i] = True
        if cut_lith:
            for i in groups["cut_lith"]:
                v[i] = True
        if full_lith:
            for i in groups["full_lith"]:
                v[i] = True
        if cut_au:
            for i in groups["cut_au"]:
                v[i] = True
        if ore:
            for idx_o, i in enumerate(groups["ore_shells"]):
                # Skip 0.3 shell inside cutaway so 0.5/1.0/2.0 stay crisp; show all in X-Ray mode
                v[i] = True if (not cut_lith or idx_o > 0 or len(groups["ore_shells"]) <= 3) else False
        if shear:
            for i in groups["shear"]:
                v[i] = True
        if unconf:
            for i in groups["unconf"]:
                v[i] = True
        return v

    view_buttons = [
        dict(label="1. Cutaway Block + Orebody", method="update", args=[{"visible": _vis(cut_lith=True, ore=True)}]),
        dict(label="2. Full 3D Lithology Block", method="update", args=[{"visible": _vis(full_lith=True)}]),
    ]
    if au_core is not None:
        view_buttons.append(
            dict(label="3. 3D Gold Grade Block Cutaway", method="update", args=[{"visible": _vis(cut_au=True)}])
        )
    if ore_meshes:
        view_buttons.append(
            dict(label="4. X-Ray Orebody + Quartz/Q-Carb Veins + Drillholes", method="update", args=[{"visible": _vis(ore=True, shear=True)}])
        )
    view_buttons.append(
        dict(label="5. Cutaway + Unconformity", method="update", args=[{"visible": _vis(cut_lith=True, unconf=True)}])
    )

    cam_buttons = [
        dict(label="Cam: SW Isometric", method="relayout", args=[{"scene.camera": dict(eye=dict(x=-1.55, y=-1.55, z=0.95))}]),
        dict(label="Cam: SE Isometric", method="relayout", args=[{"scene.camera": dict(eye=dict(x=1.55, y=-1.55, z=0.95))}]),
        dict(label="Cam: Top Plan", method="relayout", args=[{"scene.camera": dict(eye=dict(x=0.0, y=-0.01, z=2.3))}]),
    ]

    x_span = float(gx[ix_v.max()] - gx[ix_v.min()])
    y_span = float(gy[iy_v.max()] - gy[iy_v.min()])
    z_span = float(gz[iz_v.max()] - gz[iz_v.min()])
    use_data_aspect = (z_span / max(x_span, y_span, 1.0)) >= 0.35

    scene_dict = dict(
        xaxis_title="Easting (m)",
        yaxis_title="Northing (m)",
        zaxis_title="Elevation Z (m)",
        aspectmode="data" if use_data_aspect else "manual",
        camera=dict(eye=dict(x=-1.55, y=-1.55, z=0.95)),
        bgcolor="#0b1120",
    )
    if not use_data_aspect:
        scene_dict["aspectratio"] = dict(x=1.2, y=1.2 * (y_span / max(x_span, 1.0)), z=0.55)

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"<b>{title_prefix} — 3D Studio Block & Orebody Viewer</b>",
            x=0.5, y=0.98, xanchor="center", yanchor="top", yref="container",
            font=dict(size=15, color="#f8fafc"),
        ),
        updatemenus=[
            dict(
                type="dropdown", direction="down", showactive=True, active=0,
                x=0.01, y=1.045, xanchor="left", yanchor="top",
                bgcolor="#e2e8f0", bordercolor="#94a3b8", font=dict(color="#0f172a", size=11),
                buttons=view_buttons,
            ),
            dict(
                type="dropdown", direction="down", showactive=True, active=0,
                x=0.38, y=1.045, xanchor="left", yanchor="top",
                bgcolor="#bae6fd", bordercolor="#7dd3fc", font=dict(color="#0f172a", size=11),
                buttons=cam_buttons,
            ),
        ],
        scene=scene_dict,
        paper_bgcolor="#0b1120",
        legend=dict(x=0.78, y=0.95, bgcolor="rgba(15, 23, 42, 0.85)", font=dict(size=10), itemsizing="constant"),
        margin=dict(l=10, r=10, t=120, b=10),
        height=850,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    # Full embedded plotly.js so the HTML renders reliably offline and in local file previews
    fig.write_html(str(out_html), include_plotlyjs=True)
    print(f"Saved interactive 3D studio HTML to {out_html}")


def main():
    parser = argparse.ArgumentParser(description="Studio-grade 3D geological block and orebody renderer")
    parser.add_argument("--npz", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model" / "voxel_model_3d_v3.npz"))
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model" / "orebody_geometry"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    z_data = np.load(args.npz, allow_pickle=True)
    gx, gy, gz = z_data["gx"], z_data["gy"], z_data["gz"]
    vol_core = z_data["masked_vol"].astype(np.int16)
    au_core = z_data["au_grade_vol"].astype(np.float32) if "au_grade_vol" in z_data else None
    hi_gx = z_data["hi_gx"] if "hi_gx" in z_data else gx
    hi_gy = z_data["hi_gy"] if "hi_gy" in z_data else gy
    hi_gz = z_data["hi_gz"] if "hi_gz" in z_data else gz
    hi_vol = z_data["hi_vol"].astype(np.int16) if "hi_vol" in z_data else vol_core
    hi_au = z_data["hi_au_vol"].astype(np.float32) if "hi_au_vol" in z_data else au_core
    unconf_z = z_data["unconf_z"]
    class_names = [str(c) for c in z_data["class_names"]]

    is_fimiston = au_core is not None
    data_cfg = cfg.get("data", {})
    if is_fimiston:
        df_raw, area_label = load_fimiston_data(
            args.data_dir,
            filename=data_cfg.get("excel_filename"),
            sheet_name=data_cfg.get("sheet_name", "MasterSheet"),
            group_lithologies=data_cfg.get("group_lithologies", True),
            remove_shear_from_lithology=data_cfg.get("remove_shear_from_lithology", False),
            separate_felsic_volcano_sed=data_cfg.get("separate_felsic_volcano_sed", False),
        )
        comp_df = desurvey_fimiston_and_composite(df_raw, step_m=float(data_cfg.get("composite_step_m", 2.0)))
        color_map = {**FIMISTON_COLOR_MAP, **cfg.get("colors", {})}
        title_prefix = "Fimiston Gold Deposit"
    else:
        df_raw, area_label = load_and_clean(
            args.data_dir,
            filename=data_cfg.get("excel_filename", "Mastersheet_Paterson_geology_azimuth_filled.xlsx"),
            sheet_name=data_cfg.get("sheet_name", "Common_Only"),
            study_mode=cfg.get("study_mode", "MT_SEARS"),
        )
        comp_df = desurvey_and_composite(df_raw, step_m=float(data_cfg.get("composite_step_m", 5.0)))
        comp_df = comp_df[
            (comp_df["X"] >= gx[0]) & (comp_df["X"] <= gx[-1])
            & (comp_df["Y"] >= gy[0]) & (comp_df["Y"] <= gy[-1])
            & (comp_df["Z"] >= gz[0]) & (comp_df["Z"] <= gz[-1])
        ].copy()
        color_map = cfg.get("colors")
        title_prefix = area_label

    class_colors, _, _ = make_colormap(class_names, color_map=color_map)

    # Extract smooth Marching-Cubes orebody & shear meshes on hi-res grid
    ore_meshes: List[Tuple[float, str, np.ndarray, np.ndarray]] = []
    shear_mesh: Optional[Tuple[np.ndarray, np.ndarray]] = None

    dx = float(abs(hi_gx[1] - hi_gx[0]))
    dy = float(abs(hi_gy[1] - hi_gy[0]))
    dz = float(abs(hi_gz[1] - hi_gz[0]))

    if hi_au is not None:
        valid_hi = (hi_vol >= 0) & np.isfinite(hi_au)
        den = gaussian_filter(valid_hi.astype(np.float32), sigma=0.55)
        num = gaussian_filter(np.where(valid_hi, hi_au, 0.0).astype(np.float32), sigma=0.55)
        au_sm = np.where(valid_hi & (den > 1e-4), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
        pad_au = np.pad(au_sm, pad_width=1, mode="constant", constant_values=0.0)

        for cutoff, col in [(0.3, "#38bdf8"), (0.5, "#06b6d4"), (1.0, "#f59e0b"), (2.0, "#ff1e56")]:
            if float(au_sm.max()) >= cutoff:
                try:
                    v, f, _, _ = marching_cubes(pad_au, level=cutoff, spacing=(dx, dy, dz))
                    v[:, 0] += hi_gx[0] - dx
                    v[:, 1] += hi_gy[0] - dy
                    v[:, 2] += hi_gz[0] - dz
                    ore_meshes.append((cutoff, col, v, f))
                except Exception:
                    pass

        if "hi_vein_type" in z_data:
            hi_vt = z_data["hi_vein_type"].astype(np.int16)
            qm = valid_hi & np.isin(hi_vt, [1, 3])
            if int(qm.sum()) >= 5:
                q_field = gaussian_filter(qm.astype(np.float32), sigma=0.6)
                if float(q_field.max()) >= 0.30:
                    pad_q = np.pad(q_field, pad_width=1, mode="constant", constant_values=0.0)
                    try:
                        iso_q = 0.45 if float(q_field.max()) >= 0.50 else float(q_field.max()) * 0.65
                        sv, sf, _, _ = marching_cubes(pad_q, level=iso_q, spacing=(dx, dy, dz))
                        sv[:, 0] += hi_gx[0] - dx
                        sv[:, 1] += hi_gy[0] - dy
                        sv[:, 2] += hi_gz[0] - dz
                        shear_mesh = (sv, sf)
                    except Exception:
                        pass
        elif "Shear / Vein Zone" in class_names:
            s_idx = class_names.index("Shear / Vein Zone")
            sm = valid_hi & (hi_vol == s_idx)
            if int(sm.sum()) >= 15:
                s_field = gaussian_filter(sm.astype(np.float32), sigma=0.6)
                pad_s = np.pad(s_field, pad_width=1, mode="constant", constant_values=0.0)
                try:
                    sv, sf, _, _ = marching_cubes(pad_s, level=0.45, spacing=(dx, dy, dz))
                    sv[:, 0] += hi_gx[0] - dx
                    sv[:, 1] += hi_gy[0] - dy
                    sv[:, 2] += hi_gz[0] - dz
                    shear_mesh = (sv, sf)
                except Exception:
                    pass

    out_dir = Path(args.output_dir)
    render_static_studio_png(
        gx, gy, gz, vol_core, au_core,
        hi_gx, hi_gy, hi_gz, hi_vol, hi_au,
        unconf_z, comp_df, class_names, class_colors,
        ore_meshes, shear_mesh,
        out_dir / "3d_model_studio_render.png",
        title_prefix,
    )
    render_interactive_studio_html(
        gx, gy, gz, vol_core, au_core,
        unconf_z, comp_df, class_names, class_colors,
        ore_meshes, shear_mesh,
        out_dir / "interactive_3d_block_studio.html",
        title_prefix,
    )


if __name__ == "__main__":
    main()
