"""
3-D interactive HTML visualisations using Plotly.

Generates:
  1. Smooth Marching-Cubes stratigraphic layer shells
  2. 3-D Cover–Basement unconformity surface
  3. Real colour-coded borehole traces
  4. 3-D fence diagram publication figure (matplotlib)
"""

from pathlib import Path
from typing import List

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    from skimage.measure import marching_cubes
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def _add_core_borehole_traces(
    fig: "go.Figure",
    comp_df,
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    class_names: List[str],
    class_colors: List[str],
) -> None:
    """Add core-box-clipped borehole traces and color-coded lithology intervals."""
    in_core = (
        (comp_df["X"] >= hi_gx[0]) & (comp_df["X"] <= hi_gx[-1])
        & (comp_df["Y"] >= hi_gy[0]) & (comp_df["Y"] <= hi_gy[-1])
        & (comp_df["Z"] >= hi_gz[0]) & (comp_df["Z"] <= hi_gz[-1])
    )
    bh_df = comp_df[in_core]
    if len(bh_df) == 0:
        return

    # Subtle borehole trajectories
    bh_x, bh_y, bh_z = [], [], []
    for _, grp in bh_df.groupby("Hole_ID"):
        g_s = grp.sort_values("Depth_m")
        bh_x.extend(g_s["X"].tolist() + [None])
        bh_y.extend(g_s["Y"].tolist() + [None])
        bh_z.extend(g_s["Z"].tolist() + [None])

    fig.add_trace(go.Scatter3d(
        x=bh_x, y=bh_y, z=bh_z,
        mode="lines", name="Borehole Traces",
        line=dict(color="rgba(30,30,30,0.45)", width=1.6),
        hoverinfo="skip",
    ))

    # Color-coded lithology composites along boreholes
    point_colors = [class_colors[int(y_idx)] for y_idx in bh_df["y"].values]
    hover_text = [
        f"Hole: {hid}<br>Rock: {rt}<br>Strat: {st}<br>Depth: {dm:.1f} m"
        for hid, rt, st, dm in zip(
            bh_df["Hole_ID"], bh_df["Target_Label"],
            bh_df["SIMPLE_STRAT"], bh_df["Depth_m"],
        )
    ]
    fig.add_trace(go.Scatter3d(
        x=bh_df["X"], y=bh_df["Y"], z=bh_df["Z"],
        mode="markers", name="Logged Borehole Lithology",
        marker=dict(size=2.6, color=point_colors, opacity=0.95),
        text=hover_text, hoverinfo="text",
    ))


def build_interactive_3d_layers(
    hi_prob: np.ndarray,
    hi_valid: np.ndarray,
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    unconf_z: np.ndarray,
    comp_df,
    class_names: List[str],
    class_colors: List[str],
    area_label: str,
    output_dir: str | Path,
    gx_mesh: np.ndarray = None,
    gy_mesh: np.ndarray = None,
) -> None:
    """
    Build interactive HTML 3D stratigraphic layer viewer using
    Marching Cubes on the upsampled probability volume.
    """
    if not HAS_PLOTLY or not HAS_SKIMAGE:
        print("Plotly or scikit-image not available; skipping 3D HTML export.")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig_layers = go.Figure()
    dx_h = hi_gx[1] - hi_gx[0]
    dy_h = hi_gy[1] - hi_gy[0]
    dz_h = hi_gz[1] - hi_gz[0]

    for idx, cname in enumerate(class_names):
        vol_c = np.where(hi_valid, hi_prob[..., idx], 0.0)
        # Light boundary smoothing avoids jagged staircase walls along the 850m support boundary
        vol_c = gaussian_filter(vol_c, sigma=(0.6, 0.6, 0.4))
        max_p = float(vol_c.max())
        if max_p < 0.18:
            continue
        iso_level = 0.40 if max_p >= 0.45 else max_p * 0.65
        vol_pad = np.pad(vol_c, pad_width=1, mode="constant", constant_values=0.0)
        try:
            verts, faces, _, _ = marching_cubes(
                vol_pad, level=iso_level, spacing=(dx_h, dy_h, dz_h)
            )
            vx = verts[:, 0] + hi_gx[0] - dx_h
            vy = verts[:, 1] + hi_gy[0] - dy_h
            vz = verts[:, 2] + hi_gz[0] - dz_h

            cname_low = cname.lower()
            is_cover = any(
                k in cname_low
                for k in ("quaternary", "calcrete", "silcrete", "permian", "mesozoic", "cover")
            )
            fig_layers.add_trace(go.Mesh3d(
                x=vx, y=vy, z=vz,
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                name=f"Layer: {cname}",
                color=class_colors[idx],
                opacity=0.68 if is_cover else 0.88,
                flatshading=False,
                lighting=dict(ambient=0.55, diffuse=0.85, roughness=0.45, specular=0.25),
                showlegend=True,
            ))
        except Exception as e:
            print(f"Skipping shell for {cname}: {e}")

    # Cover–Basement unconformity surface
    if gx_mesh is not None and gy_mesh is not None:
        XX2, YY2 = np.meshgrid(gx_mesh, gy_mesh, indexing="ij")
        fig_layers.add_trace(go.Surface(
            x=XX2, y=YY2, z=unconf_z,
            colorscale="Greys", showscale=False, opacity=0.50,
            name="Cover–Basement Unconformity", showlegend=True,
        ))

    _add_core_borehole_traces(
        fig_layers, comp_df, hi_gx, hi_gy, hi_gz, class_names, class_colors,
    )

    fig_layers.update_layout(
        title=f"Smooth 3D Stratigraphic Layers (Click Legend to Peel Layers) — {area_label}",
        scene=dict(
            xaxis_title="Easting (m)",
            yaxis_title="Northing (m)",
            zaxis_title="Elevation Z (m)",
            aspectmode="manual",
            aspectratio=dict(x=1.2, y=1.2, z=0.32),
        ),
        legend=dict(itemsizing="constant"),
        height=780,
    )
    out_path = output_dir / "interactive_3d_smooth_layers_v3.html"
    fig_layers.write_html(str(out_path))
    print(f"Saved interactive 3D layers to {out_path}")


def build_interactive_3d_fence(
    hi_vol: np.ndarray,
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    unconf_z: np.ndarray,
    comp_df,
    collars_df,
    class_names: List[str],
    class_colors: List[str],
    area_label: str,
    output_dir: str | Path,
    focus_xy: tuple | None = None,
) -> None:
    """
    Build interactive HTML 3D intersecting fence diagram + Cover–Basement
    unconformity surface + color-coded borehole logs.
    """
    if not HAS_PLOTLY:
        return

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

    # Discrete colorscale mapping 0..num_classes-1 -> class_colors
    colorscale = []
    if num_classes == 1:
        colorscale = [[0.0, class_colors[0]], [1.0, class_colors[0]]]
    else:
        for i, col in enumerate(class_colors):
            lo = i / num_classes
            hi = (i + 1) / num_classes
            colorscale.append([lo, col])
            colorscale.append([hi, col])

    def _mask_nan(arr2d):
        return np.where(arr2d < 0, np.nan, arr2d.astype(float))

    fig = go.Figure()

    # E–W vertical section (Y = hi_gy[hi_iy])
    X_ew, Z_ew = np.meshgrid(hi_gx, hi_gz, indexing="ij")
    fig.add_trace(go.Surface(
        x=X_ew, y=np.full_like(X_ew, hi_gy[hi_iy]), z=Z_ew,
        surfacecolor=_mask_nan(hi_vol[:, hi_iy, :]),
        colorscale=colorscale, cmin=-0.5, cmax=num_classes - 0.5,
        showscale=False, opacity=0.95,
        name=f"E–W Section (Y={hi_gy[hi_iy]/1000:.2f} km)", showlegend=True,
    ))

    # N–S vertical section (X = hi_gx[hi_ix])
    Y_ns, Z_ns = np.meshgrid(hi_gy, hi_gz, indexing="ij")
    fig.add_trace(go.Surface(
        x=np.full_like(Y_ns, hi_gx[hi_ix]), y=Y_ns, z=Z_ns,
        surfacecolor=_mask_nan(hi_vol[hi_ix, :, :]),
        colorscale=colorscale, cmin=-0.5, cmax=num_classes - 0.5,
        showscale=False, opacity=0.95,
        name=f"N–S Section (X={hi_gx[hi_ix]/1000:.2f} km)", showlegend=True,
    ))

    # Horizontal plan section (Z = hi_gz[hi_iz])
    X_z, Y_z = np.meshgrid(hi_gx, hi_gy, indexing="ij")
    fig.add_trace(go.Surface(
        x=X_z, y=Y_z, z=np.full_like(X_z, hi_gz[hi_iz]),
        surfacecolor=_mask_nan(hi_vol[:, :, hi_iz]),
        colorscale=colorscale, cmin=-0.5, cmax=num_classes - 0.5,
        showscale=False, opacity=0.85,
        name=f"Plan Slice (Z={hi_gz[hi_iz]:.0f} m)", showlegend=True,
    ))

    # Unconformity surface
    XX2, YY2 = np.meshgrid(gx, gy, indexing="ij")
    fig.add_trace(go.Surface(
        x=XX2, y=YY2, z=unconf_z,
        colorscale="Greys", showscale=False, opacity=0.45,
        name="Cover–Basement Unconformity", showlegend=True,
    ))

    _add_core_borehole_traces(
        fig, comp_df, hi_gx, hi_gy, hi_gz, class_names, class_colors,
    )

    # Dummy legend entries for rock colors
    for i, cname in enumerate(class_names):
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None],
            mode="markers", marker=dict(size=7, color=class_colors[i]),
            name=f"Rock: {cname}", showlegend=True,
        ))

    fig.update_layout(
        title=f"3D Fence Diagram, Unconformity & Boreholes — {area_label}",
        scene=dict(
            xaxis_title="Easting (m)",
            yaxis_title="Northing (m)",
            zaxis_title="Elevation Z (m)",
            aspectmode="manual",
            aspectratio=dict(x=1.2, y=1.2, z=0.32),
        ),
        legend=dict(itemsizing="constant"),
        height=780,
    )
    out_path = output_dir / "interactive_3d_fence_and_unconformity_v3.html"
    fig.write_html(str(out_path))
    print(f"Saved interactive 3D fence viewer to {out_path}")


def plot_fence_and_unconformity(
    hi_vol: np.ndarray,
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    unconf_z: np.ndarray,
    class_names: List[str],
    class_colors: List[str],
    disc_cmap: ListedColormap,
    disc_norm: BoundaryNorm,
    collars_df,
    output_dir: str | Path,
) -> None:
    """
    Publication figure: 3D unconformity surface + solid fence diagram.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_names)

    gx_km = hi_gx / 1000.0
    gy_km = hi_gy / 1000.0
    med_x = float(collars_df["Easting"].median())
    med_y = float(collars_df["Northing"].median())
    hi_ix = int(np.argmin(np.abs(hi_gx - med_x)))
    hi_iy = int(np.argmin(np.abs(hi_gy - med_y)))
    hi_iz = int(len(hi_gz) * 0.65)

    XX2, YY2 = np.meshgrid(gx, gy, indexing="ij")

    fig = plt.figure(figsize=(18, 7.5))

    # Left: 3D unconformity
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(
        XX2/1000, YY2/1000, unconf_z,
        cmap="terrain", edgecolor="none", alpha=0.95, antialiased=True,
    )
    ax1.set_title("3D Cover–Basement Unconformity Surface", fontweight="bold", pad=12)
    ax1.set_xlabel("Easting (km)", labelpad=8)
    ax1.set_ylabel("Northing (km)", labelpad=8)
    ax1.set_zlabel("Unconformity Z (m)", labelpad=8)
    ax1.view_init(elev=28, azim=-48)
    try:
        ax1.set_box_aspect((1.2, 1.2, 0.55))
    except AttributeError:
        pass

    # Right: fence diagram
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    def rgba_with_alpha(arr2d):
        rgba = disc_cmap(disc_norm(np.maximum(arr2d, 0)))
        rgba[arr2d < 0, 3] = 0.0
        return rgba

    st = 2
    Y_s, Z_s = np.meshgrid(gy_km[::st], hi_gz[::st], indexing="ij")
    ax2.plot_surface(
        np.full_like(Y_s, gx_km[hi_ix]), Y_s, Z_s,
        facecolors=rgba_with_alpha(hi_vol[hi_ix, ::st, ::st]),
        rstride=1, cstride=1, shade=False,
    )

    X_s2, Z_s2 = np.meshgrid(gx_km[::st], hi_gz[::st], indexing="ij")
    ax2.plot_surface(
        X_s2, np.full_like(X_s2, gy_km[hi_iy]), Z_s2,
        facecolors=rgba_with_alpha(hi_vol[::st, hi_iy, ::st]),
        rstride=1, cstride=1, shade=False,
    )

    X_s3, Y_s3 = np.meshgrid(gx_km[::st], gy_km[::st], indexing="ij")
    ax2.plot_surface(
        X_s3, Y_s3, np.full_like(X_s3, hi_gz[hi_iz]),
        facecolors=rgba_with_alpha(hi_vol[::st, ::st, hi_iz]),
        rstride=1, cstride=1, shade=False,
    )

    ax2.set_title("Topography-Clipped & Distance-Masked 3D Fence Diagram", fontweight="bold", pad=12)
    ax2.set_xlabel("Easting (km)", labelpad=8)
    ax2.set_ylabel("Northing (km)", labelpad=8)
    ax2.set_zlabel("Elevation Z (m)", labelpad=8)
    ax2.view_init(elev=25, azim=-48)
    try:
        ax2.set_box_aspect((1.2, 1.2, 0.55))
    except AttributeError:
        pass

    handles = [
        Patch(facecolor=class_colors[i], edgecolor="black", label=class_names[i])
        for i in range(num_classes)
    ]
    fig.legend(
        handles=handles, loc="lower center",
        ncol=min(num_classes, 5), frameon=True, fontsize=10,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(
        output_dir / "02_v3_unconformity_and_solid_fence.png",
        dpi=250, bbox_inches="tight",
    )
    plt.close()
    print(f"Saved fence/unconformity figure to {output_dir}")
