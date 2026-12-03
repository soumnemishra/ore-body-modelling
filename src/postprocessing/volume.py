"""
3-D volume construction, MC-dropout uncertainty, smoothing, and masking.

Implements:
  Rule 2: 3D topology & spatial coherence (Gaussian smoothing + CC filter)
  Rule 4: Topographic boundary — no rock above ground surface
  Rule 5: Data-support envelope — mask beyond borehole corridor
  Rule 7: Uncertainty quantification via MC-dropout Shannon entropy
"""

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter, label as cc_label, zoom
from scipy.spatial import cKDTree

from ..data.loader import TopographySurface
from ..models.capsnet import GeoResAttnCapsNetPlus


# ══════════════════════════════════════════════════════════════════════════
# Grid Construction
# ══════════════════════════════════════════════════════════════════════════

def build_3d_grid(
    collars_df,
    cfg: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Define the core 3-D voxel grid from borehole collar statistics.

    Returns
    -------
    gx, gy, gz : 1-D arrays
        Grid coordinates along each axis.
    grid_xyz : (N_voxels, 3)
        Flattened 3-D grid points.
    grid_dims : tuple (nx, ny, nz)
    """
    grid_cfg = cfg.get("grid", {})
    q_lo = grid_cfg.get("core_quantile_low", 0.02)
    q_hi = grid_cfg.get("core_quantile_high", 0.98)
    depth_q = grid_cfg.get("depth_quantile_floor", 0.95)
    dims = tuple(grid_cfg.get("grid_dims", [80, 80, 50]))

    x_min = collars_df["Easting"].quantile(q_lo)
    x_max = collars_df["Easting"].quantile(q_hi)
    y_min = collars_df["Northing"].quantile(q_lo)
    y_max = collars_df["Northing"].quantile(q_hi)
    z_max = float(collars_df["RL"].max()) + 2.0
    depth_floor = float(collars_df["Max_Depth"].quantile(depth_q))
    z_min = float(collars_df["RL"].median()) - depth_floor

    nx, ny, nz = dims
    gx = np.linspace(x_min, x_max, nx)
    gy = np.linspace(y_min, y_max, ny)
    gz = np.linspace(z_min, z_max, nz)

    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_xyz = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])

    return gx, gy, gz, grid_xyz, dims


def compute_masks(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    topo_surface: TopographySurface,
    collar_xy: np.ndarray,
    max_support_dist: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute topography and distance-support masks.

    Returns
    -------
    topo_2d : (nx, ny)      Ground surface elevation.
    dist_xy_2d : (nx, ny)   Horizontal distance to nearest borehole.
    valid_mask_3d : (nx, ny, nz)  True where below ground + within support.
    """
    nx, ny, nz = len(gx), len(gy), len(gz)
    XX2, YY2 = np.meshgrid(gx, gy, indexing="ij")
    xy_2d = np.column_stack([XX2.ravel(), YY2.ravel()])

    topo_2d = topo_surface.predict(xy_2d).reshape(nx, ny)
    collar_tree = cKDTree(collar_xy)
    dist_xy_2d, _ = collar_tree.query(xy_2d, k=1)
    dist_xy_2d = dist_xy_2d.reshape(nx, ny)

    below_topo = gz[None, None, :] <= topo_2d[:, :, None]
    in_support = dist_xy_2d[:, :, None] <= max_support_dist
    valid_mask_3d = below_topo & in_support

    return topo_2d, dist_xy_2d, valid_mask_3d


# ══════════════════════════════════════════════════════════════════════════
# MC-Dropout Prediction
# ══════════════════════════════════════════════════════════════════════════

def _enable_mc_dropout(model: nn.Module):
    """Put model in eval but keep Dropout layers in train mode."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def predict_volume(
    model: GeoResAttnCapsNetPlus,
    grid_4d: np.ndarray,
    tokens: np.ndarray,
    device: torch.device,
    mc_passes: int = 16,
    batch_size: int = 2048,
    deterministic: bool = False,
) -> np.ndarray:
    """
    Run model on the full 3-D grid.

    Parameters
    ----------
    mc_passes : int
        Number of stochastic forward passes (MC-Dropout).
        Set ``deterministic=True`` for a single deterministic pass.

    Returns
    -------
    probs : (N_voxels, num_classes)
    """
    if deterministic:
        model.eval()
        probs_list = []
        with torch.no_grad():
            for s in range(0, len(grid_4d), batch_size):
                bc = torch.tensor(grid_4d[s:s+batch_size], dtype=torch.float32, device=device)
                bt = torch.tensor(tokens[s:s+batch_size], dtype=torch.float32, device=device)
                probs_list.append(model.predict_probs(bc, bt).cpu().numpy())
        return np.vstack(probs_list)
    else:
        _enable_mc_dropout(model)
        num_classes = model.caps_head.num_classes
        accum = np.zeros((len(grid_4d), num_classes), dtype=np.float64)
        with torch.no_grad():
            for _ in range(mc_passes):
                pass_p = []
                for s in range(0, len(grid_4d), batch_size):
                    bc = torch.tensor(grid_4d[s:s+batch_size], dtype=torch.float32, device=device)
                    bt = torch.tensor(tokens[s:s+batch_size], dtype=torch.float32, device=device)
                    pass_p.append(model.predict_probs(bc, bt).cpu().numpy())
                accum += np.vstack(pass_p)
        return (accum / mc_passes).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════
# Post-Processing (Rules 2, 4, 5)
# ══════════════════════════════════════════════════════════════════════════

def smooth_and_clean(
    prob_vol: np.ndarray,
    num_classes: int,
    sigma: tuple = (1.1, 1.1, 0.8),
    min_component_voxels: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply anisotropic 3-D Gaussian smoothing and connected-component
    cleanup.

    Returns
    -------
    smooth_prob : (nx, ny, nz, C)   Smoothed probability volume.
    clean_vol : (nx, ny, nz)        Cleaned argmax classification.
    """
    smooth_prob = np.stack(
        [gaussian_filter(prob_vol[..., c], sigma=sigma) for c in range(num_classes)],
        axis=-1,
    )
    clean_vol = smooth_prob.argmax(axis=-1).astype(np.int16)

    for c in range(num_classes):
        labeled, n_comp = cc_label(clean_vol == c)
        if n_comp > 0:
            sizes = np.bincount(labeled.ravel())
            small = np.where((sizes > 0) & (sizes < min_component_voxels))[0]
            small = small[small != 0]
            if len(small) > 0:
                mask = np.isin(labeled, small)
                alt = smooth_prob.copy()
                alt[..., c] = -1.0
                clean_vol[mask] = alt[mask].argmax(axis=-1)

    return smooth_prob, clean_vol


def apply_masks(
    clean_vol: np.ndarray,
    valid_mask_3d: np.ndarray,
    entropy_vol: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply topography + distance-support masks (-1 = masked)."""
    masked_vol = np.where(valid_mask_3d, clean_vol, -1)
    masked_entropy = np.where(valid_mask_3d, entropy_vol, np.nan)
    return masked_vol, masked_entropy


def compute_entropy(prob_vol: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute normalised Shannon entropy from probability volume."""
    return (
        -(prob_vol * np.log(np.clip(prob_vol, 1e-8, 1.0))).sum(axis=-1)
        / math.log(num_classes)
    )


def extract_unconformity_surface(
    smooth_base_prob: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    topo_2d: np.ndarray,
    dist_xy_2d: np.ndarray,
    max_support_dist: float,
) -> np.ndarray:
    """
    Extract the Cover–Basement unconformity surface Z(x,y) using sub-voxel
    linear interpolation where P(basement) crosses 0.5, followed by light
    NaN-aware lateral smoothing.

    Returns
    -------
    unconf_z : (nx, ny)  NaN where unsupported.
    """
    nx, ny = len(gx), len(gy)
    unconf_z = np.full((nx, ny), np.nan)
    for i in range(nx):
        for j in range(ny):
            if dist_xy_2d[i, j] > max_support_dist:
                continue
            col_p = smooth_base_prob[i, j, :]
            below_idx = np.where((gz <= topo_2d[i, j]) & (col_p >= 0.5))[0]
            if len(below_idx) > 0:
                k_top = below_idx[-1]
                if (
                    k_top + 1 < len(gz)
                    and gz[k_top + 1] <= topo_2d[i, j]
                    and col_p[k_top + 1] < 0.5
                ):
                    p0, p1 = col_p[k_top], col_p[k_top + 1]
                    t = (0.5 - p0) / min(p1 - p0, -1e-6)
                    t = float(np.clip(t, 0.0, 1.0))
                    unconf_z[i, j] = gz[k_top] + t * (gz[k_top + 1] - gz[k_top])
                else:
                    unconf_z[i, j] = gz[k_top]

    # NaN-aware Gaussian smoothing to remove remaining discrete z-step ripples
    valid = ~np.isnan(unconf_z)
    if valid.any():
        num = gaussian_filter(np.where(valid, unconf_z, 0.0), sigma=0.8)
        den = gaussian_filter(valid.astype(np.float64), sigma=0.8)
        unconf_z = np.where(valid & (den > 1e-3), num / np.maximum(den, 1e-6), np.nan)
    return unconf_z


def upsample_volume(
    smooth_prob: np.ndarray,
    smooth_base_prob: np.ndarray,
    topo_2d: np.ndarray,
    dist_xy_2d: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    factor: int,
    max_support_dist: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    2× cubic-spline upsampling for smooth, crisp geological horizons.

    Returns
    -------
    hi_prob, hi_base_p, hi_gx, hi_gy, hi_gz, hi_valid, hi_vol
    """
    if factor <= 1:
        nx, ny, nz = len(gx), len(gy), len(gz)
        valid = (gz[None, None, :] <= topo_2d[:, :, None]) & (
            dist_xy_2d[:, :, None] <= max_support_dist
        )
        return (
            smooth_prob,
            smooth_base_prob,
            gx, gy, gz,
            valid,
            np.where(valid, smooth_prob.argmax(axis=-1), -1).astype(np.int16),
        )

    nc = smooth_prob.shape[-1]
    hi_prob = np.stack(
        [zoom(smooth_prob[..., c], zoom=factor, order=3) for c in range(nc)],
        axis=-1,
    )
    hi_base_p = zoom(smooth_base_prob, zoom=factor, order=3)
    hi_gx = np.linspace(gx[0], gx[-1], hi_prob.shape[0])
    hi_gy = np.linspace(gy[0], gy[-1], hi_prob.shape[1])
    hi_gz = np.linspace(gz[0], gz[-1], hi_prob.shape[2])
    hi_topo = zoom(topo_2d, zoom=factor, order=1)
    hi_dist = zoom(dist_xy_2d, zoom=factor, order=1)
    hi_valid = (hi_gz[None, None, :] <= hi_topo[:, :, None]) & (
        hi_dist[:, :, None] <= max_support_dist
    )
    hi_vol = np.where(hi_valid, hi_prob.argmax(axis=-1), -1).astype(np.int16)

    return hi_prob, hi_base_p, hi_gx, hi_gy, hi_gz, hi_valid, hi_vol


def condition_boreholes(
    hi_vol: np.ndarray,
    comp_df,
    hi_gx: np.ndarray,
    hi_gy: np.ndarray,
    hi_gz: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    Exact hard-data borehole conditioning (Rule 6).

    Lock voxels intersected by real boreholes to their logged rock type.

    Returns
    -------
    hi_vol : conditioned volume.
    honor_before : % honor rate before conditioning.
    honor_after : % honor rate after conditioning.
    """
    x_min, x_max = gx[0], gx[-1]
    y_min, y_max = gy[0], gy[-1]
    z_min, z_max = gz[0], gz[-1]

    in_box = (
        (comp_df["X"] >= x_min) & (comp_df["X"] <= x_max)
        & (comp_df["Y"] >= y_min) & (comp_df["Y"] <= y_max)
        & (comp_df["Z"] >= z_min) & (comp_df["Z"] <= z_max)
    )
    bh_core = comp_df[in_box].copy()
    if len(bh_core) == 0:
        return hi_vol.copy(), 100.0, 100.0

    bh_ix = np.clip(
        np.round((bh_core["X"].values - hi_gx[0]) / (hi_gx[1] - hi_gx[0])).astype(int),
        0, len(hi_gx) - 1,
    )
    bh_iy = np.clip(
        np.round((bh_core["Y"].values - hi_gy[0]) / (hi_gy[1] - hi_gy[0])).astype(int),
        0, len(hi_gy) - 1,
    )
    bh_iz = np.clip(
        np.round((bh_core["Z"].values - hi_gz[0]) / (hi_gz[1] - hi_gz[0])).astype(int),
        0, len(hi_gz) - 1,
    )
    bh_true_y = bh_core["y"].values

    honor_before = float((hi_vol[bh_ix, bh_iy, bh_iz] == bh_true_y).mean() * 100.0)

    hi_vol_cond = hi_vol.copy()
    hi_vol_cond[bh_ix, bh_iy, bh_iz] = bh_true_y
    honor_after = float((hi_vol_cond[bh_ix, bh_iy, bh_iz] == bh_true_y).mean() * 100.0)

    return hi_vol_cond, honor_before, honor_after
