"""
Spatial feature engineering: 4-D coordinate encoding and anisotropic k-NN
context builder.

Implements Rule 3 (Stochastic boundary modeling): Spatial anisotropy —
vertical separations are weighted more heavily than horizontal ones
(``ANISO_Z_SCALE``), enforcing layered continuity.
"""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold
from typing import List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════
# 4-D Normalised Coordinates
# ══════════════════════════════════════════════════════════════════════════

class CoordinateEncoder:
    """
    Normalise raw ``(X, Y, Z)`` coordinates and ``Depth_Below_Surf``
    into a 4-D geological query vector::

        q = [x_norm, y_norm, z_norm, d_surf_norm]

    Directly tells the network whether a voxel is shallow (cover) or
    deep (basement), eliminating vertical striping artefacts.
    """

    def __init__(self, coords_xyz: np.ndarray, depth_surf: np.ndarray):
        self.coord_mean = coords_xyz.mean(axis=0)
        self.horiz_std = max(
            coords_xyz[:, 0].std(),
            coords_xyz[:, 1].std(),
            1.0,
        )
        self.depth_scale = max(np.percentile(depth_surf, 95), 50.0)

    def encode(
        self, xyz: np.ndarray, depth_surf: np.ndarray
    ) -> np.ndarray:
        """Return float32 array of shape ``(N, 4)``."""
        xyz_n = (xyz - self.coord_mean) / self.horiz_std
        d_n = (depth_surf / self.depth_scale)[:, None]
        return np.concatenate([xyz_n, d_n], axis=1).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════
# Anisotropic k-NN Context Builder
# ══════════════════════════════════════════════════════════════════════════

def build_knn_context(
    query_xyz_norm: np.ndarray,
    ref_xyz_norm: np.ndarray,
    ref_y: np.ndarray,
    k: int,
    num_classes: int,
    aniso_z: float,
    query_holes: Optional[np.ndarray] = None,
    ref_holes: Optional[np.ndarray] = None,
    exclude_same_hole: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build spatial context tokens for each query point from its ``k``
    nearest neighbours in the reference set, using anisotropic distance.

    Parameters
    ----------
    query_xyz_norm, ref_xyz_norm : (N, 3) and (M, 3)
        Normalised 3-D coordinates.
    ref_y : (M,)
        Integer class labels of the reference points.
    k : int
        Number of neighbours.
    num_classes : int
        Total lithology classes.
    aniso_z : float
        Vertical weighting factor.
    query_holes, ref_holes : (N,), (M,) optional
        Hole IDs — when ``exclude_same_hole=True``, neighbours from
        the same borehole as the query point are excluded.

    Returns
    -------
    tokens : (N, k, D)
        Per-neighbour feature tokens.
    tab_feats : (N, F)
        Aggregated tabular features (IDW probs, entropy, distances).
    idw_probs : (N, num_classes)
        Inverse-distance-weighted class probabilities.
    """
    scale = np.array([1.0, 1.0, aniso_z], dtype=np.float64)
    tree = cKDTree(ref_xyz_norm * scale)
    k_fetch = min(len(ref_xyz_norm), k * 4 if exclude_same_hole else k)
    dists_all, idxs_all = tree.query(query_xyz_norm * scale, k=k_fetch)
    if k_fetch == 1:
        dists_all, idxs_all = dists_all[:, None], idxs_all[:, None]

    n_q = len(query_xyz_norm)
    sel_idxs = np.zeros((n_q, k), dtype=np.int64)
    sel_dists = np.zeros((n_q, k), dtype=np.float32)

    if exclude_same_hole and query_holes is not None and ref_holes is not None:
        for i in range(n_q):
            mask = ref_holes[idxs_all[i]] != query_holes[i]
            vi, vd = idxs_all[i][mask], dists_all[i][mask]
            if len(vi) >= k:
                sel_idxs[i], sel_dists[i] = vi[:k], vd[:k]
            elif len(vi) > 0:
                pad_n = k - len(vi)
                sel_idxs[i] = np.concatenate([vi, np.repeat(vi[-1], pad_n)])
                sel_dists[i] = np.concatenate([vd, np.repeat(vd[-1], pad_n)])
            else:
                sel_idxs[i] = idxs_all[i][:k]
                sel_dists[i] = dists_all[i][:k]
    else:
        sel_idxs = idxs_all[:, :k]
        sel_dists = dists_all[:, :k].astype(np.float32)

    # Relative vectors, distances, IDW weights, one-hot labels
    nbr_xyz = ref_xyz_norm[sel_idxs]
    rel_xyz = nbr_xyz - query_xyz_norm[:, None, :]
    d_xy = np.sqrt(rel_xyz[..., 0] ** 2 + rel_xyz[..., 1] ** 2)[..., None]
    d_aniso = sel_dists[..., None]
    w_idw = 1.0 / (d_aniso + 1e-3) ** 2
    w_idw_norm = w_idw / np.maximum(w_idw.sum(axis=1, keepdims=True), 1e-12)

    nbr_y = ref_y[sel_idxs]
    onehot_y = np.eye(num_classes, dtype=np.float32)[nbr_y]

    tokens = np.concatenate(
        [
            rel_xyz.astype(np.float32),
            d_xy.astype(np.float32),
            d_aniso.astype(np.float32),
            w_idw_norm.astype(np.float32),
            onehot_y,
        ],
        axis=-1,
    )

    idw_probs = (w_idw_norm * onehot_y).sum(axis=1)
    entropy = -(idw_probs * np.log(np.clip(idw_probs, 1e-8, 1.0))).sum(
        axis=1, keepdims=True
    )

    tab_feats = np.concatenate(
        [
            query_xyz_norm.astype(np.float32),
            idw_probs.astype(np.float32),
            sel_dists[:, :1],
            sel_dists.mean(axis=1, keepdims=True),
            entropy.astype(np.float32),
        ],
        axis=1,
    )
    return tokens, tab_feats, idw_probs


# ══════════════════════════════════════════════════════════════════════════
# Fold Splits
# ══════════════════════════════════════════════════════════════════════════

def make_hole_grouped_folds(
    coords_4d: np.ndarray,
    y: np.ndarray,
    holes: np.ndarray,
    n_folds: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return a list of (train_idx, val_idx) arrays using GroupKFold."""
    gkf = GroupKFold(n_splits=n_folds)
    return list(gkf.split(coords_4d, y, groups=holes))
