"""
3-D Neural Gold Grade Estimator (GeoGradeResAttnNet).

Reuses the Random Fourier Feature + 2-layer Multi-Head Cross-Attention +
IDW-weighted residual pooling architecture of ``GeoResAttnCapsNetPlus`` to
predict continuous gold grades ``log10(Au_ppm + eps)`` and ore-zone probability
``P(Au >= cutoff)`` with MC-Dropout epistemic uncertainty.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .capsnet import PreNormResMLP, RandomFourierEncoding


AU_LOG_EPS = 0.005


def au_to_log10(au_ppm: np.ndarray, eps: float = AU_LOG_EPS) -> np.ndarray:
    """Transform Au (ppm) to log10(Au + eps)."""
    return np.log10(np.maximum(au_ppm, 0.0) + eps).astype(np.float32)


def log10_to_au(log_au: np.ndarray, eps: float = AU_LOG_EPS, max_au: Optional[float] = None) -> np.ndarray:
    """Back-transform log10(Au + eps) to non-negative Au (ppm)."""
    au = np.maximum(0.0, np.power(10.0, log_au) - eps)
    if max_au is not None:
        au = np.minimum(au, max_au)
    return au.astype(np.float32)


def build_grade_knn_context(
    query_xyz_norm: np.ndarray,
    ref_xyz_norm: np.ndarray,
    ref_y_lith: np.ndarray,
    ref_au_ppm: np.ndarray,
    k: int,
    num_lith_classes: int,
    aniso_z: float,
    query_holes: Optional[np.ndarray] = None,
    ref_holes: Optional[np.ndarray] = None,
    exclude_same_hole: bool = False,
    ore_cutoff_ppm: float = 0.5,
    ref_alt: Optional[np.ndarray] = None,
    ref_vein_type: Optional[np.ndarray] = None,
    ref_shear: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build k-NN spatial + lithological + assay-grade (and optional alteration,
    vein-type, and shear-intensity) context tokens for grade estimation.

    Base token columns (``ref_alt=None``):
      0..2 : rel_x, rel_y, rel_z
      3    : d_xy
      4    : d_aniso
      5    : w_idw_norm
      6..6+C-1 : neighbor lithology one-hot
      6+C      : neighbor log10(Au + eps)
      6+C+1    : neighbor indicator (Au >= ore_cutoff_ppm)

    Optional extra geological columns (when ``ref_alt`` / ``ref_vein_type`` / ``ref_shear`` given):
      + 5 : neighbor Alteration one-hot
      + 4 : neighbor Vein_type one-hot (0=No Vein, 1=Quartz, 2=Carbonate, 3=Q-Carb)
      + 1 : neighbor Shear_intensity / 3.0

    Returns
    -------
    tokens : (N, k, D)
    idw_log_au : (N,)  IDW baseline estimate in log10(Au + eps) space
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

    nbr_xyz = ref_xyz_norm[sel_idxs]
    rel_xyz = nbr_xyz - query_xyz_norm[:, None, :]
    d_xy = np.sqrt(rel_xyz[..., 0] ** 2 + rel_xyz[..., 1] ** 2)[..., None]
    d_aniso = sel_dists[..., None]
    w_idw = 1.0 / (d_aniso + 1e-3) ** 2
    w_idw_norm = w_idw / np.maximum(w_idw.sum(axis=1, keepdims=True), 1e-12)

    nbr_lith = np.eye(num_lith_classes, dtype=np.float32)[ref_y_lith[sel_idxs]]
    ref_log = au_to_log10(ref_au_ppm)
    nbr_log = ref_log[sel_idxs][..., None]
    nbr_ore = (ref_au_ppm[sel_idxs] >= ore_cutoff_ppm).astype(np.float32)[..., None]

    parts = [
        rel_xyz.astype(np.float32),
        d_xy.astype(np.float32),
        d_aniso.astype(np.float32),
        w_idw_norm.astype(np.float32),
        nbr_lith,
        nbr_log,
        nbr_ore,
    ]
    if ref_alt is not None:
        parts.append(np.eye(5, dtype=np.float32)[np.clip(ref_alt[sel_idxs], 0, 4)])
    if ref_vein_type is not None:
        parts.append(np.eye(4, dtype=np.float32)[np.clip(ref_vein_type[sel_idxs], 0, 3)])
    if ref_shear is not None:
        parts.append((ref_shear[sel_idxs].astype(np.float32) / 3.0)[..., None])

    tokens = np.concatenate(parts, axis=-1)
    idw_log_au = (w_idw_norm[..., 0] * nbr_log[..., 0]).sum(axis=1).astype(np.float32)
    return tokens, idw_log_au


class GradeDataset(Dataset):
    """Dataset for 4-D coordinates, grade k-NN tokens, IDW baseline, and log-Au targets."""

    def __init__(
        self,
        coords: np.ndarray,
        tokens: np.ndarray,
        idw_log: np.ndarray,
        log_au: np.ndarray,
        ore_flag: np.ndarray,
    ):
        self.coords = torch.tensor(coords, dtype=torch.float32)
        self.tokens = torch.tensor(tokens, dtype=torch.float32)
        self.idw_log = torch.tensor(idw_log, dtype=torch.float32)
        self.log_au = torch.tensor(log_au, dtype=torch.float32)
        self.ore_flag = torch.tensor(ore_flag, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.log_au)

    def __getitem__(self, idx):
        return (
            self.coords[idx],
            self.tokens[idx],
            self.idw_log[idx],
            self.log_au[idx],
            self.ore_flag[idx],
        )


class GeoGradeResAttnNet(nn.Module):
    """
    Depth-aware 3-D grade estimator predicting residual log10(Au_ppm + eps)
    over anisotropic IDW baseline plus mineralized probability P(Au >= cutoff).
    """

    def __init__(
        self,
        coord_dim: int,
        token_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        rff_dim: int = 64,
        rff_scale: float = 2.0,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.coord_enc = RandomFourierEncoding(coord_dim, num_freqs=rff_dim, scale=rff_scale)
        rff_out = coord_dim + 2 * rff_dim

        self.query_proj = nn.Sequential(
            nn.Linear(rff_out, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.cross_attn_1 = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_1 = nn.LayerNorm(d_model)
        self.ffn_1 = PreNormResMLP(d_model, dropout=dropout)

        self.cross_attn_2 = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_2 = nn.LayerNorm(d_model)
        self.ffn_2 = PreNormResMLP(d_model, dropout=dropout)

        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            PreNormResMLP(d_model, dropout=dropout),
        )
        self.grade_head = nn.Linear(d_model, 1)
        self.ore_head = nn.Linear(d_model, 1)

    def forward(
        self, coords: torch.Tensor, tokens: torch.Tensor, idw_log: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.query_proj(self.coord_enc(coords)).unsqueeze(1)
        kv = self.token_proj(tokens)

        a1, _ = self.cross_attn_1(q, kv, kv, need_weights=False)
        q = self.ffn_1(self.norm_1(q + a1))

        a2, _ = self.cross_attn_2(q, kv, kv, need_weights=False)
        q = self.ffn_2(self.norm_2(q + a2))

        pooled_kv = (kv * tokens[..., 5:6]).sum(dim=1)
        fused = self.fusion(
            torch.cat([q.squeeze(1), pooled_kv, idw_log.unsqueeze(-1)], dim=-1)
        )
        pred_log_au = idw_log + self.grade_head(fused).squeeze(-1)
        ore_logit = self.ore_head(fused).squeeze(-1)
        return pred_log_au, ore_logit


def train_grade_model(
    tr_coords: np.ndarray,
    tr_tokens: np.ndarray,
    tr_idw_log: np.ndarray,
    tr_au: np.ndarray,
    va_coords: np.ndarray,
    va_tokens: np.ndarray,
    va_idw_log: np.ndarray,
    va_au: np.ndarray,
    epochs: int,
    cfg: dict,
    device: torch.device,
    ore_cutoff_ppm: float = 0.5,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, GeoGradeResAttnNet]:
    """Train GeoGradeResAttnNet and return (va_pred_au, va_ore_prob, model)."""
    tr_log = au_to_log10(tr_au)
    va_log = au_to_log10(va_au)
    tr_ore = (tr_au >= ore_cutoff_ppm).astype(np.float32)
    va_ore = (va_au >= ore_cutoff_ppm).astype(np.float32)

    batch_size = cfg.get("batch_size", 128)
    dl_tr = DataLoader(
        GradeDataset(tr_coords, tr_tokens, tr_idw_log, tr_log, tr_ore),
        batch_size=batch_size,
        shuffle=True,
    )
    dl_va = DataLoader(
        GradeDataset(va_coords, va_tokens, va_idw_log, va_log, va_ore),
        batch_size=256,
        shuffle=False,
    )

    model = GeoGradeResAttnNet(
        coord_dim=tr_coords.shape[1],
        token_dim=tr_tokens.shape[-1],
        d_model=cfg.get("d_model", 128),
        n_heads=cfg.get("n_heads", 4),
        rff_dim=cfg.get("rff_dim", 64),
        rff_scale=cfg.get("rff_scale", 2.0),
        dropout=cfg.get("dropout", 0.15),
    ).to(device)

    pos_rate = max(float(tr_ore.mean()), 0.02)
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    lr = float(cfg.get("lr", 1.5e-3))
    wd = float(cfg.get("weight_decay", 1e-4))
    grad_clip = float(cfg.get("grad_clip", 2.0))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_score, best_state = float("inf"), None
    pot_thresh = float(np.log10(1.0 + AU_LOG_EPS))
    for ep in range(epochs):
        model.train()
        for bc, bt, bidw, blog, bore in dl_tr:
            bc, bt, bidw = bc.to(device), bt.to(device), bidw.to(device)
            blog, bore = blog.to(device), bore.to(device)
            p_log, p_ore = model(bc, bt, bidw)
            is_pot = (blog >= pot_thresh).float()
            sample_w = 1.0 + 3.5 * bore + 1.5 * is_pot
            huber = F.smooth_l1_loss(p_log, blog, beta=0.35, reduction="none")
            loss = (huber * sample_w).mean() + 0.45 * bce_fn(p_ore, bore)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
        sched.step()

        model.eval()
        va_preds, va_ores_ep = [], []
        with torch.no_grad():
            for bc, bt, bidw, _, _ in dl_va:
                p_log, p_ore = model(bc.to(device), bt.to(device), bidw.to(device))
                va_preds.append(p_log.cpu().numpy())
                va_ores_ep.append(torch.sigmoid(p_ore).cpu().numpy())
        va_p_log = np.concatenate(va_preds)
        va_p_ore = np.concatenate(va_ores_ep)
        val_rmse = float(np.sqrt(mean_squared_error(va_log, va_p_log)))
        val_auc = float(roc_auc_score(va_ore, va_p_ore)) if len(np.unique(va_ore)) > 1 else 0.5
        joint_score = val_rmse - 0.15 * val_auc
        if joint_score < best_score:
            best_score = joint_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose and (ep + 1) % 10 == 0:
            print(f"  Grade Epoch {ep+1}/{epochs} — val_log_RMSE={val_rmse:.4f}  val_AUC={val_auc:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    va_logs, va_ores = [], []
    with torch.no_grad():
        for bc, bt, bidw, _, _ in dl_va:
            p_log, p_ore = model(bc.to(device), bt.to(device), bidw.to(device))
            va_logs.append(p_log.cpu().numpy())
            va_ores.append(torch.sigmoid(p_ore).cpu().numpy())
    va_log_pred = np.concatenate(va_logs)
    va_ore_prob = np.concatenate(va_ores)
    return log10_to_au(va_log_pred), va_ore_prob, model


def finetune_grade_on_all(
    model: GeoGradeResAttnNet,
    coords_4d: np.ndarray,
    tokens: np.ndarray,
    idw_log: np.ndarray,
    au_ppm: np.ndarray,
    cfg: dict,
    device: torch.device,
    epochs: int = 8,
    ore_cutoff_ppm: float = 0.5,
) -> GeoGradeResAttnNet:
    """Brief low-LR fine-tuning of grade model on 100% of borehole composites."""
    log_au = au_to_log10(au_ppm)
    ore_flag = (au_ppm >= ore_cutoff_ppm).astype(np.float32)
    dl = DataLoader(
        GradeDataset(coords_4d, tokens, idw_log, log_au, ore_flag),
        batch_size=cfg.get("batch_size", 128),
        shuffle=True,
    )
    pos_rate = max(float(ore_flag.mean()), 0.02)
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 1.5e-3)) * 0.2,
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    grad_clip = float(cfg.get("grad_clip", 2.0))

    pot_thresh = float(np.log10(1.0 + AU_LOG_EPS))
    model.train()
    for _ in range(epochs):
        for bc, bt, bidw, blog, bore in dl:
            bc, bt, bidw = bc.to(device), bt.to(device), bidw.to(device)
            blog, bore = blog.to(device), bore.to(device)
            p_log, p_ore = model(bc, bt, bidw)
            is_pot = (blog >= pot_thresh).float()
            sample_w = 1.0 + 3.5 * bore + 1.5 * is_pot
            huber = F.smooth_l1_loss(p_log, blog, beta=0.35, reduction="none")
            loss = (huber * sample_w).mean() + 0.45 * bce_fn(p_ore, bore)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
    model.eval()
    return model


def predict_grade_volume(
    model: GeoGradeResAttnNet,
    grid_4d: np.ndarray,
    tokens: np.ndarray,
    idw_log: np.ndarray,
    device: torch.device,
    mc_passes: int = 12,
    batch_size: int = 2048,
    max_au_cap: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predict 3-D Au grade (ppm), MC-Dropout log-grade std, and P(Au >= cutoff).
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    n = len(grid_4d)
    pass_logs = np.zeros((mc_passes, n), dtype=np.float32)
    ore_accum = np.zeros(n, dtype=np.float64)

    with torch.no_grad():
        for p_idx in range(mc_passes):
            logs_list, ores_list = [], []
            for s in range(0, n, batch_size):
                bc = torch.tensor(grid_4d[s:s+batch_size], dtype=torch.float32, device=device)
                bt = torch.tensor(tokens[s:s+batch_size], dtype=torch.float32, device=device)
                bidw = torch.tensor(idw_log[s:s+batch_size], dtype=torch.float32, device=device)
                p_log, p_ore = model(bc, bt, bidw)
                logs_list.append(p_log.cpu().numpy())
                ores_list.append(torch.sigmoid(p_ore).cpu().numpy())
            pass_logs[p_idx] = np.concatenate(logs_list)
            ore_accum += np.concatenate(ores_list)

    mean_log = pass_logs.mean(axis=0)
    std_log = pass_logs.std(axis=0)
    mean_au = log10_to_au(mean_log, max_au=max_au_cap)
    mean_ore_prob = (ore_accum / mc_passes).astype(np.float32)
    return mean_au, std_log.astype(np.float32), mean_ore_prob


def evaluate_grade_predictions(
    y_true_au: np.ndarray,
    y_pred_au: np.ndarray,
    ore_prob: np.ndarray,
    ore_cutoff_ppm: float = 0.5,
) -> Dict[str, float]:
    """Compute log-grade and linear-grade regression & ore-classification metrics."""
    t_log = au_to_log10(y_true_au)
    p_log = au_to_log10(y_pred_au)
    t_ore = (y_true_au >= ore_cutoff_ppm).astype(int)
    try:
        auc = float(roc_auc_score(t_ore, ore_prob)) if len(np.unique(t_ore)) > 1 else float("nan")
    except Exception:
        auc = float("nan")
    return {
        "log10_rmse": float(np.sqrt(mean_squared_error(t_log, p_log))),
        "log10_mae": float(mean_absolute_error(t_log, p_log)),
        "log10_r2": float(r2_score(t_log, p_log)),
        "ppm_mae": float(mean_absolute_error(y_true_au, y_pred_au)),
        "ppm_rmse": float(np.sqrt(mean_squared_error(y_true_au, y_pred_au))),
        "ore_roc_auc": auc,
        "true_mean_au_ppm": float(np.mean(y_true_au)),
        "pred_mean_au_ppm": float(np.mean(y_pred_au)),
    }
