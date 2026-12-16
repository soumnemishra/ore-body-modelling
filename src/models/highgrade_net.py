"""
Dedicated 2.0 g/t (2 ppm) High-Grade Orebody Classifier (GeoHighGradeNet).

Addresses cutoff-specific delineation (Au >= 2.0 ppm, ~1.9% positive class)
using 4-D coordinates, Random Fourier Features, 2-layer Multi-Head Spatial
Cross-Attention over anisotropic 3-D k-NN tokens (encoding neighbor lithology,
alteration zone, log-Au, 0.5 ppm halo, and 2.0 ppm high-grade indicators),
and focal class-weighted BCE loss.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from .capsnet import PreNormResMLP, RandomFourierEncoding
from .grade_net import au_to_log10


ALTERATION_CLASSES: List[str] = [
    "Pyrite zone",
    "Carbonate zone",
    "Chlorite zone",
    "Actinolite zone",
    "Unaltered",
]


def encode_alteration(alt_series) -> np.ndarray:
    """Map Fimiston Alteration strings to integer indices (0..4)."""
    idx_map = {name.lower(): i for i, name in enumerate(ALTERATION_CLASSES)}
    out = np.full(len(alt_series), len(ALTERATION_CLASSES) - 1, dtype=np.int64)
    for i, val in enumerate(alt_series):
        key = str(val).strip().lower()
        if key in idx_map:
            out[i] = idx_map[key]
    return out


def build_highgrade_knn_context(
    query_xyz_norm: np.ndarray,
    ref_xyz_norm: np.ndarray,
    ref_y_lith: np.ndarray,
    ref_y_alt: np.ndarray,
    ref_au_ppm: np.ndarray,
    k: int,
    num_lith_classes: int,
    aniso_z: float,
    query_holes: Optional[np.ndarray] = None,
    ref_holes: Optional[np.ndarray] = None,
    exclude_same_hole: bool = False,
    target_cutoff_ppm: float = 2.0,
    halo_cutoff_ppm: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build k-NN context tokens tailored for high-grade (>= 2.0 ppm) orebody classification.

    Token columns:
      0..2            : rel_x, rel_y, rel_z
      3               : d_xy
      4               : d_aniso
      5               : w_idw_norm
      6..6+L-1        : neighbor lithology one-hot
      6+L..6+L+A-1    : neighbor alteration one-hot
      6+L+A           : neighbor log10(Au + 0.005)
      6+L+A+1         : neighbor halo indicator (Au >= 0.5 ppm)
      6+L+A+2         : neighbor high-grade indicator (Au >= 2.0 ppm)

    Returns
    -------
    tokens : (N, k, 6 + L + A + 3)
    idw_p_target : (N,)  Anisotropic IDW probability of Au >= target_cutoff_ppm
    idw_p_halo : (N,)    Anisotropic IDW probability of Au >= halo_cutoff_ppm
    """
    n_alt = len(ALTERATION_CLASSES)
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
    nbr_alt = np.eye(n_alt, dtype=np.float32)[ref_y_alt[sel_idxs]]
    ref_log = au_to_log10(ref_au_ppm)
    nbr_log = ref_log[sel_idxs][..., None]
    nbr_halo = (ref_au_ppm[sel_idxs] >= halo_cutoff_ppm).astype(np.float32)[..., None]
    nbr_target = (ref_au_ppm[sel_idxs] >= target_cutoff_ppm).astype(np.float32)[..., None]

    tokens = np.concatenate(
        [
            rel_xyz.astype(np.float32),
            d_xy.astype(np.float32),
            d_aniso.astype(np.float32),
            w_idw_norm.astype(np.float32),
            nbr_lith,
            nbr_alt,
            nbr_log,
            nbr_halo,
            nbr_target,
        ],
        axis=-1,
    )
    idw_p_target = (w_idw_norm[..., 0] * nbr_target[..., 0]).sum(axis=1).astype(np.float32)
    idw_p_halo = (w_idw_norm[..., 0] * nbr_halo[..., 0]).sum(axis=1).astype(np.float32)
    return tokens, idw_p_target, idw_p_halo


class HighGradeDataset(Dataset):
    def __init__(
        self,
        coords: np.ndarray,
        tokens: np.ndarray,
        idw_p: np.ndarray,
        y_bin: np.ndarray,
    ):
        self.coords = torch.tensor(coords, dtype=torch.float32)
        self.tokens = torch.tensor(tokens, dtype=torch.float32)
        self.idw_p = torch.tensor(idw_p, dtype=torch.float32)
        self.y_bin = torch.tensor(y_bin, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y_bin)

    def __getitem__(self, idx):
        return self.coords[idx], self.tokens[idx], self.idw_p[idx], self.y_bin[idx]


class GeoHighGradeNet(nn.Module):
    """
    Binary 3-D high-grade orebody classifier predicting P(Au >= 2.0 ppm)
    directly via RFF coordinates + 2-layer cross-attention + IDW prior skip.
    """

    def __init__(
        self,
        coord_dim: int,
        token_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        rff_dim: int = 64,
        rff_scale: float = 2.0,
        dropout: float = 0.20,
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

        self.cross_attn_1 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_1 = nn.LayerNorm(d_model)
        self.ffn_1 = PreNormResMLP(d_model, dropout=dropout)

        self.cross_attn_2 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_2 = nn.LayerNorm(d_model)
        self.ffn_2 = PreNormResMLP(d_model, dropout=dropout)

        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            PreNormResMLP(d_model, dropout=dropout),
        )
        self.cls_head = nn.Linear(d_model, 1)

    def forward(
        self, coords: torch.Tensor, tokens: torch.Tensor, idw_p: torch.Tensor
    ) -> torch.Tensor:
        q = self.query_proj(self.coord_enc(coords)).unsqueeze(1)
        kv = self.token_proj(tokens)

        a1, _ = self.cross_attn_1(q, kv, kv, need_weights=False)
        q = self.ffn_1(self.norm_1(q + a1))

        a2, _ = self.cross_attn_2(q, kv, kv, need_weights=False)
        q = self.ffn_2(self.norm_2(q + a2))

        pooled_kv = (kv * tokens[..., 5:6]).sum(dim=1)
        fused = self.fusion(torch.cat([q.squeeze(1), pooled_kv, idw_p.unsqueeze(-1)], dim=-1))
        return self.cls_head(fused).squeeze(-1)


def _focal_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Class-weighted binary focal loss for extreme class imbalance (~2% positives)."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = targets * pos_weight + (1.0 - targets) * 1.0
    loss = alpha_t * ((1.0 - p_t) ** gamma) * bce
    return loss.mean()


def train_highgrade_classifier(
    tr_coords: np.ndarray,
    tr_tokens: np.ndarray,
    tr_idw_p: np.ndarray,
    tr_y: np.ndarray,
    va_coords: np.ndarray,
    va_tokens: np.ndarray,
    va_idw_p: np.ndarray,
    va_y: np.ndarray,
    epochs: int,
    cfg: dict,
    device: torch.device,
    verbose: bool = False,
) -> Tuple[np.ndarray, GeoHighGradeNet]:
    """Train GeoHighGradeNet selecting the best checkpoint by validation PR-AUC (or loss)."""
    dl_tr = DataLoader(
        HighGradeDataset(tr_coords, tr_tokens, tr_idw_p, tr_y),
        batch_size=int(cfg.get("batch_size", 128)),
        shuffle=True,
    )
    dl_va = DataLoader(
        HighGradeDataset(va_coords, va_tokens, va_idw_p, va_y),
        batch_size=256,
        shuffle=False,
    )

    model = GeoHighGradeNet(
        coord_dim=tr_coords.shape[1],
        token_dim=tr_tokens.shape[-1],
        d_model=int(cfg.get("d_model", 128)),
        n_heads=int(cfg.get("n_heads", 4)),
        rff_dim=int(cfg.get("rff_dim", 64)),
        rff_scale=float(cfg.get("rff_scale", 2.0)),
        dropout=float(cfg.get("dropout", 0.20)),
    ).to(device)

    pos_rate = max(float(tr_y.mean()), 0.005)
    # Dampened inverse prevalence weight avoids extreme gradient spikes on ~2% positives
    pos_weight = float(np.clip(np.sqrt((1.0 - pos_rate) / pos_rate), 2.0, 15.0))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 1.2e-3)),
        weight_decay=float(cfg.get("weight_decay", 2.0e-4)),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    grad_clip = float(cfg.get("grad_clip", 2.0))

    best_score, best_state = -1.0, None
    has_va_pos = int(va_y.sum()) > 0
    for ep in range(epochs):
        model.train()
        for bc, bt, bidw, by in dl_tr:
            bc, bt, bidw, by = bc.to(device), bt.to(device), bidw.to(device), by.to(device)
            logits = model(bc, bt, bidw)
            loss = _focal_bce_loss(logits, by, pos_weight=pos_weight, gamma=2.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
        sched.step()

        model.eval()
        va_probs = []
        with torch.no_grad():
            for bc, bt, bidw, _ in dl_va:
                p = torch.sigmoid(model(bc.to(device), bt.to(device), bidw.to(device)))
                va_probs.append(p.cpu().numpy())
        vp = np.concatenate(va_probs)
        if has_va_pos:
            score = float(average_precision_score(va_y, vp))
        else:
            score = -float(brier_score_loss(va_y, vp))
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose and (ep + 1) % 10 == 0:
            print(f"  2ppm Epoch {ep+1}/{epochs} — val_score={score:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    va_probs = []
    with torch.no_grad():
        for bc, bt, bidw, _ in dl_va:
            va_probs.append(torch.sigmoid(model(bc.to(device), bt.to(device), bidw.to(device))).cpu().numpy())
    return np.concatenate(va_probs).astype(np.float32), model


def finetune_highgrade_on_all(
    model: GeoHighGradeNet,
    coords: np.ndarray,
    tokens: np.ndarray,
    idw_p: np.ndarray,
    y_bin: np.ndarray,
    cfg: dict,
    device: torch.device,
    epochs: int = 8,
) -> GeoHighGradeNet:
    """Brief low-LR fine-tuning on 100% of composites for final 3-D volume inference."""
    dl = DataLoader(
        HighGradeDataset(coords, tokens, idw_p, y_bin),
        batch_size=int(cfg.get("batch_size", 128)),
        shuffle=True,
    )
    pos_rate = max(float(y_bin.mean()), 0.005)
    pos_weight = float(np.clip(np.sqrt((1.0 - pos_rate) / pos_rate), 2.0, 15.0))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 1.2e-3)) * 0.2,
        weight_decay=float(cfg.get("weight_decay", 2.0e-4)),
    )
    grad_clip = float(cfg.get("grad_clip", 2.0))
    model.train()
    for _ in range(epochs):
        for bc, bt, bidw, by in dl:
            bc, bt, bidw, by = bc.to(device), bt.to(device), bidw.to(device), by.to(device)
            loss = _focal_bce_loss(model(bc, bt, bidw), by, pos_weight=pos_weight, gamma=2.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
    model.eval()
    return model


def predict_highgrade_mc(
    model: GeoHighGradeNet,
    coords: np.ndarray,
    tokens: np.ndarray,
    idw_p: np.ndarray,
    device: torch.device,
    mc_passes: int = 10,
    batch_size: int = 8192,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run MC-Dropout inference returning (mean_prob, std_prob)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    n = len(coords)
    passes = np.zeros((mc_passes, n), dtype=np.float32)
    with torch.no_grad():
        for p_idx in range(mc_passes):
            out_list = []
            for s in range(0, n, batch_size):
                bc = torch.tensor(coords[s:s+batch_size], dtype=torch.float32, device=device)
                bt = torch.tensor(tokens[s:s+batch_size], dtype=torch.float32, device=device)
                bidw = torch.tensor(idw_p[s:s+batch_size], dtype=torch.float32, device=device)
                out_list.append(torch.sigmoid(model(bc, bt, bidw)).cpu().numpy())
            passes[p_idx] = np.concatenate(out_list)
    return passes.mean(axis=0).astype(np.float32), passes.std(axis=0).astype(np.float32)


def find_optimal_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Pick probability threshold maximizing F1 on an internal validation split."""
    if int(y_true.sum()) == 0:
        return 0.5
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.10, 0.85, 31):
        f1 = float(f1_score(y_true, (probs >= th).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    return best_th


def evaluate_highgrade_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute imbalanced rare-event metrics + top-5%/10% capture rate."""
    has_both = len(np.unique(y_true)) > 1
    roc = float(roc_auc_score(y_true, probs)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, probs)) if int(y_true.sum()) > 0 else float("nan")
    brier = float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0)))

    preds = (probs >= threshold).astype(int)
    f1 = float(f1_score(y_true, preds, zero_division=0))
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, preds)) if has_both else float("nan")

    # Capture rate in top 10% highest-probability composites (targeting efficiency)
    n_top10 = max(1, int(np.ceil(0.10 * len(probs))))
    top10_idx = np.argsort(probs)[::-1][:n_top10]
    capture_top10 = (
        float(y_true[top10_idx].sum() / max(int(y_true.sum()), 1) * 100.0)
        if int(y_true.sum()) > 0
        else float("nan")
    )
    lift_top10 = (
        float((y_true[top10_idx].mean()) / max(float(y_true.mean()), 1e-9))
        if int(y_true.sum()) > 0
        else float("nan")
    )

    return {
        "ROC_AUC": round(roc, 4),
        "PR_AUC": round(pr_auc, 4),
        "Brier": round(brier, 4),
        "F1": round(f1, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "Bal_Acc_Pct": round(bal_acc * 100.0, 2) if np.isfinite(bal_acc) else float("nan"),
        "Top10_Capture_Pct": round(capture_top10, 2),
        "Top10_Lift": round(lift_top10, 2),
    }
