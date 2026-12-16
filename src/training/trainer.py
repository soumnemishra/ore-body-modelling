"""
Training loops and cross-validation.

Provides generic training for GeoResAttnCapsNet+ on both Stage 1
(Cover vs. Basement unconformity) and Stage 2 (lithology) tasks,
with cosine-annealing LR and early stopping on best balanced score.
"""

import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
)

from ..models.capsnet import GeoResAttnCapsNetPlus, FocalMarginHybridLoss


# ══════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════

class GeoDataset(Dataset):
    """Simple tensor dataset for coordinates, kNN tokens, and labels."""

    def __init__(self, coords: np.ndarray, tokens: np.ndarray, labels: np.ndarray):
        self.coords = torch.tensor(coords, dtype=torch.float32)
        self.tokens = torch.tensor(tokens, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return self.coords[idx], self.tokens[idx], self.labels[idx]


# ══════════════════════════════════════════════════════════════════════════
# Class Weights
# ══════════════════════════════════════════════════════════════════════════

def compute_class_weights(
    y_train: np.ndarray,
    num_classes: int,
    device: torch.device,
    power: float = 0.5,
) -> torch.Tensor:
    """Inverse-power class weighting for imbalanced geological data."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    w = np.where(counts > 0, 1.0 / np.power(np.maximum(counts, 1.0), power), 0.0)
    w = w / np.maximum(w.mean(), 1e-8)
    return torch.tensor(w, dtype=torch.float32, device=device)


def _make_train_loader(
    coords: np.ndarray,
    tokens: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    batch_size: int,
    balanced_sampler: bool = False,
    sampler_power: float = 0.6,
) -> DataLoader:
    ds = GeoDataset(coords, tokens, labels)
    if not balanced_sampler:
        return DataLoader(ds, batch_size=batch_size, shuffle=True)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    inv = np.where(counts > 0, 1.0 / np.power(np.maximum(counts, 1.0), sampler_power), 0.0)
    samp_w = inv[labels]
    sampler = WeightedRandomSampler(
        torch.DoubleTensor(samp_w), num_samples=len(labels), replacement=True
    )
    return DataLoader(ds, batch_size=batch_size, sampler=sampler)


# ══════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════

def train_model(
    tr_coords: np.ndarray,
    tr_tokens: np.ndarray,
    tr_y: np.ndarray,
    va_coords: np.ndarray,
    va_tokens: np.ndarray,
    va_y: np.ndarray,
    num_classes: int,
    epochs: int,
    cfg: dict,
    device: torch.device,
    verbose: bool = True,
) -> Tuple[np.ndarray, GeoResAttnCapsNetPlus]:
    """
    Train a GeoResAttnCapsNet+ model and return best validation
    probabilities + trained model.

    Parameters
    ----------
    tr_*, va_* : ndarray
        Training / validation coordinates, kNN tokens, and labels.
    num_classes : int
        Number of output classes.
    epochs : int
        Maximum training epochs.
    cfg : dict
        Model hyperparameters (from config["model"]).
    device : torch.device
    verbose : bool

    Returns
    -------
    va_probs : (N_val, num_classes) best-epoch validation probabilities.
    model : trained GeoResAttnCapsNetPlus.
    """
    batch_size = cfg.get("batch_size", 128)
    balanced_sampler = bool(cfg.get("balanced_sampler", False))
    sampler_power = float(cfg.get("sampler_power", 0.6))
    cw_power = float(cfg.get("class_weight_power", 0.25 if balanced_sampler else 0.5))
    f1_w = float(cfg.get("macro_f1_weight", 0.5))

    dl_tr = _make_train_loader(
        tr_coords, tr_tokens, tr_y, num_classes, batch_size,
        balanced_sampler=balanced_sampler, sampler_power=sampler_power,
    )
    dl_va = DataLoader(
        GeoDataset(va_coords, va_tokens, va_y),
        batch_size=256,
        shuffle=False,
    )

    model = GeoResAttnCapsNetPlus(
        coord_dim=tr_coords.shape[1],
        token_dim=tr_tokens.shape[-1],
        num_classes=num_classes,
        d_model=cfg.get("d_model", 128),
        n_heads=cfg.get("n_heads", 4),
        rff_dim=cfg.get("rff_dim", 64),
        rff_scale=cfg.get("rff_scale", 2.0),
        caps_dim=cfg.get("caps_dim", 16),
        routing_iters=cfg.get("routing_iters", 3),
        dropout=cfg.get("dropout", 0.15),
    ).to(device)

    cw = compute_class_weights(tr_y, num_classes, device, power=cw_power)
    criterion = FocalMarginHybridLoss(class_weights=cw).to(device)
    lr = float(cfg.get("lr", 1.5e-3))
    wd = float(cfg.get("weight_decay", 1e-4))
    grad_clip = float(cfg.get("grad_clip", 2.0))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        for bc, bt, by in dl_tr:
            bc, bt, by = bc.to(device), bt.to(device), by.to(device)
            loss = criterion(model(bc, bt), by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
        sched.step()

        # Validate
        model.eval()
        va_probs = []
        with torch.no_grad():
            for bc, bt, _ in dl_va:
                va_probs.append(
                    model.predict_probs(bc.to(device), bt.to(device)).cpu().numpy()
                )
        va_p = np.vstack(va_probs)
        preds = va_p.argmax(axis=1)
        score = (1.0 - f1_w) * accuracy_score(va_y, preds) + f1_w * f1_score(
            va_y, preds, average="macro", zero_division=0
        )
        if score > best_score:
            best_score = score
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if verbose and (ep + 1) % 10 == 0:
            print(f"  Epoch {ep+1}/{epochs} — score={score:.4f}  best={best_score:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    va_probs = []
    with torch.no_grad():
        for bc, bt, _ in dl_va:
            va_probs.append(
                model.predict_probs(bc.to(device), bt.to(device)).cpu().numpy()
            )
    return np.vstack(va_probs), model


# ══════════════════════════════════════════════════════════════════════════
# Fine-tuning
# ══════════════════════════════════════════════════════════════════════════

def finetune_on_all(
    model: GeoResAttnCapsNetPlus,
    coords_4d: np.ndarray,
    tokens: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    cfg: dict,
    device: torch.device,
    epochs: int = 8,
) -> GeoResAttnCapsNetPlus:
    """Brief low-LR fine-tuning on 100% of borehole data."""
    batch_size = cfg.get("batch_size", 128)
    lr = float(cfg.get("lr", 1.5e-3)) * 0.2
    wd = float(cfg.get("weight_decay", 1e-4))
    grad_clip = float(cfg.get("grad_clip", 2.0))
    balanced_sampler = bool(cfg.get("balanced_sampler", False))
    sampler_power = float(cfg.get("sampler_power", 0.6))
    cw_power = float(cfg.get("class_weight_power", 0.25 if balanced_sampler else 0.5))

    dl = _make_train_loader(
        coords_4d, tokens, y, num_classes, batch_size,
        balanced_sampler=balanced_sampler, sampler_power=sampler_power,
    )
    crit = FocalMarginHybridLoss(
        class_weights=compute_class_weights(y, num_classes, device, power=cw_power)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    model.train()
    for _ in range(epochs):
        for bc, bt, by in dl:
            bc, bt, by = bc.to(device), bt.to(device), by.to(device)
            loss = crit(model(bc, bt), by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════
# Evaluation Metrics
# ══════════════════════════════════════════════════════════════════════════

def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
) -> Dict[str, float]:
    """Return a dict of standard geological classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }


def print_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
) -> str:
    """Return a formatted sklearn classification report string."""
    return classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )
