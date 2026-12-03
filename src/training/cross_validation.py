"""
5-Fold hole-grouped cross-validation pipeline.

Runs the full two-stage hierarchical training (Stage 1: Cover/Basement
unconformity, Stage 2: lithology with domain gating) for each fold,
collects out-of-fold predictions, and reports aggregate metrics.

Implements Rule 6: Hard-data conditioning & borehole validation.
"""

import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..data.features import build_knn_context, make_hole_grouped_folds
from ..models.gating import apply_hierarchical_gate
from .trainer import train_model, evaluate


def run_cross_validation(
    coords_4d: np.ndarray,
    coords_3d_norm: np.ndarray,
    y_all: np.ndarray,
    y_strat_all: np.ndarray,
    holes_all: np.ndarray,
    num_classes: int,
    cover_mask: np.ndarray,
    basement_mask: np.ndarray,
    cfg: dict,
    device,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Run 5-fold hole-grouped cross-validation.

    Returns
    -------
    oof_strat : (N, 2)
        Out-of-fold Cover/Basement probabilities.
    oof_lith_hier : (N, C)
        Out-of-fold hierarchically gated lithology probabilities.
    summary_df : DataFrame
        Per-fold metrics summary.
    """
    spatial_cfg = cfg.get("spatial", {})
    model_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    k = spatial_cfg.get("k_neighbors", 32)
    aniso_z = spatial_cfg.get("aniso_z_scale", 8.0)
    n_folds = cfg.get("training", {}).get("n_folds", 5)
    epochs_strat = cfg.get("training", {}).get("epochs_strat", 35)
    epochs_geo = cfg.get("training", {}).get("epochs_geo_model", 45)

    fold_splits = make_hole_grouped_folds(coords_4d, y_all, holes_all, n_folds)

    oof_strat = np.zeros((len(y_all), 2), dtype=np.float32)
    oof_lith_raw = np.zeros((len(y_all), num_classes), dtype=np.float32)
    oof_lith_hier = np.zeros((len(y_all), num_classes), dtype=np.float32)
    rows = []

    t0 = time.time()
    for fold_i, (tr_idx, va_idx) in enumerate(fold_splits):
        print(f"\n{'='*60}")
        print(f"Fold {fold_i+1}/{n_folds}")
        print(f"{'='*60}")

        # Stage 1: Cover vs Basement (exclude same hole during training to prevent leakage)
        print("  Stage 1: Training Cover/Basement unconformity model...")
        tr_holes = holes_all[tr_idx]
        tr_tok_s, _, _ = build_knn_context(
            coords_3d_norm[tr_idx], coords_3d_norm[tr_idx], y_strat_all[tr_idx],
            k, 2, aniso_z, tr_holes, tr_holes, exclude_same_hole=True,
        )
        va_tok_s, _, _ = build_knn_context(
            coords_3d_norm[va_idx], coords_3d_norm[tr_idx], y_strat_all[tr_idx],
            k, 2, aniso_z, exclude_same_hole=False,
        )
        s_probs, _ = train_model(
            coords_4d[tr_idx], tr_tok_s, y_strat_all[tr_idx],
            coords_4d[va_idx], va_tok_s, y_strat_all[va_idx],
            num_classes=2, epochs=epochs_strat,
            cfg=model_cfg, device=device, verbose=False,
        )
        oof_strat[va_idx] = s_probs

        # Stage 2: Lithology (exclude same hole during training to prevent leakage)
        print("  Stage 2: Training lithology model...")
        tr_tok_l, _, _ = build_knn_context(
            coords_3d_norm[tr_idx], coords_3d_norm[tr_idx], y_all[tr_idx],
            k, num_classes, aniso_z, tr_holes, tr_holes, exclude_same_hole=True,
        )
        va_tok_l, _, _ = build_knn_context(
            coords_3d_norm[va_idx], coords_3d_norm[tr_idx], y_all[tr_idx],
            k, num_classes, aniso_z, exclude_same_hole=False,
        )
        l_probs, _ = train_model(
            coords_4d[tr_idx], tr_tok_l, y_all[tr_idx],
            coords_4d[va_idx], va_tok_l, y_all[va_idx],
            num_classes=num_classes, epochs=epochs_geo,
            cfg=model_cfg, device=device, verbose=False,
        )
        oof_lith_raw[va_idx] = l_probs

        # Hierarchical gating
        gated = apply_hierarchical_gate(l_probs, s_probs, cover_mask, basement_mask)
        oof_lith_hier[va_idx] = gated

        # Metrics
        preds_hier = gated.argmax(axis=1)
        metrics = evaluate(y_all[va_idx], preds_hier, [])
        strat_acc = float((s_probs.argmax(1) == y_strat_all[va_idx]).mean() * 100)
        rows.append({
            "Fold": fold_i + 1,
            "Strat_Acc": f"{strat_acc:.2f}%",
            "Lith_Acc": f"{metrics['accuracy']*100:.2f}%",
            "Macro_F1": f"{metrics['macro_f1']:.4f}",
            "Kappa": f"{metrics['kappa']:.4f}",
        })
        print(f"  Fold {fold_i+1} → Strat Acc={strat_acc:.2f}%  "
              f"Lith Acc={metrics['accuracy']*100:.2f}%  "
              f"Macro-F1={metrics['macro_f1']:.4f}")

    summary_df = pd.DataFrame(rows)
    elapsed = (time.time() - t0) / 60
    print(f"\n5-Fold CV finished in {elapsed:.2f} min.")
    return oof_strat, oof_lith_hier, summary_df
