"""
Run Fimiston Stratified Hole-Grouped Blind Validation & Multi-Baseline Benchmark.

Because Fimiston comprises 5 deep diamond drillholes (forming 4 independent
deep hole groups: {GGGD053, GGGD053B}, CSGD016, BAGD001, CSGD017 — 94% of all
composites) and 37 shallow air-core (IAC) holes, a naive random 20% hole split
can hold out only 5 m shallow holes.

Instead, this suite performs **4-Fold Stratified Hole-Grouped Blind Holdout**:
  - Each fold holds out 1 complete deep diamond hole group + ~25% of IAC holes.
  - TopographySurface, CoordinateEncoder, domain masks, k-NN trees, and grade
    calibration constants are fitted strictly inside each fold's training holes.
  - Parent/daughter holes (GGGD053 & GGGD053B) are always kept together.
  - Evaluates BOTH out-of-fold point predictions AND the unconditioned 3-D
    reconstructed voxel grid across all 3,852 composites.

Benchmarks:
  A. 3D Lithology (7 classes):
     - 3D Anisotropic IDW
     - Random Forest (4D + kNN)
     - HistGradientBoosting (4D + kNN)
     - Geo-ResAttnCapsNet+ v3 (Ungated)
     - Geo-ResAttnCapsNet+ v3 (Hierarchical)
     - Reconstructed 3D Voxel Grid (Unconditioned)
  B. 3D Gold Grade (Au_mean_ppm & Ore >= 0.5 g/t):
     - 3D Anisotropic IDW (Linear, 16-NN)
     - 3D Anisotropic IDW (Log10, 32-NN)
     - Random Forest (4D + Grade kNN)
     - HistGradientBoosting (4D + Grade kNN)
     - GeoGradeResAttnNet (Raw Neural)
     - Stage 3 Hybrid Blend (45% Neural Exp + 55% Linear IDW)
     - Reconstructed 3D Grade Grid (Unconditioned)

Usage:
    python scripts/run_fimiston_validation_crosscheck.py
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_fimiston_pipeline import build_fimiston_3d_grid, compute_fimiston_masks
from src.config import load_config
from src.data.features import CoordinateEncoder, build_knn_context
from src.data.fimiston_loader import desurvey_fimiston_and_composite, load_fimiston_data
from src.data.labels import build_domain_masks, encode_labels
from src.data.loader import TopographySurface, add_depth_features, build_collar_table
from src.models.gating import apply_hierarchical_gate
from src.models.grade_net import (
    au_to_log10,
    build_grade_knn_context,
    evaluate_grade_predictions,
    log10_to_au,
    predict_grade_volume,
    train_grade_model,
)
from src.postprocessing.volume import (
    extract_unconformity_surface,
    predict_volume,
    smooth_and_clean,
)
from src.training.trainer import evaluate, train_model
from src.training.validation_suite import (
    audit_stratigraphic_columns,
    compute_uncertainty_calibration,
    evaluate_blind_3d_volume,
    split_blind_holes,
    summarize_benchmarks,
)


def _make_stratified_hole_folds(
    df: pd.DataFrame, n_folds: int = 4, seed: int = 42
) -> List[Set[str]]:
    """
    Partition Hole_IDs into 4 balanced hole-grouped folds, keeping parent/daughter
    holes together and placing exactly one deep diamond hole group per fold.
    """
    all_holes = set(df["Hole_ID"].unique())
    hole_to_group = {
        h: (h[:-1] if (h.endswith("B") and h[:-1] in all_holes) else h)
        for h in all_holes
    }
    group_depths = (
        df.assign(Split_Group=df["Hole_ID"].map(hole_to_group))
        .groupby("Split_Group")["To"]
        .max()
        .sort_values(ascending=False)
    )

    deep_groups = list(group_depths[group_depths >= 200.0].index)
    shallow_groups = list(group_depths[group_depths < 200.0].index)

    rng = np.random.RandomState(seed)
    rng.shuffle(shallow_groups)

    fold_groups: List[Set[str]] = [set() for _ in range(n_folds)]
    for idx, g in enumerate(deep_groups):
        fold_groups[idx % n_folds].add(g)
    for idx, g in enumerate(shallow_groups):
        fold_groups[idx % n_folds].add(g)

    fold_holes: List[Set[str]] = []
    for fg in fold_groups:
        fold_holes.append({h for h, g in hole_to_group.items() if g in fg})
    return fold_holes


def _compute_linear_idw(
    query_xyz: np.ndarray,
    ref_xyz: np.ndarray,
    ref_au: np.ndarray,
    k: int = 16,
    aniso_z: float = 2.0,
    dist_floor_m: float = 15.0,
) -> np.ndarray:
    """Compute anisotropic 3-D linear-space IDW Au grade (ppm)."""
    scale = np.array([1.0, 1.0, aniso_z], dtype=np.float64)
    tree = cKDTree(ref_xyz * scale)
    k_eff = min(k, len(ref_xyz))
    dists, idxs = tree.query(query_xyz * scale, k=k_eff)
    if k_eff == 1:
        dists, idxs = dists[:, None], idxs[:, None]
    w = 1.0 / (dists + dist_floor_m) ** 2.0
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return (w * ref_au[idxs]).sum(axis=1).astype(np.float32)


def _run_lith_classical_baselines(
    tr_coords_4d: np.ndarray,
    tr_tab: np.ndarray,
    tr_y: np.ndarray,
    te_coords_4d: np.ndarray,
    te_tab: np.ndarray,
    te_idw_probs: np.ndarray,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Train 3-D IDW, Random Forest, and HistGradientBoosting on identical 4D+kNN features."""
    X_tr = np.hstack([tr_coords_4d[:, 3:4], tr_tab])
    X_te = np.hstack([te_coords_4d[:, 3:4], te_tab])
    num_classes = te_idw_probs.shape[1]

    results: Dict[str, np.ndarray] = {"3D Anisotropic IDW": te_idw_probs}

    rf = RandomForestClassifier(
        n_estimators=250, class_weight="balanced_subsample", random_state=seed, n_jobs=1
    )
    rf.fit(X_tr, tr_y)
    rf_full = np.zeros((len(X_te), num_classes), dtype=np.float32)
    rf_full[:, rf.classes_] = rf.predict_proba(X_te)
    results["Random Forest (4D + kNN)"] = rf_full

    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=seed)
    hgb.fit(X_tr, tr_y)
    hgb_full = np.zeros((len(X_te), num_classes), dtype=np.float32)
    hgb_full[:, hgb.classes_] = hgb.predict_proba(X_te)
    results["HistGradientBoosting (4D + kNN)"] = hgb_full
    return results


def _build_grade_tabular_features(
    coords_4d: np.ndarray,
    tokens: np.ndarray,
    idw_log: np.ndarray,
    num_lith: int,
) -> np.ndarray:
    """Extract leakage-free tabular features from 4D coords + grade k-NN tokens."""
    w = tokens[:, :, 5:6]
    d_xy_min = tokens[:, 0:1, 3]
    d_aniso_min = tokens[:, 0:1, 4]
    d_aniso_mean = tokens[:, :, 4].mean(axis=1, keepdims=True)
    lith_idw = (w * tokens[:, :, 6 : 6 + num_lith]).sum(axis=1)
    nbr_logs = tokens[:, :, 6 + num_lith]
    nbr_ores = tokens[:, :, 6 + num_lith + 1]
    idw_ore_frac = (w[:, :, 0] * nbr_ores).sum(axis=1, keepdims=True)
    log_std = nbr_logs.std(axis=1, keepdims=True)
    return np.hstack(
        [
            coords_4d,
            idw_log[:, None],
            d_xy_min,
            d_aniso_min,
            d_aniso_mean,
            idw_ore_frac,
            log_std,
            lith_idw,
        ]
    ).astype(np.float32)


def _run_grade_classical_baselines(
    X_tr: np.ndarray,
    tr_au: np.ndarray,
    X_te: np.ndarray,
    te_idw_lin: np.ndarray,
    te_idw_log: np.ndarray,
    te_ore_idw: np.ndarray,
    ore_cutoff: float,
    seed: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Train classical grade regressors & ore-zone classifiers on identical features."""
    tr_log = au_to_log10(tr_au)
    tr_ore = (tr_au >= ore_cutoff).astype(int)

    results: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "3D Anisotropic IDW (Linear, 16-NN)": (te_idw_lin, te_ore_idw),
        "3D Anisotropic IDW (Log10, 32-NN)": (log10_to_au(te_idw_log), te_ore_idw),
    }

    rf_reg = RandomForestRegressor(n_estimators=250, random_state=seed, n_jobs=1)
    rf_reg.fit(X_tr, tr_log)
    rf_clf = RandomForestClassifier(
        n_estimators=250, class_weight="balanced_subsample", random_state=seed, n_jobs=1
    )
    rf_clf.fit(X_tr, tr_ore)
    rf_ore_p = rf_clf.predict_proba(X_te)[:, 1] if len(rf_clf.classes_) > 1 else np.zeros(len(X_te))
    results["Random Forest (4D + Grade kNN)"] = (
        log10_to_au(rf_reg.predict(X_te)),
        rf_ore_p.astype(np.float32),
    )

    hgb_reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=seed)
    hgb_reg.fit(X_tr, tr_log)
    hgb_clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, random_state=seed)
    hgb_clf.fit(X_tr, tr_ore)
    hgb_ore_p = hgb_clf.predict_proba(X_te)[:, 1] if len(hgb_clf.classes_) > 1 else np.zeros(len(X_te))
    results["HistGradientBoosting (4D + Grade kNN)"] = (
        log10_to_au(hgb_reg.predict(X_te)),
        hgb_ore_p.astype(np.float32),
    )
    return results


def _summarize_grade_benchmarks(
    y_true_au: np.ndarray,
    preds_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ore_cutoff: float,
) -> pd.DataFrame:
    """Build standardized regression + ore classification summary table."""
    rows = []
    for name, (pred_au, ore_prob) in preds_dict.items():
        m = evaluate_grade_predictions(y_true_au, pred_au, ore_prob, ore_cutoff)
        rho, _ = spearmanr(y_true_au, pred_au)
        rows.append(
            {
                "Model": name,
                "Log10 RMSE": round(m["log10_rmse"], 4),
                "Log10 MAE": round(m["log10_mae"], 4),
                "Log10 R2": round(m["log10_r2"], 4),
                "ppm MAE": round(m["ppm_mae"], 4),
                "ppm RMSE": round(m["ppm_rmse"], 4),
                "Spearman r": round(float(rho) if np.isfinite(rho) else 0.0, 4),
                "Ore ROC-AUC": round(m["ore_roc_auc"], 4),
                "Pred Mean ppm": round(m["pred_mean_au_ppm"], 4),
            }
        )
    return pd.DataFrame(rows)


def _plot_fimiston_validation(
    lith_df: pd.DataFrame,
    grade_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save 3-panel Fimiston blind-hole validation benchmark figure."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))

    ax = axes[0]
    y_pos = np.arange(len(lith_df))
    ax.barh(y_pos - 0.18, lith_df["Accuracy (%)"] / 100.0, height=0.35, label="Accuracy", color="#1d4ed8")
    ax.barh(y_pos + 0.18, lith_df["Macro F1"], height=0.35, label="Macro-F1", color="#10b981")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lith_df["Model"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Score (0–1)")
    ax.set_title("Fimiston Blind-Hole Lithology Benchmark (4-Fold OOF)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1]
    y_g = np.arange(len(grade_df))
    ax.barh(y_g - 0.18, grade_df["Spearman r"], height=0.35, label="Spearman r", color="#f59e0b")
    ax.barh(y_g + 0.18, grade_df["Ore ROC-AUC"], height=0.35, label="Ore ROC-AUC (>=0.5 g/t)", color="#ef4444")
    ax.set_yticks(y_g)
    ax.set_yticklabels(grade_df["Model"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Score")
    ax.set_title("Fimiston Blind-Hole Au Grade & Ore-Zone Benchmark")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    ax = axes[2]
    ax.bar(calib_df["Quartile"], calib_df["Blind_Error_Rate_Pct"], color="#6366f1", width=0.55)
    for idx, row in calib_df.iterrows():
        ax.text(idx, row["Blind_Error_Rate_Pct"] + 1.5, f"{row['Blind_Error_Rate_Pct']:.1f}%", ha="center", fontsize=9)
    ax.set_ylabel("Blind-Hole Lithology Error Rate (%)")
    ax.set_xlabel("MC-Dropout Shannon Entropy Quartile")
    ax.set_title("Uncertainty Calibration (Blind 3D Voxels)")
    ax.set_ylim(0, max(calib_df["Blind_Error_Rate_Pct"].max() * 1.18, 10.0))
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Fimiston Stratified Hole-Grouped Validation & Baselines")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "validation"))
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    data_cfg = cfg.get("data", {})
    spatial_cfg = cfg.get("spatial", {})
    training_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    grid_cfg = cfg.get("grid", {})
    pp_cfg = cfg.get("postprocessing", {})
    ore_cutoff = float(training_cfg.get("ore_cutoff_ppm", 0.5))
    k = int(spatial_cfg.get("k_neighbors", 32))
    aniso_z = float(spatial_cfg.get("aniso_z_scale", 2.0))
    aniso_z_strat = float(spatial_cfg.get("aniso_z_scale_strat", 6.0))
    mc_passes = int(pp_cfg.get("mc_dropout_passes", 10))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Fimiston intervals & desurvey full trajectories cleanly
    df, area_label = load_fimiston_data(
        PROJECT_ROOT / "data",
        filename=data_cfg.get("excel_filename"),
        sheet_name=data_cfg.get("sheet_name", "MasterSheet"),
        group_lithologies=data_cfg.get("group_lithologies", True),
    )
    all_holes = set(df["Hole_ID"].unique())
    hole_to_group = {
        h: (h[:-1] if (h.endswith("B") and h[:-1] in all_holes) else h)
        for h in all_holes
    }

    fold_holes_list = _make_stratified_hole_folds(df, n_folds=4, seed=seed)
    comp_raw = desurvey_fimiston_and_composite(df, step_m=data_cfg.get("composite_step_m", 2.0))
    comp_raw, _, class_names = encode_labels(
        comp_raw, min_holes_per_class=data_cfg.get("min_holes_per_class", 1)
    )
    num_classes = len(class_names)

    n_total = len(comp_raw)
    lith_oof_probs: Dict[str, np.ndarray] = {
        name: np.zeros((n_total, num_classes), dtype=np.float32)
        for name in (
            "3D Anisotropic IDW",
            "Random Forest (4D + kNN)",
            "HistGradientBoosting (4D + kNN)",
            "Geo-ResAttnCapsNet+ v3 (Ungated)",
            "Geo-ResAttnCapsNet+ v3 (Hierarchical)",
        )
    }
    strat_oof_pred = np.zeros(n_total, dtype=np.int64)

    grade_model_names = (
        "3D Anisotropic IDW (Linear, 16-NN)",
        "3D Anisotropic IDW (Log10, 32-NN)",
        "Random Forest (4D + Grade kNN)",
        "HistGradientBoosting (4D + Grade kNN)",
        "GeoGradeResAttnNet (Raw Neural)",
        "Stage 3 Hybrid Blend (45% Neural + 55% IDW)",
    )
    grade_oof_au: Dict[str, np.ndarray] = {name: np.zeros(n_total, dtype=np.float32) for name in grade_model_names}
    grade_oof_ore: Dict[str, np.ndarray] = {name: np.zeros(n_total, dtype=np.float32) for name in grade_model_names}

    vox_lith_y_true, vox_lith_y_pred = [], []
    vox_eval_dfs, unconf_dfs = [], []
    vox_au_true, vox_au_pred, vox_ore_pred = [], [], []
    fold_rows = []
    strat_audits = []

    print(f"Running 4-Fold Stratified Hole-Grouped Validation on {area_label} ({len(all_holes)} holes, {n_total} composites)")
    for f_idx, blind_hole_ids in enumerate(fold_holes_list):
        tr_hole_ids = all_holes - blind_hole_ids
        is_blind = comp_raw["Hole_ID"].isin(blind_hole_ids).values
        is_tr = ~is_blind

        df_tr = df[df["Hole_ID"].isin(tr_hole_ids)].copy()
        df_blind = df[df["Hole_ID"].isin(blind_hole_ids)].copy()
        tr_collars = build_collar_table(df_tr)
        blind_collars = build_collar_table(df_blind)

        # Fit topography, domain masks, and coordinate encoder STRICTLY on training holes
        topo_tr = TopographySurface(tr_collars)
        comp_fold = add_depth_features(comp_raw.copy(), topo_tr)
        comp_tr = comp_fold[is_tr].copy()
        comp_blind = comp_fold[is_blind].copy()

        print(
            f"\n--- Fold {f_idx+1}/4: {len(tr_collars)} train holes ({len(comp_tr)} pts) | "
            f"{len(blind_collars)} blind holes ({len(comp_blind)} pts, "
            f"ore={(comp_blind['Au_mean_ppm']>=ore_cutoff).sum()}) ---"
        )

        cover_mask, basement_mask = build_domain_masks(comp_tr, class_names)
        coord_enc = CoordinateEncoder(comp_tr[["X", "Y", "Z"]].values, comp_tr["Depth_Below_Surf"].values)
        tr_4d = coord_enc.encode(comp_tr[["X", "Y", "Z"]].values, comp_tr["Depth_Below_Surf"].values)
        blind_4d = coord_enc.encode(comp_blind[["X", "Y", "Z"]].values, comp_blind["Depth_Below_Surf"].values)

        tr_y = comp_tr["y"].values.astype(np.int64)
        tr_ys = comp_tr["y_strat"].values.astype(np.int64)
        tr_au = comp_tr["Au_mean_ppm"].values.astype(np.float32)
        tr_groups = comp_tr["Hole_ID"].map(hole_to_group).values
        blind_y = comp_blind["y"].values.astype(np.int64)
        blind_ys = comp_blind["y_strat"].values.astype(np.int64)
        blind_au = comp_blind["Au_mean_ppm"].values.astype(np.float32)

        in_tr_i, in_va_i = split_blind_holes(tr_groups, test_size=0.20, seed=seed + f_idx + 1)

        tr_tok_s, _, _ = build_knn_context(
            tr_4d[:, :3], tr_4d[:, :3], tr_ys, k, 2, aniso_z_strat, tr_groups, tr_groups, exclude_same_hole=True
        )
        blind_tok_s, _, _ = build_knn_context(
            blind_4d[:, :3], tr_4d[:, :3], tr_ys, k, 2, aniso_z_strat, exclude_same_hole=False
        )
        tr_tok_l, tr_tab_l, _ = build_knn_context(
            tr_4d[:, :3], tr_4d[:, :3], tr_y, k, num_classes, aniso_z, tr_groups, tr_groups, exclude_same_hole=True
        )
        blind_tok_l, blind_tab_l, blind_idw_l = build_knn_context(
            blind_4d[:, :3], tr_4d[:, :3], tr_y, k, num_classes, aniso_z, exclude_same_hole=False
        )
        tr_tok_g, tr_idw_g = build_grade_knn_context(
            tr_4d[:, :3], tr_4d[:, :3], tr_y, tr_au, k, num_classes, aniso_z,
            tr_groups, tr_groups, exclude_same_hole=True, ore_cutoff_ppm=ore_cutoff,
        )
        blind_tok_g, blind_idw_g = build_grade_knn_context(
            blind_4d[:, :3], tr_4d[:, :3], tr_y, tr_au, k, num_classes, aniso_z,
            exclude_same_hole=False, ore_cutoff_ppm=ore_cutoff,
        )

        # Train neural models strictly on fold training holes
        _, strat_model = train_model(
            tr_4d[in_tr_i], tr_tok_s[in_tr_i], tr_ys[in_tr_i],
            tr_4d[in_va_i], tr_tok_s[in_va_i], tr_ys[in_va_i],
            num_classes=2, epochs=int(training_cfg.get("epochs_strat", 25)),
            cfg=training_cfg, device=device, verbose=False,
        )
        _, lith_model = train_model(
            tr_4d[in_tr_i], tr_tok_l[in_tr_i], tr_y[in_tr_i],
            tr_4d[in_va_i], tr_tok_l[in_va_i], tr_y[in_va_i],
            num_classes=num_classes, epochs=int(training_cfg.get("epochs_geo_model", 35)),
            cfg=training_cfg, device=device, verbose=False,
        )
        _, _, grade_model = train_grade_model(
            tr_4d[in_tr_i], tr_tok_g[in_tr_i], tr_idw_g[in_tr_i], tr_au[in_tr_i],
            tr_4d[in_va_i], tr_tok_g[in_va_i], tr_idw_g[in_va_i], tr_au[in_va_i],
            epochs=int(training_cfg.get("epochs_grade_model", 35)),
            cfg=training_cfg, device=device, ore_cutoff_ppm=ore_cutoff, verbose=False,
        )

        # Point predictions on blind fold
        blind_strat_p = predict_volume(strat_model, blind_4d, blind_tok_s, device, deterministic=True)
        blind_lith_raw = predict_volume(lith_model, blind_4d, blind_tok_l, device, mc_passes=mc_passes)
        blind_lith_hier = apply_hierarchical_gate(blind_lith_raw, blind_strat_p, cover_mask, basement_mask)
        strat_oof_pred[is_blind] = blind_strat_p.argmax(axis=1)

        lith_fold_preds = _run_lith_classical_baselines(
            tr_4d, tr_tab_l, tr_y, blind_4d, blind_tab_l, blind_idw_l, seed=seed + f_idx
        )
        lith_fold_preds["Geo-ResAttnCapsNet+ v3 (Ungated)"] = blind_lith_raw
        lith_fold_preds["Geo-ResAttnCapsNet+ v3 (Hierarchical)"] = blind_lith_hier
        for name, arr in lith_fold_preds.items():
            lith_oof_probs[name][is_blind] = arr

        # Grade point predictions on blind fold
        tr_xyz_raw = comp_tr[["X", "Y", "Z"]].values.astype(np.float64)
        blind_xyz_raw = comp_blind[["X", "Y", "Z"]].values.astype(np.float64)
        blind_idw_lin = _compute_linear_idw(blind_xyz_raw, tr_xyz_raw, tr_au, k=16, aniso_z=aniso_z, dist_floor_m=15.0)
        blind_ore_idw = (blind_tok_g[:, :, 5] * blind_tok_g[:, :, 6 + num_classes + 1]).sum(axis=1).astype(np.float32)

        X_tr_g = _build_grade_tabular_features(tr_4d, tr_tok_g, tr_idw_g, num_classes)
        X_te_g = _build_grade_tabular_features(blind_4d, blind_tok_g, blind_idw_g, num_classes)
        grade_fold_preds = _run_grade_classical_baselines(
            X_tr_g, tr_au, X_te_g, blind_idw_lin, blind_idw_g, blind_ore_idw, ore_cutoff, seed + f_idx
        )

        max_au_cap = float(np.max(tr_au))
        blind_au_raw, _, blind_ore_raw = predict_grade_volume(
            grade_model, blind_4d, blind_tok_g, blind_idw_g, device, mc_passes=mc_passes, max_au_cap=max_au_cap
        )
        ore_mean_grade = float(tr_au[tr_au >= ore_cutoff].mean()) if (tr_au >= ore_cutoff).any() else 1.8
        blind_neural_exp = (1.0 - blind_ore_raw) * blind_au_raw + blind_ore_raw * np.maximum(
            blind_au_raw, ore_mean_grade * blind_ore_raw
        )
        blind_stage3_blend = (0.45 * blind_neural_exp + 0.55 * blind_idw_lin).astype(np.float32)

        grade_fold_preds["GeoGradeResAttnNet (Raw Neural)"] = (blind_au_raw, blind_ore_raw)
        grade_fold_preds["Stage 3 Hybrid Blend (45% Neural + 55% IDW)"] = (blind_stage3_blend, blind_ore_raw)
        for name, (p_au, p_ore) in grade_fold_preds.items():
            grade_oof_au[name][is_blind] = p_au
            grade_oof_ore[name][is_blind] = p_ore

        # Reconstruct unconditioned 3D volume from training holes ONLY
        grid_mc_passes = min(mc_passes, 6)
        gx, gy, gz, grid_xyz, grid_dims = build_fimiston_3d_grid(comp_fold, build_collar_table(df), cfg)
        nx, ny, nz = grid_dims
        max_support_xy = float(grid_cfg.get("max_support_dist_m", 550.0))
        max_support_z = float(grid_cfg.get("max_support_z_m", 260.0))
        topo_2d, dist_xy_2d, valid_mask_3d = compute_fimiston_masks(
            gx, gy, gz, topo_tr, tr_xyz_raw, max_support_xy, max_support_z
        )
        valid_flat = valid_mask_3d.ravel()

        _, _, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
        grid_depth = np.maximum(0.0, np.repeat(topo_2d[:, :, None], nz, axis=2).ravel() - ZZ.ravel())
        grid_4d_valid = coord_enc.encode(grid_xyz[valid_flat], grid_depth[valid_flat])
        grid_3d_valid = grid_4d_valid[:, :3]

        g_tok_s, _, _ = build_knn_context(grid_3d_valid, tr_4d[:, :3], tr_ys, k, 2, aniso_z_strat)
        g_tok_l, _, _ = build_knn_context(grid_3d_valid, tr_4d[:, :3], tr_y, k, num_classes, aniso_z)
        g_tok_g, g_idw_g = build_grade_knn_context(
            grid_3d_valid, tr_4d[:, :3], tr_y, tr_au, k, num_classes, aniso_z, ore_cutoff_ppm=ore_cutoff
        )

        g_strat_v = predict_volume(strat_model, grid_4d_valid, g_tok_s, device, batch_size=8192, deterministic=True)
        g_lith_v = predict_volume(lith_model, grid_4d_valid, g_tok_l, device, mc_passes=grid_mc_passes, batch_size=8192)
        g_au_v, _, g_ore_v = predict_grade_volume(
            grade_model, grid_4d_valid, g_tok_g, g_idw_g, device,
            mc_passes=grid_mc_passes, batch_size=8192, max_au_cap=max_au_cap,
        )

        strat_probs = np.zeros((len(grid_xyz), 2), dtype=np.float32)
        strat_probs[:, 1] = 1.0
        strat_probs[valid_flat] = g_strat_v
        lith_probs_grid = np.full((len(grid_xyz), num_classes), 1.0 / num_classes, dtype=np.float32)
        lith_probs_grid[valid_flat] = g_lith_v
        hier_probs = apply_hierarchical_gate(lith_probs_grid, strat_probs, cover_mask, basement_mask)

        prob_vol = hier_probs.reshape(nx, ny, nz, num_classes)
        base_prob_vol = strat_probs[:, 1].reshape(nx, ny, nz)
        sigma = tuple(pp_cfg.get("smooth_sigma", [1.0, 1.0, 0.8]))
        min_comp = int(pp_cfg.get("min_component_voxels", 8))
        smooth_prob, _ = smooth_and_clean(prob_vol, num_classes, sigma, min_comp)
        smooth_base_prob = gaussian_filter(base_prob_vol, sigma=sigma)
        unconf_z = extract_unconformity_surface(smooth_base_prob, gx, gy, gz, topo_2d, dist_xy_2d, max_support_xy)

        idw_lin_flat = np.zeros(len(grid_xyz), dtype=np.float32)
        idw_lin_flat[valid_flat] = _compute_linear_idw(
            grid_xyz[valid_flat], tr_xyz_raw, tr_au, k=16, aniso_z=aniso_z, dist_floor_m=15.0
        )
        au_raw_flat = np.zeros(len(grid_xyz), dtype=np.float32)
        au_raw_flat[valid_flat] = g_au_v
        ore_raw_flat = np.zeros(len(grid_xyz), dtype=np.float32)
        ore_raw_flat[valid_flat] = g_ore_v

        au_raw_vol = au_raw_flat.reshape(nx, ny, nz)
        ore_raw_vol = ore_raw_flat.reshape(nx, ny, nz)
        idw_lin_vol = idw_lin_flat.reshape(nx, ny, nz)
        neural_exp_vol = (1.0 - ore_raw_vol) * au_raw_vol + ore_raw_vol * np.maximum(
            au_raw_vol, ore_mean_grade * ore_raw_vol
        )
        comb_au_vol = np.where(valid_mask_3d, 0.45 * neural_exp_vol + 0.55 * idw_lin_vol, 0.0).astype(np.float32)
        grade_sigma = tuple(pp_cfg.get("grade_smooth_sigma", [0.7, 0.7, 0.5]))
        den_g = gaussian_filter(valid_mask_3d.astype(np.float32), sigma=grade_sigma)
        smooth_au_vol = np.where(
            valid_mask_3d & (den_g > 1e-4),
            np.clip(gaussian_filter(comb_au_vol, sigma=grade_sigma) / np.maximum(den_g, 1e-6), 0.0, max_au_cap),
            np.nan,
        ).astype(np.float32)
        smooth_ore_vol = np.where(
            valid_mask_3d & (den_g > 1e-4),
            gaussian_filter(np.where(valid_mask_3d, ore_raw_vol, 0.0), sigma=grade_sigma) / np.maximum(den_g, 1e-6),
            np.nan,
        ).astype(np.float32)

        upsample = int(grid_cfg.get("upsample_factor", 2))
        hi_prob = np.stack([zoom(smooth_prob[..., c], zoom=upsample, order=3) for c in range(num_classes)], axis=-1)
        hi_gx = np.linspace(gx[0], gx[-1], hi_prob.shape[0])
        hi_gy = np.linspace(gy[0], gy[-1], hi_prob.shape[1])
        hi_gz = np.linspace(gz[0], gz[-1], hi_prob.shape[2])
        hi_valid = zoom(valid_mask_3d.astype(np.float32), zoom=upsample, order=1) >= 0.5
        hi_vol = np.where(hi_valid, hi_prob.argmax(axis=-1), -1).astype(np.int16)
        hi_au_vol = np.where(
            hi_valid,
            np.clip(zoom(np.nan_to_num(smooth_au_vol, nan=0.0), zoom=upsample, order=1), 0.0, max_au_cap),
            np.nan,
        ).astype(np.float32)
        hi_ore_vol = np.where(
            hi_valid,
            np.clip(zoom(np.nan_to_num(smooth_ore_vol, nan=0.0), zoom=upsample, order=1), 0.0, 1.0),
            np.nan,
        ).astype(np.float32)

        ix_chk = np.clip(np.round((comp_blind["X"].values - hi_gx[0]) / (hi_gx[1] - hi_gx[0])).astype(int), 0, len(hi_gx) - 1)
        iy_chk = np.clip(np.round((comp_blind["Y"].values - hi_gy[0]) / (hi_gy[1] - hi_gy[0])).astype(int), 0, len(hi_gy) - 1)
        iz_chk = np.clip(np.round((comp_blind["Z"].values - hi_gz[0]) / (hi_gz[1] - hi_gz[0])).astype(int), 0, len(hi_gz) - 1)
        n_supported_blind = int((hi_vol[ix_chk, iy_chk, iz_chk] >= 0).sum())

        if n_supported_blind > 0:
            b3d, eval_df, unconf_df = evaluate_blind_3d_volume(
                comp_blind, blind_collars, hi_vol, hi_prob, hi_gx, hi_gy, hi_gz,
                gx, gy, unconf_z, topo_2d, class_names,
            )
            vox_lith_y_true.append(eval_df["y"].values)
            vox_lith_y_pred.append(eval_df["pred_y"].values)
            vox_eval_dfs.append(eval_df)
            if len(unconf_df) > 0:
                unconf_dfs.append(unconf_df)

            ix_b = np.clip(np.round((eval_df["X"].values - hi_gx[0]) / (hi_gx[1] - hi_gx[0])).astype(int), 0, len(hi_gx) - 1)
            iy_b = np.clip(np.round((eval_df["Y"].values - hi_gy[0]) / (hi_gy[1] - hi_gy[0])).astype(int), 0, len(hi_gy) - 1)
            iz_b = np.clip(np.round((eval_df["Z"].values - hi_gz[0]) / (hi_gz[1] - hi_gz[0])).astype(int), 0, len(hi_gz) - 1)
            v_au = hi_au_vol[ix_b, iy_b, iz_b]
            v_ore = hi_ore_vol[ix_b, iy_b, iz_b]
            ok_g = np.isfinite(v_au) & np.isfinite(v_ore)
            if ok_g.any():
                vox_au_true.append(eval_df["Au_mean_ppm"].values[ok_g])
                vox_au_pred.append(v_au[ok_g])
                vox_ore_pred.append(v_ore[ok_g])
        else:
            b3d = {
                "blind_voxel_n": 0,
                "blind_voxel_acc": float("nan"),
                "blind_voxel_macro_f1": float("nan"),
            }

        sa = audit_stratigraphic_columns(hi_vol, cover_mask, basement_mask, topo_2d, unconf_z)
        strat_audits.append(sa)

        f_strat_acc = float((blind_strat_p.argmax(1) == blind_ys).mean() * 100.0)
        f_hier_m = evaluate(blind_y, blind_lith_hier.argmax(1), class_names)
        vox_acc_str = f"{b3d['blind_voxel_acc']*100:.2f}%" if n_supported_blind > 0 else "N/A (0 supported)"
        fold_rows.append({
            "Fold": f_idx + 1,
            "Blind_Holes": len(blind_collars),
            "Blind_Composites": len(comp_blind),
            "Supported_3D_Voxels": n_supported_blind,
            "Strat_Acc_Pct": round(f_strat_acc, 2),
            "Hier_Lith_Acc_Pct": round(f_hier_m["accuracy"] * 100.0, 2),
            "Hier_Macro_F1": round(f_hier_m["macro_f1"], 4),
            "Voxel_Lith_Acc_Pct": round(b3d["blind_voxel_acc"] * 100.0, 2) if n_supported_blind > 0 else np.nan,
            "Voxel_Macro_F1": round(b3d["blind_voxel_macro_f1"], 4) if n_supported_blind > 0 else np.nan,
            "Strat_Inversion_Pct": sa["strat_inversion_pct"],
        })
        print(
            f"  Fold {f_idx+1} Done: Strat={f_strat_acc:.2f}% | Point Hier={f_hier_m['accuracy']*100:.2f}% "
            f"| Uncond 3D Voxel={vox_acc_str} (n={b3d['blind_voxel_n']})"
        )

    # 2. Pool OOF benchmarks across all 4 folds
    y_all_lith = comp_raw["y"].values.astype(np.int64)
    y_all_strat = comp_raw["y_strat"].values.astype(np.int64)
    au_all = comp_raw["Au_mean_ppm"].values.astype(np.float32)

    strat_oof_acc = float((strat_oof_pred == y_all_strat).mean() * 100.0)
    lith_bench_df = summarize_benchmarks(y_all_lith, lith_oof_probs, class_names)

    y_vt = np.concatenate(vox_lith_y_true)
    y_vp = np.concatenate(vox_lith_y_pred)
    vox_m = evaluate(y_vt, y_vp, class_names)
    lith_bench_df = pd.concat(
        [
            lith_bench_df,
            pd.DataFrame(
                [
                    {
                        "Model": "Reconstructed 3D Voxel Grid (Unconditioned)",
                        "Accuracy (%)": round(vox_m["accuracy"] * 100.0, 2),
                        "Balanced Acc (%)": round(vox_m["balanced_accuracy"] * 100.0, 2),
                        "Macro F1": round(vox_m["macro_f1"], 4),
                        "Weighted F1": round(vox_m["weighted_f1"], 4),
                        "Cohen Kappa": round(vox_m["kappa"], 4),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    grade_preds_pooled = {name: (grade_oof_au[name], grade_oof_ore[name]) for name in grade_model_names}
    grade_bench_df = _summarize_grade_benchmarks(au_all, grade_preds_pooled, ore_cutoff)
    if len(vox_au_true) > 0:
        vat = np.concatenate(vox_au_true)
        vap = np.concatenate(vox_au_pred)
        vop = np.concatenate(vox_ore_pred)
        vox_g_row = _summarize_grade_benchmarks(
            vat, {"Reconstructed 3D Grade Grid (Unconditioned)": (vap, vop)}, ore_cutoff
        )
        grade_bench_df = pd.concat([grade_bench_df, vox_g_row], ignore_index=True)

    all_eval_df = pd.concat(vox_eval_dfs, ignore_index=True)
    calib_df = compute_uncertainty_calibration(all_eval_df, n_bins=4)
    fold_df = pd.DataFrame(fold_rows)

    unconf_summary = {}
    if len(unconf_dfs) > 0:
        unconf_all = pd.concat(unconf_dfs, ignore_index=True)
        unconf_all.to_csv(output_dir / "blind_unconformity_residuals.csv", index=False)
        unconf_summary = {
            "unconf_holes_n": int(len(unconf_all)),
            "unconf_mae_m": round(float(unconf_all["Abs_Error_m"].mean()), 2),
            "unconf_rmse_m": round(float(np.sqrt((unconf_all["Signed_Error_m"] ** 2).mean())), 2),
            "topo_mae_m": round(float(unconf_all["Topo_Abs_Error_m"].mean()), 2),
        }

    # Save artifacts
    lith_bench_df.to_csv(output_dir / "lithology_baseline_benchmark.csv", index=False)
    grade_bench_df.to_csv(output_dir / "grade_baseline_benchmark.csv", index=False)
    calib_df.to_csv(output_dir / "uncertainty_calibration.csv", index=False)
    fold_df.to_csv(output_dir / "fold_breakdown.csv", index=False)

    summary = {
        "study_area": area_label,
        "protocol": "4-Fold Stratified Hole-Grouped Blind Holdout (1 deep diamond hole group + ~25% IAC holes per fold)",
        "total_holes": int(len(all_holes)),
        "total_composites": int(n_total),
        "classes": class_names,
        "oof_stage1_strat_acc_pct": round(strat_oof_acc, 2),
        "unconditioned_3d_lith_n": int(len(y_vt)),
        "unconditioned_3d_grade_n": int(sum(len(x) for x in vox_au_true)),
        "true_mean_au_ppm": round(float(np.mean(au_all)), 4),
        "unconf_summary": unconf_summary,
        "mean_strat_inversion_pct": round(float(np.mean([s["strat_inversion_pct"] for s in strat_audits])), 2),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (output_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    _plot_fimiston_validation(lith_bench_df, grade_bench_df, calib_df, output_dir / "01_fimiston_blind_validation.png")

    print("\n=== FIMISTON 4-FOLD OOF LITHOLOGY BENCHMARK ===")
    print(lith_bench_df.to_string(index=False))
    print("\n=== FIMISTON 4-FOLD OOF GOLD GRADE BENCHMARK ===")
    print(grade_bench_df.to_string(index=False))
    print("\n=== FOLD BREAKDOWN ===")
    print(fold_df.to_string(index=False))
    print("\n=== UNCERTAINTY CALIBRATION ===")
    print(calib_df.to_string(index=False))
    print(f"\nCompleted in {summary['elapsed_min']} min → {output_dir}")


if __name__ == "__main__":
    main()
