"""
scripts/run_fimiston_pipeline.py — Fresh 3D Lithology + Gold Grade Modeling
==========================================================================

Trains Geo-ResAttnCapsNet+ v3 (Cover/Basement + Lithology) and
GeoGradeResAttnNet (3D Gold Grade Au_mean_ppm + Ore Zone) from scratch on:
  data/Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx

Saves all trained checkpoints, 3D voxel model, compliance audit, infill targets,
2D figures, and interactive 3D HTML viewers into a fresh directory:
  outputs_fimiston/
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.fimiston_loader import (
    FIMISTON_COLOR_MAP,
    VEIN_TYPE_NAMES,
    desurvey_fimiston_and_composite,
    load_fimiston_data,
)
from src.data.features import (
    CoordinateEncoder,
    build_knn_context,
    make_hole_grouped_folds,
)
from src.data.labels import build_domain_masks, encode_labels, make_colormap
from src.data.loader import TopographySurface, add_depth_features, build_collar_table
from src.models.capsnet import GeoResAttnCapsNetPlus
from src.models.gating import apply_hierarchical_gate
from src.models.grade_net import (
    GeoGradeResAttnNet,
    au_to_log10,
    build_grade_knn_context,
    evaluate_grade_predictions,
    finetune_grade_on_all,
    log10_to_au,
    predict_grade_volume,
    train_grade_model,
)
from src.models.highgrade_net import encode_alteration
from src.postprocessing.volume import (
    apply_masks,
    compute_entropy,
    extract_unconformity_surface,
    predict_volume,
    smooth_and_clean,
)
from src.training.cross_validation import run_cross_validation
from src.training.trainer import evaluate, finetune_on_all, print_report, train_model
from src.visualization.compliance import (
    compute_infill_targets,
    count_isolated_voxels,
    generate_compliance_report,
)
from src.visualization.cross_sections import plot_cross_sections
from src.visualization.interactive_3d import (
    build_interactive_3d_fence,
    build_interactive_3d_layers,
    plot_fence_and_unconformity,
)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_fimiston_3d_grid(comp_df: pd.DataFrame, collars_df: pd.DataFrame, cfg: dict):
    """Build 3-D voxel grid covering all actual 3-D desurveyed borehole composites."""
    grid_cfg = cfg.get("grid", {})
    pad_xy = float(grid_cfg.get("pad_xy_m", 120.0))
    pad_zb = float(grid_cfg.get("pad_z_bottom_m", 30.0))
    dims = tuple(grid_cfg.get("grid_dims", [80, 64, 72]))

    x_min = float(comp_df["X"].min()) - pad_xy
    x_max = float(comp_df["X"].max()) + pad_xy
    y_min = float(comp_df["Y"].min()) - pad_xy
    y_max = float(comp_df["Y"].max()) + pad_xy
    z_min = float(comp_df["Z"].min()) - pad_zb
    z_max = float(collars_df["RL"].max()) + 2.0

    nx, ny, nz = dims
    gx = np.linspace(x_min, x_max, nx)
    gy = np.linspace(y_min, y_max, ny)
    gz = np.linspace(z_min, z_max, nz)

    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_xyz = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])
    return gx, gy, gz, grid_xyz, dims


def compute_fimiston_masks(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    topo_surface: TopographySurface,
    comp_xyz: np.ndarray,
    max_support_xy: float,
    max_support_z: float,
):
    """
    Rule 4 (no rock in air) + Rule 5 (3-D ellipsoidal support corridor around
    actual 3-D desurveyed borehole composites so shallow IAC holes do not
    extrapolate to 1.8 km depth while inclined deep holes stay supported).
    """
    nx, ny, nz = len(gx), len(gy), len(gz)
    XX2, YY2 = np.meshgrid(gx, gy, indexing="ij")
    xy_2d = np.column_stack([XX2.ravel(), YY2.ravel()])

    topo_2d = topo_surface.predict(xy_2d).reshape(nx, ny)
    xy_tree = cKDTree(comp_xyz[:, :2])
    dist_xy_2d, _ = xy_tree.query(xy_2d, k=1)
    dist_xy_2d = dist_xy_2d.reshape(nx, ny)

    XX3, YY3, ZZ3 = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_xyz = np.column_stack([XX3.ravel(), YY3.ravel(), ZZ3.ravel()])
    scale = np.array([1.0 / max_support_xy, 1.0 / max_support_xy, 1.0 / max_support_z])
    tree_3d = cKDTree(comp_xyz * scale)
    dist_3d_norm, _ = tree_3d.query(grid_xyz * scale, k=1)
    in_support_3d = (dist_3d_norm.reshape(nx, ny, nz)) <= 1.0

    below_topo = gz[None, None, :] <= topo_2d[:, :, None]
    valid_mask_3d = below_topo & in_support_3d
    return topo_2d, dist_xy_2d, valid_mask_3d


def condition_voxels_lith_and_grade(
    lith_vol: np.ndarray,
    au_vol: np.ndarray,
    comp_df: pd.DataFrame,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
):
    """
    Condition voxel lithology (mode) and Au grade (mean ppm) to intersecting
    borehole composites (Rule 6).
    """
    bh_ix = np.clip(np.round((comp_df["X"].values - gx[0]) / (gx[1] - gx[0])).astype(int), 0, len(gx) - 1)
    bh_iy = np.clip(np.round((comp_df["Y"].values - gy[0]) / (gy[1] - gy[0])).astype(int), 0, len(gy) - 1)
    bh_iz = np.clip(np.round((comp_df["Z"].values - gz[0]) / (gz[1] - gz[0])).astype(int), 0, len(gz) - 1)

    tmp = pd.DataFrame({
        "ix": bh_ix,
        "iy": bh_iy,
        "iz": bh_iz,
        "y": comp_df["y"].values,
        "au": comp_df["Au_mean_ppm"].values,
    })
    agg = tmp.groupby(["ix", "iy", "iz"], as_index=False).agg(
        y_mode=("y", lambda s: int(s.value_counts().index[0])),
        au_mean=("au", "mean"),
    )

    ix_u = agg["ix"].values
    iy_u = agg["iy"].values
    iz_u = agg["iz"].values
    y_u = agg["y_mode"].values
    au_u = agg["au_mean"].values

    honor_before = float((lith_vol[bh_ix, bh_iy, bh_iz] == comp_df["y"].values).mean() * 100.0)
    lith_out = lith_vol.copy()
    au_out = au_vol.copy()
    lith_out[ix_u, iy_u, iz_u] = y_u
    au_out[ix_u, iy_u, iz_u] = au_u
    honor_after = float((lith_out[bh_ix, bh_iy, bh_iz] == comp_df["y"].values).mean() * 100.0)
    return lith_out, au_out, honor_before, honor_after


def run_grade_cross_validation(
    coords_4d: np.ndarray,
    coords_3d_norm: np.ndarray,
    y_lith_all: np.ndarray,
    au_all: np.ndarray,
    holes_all: np.ndarray,
    num_classes: int,
    cfg: dict,
    device: torch.device,
    alt_all: np.ndarray | None = None,
    vein_type_all: np.ndarray | None = None,
    shear_all: np.ndarray | None = None,
    fold_splits: list | None = None,
):
    """5-fold CV for GeoGradeResAttnNet."""
    spatial_cfg = cfg.get("spatial", {})
    tr_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    k = spatial_cfg.get("k_neighbors", 32)
    aniso_z = spatial_cfg.get("aniso_z_scale", 2.0)
    n_folds = tr_cfg.get("n_folds", 5)
    epochs_grade = tr_cfg.get("epochs_grade_model", 35)
    ore_cutoff = float(tr_cfg.get("ore_cutoff_ppm", 0.5))

    if fold_splits is None:
        fold_splits = make_hole_grouped_folds(coords_4d, y_lith_all, holes_all, n_folds)
    oof_au = np.zeros(len(au_all), dtype=np.float32)
    oof_ore_p = np.zeros(len(au_all), dtype=np.float32)
    rows = []

    for fold_i, (tr_idx, va_idx) in enumerate(fold_splits):
        tr_holes = holes_all[tr_idx]
        extra_tr = (
            dict(
                ref_alt=alt_all[tr_idx],
                ref_vein_type=vein_type_all[tr_idx],
                ref_shear=shear_all[tr_idx],
            )
            if alt_all is not None and vein_type_all is not None and shear_all is not None
            else {}
        )
        tr_tok, tr_idw = build_grade_knn_context(
            coords_3d_norm[tr_idx], coords_3d_norm[tr_idx],
            y_lith_all[tr_idx], au_all[tr_idx],
            k, num_classes, aniso_z,
            tr_holes, tr_holes, exclude_same_hole=True,
            ore_cutoff_ppm=ore_cutoff, **extra_tr,
        )
        va_tok, va_idw = build_grade_knn_context(
            coords_3d_norm[va_idx], coords_3d_norm[tr_idx],
            y_lith_all[tr_idx], au_all[tr_idx],
            k, num_classes, aniso_z,
            exclude_same_hole=False,
            ore_cutoff_ppm=ore_cutoff, **extra_tr,
        )
        va_pred_au, va_ore_p, _ = train_grade_model(
            coords_4d[tr_idx], tr_tok, tr_idw, au_all[tr_idx],
            coords_4d[va_idx], va_tok, va_idw, au_all[va_idx],
            epochs=epochs_grade, cfg=tr_cfg, device=device,
            ore_cutoff_ppm=ore_cutoff, verbose=False,
        )
        oof_au[va_idx] = va_pred_au
        oof_ore_p[va_idx] = va_ore_p
        m = evaluate_grade_predictions(au_all[va_idx], va_pred_au, va_ore_p, ore_cutoff)
        m["Fold"] = fold_i + 1
        rows.append(m)
        print(
            f"  Grade Fold {fold_i+1}/{n_folds} → log10_RMSE={m['log10_rmse']:.4f}, "
            f"R2={m['log10_r2']:.3f}, Ore_AUC={m['ore_roc_auc']:.3f}"
        )

    overall = evaluate_grade_predictions(au_all, oof_au, oof_ore_p, ore_cutoff)
    overall["Fold"] = "ALL_OOF"
    rows.append(overall)
    return oof_au, oof_ore_p, pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Fimiston 3D Lithology + Gold Orebody Pipeline")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "fimiston_v1" / "model"))
    parser.add_argument("--skip-cv", action="store_true", help="Skip 5-fold cross-validation")
    parser.add_argument("--from-checkpoints", action="store_true", help="Load existing checkpoints from output-dir")
    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))

    dev_str = cfg.get("device", "auto")
    device = torch.device("cuda" if (dev_str == "auto" and torch.cuda.is_available()) else ("cpu" if dev_str == "auto" else dev_str))
    print(f"PyTorch {torch.__version__} | Device: {device}")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # STAGE 0: Load Fimiston Data, Cumulative Desurveying & Features
    # ==================================================================
    print("\n" + "=" * 70)
    print("STAGE 0: Fimiston Data Loading, Cumulative Desurveying & Features")
    print("=" * 70)
    data_cfg = cfg.get("data", {})
    df, area_label = load_fimiston_data(
        data_dir,
        filename=data_cfg.get("excel_filename"),
        sheet_name=data_cfg.get("sheet_name", "MasterSheet"),
        group_lithologies=data_cfg.get("group_lithologies", True),
        remove_shear_from_lithology=data_cfg.get("remove_shear_from_lithology", False),
        separate_felsic_volcano_sed=data_cfg.get("separate_felsic_volcano_sed", False),
    )
    print(f"Study Area: {area_label} | Raw intervals: {len(df):,}")

    collars_df = build_collar_table(df)
    print(f"Boreholes: {len(collars_df)}")

    topo_surface = TopographySurface(collars_df)
    comp_df = desurvey_fimiston_and_composite(df, step_m=data_cfg.get("composite_step_m", 2.0))
    comp_df = add_depth_features(comp_df, topo_surface)
    print(f"Composites ({data_cfg.get('composite_step_m', 2.0)} m): {len(comp_df):,}")

    comp_df, _, class_names = encode_labels(
        comp_df, min_holes_per_class=data_cfg.get("min_holes_per_class", 1)
    )
    num_classes = len(class_names)
    cover_mask, basement_mask = build_domain_masks(comp_df, class_names)
    color_map = {**FIMISTON_COLOR_MAP, **cfg.get("colors", {})}
    class_colors, disc_cmap, disc_norm = make_colormap(class_names, color_map=color_map)
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Composite Au_mean_ppm: min={comp_df['Au_mean_ppm'].min():.4f}, "
          f"mean={comp_df['Au_mean_ppm'].mean():.4f}, max={comp_df['Au_mean_ppm'].max():.2f} ppm")

    spatial_cfg = cfg.get("spatial", {})
    coords_raw = comp_df[["X", "Y", "Z"]].values.astype(np.float64)
    depth_raw = comp_df["Depth_Below_Surf"].values.astype(np.float64)
    y_all = comp_df["y"].values.astype(np.int64)
    y_strat_all = comp_df["y_strat"].values.astype(np.int64)
    au_all = comp_df["Au_mean_ppm"].values.astype(np.float32)
    holes_all = comp_df["Hole_ID"].values
    alt_all = encode_alteration(comp_df["Alteration"].values) if "Alteration" in comp_df.columns else np.zeros(len(comp_df), dtype=np.int64)
    vein_type_all = comp_df["Vein_type"].values.astype(np.int64) if "Vein_type" in comp_df.columns else np.zeros(len(comp_df), dtype=np.int64)
    vein_occ_all = comp_df["Vein_occurrence"].values.astype(np.float32) if "Vein_occurrence" in comp_df.columns else np.zeros(len(comp_df), dtype=np.float32)
    shear_all = comp_df["Shear_intensity"].values.astype(np.float32) if "Shear_intensity" in comp_df.columns else np.zeros(len(comp_df), dtype=np.float32)

    coord_encoder = CoordinateEncoder(coords_raw, depth_raw)
    coords_4d = coord_encoder.encode(coords_raw, depth_raw)
    coords_3d_norm = coords_4d[:, :3]

    k = spatial_cfg.get("k_neighbors", 32)
    aniso_z = spatial_cfg.get("aniso_z_scale", 2.0)
    aniso_z_strat = spatial_cfg.get("aniso_z_scale_strat", 6.0)
    training_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    ore_cutoff = float(training_cfg.get("ore_cutoff_ppm", 0.5))
    potential_cutoff = float(training_cfg.get("potential_cutoff_ppm", 1.0))
    use_geo_grade = bool(
        training_cfg.get("use_geological_grade_context", data_cfg.get("remove_shear_from_lithology", False))
    )
    grade_extra_full = (
        dict(ref_alt=alt_all, ref_vein_type=vein_type_all, ref_shear=shear_all)
        if use_geo_grade
        else {}
    )
    seg_groups = np.array([f"{h}_{int(d // 30.0)}" for h, d in zip(comp_df["Hole_ID"], comp_df["Depth_m"])])
    seg_splits = list(StratifiedGroupKFold(n_splits=training_cfg.get("n_folds", 5)).split(coords_4d, y_all, groups=seg_groups))

    # ==================================================================
    # STAGE 1: 5-Fold Hole-Grouped Cross-Validation (Lithology + Grade)
    # ==================================================================
    if not args.skip_cv and not args.from_checkpoints:
        print("\n" + "=" * 70)
        print("STAGE 1A: 5-Fold Hole-Grouped CV (Stratigraphy & Lithology)")
        print("=" * 70)
        cv_cfg = {**cfg, "spatial": {**spatial_cfg, "aniso_z_scale": aniso_z}}
        oof_strat, oof_lith_hier, cv_summary = run_cross_validation(
            coords_4d, coords_3d_norm, y_all, y_strat_all, holes_all,
            num_classes, cover_mask, basement_mask, cv_cfg, device,
        )
        cv_summary.to_csv(output_dir / "v3_hierarchical_cv_results.csv", index=False)
        print(cv_summary.to_string(index=False))

        cv_preds = oof_lith_hier.argmax(axis=1)
        cv_metrics = evaluate(y_all, cv_preds, class_names)
        strat_acc = float((oof_strat.argmax(1) == y_strat_all).mean() * 100)
        report_txt = print_report(y_all, cv_preds, class_names)
        (output_dir / "classification_report_v3.txt").write_text(report_txt)
        print("\nClassification Report (Hierarchical CV):")
        print(report_txt)

        print("\n" + "=" * 70)
        print(f"STAGE 1B: 5-Fold Hole-Grouped CV (3D Gold Grade, cutoff={ore_cutoff} ppm)")
        print("=" * 70)
        _, _, grade_cv_df = run_grade_cross_validation(
            coords_4d, coords_3d_norm, y_all, au_all, holes_all,
            num_classes, cfg, device,
            alt_all=alt_all if use_geo_grade else None,
            vein_type_all=vein_type_all if use_geo_grade else None,
            shear_all=shear_all if use_geo_grade else None,
        )
        grade_cv_df.to_csv(output_dir / "au_grade_cv_metrics.csv", index=False)
        print(grade_cv_df.to_string(index=False))

        print("\n" + "=" * 70)
        print("STAGE 1C: 5-Fold 30m Contiguous Segment-Block CV (All Lithology Classes)")
        print("=" * 70)
        oof_seg = np.zeros((len(y_all), num_classes), dtype=np.float32)
        seg_rows = []
        for s_i, (str_idx, sva_idx) in enumerate(seg_splits):
            str_tok, _, _ = build_knn_context(
                coords_3d_norm[str_idx], coords_3d_norm[str_idx], y_all[str_idx],
                k, num_classes, aniso_z, holes_all[str_idx], holes_all[str_idx], exclude_same_hole=True,
            )
            sva_tok, _, _ = build_knn_context(
                coords_3d_norm[sva_idx], coords_3d_norm[str_idx], y_all[str_idx],
                k, num_classes, aniso_z, exclude_same_hole=False,
            )
            sp, _ = train_model(
                coords_4d[str_idx], str_tok, y_all[str_idx],
                coords_4d[sva_idx], sva_tok, y_all[sva_idx],
                num_classes=num_classes, epochs=training_cfg.get("epochs_geo_model", 35),
                cfg=training_cfg, device=device, verbose=False,
            )
            oof_seg[sva_idx] = sp
            sm = evaluate(y_all[sva_idx], sp.argmax(axis=1), class_names)
            seg_rows.append({
                "Fold": s_i + 1,
                "Lith_Acc": f"{sm['accuracy']*100:.2f}%",
                "Macro_F1": f"{sm['macro_f1']:.4f}",
                "Kappa": f"{sm['kappa']:.4f}",
            })
        pd.DataFrame(seg_rows).to_csv(output_dir / "segment_block_cv_results.csv", index=False)
        seg_rep = print_report(y_all, oof_seg.argmax(axis=1), class_names)
        (output_dir / "classification_report_segment_cv.txt").write_text(seg_rep)
        print(seg_rep)

        _, _, grade_seg_df = run_grade_cross_validation(
            coords_4d, coords_3d_norm, y_all, au_all, holes_all,
            num_classes, cfg, device,
            alt_all=alt_all if use_geo_grade else None,
            vein_type_all=vein_type_all if use_geo_grade else None,
            shear_all=shear_all if use_geo_grade else None,
            fold_splits=seg_splits,
        )
        grade_seg_df.to_csv(output_dir / "au_grade_segment_cv_metrics.csv", index=False)
        print("Segment-Block Grade CV:")
        print(grade_seg_df.to_string(index=False))
    else:
        cv_csv = output_dir / "v3_hierarchical_cv_results.csv"
        if args.from_checkpoints and cv_csv.exists():
            prev_cv = pd.read_csv(cv_csv)
            strat_acc = float(prev_cv["Strat_Acc"].str.rstrip("%").astype(float).mean())
            cv_metrics = {
                "accuracy": float(prev_cv["Lith_Acc"].str.rstrip("%").astype(float).mean()) / 100.0,
                "macro_f1": float(prev_cv["Macro_F1"].astype(float).mean()),
            }
        else:
            cv_metrics = {"accuracy": 0.0, "macro_f1": 0.0}
            strat_acc = 0.0

    # ==================================================================
    # STAGE 2: Train or Load Stratigraphy, Lithology & Gold Grade Models
    # ==================================================================
    print("\n" + "=" * 70)
    print("STAGE 2: Stratigraphy, Lithology & Gold Grade Models")
    print("=" * 70)
    strat_ckpt = output_dir / "strat_model_v3.pt"
    lith_ckpt = output_dir / "lith_model_v3.pt"
    grade_ckpt = output_dir / "au_grade_model_v3.pt"

    if args.from_checkpoints and strat_ckpt.exists() and lith_ckpt.exists() and grade_ckpt.exists():
        print(f"Loading existing model checkpoints from {output_dir}...")
        m_kwargs = dict(
            coord_dim=coords_4d.shape[1],
            d_model=training_cfg.get("d_model", 128),
            n_heads=training_cfg.get("n_heads", 4),
            rff_dim=training_cfg.get("rff_dim", 64),
            rff_scale=training_cfg.get("rff_scale", 2.0),
            caps_dim=training_cfg.get("caps_dim", 16),
            routing_iters=training_cfg.get("routing_iters", 3),
            dropout=training_cfg.get("dropout", 0.15),
        )
        strat_model = GeoResAttnCapsNetPlus(token_dim=8, num_classes=2, **m_kwargs).to(device)
        strat_model.load_state_dict(torch.load(strat_ckpt, map_location=device))
        strat_model.eval()

        lith_model = GeoResAttnCapsNetPlus(token_dim=6 + num_classes, num_classes=num_classes, **m_kwargs).to(device)
        lith_model.load_state_dict(torch.load(lith_ckpt, map_location=device))
        lith_model.eval()

        grade_tok_dim = 6 + num_classes + (12 if use_geo_grade else 2)
        grade_model = GeoGradeResAttnNet(
            coord_dim=coords_4d.shape[1],
            token_dim=grade_tok_dim,
            d_model=training_cfg.get("d_model", 128),
            n_heads=training_cfg.get("n_heads", 4),
            rff_dim=training_cfg.get("rff_dim", 64),
            rff_scale=training_cfg.get("rff_scale", 2.0),
            dropout=training_cfg.get("dropout", 0.15),
        ).to(device)
        grade_model.load_state_dict(torch.load(grade_ckpt, map_location=device))
        grade_model.eval()
        print("Loaded all 3 checkpoints successfully.")
    else:
        # Use 30m segment-block split across all 42 holes so every lithology is present in Stage 2 train & val
        tr_f, va_f = seg_splits[0]

        print("Training Stage 1 (Regolith Cover / Archean Basement)...")
        full_tok_s, _, _ = build_knn_context(
            coords_3d_norm, coords_3d_norm, y_strat_all,
            k, 2, aniso_z_strat, holes_all, holes_all, exclude_same_hole=True,
        )
        _, strat_model = train_model(
            coords_4d[tr_f], full_tok_s[tr_f], y_strat_all[tr_f],
            coords_4d[va_f], full_tok_s[va_f], y_strat_all[va_f],
            num_classes=2, epochs=training_cfg.get("epochs_strat", 25),
            cfg=training_cfg, device=device,
        )

        print("Training Stage 2A (Multi-class Fimiston Lithology)...")
        full_tok_l, _, _ = build_knn_context(
            coords_3d_norm, coords_3d_norm, y_all,
            k, num_classes, aniso_z, holes_all, holes_all, exclude_same_hole=True,
        )
        _, lith_model = train_model(
            coords_4d[tr_f], full_tok_l[tr_f], y_all[tr_f],
            coords_4d[va_f], full_tok_l[va_f], y_all[va_f],
            num_classes=num_classes, epochs=training_cfg.get("epochs_geo_model", 35),
            cfg=training_cfg, device=device,
        )

        print(f"Training Stage 2B (3D Gold Grade Au_mean_ppm Estimator, cutoff={ore_cutoff} ppm)...")
        full_tok_g, full_idw_g = build_grade_knn_context(
            coords_3d_norm, coords_3d_norm, y_all, au_all,
            k, num_classes, aniso_z, holes_all, holes_all,
            exclude_same_hole=True, ore_cutoff_ppm=ore_cutoff, **grade_extra_full,
        )
        _, _, grade_model = train_grade_model(
            coords_4d[tr_f], full_tok_g[tr_f], full_idw_g[tr_f], au_all[tr_f],
            coords_4d[va_f], full_tok_g[va_f], full_idw_g[va_f], au_all[va_f],
            epochs=training_cfg.get("epochs_grade_model", 35),
            cfg=training_cfg, device=device, ore_cutoff_ppm=ore_cutoff,
        )

        print("Fine-tuning all final models on 100% of borehole data...")
        ft_epochs = training_cfg.get("epochs_finetune", 8)
        strat_model = finetune_on_all(
            strat_model, coords_4d, full_tok_s, y_strat_all, 2, training_cfg, device, ft_epochs
        )
        lith_model = finetune_on_all(
            lith_model, coords_4d, full_tok_l, y_all, num_classes, training_cfg, device, ft_epochs
        )
        grade_model = finetune_grade_on_all(
            grade_model, coords_4d, full_tok_g, full_idw_g, au_all, training_cfg, device, ft_epochs, ore_cutoff
        )

        torch.save(strat_model.state_dict(), strat_ckpt)
        torch.save(lith_model.state_dict(), lith_ckpt)
        torch.save(grade_model.state_dict(), grade_ckpt)
        print("Saved checkpoints: strat_model_v3.pt, lith_model_v3.pt, au_grade_model_v3.pt")

    # ==================================================================
    # STAGE 3: 3D Volume Prediction (Lithology + Au Grade) & Conditioning
    # ==================================================================
    print("\n" + "=" * 70)
    print("STAGE 3: 3D Volume Prediction (Lithology + Au Grade) & Conditioning")
    print("=" * 70)
    grid_cfg = cfg.get("grid", {})
    pp_cfg = cfg.get("postprocessing", {})

    gx, gy, gz, grid_xyz, grid_dims = build_fimiston_3d_grid(comp_df, collars_df, cfg)
    nx, ny, nz = grid_dims
    print(f"Core 3D block: {nx}x{ny}x{nz} = {len(grid_xyz):,} voxels")

    max_support_xy = float(grid_cfg.get("max_support_dist_m", 550.0))
    max_support_z = float(grid_cfg.get("max_support_z_m", 260.0))
    topo_2d, dist_xy_2d, valid_mask_3d = compute_fimiston_masks(
        gx, gy, gz, topo_surface, coords_raw, max_support_xy, max_support_z
    )
    valid_flat = valid_mask_3d.ravel()
    print(f"Data-supported voxels: {valid_flat.sum():,} ({100*valid_flat.mean():.1f}%) — predicting supported voxels only")

    _, _, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_depth = np.maximum(0.0, np.repeat(topo_2d[:, :, None], nz, axis=2).ravel() - ZZ.ravel())
    grid_4d_valid = coord_encoder.encode(grid_xyz[valid_flat], grid_depth[valid_flat])
    grid_3d_valid = grid_4d_valid[:, :3]

    print("Building k-NN contexts for supported 3D voxels...")
    g_tok_s, _, _ = build_knn_context(grid_3d_valid, coords_3d_norm, y_strat_all, k, 2, aniso_z_strat)
    g_tok_l, _, _ = build_knn_context(grid_3d_valid, coords_3d_norm, y_all, k, num_classes, aniso_z)
    g_tok_g, g_idw_g = build_grade_knn_context(
        grid_3d_valid, coords_3d_norm, y_all, au_all, k, num_classes, aniso_z,
        ore_cutoff_ppm=ore_cutoff, **grade_extra_full,
    )

    print("Predicting Cover/Basement probabilities...")
    strat_probs_v = predict_volume(strat_model, grid_4d_valid, g_tok_s, device, deterministic=True)

    mc_passes = pp_cfg.get("mc_dropout_passes", 10)
    print(f"Predicting lithology probabilities ({mc_passes} MC-Dropout passes)...")
    lith_probs_v = predict_volume(lith_model, grid_4d_valid, g_tok_l, device, mc_passes=mc_passes)

    print(f"Predicting 3D Au grade (ppm) & uncertainty ({mc_passes} MC-Dropout passes)...")
    max_au_cap = float(np.max(au_all))
    au_pred_v, au_std_v, ore_prob_v = predict_grade_volume(
        grade_model, grid_4d_valid, g_tok_g, g_idw_g, device,
        mc_passes=mc_passes, max_au_cap=max_au_cap,
    )

    # Scatter supported-voxel predictions back to full 3D grid
    strat_probs = np.zeros((len(grid_xyz), 2), dtype=np.float32)
    strat_probs[:, 1] = 1.0
    strat_probs[valid_flat] = strat_probs_v

    lith_probs_mean = np.full((len(grid_xyz), num_classes), 1.0 / num_classes, dtype=np.float32)
    lith_probs_mean[valid_flat] = lith_probs_v

    au_pred_flat = np.zeros(len(grid_xyz), dtype=np.float32)
    au_pred_flat[valid_flat] = au_pred_v
    au_std_flat = np.zeros(len(grid_xyz), dtype=np.float32)
    au_std_flat[valid_flat] = au_std_v
    ore_prob_flat = np.zeros(len(grid_xyz), dtype=np.float32)
    ore_prob_flat[valid_flat] = ore_prob_v

    print("Applying hierarchical domain gating...")
    hier_probs = apply_hierarchical_gate(lith_probs_mean, strat_probs, cover_mask, basement_mask)
    prob_vol = hier_probs.reshape(nx, ny, nz, num_classes)
    base_prob_vol = strat_probs[:, 1].reshape(nx, ny, nz)
    entropy_vol = compute_entropy(prob_vol, num_classes)

    sigma = tuple(pp_cfg.get("smooth_sigma", [1.0, 1.0, 0.8]))
    min_comp = pp_cfg.get("min_component_voxels", 8)
    smooth_prob, clean_vol = smooth_and_clean(prob_vol, num_classes, sigma, min_comp)
    smooth_base_prob = gaussian_filter(base_prob_vol, sigma=sigma)

    # Indicator-guided conditional expectation + anisotropic 3-D linear IDW blend
    # (prevents log-space geometric-mean bias and boundary NaN dilution)
    scale_idw = np.array([1.0, 1.0, aniso_z], dtype=np.float64)
    tree_idw = cKDTree(coords_raw * scale_idw)
    d_idw, i_idw = tree_idw.query(grid_xyz[valid_flat] * scale_idw, k=16)
    w_idw = 1.0 / (d_idw + 15.0) ** 2.0
    w_idw /= np.maximum(w_idw.sum(axis=1, keepdims=True), 1e-12)
    idw_lin_vol = np.zeros(valid_mask_3d.shape, dtype=np.float32)
    idw_lin_flat = np.zeros(len(grid_xyz), dtype=np.float32)
    idw_lin_flat[valid_flat] = (w_idw * au_all[i_idw]).sum(axis=1).astype(np.float32)
    idw_lin_vol = idw_lin_flat.reshape(nx, ny, nz)

    au_raw_vol = np.nan_to_num(au_pred_flat.reshape(nx, ny, nz), nan=0.0)
    ore_raw_vol = np.nan_to_num(ore_prob_flat.reshape(nx, ny, nz), nan=0.0)
    # Prior-odds calibration for BCEWithLogitsLoss pos_weight so P(ore) matches empirical base rate
    pos_rate = max(float((au_all >= ore_cutoff).mean()), 0.02)
    pos_w = (1.0 - pos_rate) / pos_rate
    ore_cal_vol = ore_raw_vol / np.maximum(ore_raw_vol + (1.0 - ore_raw_vol) * pos_w, 1e-8)
    ore_mean_grade = float(au_all[au_all >= ore_cutoff].mean()) if (au_all >= ore_cutoff).any() else ore_cutoff
    boost_w = np.clip((ore_cal_vol - 0.20) / 0.80, 0.0, 1.0)
    neural_exp_vol = (1.0 - boost_w) * au_raw_vol + boost_w * np.maximum(
        au_raw_vol, ore_mean_grade * ore_cal_vol
    )
    comb_au_vol = np.where(valid_mask_3d, 0.45 * neural_exp_vol + 0.55 * idw_lin_vol, 0.0).astype(np.float32)

    # NaN-aware linear-space Gaussian smoothing
    grade_sigma = tuple(pp_cfg.get("grade_smooth_sigma", [0.7, 0.7, 0.5]))
    v_f = valid_mask_3d.astype(np.float32)
    den_g = gaussian_filter(v_f, sigma=grade_sigma)
    smooth_au_vol = np.where(
        valid_mask_3d & (den_g > 1e-4),
        np.clip(gaussian_filter(comb_au_vol, sigma=grade_sigma) / np.maximum(den_g, 1e-6), 0.0, max_au_cap),
        np.nan,
    ).astype(np.float32)
    au_std_vol = au_std_flat.reshape(nx, ny, nz)
    ore_prob_vol = np.where(
        valid_mask_3d & (den_g > 1e-4),
        gaussian_filter(np.where(valid_mask_3d, ore_cal_vol, 0.0), sigma=grade_sigma) / np.maximum(den_g, 1e-6),
        np.nan,
    ).astype(np.float32)

    masked_vol, masked_entropy = apply_masks(clean_vol, valid_mask_3d, entropy_vol)
    masked_au_vol = smooth_au_vol.copy()
    masked_au_std_vol = np.where(valid_mask_3d, au_std_vol, np.nan).astype(np.float32)
    masked_ore_prob_vol = ore_prob_vol.copy()

    # Exact borehole conditioning on core grid
    masked_vol, masked_au_vol, bh_core_before, bh_core_after = condition_voxels_lith_and_grade(
        masked_vol, masked_au_vol, comp_df, gx, gy, gz
    )
    # Ensure conditioned borehole voxels are marked valid
    valid_mask_3d = valid_mask_3d | (masked_vol >= 0)
    masked_au_vol = np.where(valid_mask_3d, masked_au_vol, np.nan).astype(np.float32)

    # Gold Zone volume: 0=Barren (<1.0), 1=Potential (1.0-2.0), 2=Prospect (>=2.0), -1=Masked
    gold_zone_names = ["Barren", "Potential", "Prospect"]
    gold_zone_vol = np.full(masked_vol.shape, -1, dtype=np.int16)
    v_ok = valid_mask_3d & (~np.isnan(masked_au_vol))
    gold_zone_vol[v_ok] = 0
    gold_zone_vol[v_ok & (masked_au_vol >= potential_cutoff)] = 1
    gold_zone_vol[v_ok & (masked_au_vol >= ore_cutoff)] = 2

    # 3-D Vein Occurrence & Vein Type volumes (0=No Vein, 1=Quartz, 2=Carbonate, 3=Quartz-Carbonate)
    d_v, i_v = tree_idw.query(grid_xyz[valid_flat] * scale_idw, k=16)
    w_v = 1.0 / (d_v + 15.0) ** 2.0
    w_v /= np.maximum(w_v.sum(axis=1, keepdims=True), 1e-12)
    vein_occ_flat = np.full(len(grid_xyz), np.nan, dtype=np.float32)
    vein_occ_flat[valid_flat] = (w_v * vein_occ_all[i_v]).sum(axis=1).astype(np.float32)
    vein_occ_vol = vein_occ_flat.reshape(nx, ny, nz)

    vein_probs_v = np.column_stack([(w_v * (vein_type_all[i_v] == vt)).sum(axis=1) for vt in range(4)])
    vein_type_flat = np.full(len(grid_xyz), -1, dtype=np.int16)
    vein_type_flat[valid_flat] = vein_probs_v.argmax(axis=1).astype(np.int16)
    vein_type_vol = vein_type_flat.reshape(nx, ny, nz)

    unconf_z = extract_unconformity_surface(
        smooth_base_prob, gx, gy, gz, topo_2d, dist_xy_2d, max_support_xy
    )

    # 2x Upsampling for crisp 3D visualizations & borehole conditioning
    upsample = int(grid_cfg.get("upsample_factor", 2))
    print(f"Applying {upsample}x cubic-spline upsampling for smooth 3D visuals...")
    if upsample > 1:
        hi_prob = np.stack([zoom(smooth_prob[..., c], zoom=upsample, order=3) for c in range(num_classes)], axis=-1)
        hi_base_p = zoom(smooth_base_prob, zoom=upsample, order=3)
        hi_gx = np.linspace(gx[0], gx[-1], hi_prob.shape[0])
        hi_gy = np.linspace(gy[0], gy[-1], hi_prob.shape[1])
        hi_gz = np.linspace(gz[0], gz[-1], hi_prob.shape[2])
        hi_valid = zoom(valid_mask_3d.astype(np.float32), zoom=upsample, order=1) >= 0.5
        hi_vol = np.where(hi_valid, hi_prob.argmax(axis=-1), -1).astype(np.int16)
        hi_au_num = zoom(np.nan_to_num(masked_au_vol, nan=0.0), zoom=upsample, order=1)
        hi_au_vol = np.where(hi_valid, np.clip(hi_au_num, 0.0, max_au_cap), np.nan).astype(np.float32)
        hi_vt_probs = np.stack([
            zoom(np.where(valid_mask_3d & (vein_type_vol == vt), 1.0, 0.0).astype(np.float32), zoom=upsample, order=1)
            for vt in range(4)
        ], axis=-1)
        hi_vein_type = np.where(hi_valid, hi_vt_probs.argmax(axis=-1), -1).astype(np.int16)
    else:
        hi_prob, hi_base_p = smooth_prob, smooth_base_prob
        hi_gx, hi_gy, hi_gz = gx, gy, gz
        hi_valid = valid_mask_3d
        hi_vol = masked_vol.copy()
        hi_au_vol = masked_au_vol.copy()
        hi_vein_type = vein_type_vol.copy()

    hi_vol, hi_au_vol, bh_honor_before, bh_honor_after = condition_voxels_lith_and_grade(
        hi_vol, hi_au_vol, comp_df, hi_gx, hi_gy, hi_gz
    )
    # Condition hi_vein_type and vein_type_vol to borehole vein logs
    for target_vt, t_gx, t_gy, t_gz in [(vein_type_vol, gx, gy, gz), (hi_vein_type, hi_gx, hi_gy, hi_gz)]:
        b_ix = np.clip(np.round((comp_df["X"].values - t_gx[0]) / (t_gx[1] - t_gx[0])).astype(int), 0, len(t_gx) - 1)
        b_iy = np.clip(np.round((comp_df["Y"].values - t_gy[0]) / (t_gy[1] - t_gy[0])).astype(int), 0, len(t_gy) - 1)
        b_iz = np.clip(np.round((comp_df["Z"].values - t_gz[0]) / (t_gz[1] - t_gz[0])).astype(int), 0, len(t_gz) - 1)
        vt_agg = pd.DataFrame({"ix": b_ix, "iy": b_iy, "iz": b_iz, "vt": vein_type_all}).groupby(["ix", "iy", "iz"], as_index=False).agg(vt_mode=("vt", lambda s: int(s.value_counts().index[0])))
        target_vt[vt_agg["ix"].values, vt_agg["iy"].values, vt_agg["iz"].values] = vt_agg["vt_mode"].values

    print(f"Core borehole honor: {bh_core_before:.1f}% -> {bh_core_after:.1f}% | "
          f"Upsampled honor: {bh_honor_before:.1f}% -> {bh_honor_after:.1f}%")

    vein_type_names = [VEIN_TYPE_NAMES[i] for i in range(4)]

    # Save complete 3D model NPZ
    np.savez_compressed(
        output_dir / "voxel_model_3d_v3.npz",
        gx=gx, gy=gy, gz=gz,
        masked_vol=masked_vol,
        smooth_prob=smooth_prob,
        entropy_vol=masked_entropy,
        topo_2d=topo_2d,
        unconf_z=unconf_z,
        dist_xy_2d=dist_xy_2d,
        valid_mask_3d=valid_mask_3d,
        class_names=np.array(class_names),
        au_grade_vol=masked_au_vol,
        au_std_vol=masked_au_std_vol,
        ore_prob_vol=masked_ore_prob_vol,
        gold_zone_vol=gold_zone_vol,
        gold_zone_names=np.array(gold_zone_names),
        vein_occ_vol=vein_occ_vol,
        vein_type_vol=vein_type_vol,
        hi_vein_type=hi_vein_type,
        vein_type_names=np.array(vein_type_names),
        ore_cutoff_ppm=np.array([ore_cutoff], dtype=np.float32),
        potential_cutoff_ppm=np.array([potential_cutoff], dtype=np.float32),
        hi_gx=hi_gx, hi_gy=hi_gy, hi_gz=hi_gz,
        hi_vol=hi_vol, hi_au_vol=hi_au_vol,
    )
    print(f"Saved 3D voxel model to {output_dir / 'voxel_model_3d_v3.npz'}")

    # ==================================================================
    # STAGE 4: Standard 2D/3D Visualizations & 7-Rule Compliance Report
    # ==================================================================
    print("\n" + "=" * 70)
    print("STAGE 4: Generating Standard 3D Visuals & Compliance Audit")
    print("=" * 70)

    # Center cross-sections & fence on the mineralized core (deep holes) instead of shallow IAC corner
    ore_comp = comp_df[comp_df["Au_mean_ppm"] >= ore_cutoff]
    if len(ore_comp) == 0:
        ore_comp = comp_df[comp_df["Au_mean_ppm"] >= 0.5]
    if len(ore_comp) > 0:
        focus_xy = (float(ore_comp["X"].median()), float(ore_comp["Y"].median()))
    else:
        focus_xy = (float(collars_df["Easting"].median()), float(collars_df["Northing"].median()))
    focus_collars = pd.DataFrame({
        "Hole_ID": ["FOCUS"],
        "Easting": [focus_xy[0]],
        "Northing": [focus_xy[1]],
    })

    band_m = float(pp_cfg.get("slice_borehole_band_m", 250.0))
    plot_cross_sections(
        hi_vol, hi_gx, hi_gy, hi_gz, hi_base_p,
        comp_df, collars_df,
        masked_entropy, gx, gy, class_names, class_colors, disc_cmap, disc_norm,
        output_dir, band_m, focus_xy=focus_xy,
    )

    build_interactive_3d_layers(
        hi_prob, hi_valid, hi_gx, hi_gy, hi_gz,
        unconf_z, comp_df, class_names, class_colors,
        area_label, output_dir, gx_mesh=gx, gy_mesh=gy,
    )
    build_interactive_3d_fence(
        hi_vol, hi_gx, hi_gy, hi_gz, gx, gy, unconf_z,
        comp_df, collars_df, class_names, class_colors,
        area_label, output_dir, focus_xy=focus_xy,
    )
    plot_fence_and_unconformity(
        hi_vol, hi_gx, hi_gy, hi_gz, gx, gy, unconf_z,
        class_names, class_colors, disc_cmap, disc_norm,
        focus_collars, output_dir,
    )

    infill_df = compute_infill_targets(masked_entropy, gx, gy)
    infill_df.to_csv(output_dir / "infill_drill_targets_v3.csv", index=False)

    raw_outliers = count_isolated_voxels(
        np.where(valid_mask_3d, prob_vol.argmax(axis=-1), -1), num_classes, min_comp
    )
    clean_outliers = count_isolated_voxels(masked_vol, num_classes, min_comp)
    pure_cover = [i for i in range(num_classes) if cover_mask[i] > 0.5 and basement_mask[i] < 0.5]
    below_unconf = hi_valid & (hi_base_p >= 0.5)
    rule1_viol = (
        float(np.isin(hi_vol[below_unconf], pure_cover).mean() * 100)
        if below_unconf.sum() > 0 and len(pure_cover) > 0
        else 0.0
    )

    below_topo = gz[None, None, :] <= topo_2d[:, :, None]
    air_masked = int((~below_topo).sum())
    undrilled_masked = int((below_topo & (~valid_mask_3d)).sum())
    depth_floor = float(comp_df["Depth_Below_Surf"].quantile(0.95))

    compliance_df = generate_compliance_report(
        metrics={
            "strat_acc": strat_acc,
            "rule1_violation_pct": rule1_viol,
            "raw_outliers": raw_outliers,
            "clean_outliers": clean_outliers,
            "min_component_voxels": min_comp,
            "cv_accuracy": cv_metrics.get("accuracy", 0.0),
            "cv_macro_f1": cv_metrics.get("macro_f1", 0.0),
            "n_folds": training_cfg.get("n_folds", 5),
            "aniso_z_scale": aniso_z,
            "air_voxels_masked": air_masked,
            "undrilled_masked": undrilled_masked,
            "supported_voxels": int(valid_mask_3d.sum()),
            "max_support_dist_m": max_support_xy,
            "depth_floor": depth_floor,
            "bh_honor_before": bh_honor_before,
            "bh_honor_after": bh_honor_after,
            "bh_core_count": len(comp_df),
            "mc_passes": mc_passes,
            "mean_entropy": float(np.nanmean(masked_entropy)),
        },
        output_dir=output_dir,
    )
    print(compliance_df.to_string(index=False))

    elapsed = (time.time() - t_start) / 60
    print(f"\n{'=' * 70}")
    print(f"Fimiston 3D Pipeline complete in {elapsed:.2f} minutes.")
    print(f"All outputs saved to: {output_dir}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
