"""
Run the 5-Layer Blind-Hole 3D Cross-Check & Multi-Baseline Benchmark Suite.

Usage:
    python scripts/run_validation_crosscheck.py \
        --config configs/grouped_mt_sears_config.yaml \
        --output-dir outputs_validation
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.loader import (
    load_and_clean,
    build_collar_table,
    TopographySurface,
    desurvey_and_composite,
    add_depth_features,
)
from src.data.labels import encode_labels, build_domain_masks, make_colormap
from src.data.features import CoordinateEncoder, build_knn_context
from src.models.gating import apply_hierarchical_gate
from src.training.trainer import train_model
from src.postprocessing.volume import (
    build_3d_grid,
    compute_masks,
    predict_volume,
    smooth_and_clean,
    apply_masks,
    compute_entropy,
    extract_unconformity_surface,
    upsample_volume,
)
from src.training.validation_suite import (
    split_blind_holes,
    run_classical_baselines,
    summarize_benchmarks,
    evaluate_blind_3d_volume,
    compute_uncertainty_calibration,
    audit_stratigraphic_columns,
    plot_blind_validation_figures,
)


def main():
    parser = argparse.ArgumentParser(description="Blind-Hole 3D Model Cross-Check")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "grouped_mt_sears_config.yaml"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "paterson" / "validation"))
    parser.add_argument("--test-size", type=float, default=0.20)
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dev_str = cfg.get("device", "auto")
    device = torch.device("cuda" if (dev_str == "auto" and torch.cuda.is_available()) else (dev_str if dev_str != "auto" else "cpu"))

    data_cfg = cfg.get("data", {})
    spatial_cfg = cfg.get("spatial", {})
    training_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    grid_cfg = cfg.get("grid", {})
    pp_cfg = cfg.get("postprocessing", {})

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load intervals & split boreholes BEFORE fitting topography/encoders
    df, area_label = load_and_clean(
        PROJECT_ROOT / "data",
        filename=data_cfg.get("excel_filename", "Mastersheet_Paterson_geology_grouped_aligned.xlsx"),
        sheet_name=data_cfg.get("sheet_name", "Common_Only"),
        study_mode=cfg.get("study_mode", "MT_SEARS"),
    )

    all_collars = build_collar_table(df)
    tr_hole_idx, blind_hole_idx = split_blind_holes(all_collars["Hole_ID"].values, test_size=args.test_size, seed=seed)
    tr_hole_ids = set(all_collars["Hole_ID"].values[tr_hole_idx])
    blind_hole_ids = set(all_collars["Hole_ID"].values[blind_hole_idx])

    df_tr = df[df["Hole_ID"].isin(tr_hole_ids)].copy()
    df_blind = df[df["Hole_ID"].isin(blind_hole_ids)].copy()
    tr_collars = build_collar_table(df_tr)
    blind_collars = build_collar_table(df_blind)

    print(f"Blind-Hole Holdout: {len(tr_collars)} model holes | {len(blind_collars)} strictly blind test holes")

    # Fit topography ONLY on 80% modeling collars
    topo_tr = TopographySurface(tr_collars)
    comp_all = desurvey_and_composite(df, step_m=data_cfg.get("composite_step_m", 5.0))
    comp_all = add_depth_features(comp_all, topo_tr)
    # Use true collar RL for blind depth-to-surface comparison reference where needed
    comp_all, _, class_names = encode_labels(comp_all, min_holes_per_class=data_cfg.get("min_holes_per_class", 5))
    num_classes = len(class_names)
    class_colors, disc_cmap, disc_norm = make_colormap(class_names, color_map=cfg.get("colors"))

    is_tr = comp_all["Hole_ID"].isin(tr_hole_ids).values
    is_blind = ~is_tr
    comp_tr = comp_all[is_tr].copy()
    comp_blind = comp_all[is_blind].copy()

    # Domain masks computed strictly from 80% training holes
    cover_mask, basement_mask = build_domain_masks(comp_tr, class_names)

    # Coordinate encoder fitted strictly on 80% training composites
    coord_enc = CoordinateEncoder(comp_tr[["X", "Y", "Z"]].values, comp_tr["Depth_Below_Surf"].values)
    tr_4d = coord_enc.encode(comp_tr[["X", "Y", "Z"]].values, comp_tr["Depth_Below_Surf"].values)
    blind_4d = coord_enc.encode(comp_blind[["X", "Y", "Z"]].values, comp_blind["Depth_Below_Surf"].values)

    tr_y = comp_tr["y"].values.astype(np.int64)
    tr_ys = comp_tr["y_strat"].values.astype(np.int64)
    tr_holes = comp_tr["Hole_ID"].values
    blind_y = comp_blind["y"].values.astype(np.int64)
    blind_ys = comp_blind["y_strat"].values.astype(np.int64)

    k = spatial_cfg.get("k_neighbors", 32)
    aniso_z = spatial_cfg.get("aniso_z_scale", 8.0)

    # Internal val split inside the 80% train holes for early stopping
    in_tr_i, in_va_i = split_blind_holes(tr_holes, test_size=0.15, seed=seed + 1)

    # Build k-NN contexts (train uses exclude_same_hole=True; blind queries ONLY 80% train holes)
    tr_tok_s, _, _ = build_knn_context(tr_4d[:, :3], tr_4d[:, :3], tr_ys, k, 2, aniso_z, tr_holes, tr_holes, exclude_same_hole=True)
    blind_tok_s, _, _ = build_knn_context(blind_4d[:, :3], tr_4d[:, :3], tr_ys, k, 2, aniso_z, exclude_same_hole=False)

    tr_tok_l, tr_tab_l, _ = build_knn_context(tr_4d[:, :3], tr_4d[:, :3], tr_y, k, num_classes, aniso_z, tr_holes, tr_holes, exclude_same_hole=True)
    blind_tok_l, blind_tab_l, blind_idw_l = build_knn_context(blind_4d[:, :3], tr_4d[:, :3], tr_y, k, num_classes, aniso_z, exclude_same_hole=False)

    # 2. Train Stage 1 & Stage 2 on 80% holes
    print("Training Stage 1 (Cover/Basement) on 80% holes...")
    _, strat_model = train_model(
        tr_4d[in_tr_i], tr_tok_s[in_tr_i], tr_ys[in_tr_i],
        tr_4d[in_va_i], tr_tok_s[in_va_i], tr_ys[in_va_i],
        num_classes=2, epochs=training_cfg.get("epochs_strat", 18),
        cfg=training_cfg, device=device, verbose=False,
    )

    print("Training Stage 2 (Lithology) on 80% holes...")
    _, lith_model = train_model(
        tr_4d[in_tr_i], tr_tok_l[in_tr_i], tr_y[in_tr_i],
        tr_4d[in_va_i], tr_tok_l[in_va_i], tr_y[in_va_i],
        num_classes=num_classes, epochs=training_cfg.get("epochs_geo_model", 24),
        cfg=training_cfg, device=device, verbose=False,
    )

    # Point predictions on strictly blind holes
    blind_strat_p = predict_volume(strat_model, blind_4d, blind_tok_s, device, deterministic=True)
    blind_lith_raw = predict_volume(lith_model, blind_4d, blind_tok_l, device, mc_passes=pp_cfg.get("mc_dropout_passes", 6))
    blind_lith_hier = apply_hierarchical_gate(blind_lith_raw, blind_strat_p, cover_mask, basement_mask)

    strat_blind_acc = float((blind_strat_p.argmax(1) == blind_ys).mean() * 100.0)
    print(f"Blind-Hole Stage 1 (Cover/Basement) Accuracy: {strat_blind_acc:.2f}%")

    # 3. Classical baselines on identical 80%/20% split
    print("Running classical 3D baselines (IDW, Random Forest, HistGradientBoosting)...")
    baseline_probs = run_classical_baselines(tr_4d, tr_tab_l, tr_y, blind_4d, blind_tab_l, blind_idw_l, seed=seed)
    baseline_probs["Geo-ResAttnCapsNet+ v3 (Ungated)"] = blind_lith_raw
    baseline_probs["Geo-ResAttnCapsNet+ v3 (Hierarchical)"] = blind_lith_hier

    bench_df = summarize_benchmarks(blind_y, baseline_probs, class_names)

    # 4. Build unconditioned 3D volume from 80% holes ONLY
    print("Reconstructing unconditioned 3D volume from 80% holes...")
    gx, gy, gz, grid_xyz, grid_dims = build_3d_grid(tr_collars, cfg)
    nx, ny, nz = grid_dims
    max_support_dist = grid_cfg.get("max_support_dist_m", 850.0)
    topo_2d, dist_xy_2d, valid_mask_3d = compute_masks(
        gx, gy, gz, topo_tr, tr_collars[["Easting", "Northing"]].values, max_support_dist,
    )
    _, _, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_depth = np.maximum(0.0, np.repeat(topo_2d[:, :, None], nz, axis=2).ravel() - ZZ.ravel())
    grid_4d = coord_enc.encode(grid_xyz, grid_depth)

    g_tok_s, _, _ = build_knn_context(grid_4d[:, :3], tr_4d[:, :3], tr_ys, k, 2, aniso_z)
    g_tok_l, _, _ = build_knn_context(grid_4d[:, :3], tr_4d[:, :3], tr_y, k, num_classes, aniso_z)

    g_strat_p = predict_volume(strat_model, grid_4d, g_tok_s, device, deterministic=True)
    g_lith_p = predict_volume(lith_model, grid_4d, g_tok_l, device, mc_passes=pp_cfg.get("mc_dropout_passes", 6))
    g_hier_p = apply_hierarchical_gate(g_lith_p, g_strat_p, cover_mask, basement_mask)

    prob_vol = g_hier_p.reshape(nx, ny, nz, num_classes)
    base_prob_vol = g_strat_p[:, 1].reshape(nx, ny, nz)
    sigma = tuple(pp_cfg.get("smooth_sigma", [1.0, 1.0, 0.7]))
    min_comp = pp_cfg.get("min_component_voxels", 6)
    smooth_prob, clean_vol = smooth_and_clean(prob_vol, num_classes, sigma, min_comp)
    smooth_base_prob = gaussian_filter(base_prob_vol, sigma=sigma)
    unconf_z = extract_unconformity_surface(smooth_base_prob, gx, gy, gz, topo_2d, dist_xy_2d, max_support_dist)

    hi_prob, hi_base_p, hi_gx, hi_gy, hi_gz, hi_valid, hi_vol = upsample_volume(
        smooth_prob, smooth_base_prob, topo_2d, dist_xy_2d,
        gx, gy, gz, grid_cfg.get("upsample_factor", 2), max_support_dist,
    )

    # 5. Evaluate *unconditioned* 3D voxel grid & unconformity surface at hidden blind holes
    blind_3d_summary, blind_eval_df, unconf_df = evaluate_blind_3d_volume(
        comp_blind, blind_collars, hi_vol, hi_prob, hi_gx, hi_gy, hi_gz,
        gx, gy, unconf_z, topo_2d, class_names,
    )

    # Append 3D Grid row to benchmark table
    bench_df = pd.concat([
        bench_df,
        pd.DataFrame([{
            "Model": "Reconstructed 3D Voxel Grid (Unconditioned)",
            "Accuracy (%)": round(blind_3d_summary["blind_voxel_acc"] * 100.0, 2),
            "Balanced Acc (%)": round(blind_3d_summary["blind_voxel_bal_acc"] * 100.0, 2),
            "Macro F1": round(blind_3d_summary["blind_voxel_macro_f1"], 4),
            "Weighted F1": round(blind_3d_summary["blind_voxel_weighted_f1"], 4),
            "Cohen Kappa": round(blind_3d_summary["blind_voxel_kappa"], 4),
        }]),
    ], ignore_index=True)

    # 6. Uncertainty calibration & stratigraphic column realism audit
    calib_df = compute_uncertainty_calibration(blind_eval_df, n_bins=4)
    strat_audit = audit_stratigraphic_columns(hi_vol, cover_mask, basement_mask, topo_2d, unconf_z)

    # Save CSVs & JSON summary
    bench_df.to_csv(output_dir / "baseline_benchmark_results.csv", index=False)
    calib_df.to_csv(output_dir / "uncertainty_calibration.csv", index=False)
    unconf_df.to_csv(output_dir / "blind_unconformity_residuals.csv", index=False)

    full_summary = {
        "study_area": area_label,
        "train_holes": int(len(tr_collars)),
        "blind_holes": int(len(blind_collars)),
        "train_composites": int(len(comp_tr)),
        "blind_composites": int(len(comp_blind)),
        "classes": class_names,
        "blind_stage1_strat_acc_pct": round(strat_blind_acc, 2),
        "blind_3d_summary": blind_3d_summary,
        "stratigraphic_column_audit": strat_audit,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (output_dir / "validation_summary.json").write_text(json.dumps(full_summary, indent=2))

    # 7. Figures
    plot_blind_validation_figures(
        hi_vol, hi_gx, hi_gy, hi_gz, hi_base_p,
        comp_blind, blind_collars, unconf_df, blind_3d_summary,
        bench_df, calib_df, topo_2d, unconf_z, gx, gy,
        class_names, class_colors, disc_cmap, disc_norm,
        output_dir, band_m=pp_cfg.get("slice_borehole_band_m", 300.0),
    )

    print("\n=== BENCHMARK RESULTS (STRICT 20% BLIND HOLES) ===")
    print(bench_df.to_string(index=False))
    print("\n=== UNCONFORMITY & TOPOGRAPHY RESIDUALS (BLIND HOLES) ===")
    print(json.dumps(blind_3d_summary, indent=2))
    print("\n=== UNCERTAINTY CALIBRATION (BLIND HOLES) ===")
    print(calib_df.to_string(index=False))
    print("\n=== STRATIGRAPHIC COLUMN REALISM AUDIT ===")
    print(json.dumps(strat_audit, indent=2))
    print(f"\nValidation suite completed in {full_summary['elapsed_min']} min -> {output_dir}")


if __name__ == "__main__":
    main()
