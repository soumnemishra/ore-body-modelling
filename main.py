"""


dividing the sheets into the 4 parts
1. Part A : Set up command line flags and Stage 0 setting up the excel data ( getting the 
ready for Ai )
2. Part B : Stage 1 and Stage 2 ( training the model and cross validation )

3. Part C: Stage 3 (Building the 3D voxel block and applying the 7 geology rules).

4. Part D: Stage 4 (Charts, interactive 3D viewers, infill targets, and the compliance audit).
main.py — Full 3D Geological Modeling Pipeline
================================================

Paterson Province Geo-ResAttnCapsNet+ v3 (Rule-Guided)

Usage:
    python main.py                          # Default config
    python main.py --config configs/default_config.yaml
    python main.py --study-mode FULL_PROVINCE
    python main.py --skip-cv                # Skip cross-validation (faster)

Outputs are saved to ``outputs/`` by default.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

# ── Ensure project root is on sys.path ────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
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
from src.data.features import (
    CoordinateEncoder,
    build_knn_context,
    make_hole_grouped_folds,
)
from src.models.capsnet import GeoResAttnCapsNetPlus
from src.models.gating import apply_hierarchical_gate
from src.training.trainer import train_model, finetune_on_all, evaluate, print_report
from src.training.cross_validation import run_cross_validation
from src.postprocessing.volume import (
    build_3d_grid,
    compute_masks,
    predict_volume,
    smooth_and_clean,
    apply_masks,
    compute_entropy,
    extract_unconformity_surface,
    upsample_volume,
    condition_boreholes,
)
from src.visualization.cross_sections import plot_cross_sections
from src.visualization.interactive_3d import (
    build_interactive_3d_layers,
    build_interactive_3d_fence,
    plot_fence_and_unconformity,
)
from src.visualization.compliance import (
    count_isolated_voxels,
    compute_infill_targets,
    generate_compliance_report,
)


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paterson Province 3D Geological Modeling Pipeline"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--study-mode", type=str, default=None,
        choices=["MT_SEARS", "RUDALL_REGION", "FULL_PROVINCE"],
        help="Override study area",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to data directory",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Path to output directory",
    )
    parser.add_argument(
        "--skip-cv", action="store_true",
        help="Skip cross-validation (faster for iteration)",
    )
    parser.add_argument(
        "--from-checkpoints", action="store_true",
        help="Load existing strat_model_v3.pt & lith_model_v3.pt and regenerate 3D outputs",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    # ── Load Configuration ─────────────────────────────────────────────
    overrides = {}
    if args.study_mode:
        overrides["study_mode"] = args.study_mode

    cfg_path = args.config
    if cfg_path is None:
        default_cfg = PROJECT_ROOT / "configs" / "default_config.yaml"
        if default_cfg.exists():
            cfg_path = str(default_cfg)
    # reads the yaml file into the python dictionary called cfg
    #if we write the terminal flag like --study-mode FULL_PROVINCE then the value of study_mode in the CFG dictionary will be overwritten to FULL_PROVINCE
    cfg = load_config(cfg_path, overrides)
    #cfg is the dictionary that contains all the configuration parameters for the pipeline, 
    #including data paths, model hyperparameters, 
    #training settings, and post-processing options.

    # seed_everything check the config dictionary for a Config key called seed if any 
    #value is given then its ok and if not then it will set the default value as the 42 
    # the below part asks the questions that do you have the setting called the seed if yes
    # does it contains any value if yes then use that value 
    #if not then set the default value as 42 and then call the 
    #seed_everything function to set the random seed for reproducibility.
    # why do we need the seed everything because 
    '''because the neural network training involves the random intializations 
    2. it feeds the data in random order 
    3.it randomly switches some neurons off during the training (dropout)
    
    it is very important because if we want to reproduce the
     same results we need to set the random seed to a fixed value 
     so that the random number generator produces the same sequence of random numbers
    each time we run the code.
    '''
    seed_everything(cfg.get("seed", 42))

    # Device
    #CHECKS that the device has a gpu or not
    #if not installed then it will use the cpu for training 
    #and if installed then it will use the gpu for training
    dev_str = cfg.get("device", "auto")
    if dev_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(dev_str)
    print(f"PyTorch {torch.__version__} | Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    '''IN: Your YAML file (configs/default_config.yaml) + terminal flags.

       OUT: A settings dictionary (cfg), a compute device (cpu or cuda), 
       and ready-to-use data_dir and output_dir folder paths.'''

    # Paths
    #this specify the data directory and out put directory for the pipeline 
    data_dir = Path(args.data_dir) if args.data_dir else PROJECT_ROOT / "data"
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / "paterson" / "mt_sears"
    #create the output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # STAGE 0: Data Loading & Feature Engineering
    # ==================================================================
    print("\n" + "=" * 70)
    print("STAGE 0: Data Loading, Topography Fitting & Feature Engineering")
    print("=" * 70)
    # stage 0 is the data loading and feature engineering stage 
    data_cfg = cfg.get("data", {}) # go to the cofig dictiornary checks the data is there 
    # or not and if its not there then it will set the default value as the empty dictionary 
    # data config is the little bag that hold the configs for the data loading and feature engineering stage

    # df is the whole big table 
    # but the area label is the study area that we are working on 
    df, area_label = load_and_clean(
        data_dir,
        filename=data_cfg.get("excel_filename", "Mastersheet_Paterson_geology_azimuth_filled.xlsx"),# default file name 
        sheet_name=data_cfg.get("sheet_name", "Common_Only"),# this is also the deafault sheet name
        study_mode=cfg.get("study_mode", "MT_SEARS"), # this is the default study mode 
    )

    print(f"Study Area: {area_label}") # this prints the study area that is being used for the pipeline
    '''
    IN: Raw Excel spreadsheet (Mastersheet_Paterson_geology_azimuth_filled.xlsx).
  
    OUT:

        df = e.g., 4,000+ rows (one row for every rock interval down every hole).

        collars_df = e.g., 248 rows (exactly 1 row per borehole, like 248 map pushpins).

           If someone asks why we need both df and collars_df: 
           df tells you what rocks are underground, while collars_df tells you where 
           each hole starts on the ground surface and how far apart the holes are.'''



# now before that block 3 takes what the block 2 gives and then build the does the three things
    '''
    Build a model on the ground surface (so we know how high the ground is 
    everywhere)
    2. Slice the drill hole into equal 5m 3d points (so we can feed the model a regular grid of points)
    3. Add depth features to each point (so the model knows how deep each point

    df = rock intervals, uneven lengths, still in "depth along hole" form.

    collars_df = one pushpin per hole showing where it starts on the ground.
           '''
    collars_df = build_collar_table(df)
    print(f"Boreholes: {len(collars_df)}")
    

    # the topo surface that tells u the ground height at every x,y location in the study area

    # now suppose we have 248 boreholes Each boreholes has a start 
    # at known x,y location and a knowen z location 
    # But the ground between the boreholes is unknown (mystery)
    # hills , valleys etc 
    #  if we later cut a 3d block out of the ground , we dont want rock sticking 
    # up into the air above the hills and we dont want to cut the rock that sits below a valley
    # so we need to know the ground height at every X,Y locations or how high is the ground 
    topo_surface = TopographySurface(collars_df)
    print("Topography surface fitted (Thin-Plate-Spline RBF)") # this is the interpolation method 
    print(f"Topography surface: {topo_surface}")

    # a Drill hole is not always straight down , it has a direction (Azimuth)
    # like a compass bearing and A dip (How steep)
    # the rocks rows in df  says at 120m down the whole hole we found sandstone 
    # but 120m down a tilted hole is not the straight below the collar it is off to 
    # the side well 
    '''Example : A hole tilted 45 degree At 100m the true position is roughly 71m down and 71m sideways from the collar 
    If we wrote the 100m straight down  then we had put the samplein the wrong plave in the 3d'''
    comp_df = desurvey_and_composite(df, step_m=data_cfg.get("composite_step_m", 5.0))
    comp_df = add_depth_features(comp_df, topo_surface)
    print(f"Composites: {len(comp_df):,}")

    comp_df, label_encoder, class_names = encode_labels(
        comp_df, min_holes_per_class=data_cfg.get("min_holes_per_class", 5)
    )
    num_classes = len(class_names)
    cover_mask, basement_mask = build_domain_masks(comp_df, class_names)
    class_colors, disc_cmap, disc_norm = make_colormap(
        class_names, color_map=cfg.get("colors")
    )

    print(f"Classes ({num_classes}): {class_names}")
    print(f"Drilled depth 95th-pct: {collars_df['Max_Depth'].quantile(0.95):.1f} m")

    # Coordinate encoding
    spatial_cfg = cfg.get("spatial", {})
    coords_raw = comp_df[["X", "Y", "Z"]].values.astype(np.float64)
    depth_raw = comp_df["Depth_Below_Surf"].values.astype(np.float64)
    y_all = comp_df["y"].values.astype(np.int64)
    y_strat_all = comp_df["y_strat"].values.astype(np.int64)
    holes_all = comp_df["Hole_ID"].values

    coord_encoder = CoordinateEncoder(coords_raw, depth_raw)
    coords_4d = coord_encoder.encode(coords_raw, depth_raw)
    coords_3d_norm = coords_4d[:, :3]

    k = spatial_cfg.get("k_neighbors", 32)
    aniso_z = spatial_cfg.get("aniso_z_scale", 8.0)

    # ==================================================================
    # STAGE 1: Cross-Validation (optional)
    # ==================================================================
    if not args.skip_cv and not args.from_checkpoints:
        print("\n" + "=" * 70)
        print("STAGE 1: 5-Fold Hole-Grouped Cross-Validation")
        print("=" * 70)
        oof_strat, oof_lith_hier, cv_summary = run_cross_validation(
            coords_4d, coords_3d_norm, y_all, y_strat_all, holes_all,
            num_classes, cover_mask, basement_mask, cfg, device,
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
    else:
        print("\n[Skipping cross-validation]")
        cv_csv = output_dir / "v3_hierarchical_cv_results.csv"
        if args.from_checkpoints and cv_csv.exists():
            import pandas as pd
            prev_cv = pd.read_csv(cv_csv)
            strat_acc = float(prev_cv["Strat_Acc"].str.rstrip("%").astype(float).mean())
            cv_metrics = {
                "accuracy": float(prev_cv["Lith_Acc"].str.rstrip("%").astype(float).mean()) / 100.0,
                "macro_f1": float(prev_cv["Macro_F1"].astype(float).mean()),
            }
        else:
            cv_metrics = {"accuracy": 0, "macro_f1": 0}
            strat_acc = 0.0

    # ==================================================================
    # STAGE 2: Train Final Models on 100% Data
    # ==================================================================
    print("\n" + "=" * 70)
    print("STAGE 2: Training Final Stage 1 + Stage 2 Models")
    print("=" * 70)

    training_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    strat_ckpt = output_dir / "strat_model_v3.pt"
    lith_ckpt = output_dir / "lith_model_v3.pt"

    if args.from_checkpoints and strat_ckpt.exists() and lith_ckpt.exists():
        print("Loading saved model checkpoints from", output_dir)
        model_kwargs = dict(
            coord_dim=coords_4d.shape[1],
            d_model=training_cfg.get("d_model", 128),
            n_heads=training_cfg.get("n_heads", 4),
            rff_dim=training_cfg.get("rff_dim", 64),
            rff_scale=training_cfg.get("rff_scale", 2.0),
            caps_dim=training_cfg.get("caps_dim", 16),
            routing_iters=training_cfg.get("routing_iters", 3),
            dropout=training_cfg.get("dropout", 0.15),
        )
        strat_model = GeoResAttnCapsNetPlus(token_dim=8, num_classes=2, **model_kwargs).to(device)
        strat_model.load_state_dict(torch.load(strat_ckpt, map_location=device))
        strat_model.eval()

        lith_model = GeoResAttnCapsNetPlus(token_dim=6 + num_classes, num_classes=num_classes, **model_kwargs).to(device)
        lith_model.load_state_dict(torch.load(lith_ckpt, map_location=device))
        lith_model.eval()
        print("Checkpoints loaded.")
    else:
        n_folds = training_cfg.get("n_folds", 5)
        fold_splits = make_hole_grouped_folds(coords_4d, y_all, holes_all, n_folds)
        tr_f, va_f = fold_splits[0]

        # Stage 1: Cover/Basement
        print("Training Stage 1 (Cover/Basement unconformity)...")
        full_tok_s, _, _ = build_knn_context(
            coords_3d_norm, coords_3d_norm, y_strat_all,
            k, 2, aniso_z, holes_all, holes_all, exclude_same_hole=True,
        )
        _, strat_model = train_model(
            coords_4d[tr_f], full_tok_s[tr_f], y_strat_all[tr_f],
            coords_4d[va_f], full_tok_s[va_f], y_strat_all[va_f],
            num_classes=2, epochs=training_cfg.get("epochs_strat", 35),
            cfg=training_cfg, device=device,
        )

        # Stage 2: Lithology
        print("Training Stage 2 (Multi-class lithology)...")
        full_tok_l, _, _ = build_knn_context(
            coords_3d_norm, coords_3d_norm, y_all,
            k, num_classes, aniso_z, holes_all, holes_all, exclude_same_hole=True,
        )
        _, lith_model = train_model(
            coords_4d[tr_f], full_tok_l[tr_f], y_all[tr_f],
            coords_4d[va_f], full_tok_l[va_f], y_all[va_f],
            num_classes=num_classes, epochs=training_cfg.get("epochs_geo_model", 45),
            cfg=training_cfg, device=device,
        )

        # Fine-tune on 100%
        print("Fine-tuning on 100% of borehole data...")
        ft_epochs = training_cfg.get("epochs_finetune", 8)
        strat_model = finetune_on_all(
            strat_model, coords_4d, full_tok_s, y_strat_all, 2, training_cfg, device, ft_epochs,
        )
        lith_model = finetune_on_all(
            lith_model, coords_4d, full_tok_l, y_all, num_classes, training_cfg, device, ft_epochs,
        )
        torch.save(strat_model.state_dict(), strat_ckpt)
        torch.save(lith_model.state_dict(), lith_ckpt)
        print("Final models trained and checkpoints saved.")

    # ==================================================================
    # STAGE 3: 3D Volume Prediction & Post-Processing
    # ==================================================================
    print("\n" + "=" * 70)
    print("STAGE 3: 3D Volume Prediction & Post-Processing")
    print("=" * 70)

    grid_cfg = cfg.get("grid", {})
    pp_cfg = cfg.get("postprocessing", {})

    gx, gy, gz, grid_xyz, grid_dims = build_3d_grid(collars_df, cfg)
    nx, ny, nz = grid_dims
    print(f"Core 3D block: {nx}×{ny}×{nz} = {len(grid_xyz):,} voxels")

    collar_xy = collars_df[["Easting", "Northing"]].values
    max_support_dist = grid_cfg.get("max_support_dist_m", 850.0)
    topo_2d, dist_xy_2d, valid_mask_3d = compute_masks(
        gx, gy, gz, topo_surface, collar_xy, max_support_dist,
    )
    print(f"Data-supported voxels: {valid_mask_3d.sum():,} ({100*valid_mask_3d.mean():.1f}%)")

    # Compute depth features for grid
    _, _, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_depth = np.maximum(
        0.0, np.repeat(topo_2d[:, :, None], nz, axis=2).ravel() - ZZ.ravel()
    )
    grid_4d = coord_encoder.encode(grid_xyz, grid_depth)
    grid_3d_norm = grid_4d[:, :3]

    # Build grid k-NN contexts
    print("Building k-NN contexts for 3D grid...")
    g_tok_s, _, _ = build_knn_context(grid_3d_norm, coords_3d_norm, y_strat_all, k, 2, aniso_z)
    g_tok_l, _, _ = build_knn_context(grid_3d_norm, coords_3d_norm, y_all, k, num_classes, aniso_z)

    # Stage 1: deterministic prediction
    print("Predicting Cover/Basement probabilities...")
    strat_probs = predict_volume(
        strat_model, grid_4d, g_tok_s, device, deterministic=True,
    )

    # Stage 2: MC-Dropout prediction
    mc_passes = pp_cfg.get("mc_dropout_passes", 16)
    print(f"Predicting lithology probabilities ({mc_passes} MC-Dropout passes)...")
    lith_probs_mean = predict_volume(
        lith_model, grid_4d, g_tok_l, device, mc_passes=mc_passes,
    )

    # Hierarchical gating
    print("Applying hierarchical domain gating...")
    hier_probs = apply_hierarchical_gate(lith_probs_mean, strat_probs, cover_mask, basement_mask)

    prob_vol = hier_probs.reshape(nx, ny, nz, num_classes)
    base_prob_vol = strat_probs[:, 1].reshape(nx, ny, nz)
    entropy_vol = compute_entropy(prob_vol, num_classes)

    # Smoothing & cleanup
    sigma = tuple(pp_cfg.get("smooth_sigma", [1.1, 1.1, 0.8]))
    min_comp = pp_cfg.get("min_component_voxels", 8)
    smooth_prob, clean_vol = smooth_and_clean(prob_vol, num_classes, sigma, min_comp)

    from scipy.ndimage import gaussian_filter
    smooth_base_prob = gaussian_filter(base_prob_vol, sigma=sigma)

    masked_vol, masked_entropy = apply_masks(clean_vol, valid_mask_3d, entropy_vol)

    # Unconformity surface
    unconf_z = extract_unconformity_surface(
        smooth_base_prob, gx, gy, gz, topo_2d, dist_xy_2d, max_support_dist,
    )

    # Upsampling
    upsample = grid_cfg.get("upsample_factor", 2)
    print(f"Applying {upsample}× cubic-spline upsampling...")
    hi_prob, hi_base_p, hi_gx, hi_gy, hi_gz, hi_valid, hi_vol = upsample_volume(
        smooth_prob, smooth_base_prob, topo_2d, dist_xy_2d,
        gx, gy, gz, upsample, max_support_dist,
    )

    # Borehole conditioning
    print("Applying exact hard-data borehole conditioning...")
    hi_vol, bh_honor_before, bh_honor_after = condition_boreholes(
        hi_vol, comp_df, hi_gx, hi_gy, hi_gz, gx, gy, gz,
    )
    print(f"Borehole honor rate: {bh_honor_before:.1f}% → {bh_honor_after:.1f}%")

    # Save volumes
    np.savez_compressed(
        output_dir / "voxel_model_3d_v3.npz",
        gx=gx, gy=gy, gz=gz,
        masked_vol=masked_vol, smooth_prob=smooth_prob,
        entropy_vol=masked_entropy, topo_2d=topo_2d,
        unconf_z=unconf_z, dist_xy_2d=dist_xy_2d,
        class_names=np.array(class_names),
    )
    print(f"3D model saved: upsampled volume = {hi_vol.shape}")

    # ==================================================================
    # STAGE 4: Visualisation & Reporting
    # ==================================================================
    print("\n" + "=" * 70)
    print("STAGE 4: Visualisation & Compliance Reporting")
    print("=" * 70)

    # Cross-sections
    band_m = pp_cfg.get("slice_borehole_band_m", 300.0)
    plot_cross_sections(
        hi_vol, hi_gx, hi_gy, hi_gz, hi_base_p,
        comp_df, collars_df, masked_entropy,
        gx, gy, class_names, class_colors, disc_cmap, disc_norm,
        output_dir, band_m,
    )

    # Interactive 3D
    build_interactive_3d_layers(
        hi_prob, hi_valid, hi_gx, hi_gy, hi_gz,
        unconf_z, comp_df, class_names, class_colors,
        area_label, output_dir,
        gx_mesh=gx, gy_mesh=gy,
    )
    build_interactive_3d_fence(
        hi_vol, hi_gx, hi_gy, hi_gz, gx, gy, unconf_z,
        comp_df, collars_df, class_names, class_colors,
        area_label, output_dir,
    )

    # Fence diagram
    plot_fence_and_unconformity(
        hi_vol, hi_gx, hi_gy, hi_gz, gx, gy, unconf_z,
        class_names, class_colors, disc_cmap, disc_norm,
        collars_df, output_dir,
    )

    # Infill targets
    infill_df = compute_infill_targets(masked_entropy, gx, gy)
    infill_df.to_csv(output_dir / "infill_drill_targets_v3.csv", index=False)

    # Rule audit metrics
    raw_outliers = count_isolated_voxels(
        np.where(valid_mask_3d, prob_vol.argmax(axis=-1), -1), num_classes, min_comp,
    )
    clean_outliers = count_isolated_voxels(masked_vol, num_classes, min_comp)

    # Rule 1 check
    pure_cover = [
        i for i in range(num_classes)
        if cover_mask[i] > 0.5 and basement_mask[i] < 0.5
    ]
    below_unconf = hi_valid & (hi_base_p >= 0.5)
    if below_unconf.sum() > 0 and len(pure_cover) > 0:
        rule1_viol = float(np.isin(hi_vol[below_unconf], pure_cover).mean() * 100)
    else:
        rule1_viol = 0.0

    # Count mask stats
    below_topo = gz[None, None, :] <= topo_2d[:, :, None]
    in_support = dist_xy_2d[:, :, None] <= max_support_dist
    air_masked = int((~below_topo).sum())
    undrilled_masked = int((below_topo & (~in_support)).sum())
    depth_floor = float(collars_df["Max_Depth"].quantile(
        grid_cfg.get("depth_quantile_floor", 0.95)
    ))

    bh_core_count = int(
        ((comp_df["X"] >= gx[0]) & (comp_df["X"] <= gx[-1])
         & (comp_df["Y"] >= gy[0]) & (comp_df["Y"] <= gy[-1])
         & (comp_df["Z"] >= gz[0]) & (comp_df["Z"] <= gz[-1])).sum()
    )

    compliance_df = generate_compliance_report(
        metrics={
            "strat_acc": strat_acc,
            "rule1_violation_pct": rule1_viol,
            "raw_outliers": raw_outliers,
            "clean_outliers": clean_outliers,
            "min_component_voxels": min_comp,
            "cv_accuracy": cv_metrics.get("accuracy", 0),
            "cv_macro_f1": cv_metrics.get("macro_f1", 0),
            "n_folds": training_cfg.get("n_folds", 5),
            "aniso_z_scale": aniso_z,
            "air_voxels_masked": air_masked,
            "undrilled_masked": undrilled_masked,
            "supported_voxels": int(valid_mask_3d.sum()),
            "max_support_dist_m": max_support_dist,
            "depth_floor": depth_floor,
            "bh_honor_before": bh_honor_before,
            "bh_honor_after": bh_honor_after,
            "bh_core_count": bh_core_count,
            "mc_passes": mc_passes,
            "mean_entropy": float(np.nanmean(masked_entropy)),
        },
        output_dir=output_dir,
    )
    print(compliance_df.to_string(index=False))

    elapsed = (time.time() - t_start) / 60
    print(f"\n{'=' * 70}")
    print(f"Pipeline complete in {elapsed:.1f} minutes.")
    print(f"All outputs saved to: {output_dir}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
