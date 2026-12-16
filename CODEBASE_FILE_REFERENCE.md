# Codebase File Reference: `ore-body-mdoelling`

Comprehensive index of all configuration files, Python modules, entry-point scripts, unit tests, datasets, and generated outputs in `e:\vikram-sodhi-project\ore-body-mdoelling`. All line citations match the source repository as inspected on 2026-12-09.

---

## Quick File Map

| Layer | Files |
|---|---|
| **Entry Points** | [main.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/main.py) (Paterson), [scripts/run_fimiston_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py) (Fimiston) |
| **Config** | [src/config.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/config.py), [configs/fimiston_config.yaml](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/fimiston_config.yaml), [configs/default_config.yaml](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/default_config.yaml), `fast_cpu_config.yaml`, `full_province_cpu_config.yaml`, `grouped_*.yaml` |
| **Data & Features** | [src/data/fimiston_loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py), [src/data/loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py), [src/data/labels.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/labels.py), [src/data/features.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py) |
| **Models** | [src/models/capsnet.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py), [src/models/gating.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/gating.py), [src/models/grade_net.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py) |
| **Training & Validation** | [src/training/trainer.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/trainer.py), [src/training/cross_validation.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/cross_validation.py), [src/training/validation_suite.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/validation_suite.py) |
| **Post-Processing & Visuals** | [src/postprocessing/volume.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py), [src/visualization/cross_sections.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/cross_sections.py), [src/visualization/interactive_3d.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/interactive_3d.py), [src/visualization/compliance.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/compliance.py) |
| **Downstream & Utility Scripts** | [scripts/generate_fimiston_sections_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_fimiston_sections_tonnage.py), [scripts/export_3d_orebody_geometry.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_3d_orebody_geometry.py), [scripts/generate_sections_and_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_sections_and_tonnage.py), [scripts/run_validation_crosscheck.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_validation_crosscheck.py), [scripts/build_aligned_grouped_dataset.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/build_aligned_grouped_dataset.py), `export_study_notes_pdf.py`, `export_validation_report_pdf.py` |
| **Tests** | [tests/test_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/tests/test_pipeline.py), [tests/test_fimiston.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/tests/test_fimiston.py) |

---

## 1. Configuration Subsystem

### [src/config.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/config.py) (`123` lines)
- **`_DEFAULTS`** (`L32-81`): Nested dictionary holding built-in defaults for `seed`, `study_mode`, `device`, `data`, `spatial`, `model`, `training`, `grid`, `postprocessing`.
- **`_deep_merge(base: dict, override: dict) -> dict`** (`L84-92`): Recursively merges nested dicts; overwrites scalars/lists and injects keys absent from `_DEFAULTS`.
- **`load_config(config_path: Optional[str] = None, overrides: Optional[dict] = None) -> dict`** (`L95-123`): Deep-copies `_DEFAULTS`, overlays `yaml.safe_load(config_path)` if present, then overlays CLI/runtime `overrides`.
- **Called by**: Every pipeline and post-processing script.

### Config Presets (`configs/`)
- **[configs/fimiston_config.yaml](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/fimiston_config.yaml)** (`66` lines): Fimiston Gold Deposit preset (`MasterSheet`, `composite_step_m: 2.0`, `aniso_z_scale_strat: 6.0`, `aniso_z_scale: 2.0`, `grid_dims: [80, 64, 72]`, `max_support_dist_m: 550.0`, `max_support_z_m: 260.0`, `epochs_grade_model: 35`, `ore_cutoff_ppm: 0.5`, 8-color hex palette).
- **[configs/default_config.yaml](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/default_config.yaml)** (`82` lines): Paterson `MT_SEARS` preset (`grid_dims: [80, 80, 50]`, `mc_dropout_passes: 16`, includes unused `fallback_palette` YAML key).
- **`configs/fast_cpu_config.yaml`** (`65` lines): Fast smoke preset (`epochs_strat: 6`, `epochs_geo_model: 8`, `n_folds: 3`, `grid_dims: [40, 40, 25]`).
- **`configs/full_province_cpu_config.yaml`** (`77` lines): Regional Paterson preset (`study_mode: "FULL_PROVINCE"`, `batch_size: 1024`, `max_support_dist_m: 6000.0`, `grid_dims: [60, 60, 36]`, `slice_borehole_band_m: 3500.0`).
- **`configs/grouped_mt_sears_config.yaml`** (`51` lines) & **`configs/grouped_full_province_config.yaml`** (`51` lines): Use aligned `Mastersheet_Paterson_geology_grouped_aligned.xlsx`.

---

## 2. Data Loading, Desurveying, Labels & Spatial Features (`src/data/`)

### [src/data/fimiston_loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py) (`271` lines)
- **`FIMISTON_LITHOLOGY_MAP`** (`L22-42`): Maps 19 raw Fimiston `Lithology` strings to 7 classes (`Regolith`, `Basalt`, `Dolerite`, `Porphyry intrusive`, `Felsic / Volcano-sedimentary`, `Sediments`, `Shear / Vein Zone`).
- **`FIMISTON_COLOR_MAP`** (`L44-53`) & **`FIMISTON_SG_MAP`** (`L55-64`): High-contrast hex colors and bulk Specific Gravities (`1.95` to `2.95 t/m^3`).
- **`load_fimiston_data(data_dir, filename=..., sheet_name="MasterSheet", group_lithologies=True)`** (`L67-138`):
  - **Inputs**: Excel path + sheet. **Outputs**: `(df, "Fimiston Gold Deposit (Kalgoorlie)")`.
  - Renames `AMG_E/N` -> `Easting/Northing`, `Local_RL` -> `RL`, `Lithology` -> `Raw_Lithology`. Derives `SIMPLE_STRAT` (`Regolith -> "cover"`, else `"basement"`), cleans numeric `Dip (-90)`, `Azimuth (0)`, `Au_mean_ppm (0.005)`, filters `To > From`, sorts by `["Hole_ID", "From"]`.
- **`_integrate_hole_trajectory(g, step_m, parent_traj=None)`** (`L141-237`):
  - **Inputs**: Single-hole interval DataFrame, composite step (`2.0 m`), optional parent polyline `(md, X, Y, Z)`.
  - **Outputs**: `(comp_hole, traj_hole)`. Performs piecewise tangential integration `dx=cos(dip)sin(az), dy=cos(dip)cos(az), dz=sin(dip)`, interpolates kickoff from `parent_traj` via `np.interp` if `f0 > 0`, splits intervals via `n_steps = max(1, ceil(seg_len / step_m))`.
- **`desurvey_fimiston_and_composite(intervals_df, step_m=2.0)`** (`L240-271`): Sorts parent holes before `"B"`-suffixed daughter holes (`L253-256`) and concatenates `_integrate_hole_trajectory` outputs (`3,852` composites on Fimiston).

### [src/data/loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py) (`318` lines)
- **`_STUDY_FILTERS` / `_STUDY_LABELS`** (`L20-29`): Paterson `Location` string mappings.
- **`_resolve_rock_column(df)`** (`L36-47`): Normalizes `'ROCK_TYPE'`/`'Rock type'` variants.
- **`validate_strat_alignment(df)`** (`L50-80`): Emits `UserWarning` if $>25\%$ of cover/basement indicator units mismatch `SIMPLE_STRAT`.
- **`build_grouped_rock_type(df)`** (`L83-131`): Rule-based Paterson 20-class lithostratigraphic grouping (called by `build_aligned_grouped_dataset.py`).
- **`load_and_clean(data_dir, filename=..., sheet_name="Common_Only", study_mode="MT_SEARS")`** (`L134-193`): Generic Paterson interval loader.
- **`build_collar_table(df)`** (`L196-208`): Aggregates per-`Hole_ID` collar `(Easting, Northing, RL, Max_Depth)`. Shared by both Paterson & Fimiston pipelines.
- **`TopographySurface(collars_df, smoothing=1.0)`** (`L213-L246`):
  - Fits normalized `scipy.interpolate.RBFInterpolator(..., kernel="thin_plate_spline", smoothing=1.0)` over collar `(Easting, Northing) -> RL`.
  - **`predict(xy)`** (`L235-238`): Evaluates surface RL clipped to `[RL.min()-5.0, RL.max()+5.0]`.
- **`desurvey_and_composite(intervals_df, step_m=5.0)`** (`L251-301`): Straight-ray Paterson desurveyor from `(Easting, Northing, RL)`.
- **`add_depth_features(comp_df, topo_surface)`** (`L304-318`): Computes `Topo_RL` and `Depth_Below_Surf = max(0, Topo_RL - Z)`. Shared by both pipelines.

### [src/data/labels.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/labels.py) (`155` lines)
- **`GEOLOGY_COLOR_MAP`** (`L19-54`) & **`FALLBACK_PALETTE`** (`L56-59`): Paterson rock color lookup.
- **`encode_labels(comp_df, min_holes_per_class=5)`** (`L62-98`): Collapses rock types with fewer than `min_holes_per_class` unique holes into `'Other'`; runs `sklearn.preprocessing.LabelEncoder`; adds `Target_Label`, `y`, and `y_strat` (`1` if `basement`, `0` if `cover`).
- **`build_domain_masks(comp_df, class_names, threshold=0.05)`** (`L101-129`): Cross-tabulates `Target_Label` vs `SIMPLE_STRAT` to build `(C,)` binary float32 compatibility arrays `cover_mask` and `basement_mask`.
- **`make_colormap(class_names, color_map=None)`** (`L132-155`): Builds `(colors_list, ListedColormap, BoundaryNorm)`.

### [src/data/features.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py) (`173` lines)
- **`CoordinateEncoder(coords_xyz, depth_surf)`** (`L20-46`): Computes `coord_mean (3,)`, `horiz_std = max(std_x, std_y, 1.0)`, `depth_scale = max(P95(depth_surf), 50.0)`. `encode(xyz, depth_surf)` returns `(N, 4) float32` normalized coordinates.
- **`build_knn_context(query_xyz_norm, ref_xyz_norm, ref_y, k, num_classes, aniso_z, query_holes=None, ref_holes=None, exclude_same_hole=False)`** (`L53-158`):
  - Scales `Z` by `aniso_z`, queries `cKDTree` for `k*4` when `exclude_same_hole=True`, filters `ref_holes != query_holes[i]` (with fallback to `idxs_all[i][:k]` when 0 cross-hole neighbors appear in top `4k`!).
  - **Returns**: `tokens (N, k, 6+C)` (`[rel_x, rel_y, rel_z, d_xy, d_aniso, w_idw_norm, onehot_y...]`), `tab_feats (N, 6+C)` (`[xyz_norm, idw_probs, d_min, d_mean, entropy]`), `idw_probs (N, C)`.
- **`make_hole_grouped_folds(coords_4d, y, holes, n_folds=5)`** (`L165-173`): Returns list of `(train_idx, val_idx)` via `GroupKFold(n_splits=n_folds)`.

---

## 3. Neural Architecture & Gating (`src/models/`)

### [src/models/capsnet.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py) (`279` lines)
- **`squash(tensor, dim=-1, eps=1e-8)`** (`L28-31`): Capsule vector nonlinearity scaling norms into `(0, 1)`.
- **`RandomFourierEncoding(in_dim=4, num_freqs=64, scale=2.0)`** (`L38-52`): Fixed `B ~ N(0, scale^2)` buffer; returns `[coords, sin(2pi*coords@B), cos(2pi*coords@B)]` (`dim=4+2*num_freqs=132`).
- **`PreNormResMLP(dim, dropout=0.15)`** (`L55-66`): Residual block `x + [LN -> GELU -> Drop -> Linear] x 2`.
- **`DigitCapsLayer(in_caps, in_dim, num_classes, caps_dim=16, routing_iters=3)`** (`L69-110`): Learns `W (1, 16, C, 16, 8)` and performs dynamic routing-by-agreement (`b_ij += <u_hat_det, v_j>` for `it < routing_iters - 1`).
- **`FocalMarginHybridLoss(class_weights=None, m_plus=0.9, m_minus=0.1, lam=0.5, gamma=1.5, alpha_ce=0.35)`** (`L117-164`): Weighted margin loss on `||v_j||` plus `0.35 * focal_ce` on `lengths * 6.0`.
- **`GeoResAttnCapsNetPlus(coord_dim, token_dim, num_classes, d_model=128, n_heads=4, rff_dim=64, rff_scale=2.0, caps_dim=16, routing_iters=3, dropout=0.15)`** (`L171-279`):
  - `forward(coords, tokens)` (`L247-270`) -> `(B, num_classes, caps_dim)`: RFF -> `query_proj` (`132->128`) & `token_proj` (`D->128`) -> 2 layers of `MultiheadAttention` + `PreNormResMLP` -> IDW pooling (`tokens[..., 5:6]`) -> `fusion (256->128)` -> `16` primary capsules (`8D`) -> `DigitCapsLayer`.
  - `predict_probs(coords, tokens)` (`L272-279`) -> `(B, num_classes)`: `softmax(6.0 * ||v_j||)`.

### [src/models/gating.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/gating.py) (`42` lines)
- **`apply_hierarchical_gate(lith_probs, strat_probs, cover_mask, basement_mask)`** (`L14-42`): Enforces stratigraphic domain exclusivity by reweighting and renormalizing `lith_probs * max(P(cov)*M_cov + P(bas)*M_bas, 1e-4)`.

### [src/models/grade_net.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py) (`440` lines)
- **`AU_LOG_EPS = 0.005`** (`L23`), **`au_to_log10()`** (`L26-28`), **`log10_to_au()`** (`L31-36`): Invertible detection-floor log10 grade transforms.
- **`build_grade_knn_context(...)`** (`L39-122`): Returns `tokens (N, k, 6+C+2)` (adding neighbor `log10(Au+0.005)` & indicator `Au>=cutoff`) and scalar IDW baseline `idw_log_au (N,)`. Uses identical `k*4` + same-hole fallback as `build_knn_context`.
- **`GradeDataset`** (`L125-152`): Torch `Dataset` yielding `(coords, tokens, idw_log, log_au, ore_flag)`.
- **`GeoGradeResAttnNet`** (`L155-230`): RFF + 2-layer cross-attention + IDW pooling + `fusion (257->128)` -> `pred_log_au = idw_log + grade_head(fused)` and `ore_logit = ore_head(fused)`.
- **`train_grade_model(...)`** (`L233-326`): AdamW + CosineAnnealingLR, joint `sample_w`-weighted `SmoothL1(beta=0.35)` + `0.25 * BCEWithLogits(pos_weight)`, best-checkpoint by `val_log_RMSE`.
- **`finetune_grade_on_all(...)`** (`L329-372`): 100%-data constant `0.2 * lr` fine-tuning.
- **`predict_grade_volume(...)`** (`L375-414`): Runs `mc_passes` MC-Dropout forward passes in batches of `2048`, returning `(mean_au_ppm, std_log, mean_ore_prob)`.
- **`evaluate_grade_predictions(...)`** (`L417-440`): Computes `log10_rmse`, `log10_mae`, `log10_r2`, `ppm_mae`, `ppm_rmse`, `ore_roc_auc`, `true_mean_au_ppm`, `pred_mean_au_ppm`.

---

## 4. Training & Validation (`src/training/`)

### [src/training/trainer.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/trainer.py) (`252` lines)
- **`GeoDataset`** (`L32-44`): Torch `Dataset` for `(coords, tokens, labels)`.
- **`compute_class_weights(y_train, num_classes, device)`** (`L51-60`): Inverse-sqrt frequency weights normalized to mean `1.0`.
- **`train_model(...)`** (`L67-176`): Trains `GeoResAttnCapsNetPlus` with `FocalMarginHybridLoss`, `AdamW`, `CosineAnnealingLR(T_max=epochs)`, gradient clipping (`2.0`), selecting best epoch on `0.5 * Acc + 0.5 * MacroF1`.
- **`finetune_on_all(...)`** (`L183-219`): Low-LR (`0.2 * lr`) full-dataset fine-tuning without early stopping.
- **`evaluate(...)`** (`L226-238`) & **`print_report(...)`** (`L241-252`): Sklearn accuracy, balanced accuracy, macro/weighted F1, Cohen's kappa, classification report string.

### [src/training/cross_validation.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/cross_validation.py) (`126` lines)
- **`run_cross_validation(...)`** (`L22-126`): Runs `n_folds` `GroupKFold` loop: per fold builds `exclude_same_hole=True` training tokens and `exclude_same_hole=False` validation tokens for Stage 1 (using `aniso_z_scale`) and Stage 2, applies `apply_hierarchical_gate`, records `v3_hierarchical_cv_results.csv` metrics, and returns `(oof_strat, oof_lith_hier, summary_df)`.

### [src/training/validation_suite.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/validation_suite.py) (`467` lines — *Paterson only*)
- **`split_blind_holes(holes, test_size=0.20, seed=42)`** (`L37-48`): `GroupShuffleSplit` hole holdout.
- **`run_classical_baselines(...)`** (`L51-95`): Benchmarks 3-D IDW, `RandomForestClassifier(250)`, and `HistGradientBoostingClassifier(200)` on identical 4-D/k-NN features.
- **`summarize_benchmarks(...)`** (`L98-127`): Tabulates Accuracy, Bal Acc, Macro-F1, Weighted-F1, Kappa.
- **`evaluate_blind_3d_volume(...)`** (`L130-221`): Evaluates *unconditioned* `hi_vol` & `unconf_z` against strictly blind holes via `RegularGridInterpolator`.
- **`compute_uncertainty_calibration(...)`** (`L224-258`): Bins empirical blind error rate across Shannon entropy quartiles.
- **`audit_stratigraphic_columns(...)`** (`L261-315`): Checks vertical column stratigraphic inversions & cover thickness stats.
- **`plot_blind_validation_figures(...)`** (`L318-467`): Exports `01_blind_hole_3d_validation_slices.png` & `02_benchmark_and_uncertainty_calibration.png`.

---

## 5. Post-Processing & Visualization (`src/postprocessing/`, `src/visualization/`)

### [src/postprocessing/volume.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py) (`371` lines)
- **`build_3d_grid(collars_df, cfg)`** (`L28-65`): Paterson quantile-clipped core grid (`unused by Fimiston`, which calls `build_fimiston_3d_grid`).
- **`compute_masks(...)`** (`L68-98`): Paterson 2-D `dist_xy_2d` + `topo_2d` mask (`unused by Fimiston`).
- **`_enable_mc_dropout(model)`** (`L105-110`) & **`predict_volume(...)`** (`L113-156`): Deterministic or `mc_passes`-averaged batched inference (`batch_size=2048`).
- **`smooth_and_clean(prob_vol, num_classes, sigma, min_component_voxels)`** (`L163-196`): 3-D Gaussian filter per class probability channel + `cc_label` pruning of blobs `< min_component_voxels` to second-best class.
- **`apply_masks(clean_vol, valid_mask_3d, entropy_vol)`** (`L199-207`): Masks invalid voxels to `-1` and `NaN`.
- **`compute_entropy(prob_vol, num_classes)`** (`L210-215`): Computes normalized Shannon entropy $H / \ln(C)$.
- **`extract_unconformity_surface(...)`** (`L218-264`): Extracts sub-voxel linear crossing where `smooth_base_prob = 0.5`, plus NaN-aware `sigma=0.8` lateral Gaussian smoothing.
- **`upsample_volume(...)`** (`L267-314`): $2\times$ cubic-spline (`order=3`) probability zoom + linear (`order=1`) mask zoom (Paterson; Fimiston runs custom inline version including `hi_au_vol`).
- **`condition_boreholes(...)`** (`L317-371`): Paterson lithology-only voxel snap (Fimiston replaces this with `condition_voxels_lith_and_grade`).

### [src/visualization/cross_sections.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/cross_sections.py) (`191` lines)
- **`plot_cross_sections(...)`** (`L21-191`): Generates 4-panel `01_v3_validated_cross_sections_and_uncertainty.png` (E-W, N-S, Z-plan centered on `focus_xy` or median collar, plus XY entropy + top-10 local-max infill stars).

### [src/visualization/interactive_3d.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/interactive_3d.py) (`404` lines)
- **`_add_core_borehole_traces(...)`** (`L33-81`): Box-clipped Plotly 3-D lines & markers.
- **`build_interactive_3d_layers(...)`** (`L84-177`): Marching-Cubes smoothed class shells (`level=0.40` or `0.65*max_p`), unconformity mesh, and boreholes -> `interactive_3d_smooth_layers_v3.html`.
- **`build_interactive_3d_fence(...)`** (`L180-296`): Intersecting E-W, N-S, plan sections centered on `focus_xy` -> `interactive_3d_fence_and_unconformity_v3.html`.
- **`plot_fence_and_unconformity(...)`** (`L299-404`): Static 2-panel matplotlib figure `02_v3_unconformity_and_solid_fence.png`.

### [src/visualization/compliance.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/compliance.py) (`149` lines)
- **`count_isolated_voxels(vol, num_classes, min_size=8)`** (`L16-24`): Counts connected components $< 8$ voxels.
- **`compute_infill_targets(masked_entropy, gx, gy, top_n=10)`** (`L27-45`): `maximum_filter(..., size=5)` on `nanmean(entropy, axis=2)` returning top-10 `(Easting, Northing, Entropy)` rows.
- **`generate_compliance_report(metrics, output_dir)`** (`L48-149`): Writes `v3_7rule_compliance_report.csv`.

---

## 6. Executable Pipelines & Utility Scripts (`main.py`, `scripts/`)

- **[main.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/main.py)** (`601` lines): Paterson Province Stages 0–4 orchestrator (`parse_args`, `seed_everything`, `main`). Outputs to `outputs/`.
- **[scripts/run_fimiston_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py)** (`751` lines): Fimiston Stages 0–4 orchestrator adding `build_fimiston_3d_grid` (`L85-106`), `compute_fimiston_masks` (`L109-141`), `condition_voxels_lith_and_grade` (`L144-184`), `run_grade_cross_validation` (`L187-246`), and `main` (`L259-747`). Saves checkpoints and `voxel_model_3d_v3.npz` to `outputs_fimiston/`.
- **[scripts/generate_fimiston_sections_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_fimiston_sections_tonnage.py)** (`788` lines): Reads `outputs_fimiston/voxel_model_3d_v3.npz`, computes SG-weighted voxel tonnage (`get_sg_array`, `compute_voxel_tonnage`), section tables (`compute_slice_grade_tonnage`), global cutoffs (`compute_grade_tonnage_curve`), rock & `Gold_Zone` breakdowns, 4 matplotlib figures, and `interactive_3d_ore_grade_tonnage.html`.
- **[scripts/export_3d_orebody_geometry.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_3d_orebody_geometry.py)** (`955` lines): Reads `voxel_model_3d_v3.npz` + `MasterSheet`, exports `.obj`/`.stl`/`.ply` Au shells (`0.3, 0.5, 1.0, 2.0 g/t`), Divergence Theorem closed volumes (`L54-64`), PCA strike/plunge (`L67-81`), Lithology–Au & Alteration `k=16` IDW association tables/charts, `all_42_drillholes_collar_map.png`, and 7-view `interactive_3d_orebody_geometry.html`.
- **[scripts/generate_sections_and_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_sections_and_tonnage.py)** (`394` lines): Paterson lithology-only section volume & SG tonnage calculator (`DEFAULT_SG_MAP`, `outputs/sections_tonnage/`).
- **[scripts/run_validation_crosscheck.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_validation_crosscheck.py)** (`274` lines): Paterson strict 80/20 leakage-isolated blind-hole validation benchmark (`outputs_validation/`).
- **[scripts/build_aligned_grouped_dataset.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/build_aligned_grouped_dataset.py)** (`43` lines): Generates `data/Mastersheet_Paterson_geology_grouped_aligned.xlsx`.
- **[scripts/export_study_notes_pdf.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_study_notes_pdf.py)** (`438` lines) & **[scripts/export_validation_report_pdf.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_validation_report_pdf.py)** (`210` lines): Convert `docs/*.md` into standalone HTML/PDF via local headless Chrome (`C:\Program Files\Google\Chrome\Application\chrome.exe`).

---

## 7. Tests, Documentation & Generated Workspace Artifacts

- **[tests/test_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/tests/test_pipeline.py)** (`273` lines): 7 unit tests covering `build_collar_table`, `TopographySurface`, `desurvey_and_composite`, `CoordinateEncoder`, `build_knn_context`, `GeoResAttnCapsNetPlus`, `apply_hierarchical_gate`, `FocalMarginHybridLoss`, `smooth_and_clean`, `upsample_volume`, `condition_boreholes`, `validate_strat_alignment`, and `validation_suite` helpers.
- **[tests/test_fimiston.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/tests/test_fimiston.py)** (`84` lines): 3 unit tests covering `load_fimiston_data`, `GGGD053B` kickoff distance `< 15 m` from `GGGD053`, `au_to_log10`/`log10_to_au` roundtrip, `build_grade_knn_context`, `GeoGradeResAttnNet` forward shapes, and `fimiston_config.yaml` schema.
- **`data/`**: Contains raw Fimiston workbook (`Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx`), 3 Paterson workbooks, and `hole_level_table.csv`.
- **`outputs/` & `outputs_fimiston/`**: Complete Paterson (`outputs/`) and Fimiston (`outputs_fimiston/`) model checkpoints, `.npz` block models, CV reports, sections, and 3-D geometry assets. *(Unverified files not read line-by-line beyond structural/path listing: `outputs_validation/*` contents except as driven by `run_validation_crosscheck.py`, `docs/3D_MODELLING_STUDY_NOTES.md`, `CODEBASE_INTELLIGENCE.md` tail L201–617, `outputs/` Paterson artifact contents.)*
