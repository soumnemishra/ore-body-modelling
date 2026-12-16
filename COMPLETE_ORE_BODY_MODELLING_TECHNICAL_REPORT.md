# Complete In-Depth Technical and Scientific Report: `ore-body-mdoelling`

**Repository:** `e:\vikram-sodhi-project\ore-body-mdoelling`  
**Audit Date:** 2026-12-09 (Static code audit + lightweight non-mutating inspection against saved Fimiston artifacts)  
**Deliverable Scope:** Complete reverse-engineering of the implemented system (`Geo-ResAttnCapsNet+ v3` and `GeoGradeResAttnNet`), distinguishing **what is actually implemented in code today** from intended design, and separating **Fimiston-specific workflows** from **generic Paterson Province workflows**.

---

## Table of Contents

- [PART A — Project Overview and Architecture](#part-a--project-overview-and-architecture)
- [PART B — Geological Data and Data Engineering](#part-b--geological-data-and-data-engineering)
- [PART C — Feature Engineering and Spatial Context](#part-c--feature-engineering-and-spatial-context)
- [PART D — Neural Network Architecture](#part-d--neural-network-architecture)
- [PART E — Training and Validation](#part-e--training-and-validation)
- [PART F — 3D Grid and Inference](#part-f--3d-grid-and-inference)
- [PART G — Post-Processing and Geological Constraints](#part-g--post-processing-and-geological-constraints)
- [PART H — Final Outputs and Exports](#part-h--final-outputs-and-exports)
- [PART I — Scientific and Code Quality Audit](#part-i--scientific-and-code-quality-audit)
- [PART J — Complete End-to-End Worked Example](#part-j--complete-end-to-end-worked-example)
- [PART K — How to Read and Understand This Codebase](#part-k--how-to-read-and-understand-this-codebase)

---

## PART A — Project Overview and Architecture

### A1. What the System Solves

**Ore-body modelling** is the inverse spatial reconstruction problem of turning sparse, 1-D downhole geological observations along drilled boreholes into a continuous, volumetric 3-D block model of subsurface rock domains (`lithology`), stratigraphic interfaces (`cover vs. basement unconformity`), mineralization concentration (`Au_mean_ppm`), epistemic uncertainty, and recoverable resource tonnage.

This repository solves **two closely related but code-distinct workflows** built around the **Wellmann & Caumon (2018)** geological plausibility philosophy (operationalized in code as a "7-Rule" framework):

1. **Paterson Province 3-D Stratigraphic & Lithological Pipeline ([main.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/main.py))**:
   - Models multi-class discrete lithology and the Cover–Basement unconformity (no assay/grade target) across `MT_SEARS`, `RUDALL_REGION`, or `FULL_PROVINCE`.
   - Uses straight-hole compositing ([src/data/loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py#L251-L301)) and a 2-D horizontal support envelope ([src/postprocessing/volume.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py#L68-L98)).
2. **Fimiston Gold Deposit 3-D Lithology & Ore-Grade Pipeline ([scripts/run_fimiston_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py))**:
   - Extends the hierarchical 3-D lithology architecture with **cumulative downhole desurveying** supporting curving surveys and daughter/wedge branching (`GGGD053B` from `GGGD053`), a **3-D ellipsoidal support mask** (preventing shallow holes from extrapolating to 1.8 km depth), and a **neural + IDW hybrid gold-grade model (`GeoGradeResAttnNet`)** predicting continuous `Au_mean_ppm` and ore probability `P(Au >= 0.5 ppm)`.
   - Downstream Fimiston scripts compute cross-sectional and global grade-tonnage curves ([scripts/generate_fimiston_sections_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_fimiston_sections_tonnage.py)) and export watertight Marching-Cubes `.obj`/`.stl`/`.ply` orebody shells, lithology solids, alteration k-NN solids, and 7-mode Plotly 3-D viewers ([scripts/export_3d_orebody_geometry.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_3d_orebody_geometry.py)).

#### Inputs, Intermediate Artifacts, and Final Outputs

| Stage | Artifact / Quantity | Concrete Example in Fimiston |
|---|---|---|
| **Inputs** | Raw interval Excel workbook + YAML hyperparameters | `data/Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx` (`MasterSheet`, `3,651` rows, `25` cols, `42` holes) + [configs/fimiston_config.yaml](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/fimiston_config.yaml) |
| **Intermediate Outputs** | Collar table, Thin-Plate-Spline ground surface, 3-D composites, 4-D normalized coordinates, anisotropic $k$-NN tokens, trained `.pt` checkpoints, CV CSVs | `3,852` composites (2.0 m step), `strat_model_v3.pt`, `lith_model_v3.pt`, `au_grade_model_v3.pt`, `v3_hierarchical_cv_results.csv`, `au_grade_cv_metrics.csv` |
| **Final Outputs** | Post-processed 3-D & $2\times$ upsampled block model (`.npz`), 7-rule compliance audit, infill targets, cross-sections, grade-tonnage CSVs, `.obj`/`.stl`/`.ply` wireframe meshes, interactive `.html` viewers | `outputs_fimiston/voxel_model_3d_v3.npz` (`80x64x72` & `160x128x144`), `v3_7rule_compliance_report.csv`, `sections_tonnage/*.csv`, `orebody_geometry/*.obj`, `interactive_3d_orebody_geometry.html` |

#### Role of Machine Learning vs. Role of Geological Knowledge & Hard Constraints

- **Role of Machine Learning**: Learns non-linear spatial-geological transitions from 4-D normalized coordinates (`RFF`) fused with multi-head cross-attention over $k=32$ neighboring composite tokens and IDW-weighted pooling, outputting calibrated Cover/Basement probabilities (Stage 1), multi-class lithology probabilities (Stage 2A), and log-grade residuals + ore-indicator logits (Stage 2B) with MC-Dropout epistemic uncertainty.
- **Role of Geological Knowledge & Hard Constraints**: Neural predictions are *constrained rather than left raw*:
  1. **Domain Separation (`SIMPLE_STRAT`) & Hierarchical Gating**: Prevents weathered `Regolith` (`cover`) from appearing in `basement` and vice-versa ([src/models/gating.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/gating.py#L14-L42)).
  2. **Lithology Grouping**: Maps 19 logged rock names into 7 geologically coherent units preserving Archean host rocks vs. shear/vein zones ([src/data/fimiston_loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py#L22-L42)).
  3. **Spatial Anisotropy (`aniso_z_scale`)**: Encodes flat-lying cover layering (`6.0`) vs. steeper Archean greenstone continuity (`2.0` in Fimiston, `8.0` in Paterson) directly into $k$-NN metric distances.
  4. **Hard Physical Envelopes & Conditioning**: Thin-Plate-Spline RBF clips air voxels; 3-D/2-D distance envelopes mask undrilled space; anisotropic Gaussian smoothing + connected-component pruning remove isolated speckles; exact borehole voxel overwriting enforces core honor; Specific Gravity (`FIMISTON_SG_MAP`) converts voxel volume to tonnage.

```mermaid
flowchart LR
    A["Excel Drillholes\n(From-To, Dip, Azimuth,\nLithology, Au_mean_ppm)"] --> B["Stage 0: Loader,\nDesurvey & 2m/5m Composite,\nTPS Topography + Depth"]
    B --> C["Feature Prep:\nCoordinateEncoder (4D)\n+ Anisotropic k-NN (k=32)"]
    C --> D["Stage 1: Hole-Grouped CV\n(5-Fold Strat/Lith + Grade)"]
    C --> E["Stage 2: Train Final\nStrat CapsNet + Lith CapsNet\n+ GradeResAttnNet"]
    E --> F["Stage 3: Dense 3D Grid\nMC-Dropout + Hierarchical Gate\n+ IDW Grade Blend"]
    F --> G["Post-Processing:\nGauss Smooth, CC Cleanup,\nTopo/Support Mask, 2x Zoom,\nBorehole Conditioning"]
    G --> H["voxel_model_3d_v3.npz\n& Stage 4 2D/3D Plots,\nCompliance & Infill CSV"]
    H --> I["Post-Model Resource Scripts:\nSections, Grade-Tonnage Curves,\nMarching-Cubes OBJ/STL/PLY"]
```

---

### A2. Repository Architecture

The repository separates reusable library modules (`src/`), YAML configurations (`configs/`), dataset assets (`data/`), orchestration & post-processing executables (`main.py`, `scripts/`), unit tests (`tests/`), generated documentation (`docs/`), and saved experiment directories (`outputs/`, `outputs_fimiston/`, `outputs_validation/`).

#### Directory & File Inventory

| Directory / File | Responsibility | Key Classes & Functions | Inputs | Outputs | Callers / Dependents |
|---|---|---|---|---|---|
| [src/config.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/config.py) | Central defaults & recursive YAML/CLI merge | `_DEFAULTS`, `_deep_merge()`, `load_config()` | YAML path, override dict | Merged `dict` | `main.py`, `run_fimiston_pipeline.py`, export & validation scripts |
| [configs/fimiston_config.yaml](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/fimiston_config.yaml) | Fimiston modeling hyperparameters, grid padding, SG palette | YAML mapping | — | Overrides `_DEFAULTS` | `run_fimiston_pipeline.py`, `generate_fimiston_sections_tonnage.py`, `export_3d_orebody_geometry.py` |
| [configs/default_config.yaml](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/default_config.yaml), `fast_cpu_config.yaml`, `full_province_cpu_config.yaml`, `grouped_*.yaml` | Paterson Province modeling presets | YAML mappings | — | Overrides `_DEFAULTS` | `main.py`, `run_validation_crosscheck.py` |
| [src/data/loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py) | Paterson loader, collar aggregator, TPS topography, straight-hole desurveyor, depth calculator | `load_and_clean()`, `validate_strat_alignment()`, `build_grouped_rock_type()`, `build_collar_table()`, `TopographySurface`, `desurvey_and_composite()`, `add_depth_features()` | Excel/DataFrame | Standardized intervals, collar table, TPS predictor, composites | `main.py`, `run_fimiston_pipeline.py` (imports `build_collar_table`, `TopographySurface`, `add_depth_features`), `volume.py`, `export_3d_orebody_geometry.py` |
| [src/data/fimiston_loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py) | Fimiston Excel loader, 19-to-7 mapping, SG/color dicts, cumulative segmented desurveying w/ daughter kickoff | `FIMISTON_LITHOLOGY_MAP`, `FIMISTON_COLOR_MAP`, `FIMISTON_SG_MAP`, `load_fimiston_data()`, `_integrate_hole_trajectory()`, `desurvey_fimiston_and_composite()` | `MasterSheet` Excel | Standardized intervals w/ `Au_mean_ppm` & `Alteration`, cumulative composites | `run_fimiston_pipeline.py`, `generate_fimiston_sections_tonnage.py`, `export_3d_orebody_geometry.py`, `test_fimiston.py` |
| [src/data/labels.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/labels.py) | Rare-class `'Other'` consolidation, integer encoding, Cover/Basement masks, matplotlib discrete colormaps | `GEOLOGY_COLOR_MAP`, `FALLBACK_PALETTE`, `encode_labels()`, `build_domain_masks()`, `make_colormap()` | `comp_df`, `class_names` | `y`, `y_strat`, `cover_mask`, `basement_mask`, `cmap`/`norm` | `main.py`, `run_fimiston_pipeline.py`, `run_validation_crosscheck.py`, export scripts |
| [src/data/features.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py) | 4-D coordinate standardization, anisotropic 3-D $k$-NN token/tabular builder, hole-grouped CV splits | `CoordinateEncoder`, `build_knn_context()`, `make_hole_grouped_folds()` | Raw `(X,Y,Z)`, `Depth_Below_Surf`, labels, `Hole_ID` | `coords_4d`, `tokens (N,k,6+C)`, `tab_feats`, `idw_probs`, fold indices | `main.py`, `run_fimiston_pipeline.py`, `cross_validation.py`, `validation_suite.py` |
| [src/models/capsnet.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py) | Primary Stage 1 & Stage 2 classifier network + RFF + dynamic routing + hybrid loss | `squash()`, `RandomFourierEncoding`, `PreNormResMLP`, `DigitCapsLayer`, `FocalMarginHybridLoss`, `GeoResAttnCapsNetPlus` | `coords (B,4)`, `tokens (B,k,D)` | Capsules `(B,C,16)`, scalar loss, probs `(B,C)` | `trainer.py`, `volume.py`, `main.py`, `run_fimiston_pipeline.py`, imports in `grade_net.py` |
| [src/models/gating.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/gating.py) | Hierarchical stratigraphic gating enforcing Cover vs. Basement domain exclusivity | `apply_hierarchical_gate()` | `lith_probs`, `strat_probs`, `cover_mask`, `basement_mask` | Renormalized `gated_probs (N,C)` | `main.py`, `run_fimiston_pipeline.py`, `cross_validation.py`, `run_validation_crosscheck.py` |
| [src/models/grade_net.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py) | Fimiston log-Au residual + ore indicator network, grade $k$-NN builder, train/finetune/MC-predict/eval | `AU_LOG_EPS`, `au_to_log10()`, `log10_to_au()`, `build_grade_knn_context()`, `GradeDataset`, `GeoGradeResAttnNet`, `train_grade_model()`, `finetune_grade_on_all()`, `predict_grade_volume()`, `evaluate_grade_predictions()` | `coords_4d`, grade tokens `(N,k,8+C)`, `idw_log`, `au_ppm` | `au_pred_ppm`, `std_log`, `ore_prob`, trained model, metrics | `run_fimiston_pipeline.py`, `test_fimiston.py` |
| [src/training/trainer.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/trainer.py) | PyTorch training/fine-tuning loops & sklearn metrics for `GeoResAttnCapsNetPlus` | `GeoDataset`, `compute_class_weights()`, `train_model()`, `finetune_on_all()`, `evaluate()`, `print_report()` | Train/val coords, tokens, labels | Best validation probs, trained model, metrics dict | `main.py`, `run_fimiston_pipeline.py`, `cross_validation.py`, `validation_suite.py` |
| [src/training/cross_validation.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/cross_validation.py) | 5-fold hole-grouped hierarchical CV orchestrator (Stage 1 + Stage 2 + gating) | `run_cross_validation()` | `coords_4d`, `coords_3d_norm`, `y_all`, `y_strat_all`, `holes_all` | `oof_strat`, `oof_lith_hier`, `summary_df` | `main.py`, `run_fimiston_pipeline.py` |
| [src/training/validation_suite.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/validation_suite.py) | Strict 20% blind-hole holdout benchmarks (IDW, RF, HGB), 3-D volume & unconformity evaluation, calibration, column audit | `split_blind_holes()`, `run_classical_baselines()`, `summarize_benchmarks()`, `evaluate_blind_3d_volume()`, `compute_uncertainty_calibration()`, `audit_stratigraphic_columns()`, `plot_blind_validation_figures()` | 80/20 hole split, unconditioned `hi_vol` | Benchmark CSV, calibration CSV, audit dict, PNGs | `scripts/run_validation_crosscheck.py`, `tests/test_pipeline.py` |
| [src/postprocessing/volume.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py) | Grid creation, 2-D masking, MC-Dropout inference, Gaussian/CC smoothing, entropy, unconformity extraction, $2\times$ spline zoom, conditioning | `build_3d_grid()`, `compute_masks()`, `_enable_mc_dropout()`, `predict_volume()`, `smooth_and_clean()`, `apply_masks()`, `compute_entropy()`, `extract_unconformity_surface()`, `upsample_volume()`, `condition_boreholes()` | Models, grid coords, collars, `topo_surface` | `masked_vol`, `smooth_prob`, `entropy_vol`, `unconf_z`, `hi_vol` | `main.py`, `run_fimiston_pipeline.py` (imports subset & re-implements custom 3-D masks/upsampling/conditioning) |
| [src/visualization/cross_sections.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/cross_sections.py) | 4-panel static publication figure (E-W, N-S, plan, uncertainty + infill targets) | `plot_cross_sections()` | `hi_vol`, `hi_base_p`, `comp_df`, `masked_entropy`, `focus_xy` | `01_v3_validated_cross_sections_and_uncertainty.png` | `main.py`, `run_fimiston_pipeline.py` |
| [src/visualization/interactive_3d.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/interactive_3d.py) | Plotly Marching-Cubes shells, 3-D fence HTML, matplotlib fence + unconformity | `_add_core_borehole_traces()`, `build_interactive_3d_layers()`, `build_interactive_3d_fence()`, `plot_fence_and_unconformity()` | `hi_prob`, `hi_vol`, `unconf_z`, `comp_df` | 2 HTML viewers + `02_v3_unconformity_and_solid_fence.png` | `main.py`, `run_fimiston_pipeline.py` |
| [src/visualization/compliance.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/compliance.py) | Connected-component outlier counter, top-10 infill target extractor, 7-rule CSV generator | `count_isolated_voxels()`, `compute_infill_targets()`, `generate_compliance_report()` | `masked_vol`, `masked_entropy`, metrics dict | `infill_drill_targets_v3.csv`, `v3_7rule_compliance_report.csv` | `main.py`, `run_fimiston_pipeline.py` |
| [scripts/run_fimiston_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py) | End-to-end Fimiston Stages 0–4 orchestrator | `seed_everything()`, `build_fimiston_3d_grid()`, `compute_fimiston_masks()`, `condition_voxels_lith_and_grade()`, `run_grade_cross_validation()`, `parse_args()`, `main()` | CLI args, YAML config, Excel | Checkpoints, `voxel_model_3d_v3.npz`, CV CSVs, figures, HTMLs | Primary Fimiston CLI entry point |
| [scripts/generate_fimiston_sections_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_fimiston_sections_tonnage.py) | Horizontal & vertical section slices, grade-tonnage curve, rock/zone summaries, interactive 3-D grade-tonnage HTML | `get_sg_array()`, `compute_voxel_tonnage()`, `compute_slice_grade_tonnage()`, `compute_grade_tonnage_curve()`, `compute_rock_type_grade_tonnage()`, `compute_gold_zone_summary()`, `plot_paired_lith_and_grade_sections()`, `plot_grade_tonnage_summary()`, `build_interactive_3d_grade_tonnage()` | `outputs_fimiston/voxel_model_3d_v3.npz`, Excel | `outputs_fimiston/sections_tonnage/*` (6 CSVs, 4 PNGs, 1 HTML) | Standalone post-processing CLI |
| [scripts/export_3d_orebody_geometry.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_3d_orebody_geometry.py) | Au-cutoff wireframe extraction, Divergence Theorem volume, PCA strike/plunge, lithology & alteration gold associations, 7-view 3-D HTML | `compute_closed_mesh_volume()`, `compute_pca_orientation()`, `write_obj/binary_stl/ply()`, `compute_model_lithology_gold_table()`, `compute_drillhole_lithology_gold_table()`, `plot_lithology_gold_association()`, `plot_all_42_drillholes_map()` | `outputs_fimiston/voxel_model_3d_v3.npz`, Excel | `outputs_fimiston/orebody_geometry/*` (20+ meshes, 5 CSVs, 2 PNGs, 1 HTML) | Standalone geometry export CLI |
| [scripts/generate_sections_and_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_sections_and_tonnage.py) | Generic Paterson lithology section & tonnage script (no Au grade) | `get_sg_array()`, `compute_slice_table()`, `compute_total_summary()`, `plot_section_grid()`, `plot_tonnage_summary()` | `outputs/voxel_model_3d_v3.npz` | `outputs/sections_tonnage/*` | Paterson post-processing CLI |
| [scripts/run_validation_crosscheck.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_validation_crosscheck.py) | Runs strict 80/20 leakage-isolated blind-hole benchmark on Paterson data | `seed_everything()`, `main()` | Paterson config + Excel | `outputs_validation/*` | Paterson validation CLI |
| [scripts/build_aligned_grouped_dataset.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/build_aligned_grouped_dataset.py) | Materializes `Mastersheet_Paterson_geology_grouped_aligned.xlsx` | Script calling `load_and_clean` + `build_grouped_rock_type` | `Mastersheet_Paterson_geology_azimuth_filled.xlsx` | `Mastersheet_Paterson_geology_grouped_aligned.xlsx` | Offline data prep script |
| `scripts/export_*_pdf.py` | Renders markdown docs into headless-Chrome PDFs | `_latex_to_html()`, `md_to_html()` | `docs/*.md` | `docs/*.html`, `docs/*.pdf` | Standalone doc exporter |
| [tests/test_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/tests/test_pipeline.py), [tests/test_fimiston.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/tests/test_fimiston.py) | 10 unit/smoke tests (7 Paterson + 3 Fimiston) | Synthetic & Fimiston data checks, forward pass & volume post-proc checks | Fixtures / Fimiston Excel | Pass/fail assertions | `pytest tests/` |

#### Module Dependency Diagram

```mermaid
flowchart TD
    CFG["src/config.py"] --> RUNF["scripts/run_fimiston_pipeline.py"]
    CFG --> MAIN["main.py"]
    CFG --> SEC["scripts/generate_fimiston_sections_tonnage.py"]
    CFG --> EXP["scripts/export_3d_orebody_geometry.py"]

    FL["src/data/fimiston_loader.py"] --> RUNF
    FL --> SEC
    FL --> EXP
    DL["src/data/loader.py"] --> RUNF
    DL --> MAIN
    DL --> EXP
    DL --> VOL["src/postprocessing/volume.py"]

    LBL["src/data/labels.py"] --> RUNF
    LBL --> MAIN
    LBL --> SEC
    LBL --> EXP

    FEAT["src/data/features.py"] --> RUNF
    FEAT --> MAIN
    FEAT --> CV["src/training/cross_validation.py"]

    CAPS["src/models/capsnet.py"] --> TR["src/training/trainer.py"]
    CAPS --> GR["src/models/grade_net.py"]
    CAPS --> VOL
    GATE["src/models/gating.py"] --> CV
    GATE --> RUNF
    GATE --> MAIN

    TR --> CV
    TR --> RUNF
    TR --> MAIN
    CV --> RUNF
    CV --> MAIN
    GR --> RUNF
    VOL --> RUNF
    VOL --> MAIN

    CS["src/visualization/cross_sections.py"] --> RUNF & MAIN
    I3D["src/visualization/interactive_3d.py"] --> RUNF & MAIN
    CMP["src/visualization/compliance.py"] --> RUNF & MAIN
```

Notice **clean acyclic layering**: no circular imports exist anywhere in `src/` or `scripts/`. Both `grade_net.py` and `trainer.py` import reusable building blocks (`PreNormResMLP`, `RandomFourierEncoding`, `GeoResAttnCapsNetPlus`, `FocalMarginHybridLoss`) from `capsnet.py`, while `cross_sections.py`, `interactive_3d.py`, and `compliance.py` are pure leaf visualization/audit sinks. Notice also that `validation_suite.py` is **only invoked for Paterson** via `scripts/run_validation_crosscheck.py`—Fimiston does not run a leakage-isolated 80/20 classical baseline comparison yet.

---

### A3. End-to-End Execution Flow (`scripts/run_fimiston_pipeline.py`)

Tracing actual function calls starting at `if __name__ == "__main__": main()` ([scripts/run_fimiston_pipeline.py#L750-L751](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L750-L751)):

1. **Initialization (`L260-273`)**: `parse_args()` reads `--config` (default `configs/fimiston_config.yaml`), `--data-dir`, `--output-dir` (`outputs_fimiston`), `--skip-cv`, `--from-checkpoints`. `load_config(args.config)` merges YAML onto `_DEFAULTS`. `seed_everything(cfg.get("seed", 42))` fixes `np.random` and `torch` seeds. Device is resolved (`cpu`).
2. **Stage 0 — Data Loading & Features (`L280-325`)**:
   - `load_fimiston_data(...)` loads `MasterSheet`, renames coordinates, maps 19 raw lithologies into 7 classes (or keeps raw if `group_lithologies=false`), sets `SIMPLE_STRAT` (`Regolith` -> `cover`, all others -> `basement`), fills missing `Dip`/`Azimuth`/`Au_mean_ppm`.
   - `build_collar_table(df)` extracts one row per `Hole_ID` (`42` holes) using `"first"` `Easting`, `Northing`, `RL` and `max(To)`.
   - `TopographySurface(collars_df)` fits a Thin-Plate-Spline `RBFInterpolator` over the `42` collars.
   - `desurvey_fimiston_and_composite(df, step_m=2.0)` sorts `GGGD053` before `GGGD053B`, integrates cumulative 3-D trajectories, and splits intervals into $\le 2.0\text{ m}$ composites (`3,852` points).
   - `add_depth_features(comp_df, topo_surface)` evaluates `Topo_RL` and `Depth_Below_Surf` for every composite.
   - `encode_labels(comp_df, min_holes_per_class=1)` adds `Target_Label`, integer `y` (`0..6`), and `y_strat` (`0`/`1`).
   - `build_domain_masks(comp_df, class_names)` builds `cover_mask` and `basement_mask` (`(7,)` binary arrays).
   - `CoordinateEncoder(coords_raw, depth_raw).encode(...)` normalizes **all 3,852 composites globally** into `coords_4d` (`(3852, 4)`).
3. **Stage 1 — 5-Fold Hole-Grouped CV (`L329-370`, skipped if `--skip-cv` or `--from-checkpoints`)**:
   - **Stage 1A (`L333-347`)**: Calls `run_cross_validation(...)` with `aniso_z_scale = 2.0` (from `cfg["spatial"]["aniso_z_scale"]`) for **both** Stage 1 Cover/Basement and Stage 2 Lithology CV. Saves `v3_hierarchical_cv_results.csv` and `classification_report_v3.txt`.
   - **Stage 1B (`L349-357`)**: Calls `run_grade_cross_validation(...)` (`L187-246`), which runs 5-fold `GroupKFold` for `GeoGradeResAttnNet` using `build_grade_knn_context` and `train_grade_model`. Saves `au_grade_cv_metrics.csv`.
4. **Stage 2 — Final Model Training or Checkpoint Load (`L377-470`)**:
   - If `--from-checkpoints` and all 3 `.pt` files exist: instantiates `GeoResAttnCapsNetPlus(token_dim=8, num_classes=2)`, `GeoResAttnCapsNetPlus(token_dim=13, num_classes=7)`, and `GeoGradeResAttnNet(token_dim=15)` and loads state dicts (`L381-412`).
   - Otherwise (`L413-470`): takes **only `fold_splits[0]`** (`tr_f, va_f`) for early-stopping checkpoint selection while training:
     - Stage 1 Cover/Basement (`aniso_z_strat=6.0`, `epochs_strat=25`),
     - Stage 2A Lithology (`aniso_z=2.0`, `epochs_geo_model=35`),
     - Stage 2B Gold Grade (`aniso_z=2.0`, `epochs_grade_model=35`).
     - Then fine-tunes all 3 final models for `epochs_finetune=8` on **100% of composites** at `0.2 * lr`, saving `strat_model_v3.pt`, `lith_model_v3.pt`, `au_grade_model_v3.pt`.
5. **Stage 3 — 3-D Grid Prediction, Post-Processing & Conditioning (`L478-652`)**:
   - `build_fimiston_3d_grid(...)` defines an `80 x 64 x 72` (`368,640` voxel) bounding box padded by `pad_xy_m=120.0` and `pad_z_bottom_m=30.0`.
   - `compute_fimiston_masks(...)` restricts prediction to voxels below `topo_2d` and inside a **3-D ellipsoidal composite corridor** (`max_support_dist_m=550.0` XY, `max_support_z_m=260.0` Z), yielding `valid_flat` (`98,296` supported voxels).
   - Builds query `grid_4d_valid` and 3-D $k$-NN contexts (`k=32`, `aniso_z_strat=6.0` for Stage 1; `aniso_z=2.0` for Stage 2A/2B), runs deterministic Stage 1 + 10 MC-Dropout passes for Stage 2A and Stage 2B.
   - Scatters supported predictions back into full arrays, applies `apply_hierarchical_gate`, computes `entropy_vol`, applies `smooth_and_clean` (`sigma=[1.0, 1.0, 0.8]`, `min_comp=8`), blends Stage 2B conditional grade with 16-NN linear IDW (`0.45 * neural_exp_vol + 0.55 * idw_lin_vol`), applies NaN-aware Gaussian smoothing (`[0.7, 0.7, 0.5]`), extracts `unconf_z`, applies borehole conditioning (`condition_voxels_lith_and_grade`) on the core grid and after $2\times$ `scipy.ndimage.zoom` (`160 x 128 x 144`), constructs `gold_zone_vol`, and saves `outputs_fimiston/voxel_model_3d_v3.npz`.
6. **Stage 4 — Standard Plots, HTML Viewers & Compliance Audit (`L660-747`)**:
   - Centers sections on `focus_xy` (median `(X, Y)` of composites with `Au >= 0.5 ppm`).
   - Calls `plot_cross_sections`, `build_interactive_3d_layers`, `build_interactive_3d_fence`, `plot_fence_and_unconformity`, `compute_infill_targets`, `count_isolated_voxels`, and `generate_compliance_report`.

```mermaid
flowchart TD
    S0["main() -> parse_args() -> load_config() -> seed_everything()"] --> L0["load_fimiston_data() -> build_collar_table() -> TopographySurface()"]
    L0 --> L1["desurvey_fimiston_and_composite() -> add_depth_features() -> encode_labels() -> build_domain_masks()"]
    L1 --> ENC["CoordinateEncoder.encode(all composites)"]
    ENC --> BRANCH1{"--skip-cv or\n--from-checkpoints?"}
    BRANCH1 -- "No" --> CV1["run_cross_validation() [aniso_z=2.0] + run_grade_cross_validation()"]
    BRANCH1 -- "Yes" --> CHK
    CV1 --> CHK{"--from-checkpoints\nand .pt exist?"}
    CHK -- "Yes" --> LOADM["torch.load(strat, lith, grade .pt)"]
    CHK -- "No" --> TRN["fold_splits[0] val selection:\ntrain_model(strat, aniso=6.0)\ntrain_model(lith, aniso=2.0)\ntrain_grade_model(aniso=2.0)"]
    TRN --> FT["finetune_on_all / finetune_grade_on_all (8 epochs, 100% data) -> torch.save()"]
    LOADM --> GRD
    FT --> GRD["build_fimiston_3d_grid() -> compute_fimiston_masks() -> valid_flat (98,296)"]
    GRD --> INF["build_knn_context / build_grade_knn_context -> predict_volume(det/MC) + predict_grade_volume(MC)"]
    INF --> PP["apply_hierarchical_gate() -> smooth_and_clean() -> 0.45*Neural + 0.55*IDW -> NaN-aware Gauss"]
    PP --> COND1["condition_voxels_lith_and_grade(core) -> expand valid_mask_3d -> gold_zone_vol -> extract_unconformity_surface()"]
    COND1 --> UP["2x zoom (order=3 probs, order=1 valid & Au) -> condition_voxels_lith_and_grade(hi) -> savez_compressed()"]
    UP --> VIS["plot_cross_sections, interactive_3d HTMLs, fence PNG, infill CSV, 7-Rule compliance CSV"]
```

#### Comparison: `scripts/run_fimiston_pipeline.py` vs. `main.py`

| Aspect | Paterson [main.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/main.py) | Fimiston [scripts/run_fimiston_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py) |
|---|---|---|
| **Loader & Desurveying** | `load_and_clean`, straight single-segment `desurvey_and_composite` (`5.0 m`) | `load_fimiston_data`, cumulative segmented `_integrate_hole_trajectory` + `GGGD053B` wedge (`2.0 m`) |
| **Targets** | Stage 1 (2 classes) + Stage 2 (Lithology) | Stage 1 (2 classes) + Stage 2A (7 Lithologies) + Stage 2B (`Au_mean_ppm` + `P(Au>=0.5)`) |
| **Anisotropy** | Single `aniso_z_scale` (`8.0`) | Split `aniso_z_scale_strat=6.0` (final Stage 1 + inf) vs `aniso_z_scale=2.0` (Stage 2A/2B + all CV!) |
| **3-D Grid Extents** | Quantile collar trimming (`core_quantile_low/high`, `depth_quantile_floor`) | Tight padded min/max around all 3-D composites (`pad_xy_m=120`, `pad_z_bottom_m=30`) |
| **Support Envelope** | 2-D horizontal collar radius (`dist_xy_2d <= max_support_dist_m`) | **3-D ellipsoidal composite radius** (`(dx/550)^2 + (dy/550)^2 + (dz/260)^2 <= 1`) + `topo_2d` |
| **Inference Scope** | Predicts **all** `320,000` grid voxels then masks | Predicts **only** `98,296` supported voxels (`valid_flat`), then scatters back |
| **Conditioning** | Only on $2\times$ upsampled `hi_vol` (`condition_boreholes`) | On **both** core `masked_vol`/`masked_au_vol` AND $2\times$ `hi_vol`/`hi_au_vol` |
| **Section Center** | Median collar `(Easting, Northing)` | `focus_xy` = median `(X, Y)` of mineralized composites (`Au >= 0.5`) |

---

### A4. Configuration Parameter Analysis

[src/config.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/config.py#L32-L123) establishes a 3-tier merge order via `copy.deepcopy(_DEFAULTS)` -> `_deep_merge(cfg, yaml_dict)` -> `_deep_merge(cfg, cli_overrides)`. Crucially, `_deep_merge` overwrites leaf scalars/lists directly and merges nested dicts recursively—so YAML keys absent from `_DEFAULTS` (like `aniso_z_scale_strat`, `epochs_grade_model`, `ore_cutoff_ppm`, `pad_xy_m`, `pad_z_bottom_m`, `max_support_z_m`, `grade_smooth_sigma`, `group_lithologies`, `colors`) are **injected seamlessly into `cfg`**.

| Section & Parameter | `_DEFAULTS` Value | Fimiston YAML Value | Type | Where Consumed | Purpose & Implementation Notes |
|---|---|---|---|---|---|
| `seed` | `42` | `42` | `int` | `run_fimiston_pipeline.py:264`, `main.py:130` | Seeds `numpy` and `torch` RNGs (note: `sklearn` GroupKFold is deterministic). |
| `study_mode` | `"MT_SEARS"` | `"FIMISTON"` | `str` | `main.py:136,158`, `test_fimiston.py:83` | Filters Paterson `Location`; **unused by `run_fimiston_pipeline.py` itself**. |
| `device` | `"auto"` | `"cpu"` | `str` | `run_fimiston_pipeline.py:266-267`, `main.py:133` | Resolves PyTorch compute device (`cuda` vs `cpu`). |
| `data.excel_filename` | `"Mastersheet_Paterson_geology_azimuth_filled.xlsx"` | `"Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx"` | `str` | `run_fimiston_pipeline.py:283`, `generate_fimiston_sections_tonnage.py:766`, `export_3d_orebody_geometry.py:432` | Target Excel workbook inside `--data-dir`. |
| `data.sheet_name` | `"Common_Only"` | `"MasterSheet"` | `str` | `run_fimiston_pipeline.py:284`, export scripts | Excel sheet name passed to `pd.read_excel`. |
| `data.group_lithologies` | *(absent)* | `true` | `bool` | `run_fimiston_pipeline.py:285`, export scripts | Enables 19-to-7 `FIMISTON_LITHOLOGY_MAP` aggregation. |
| `data.composite_step_m` | `5.0` | `2.0` | `float` | `run_fimiston_pipeline.py:293`, export scripts | Max segment length (m) during downhole compositing. |
| `data.min_holes_per_class` | `5` | `1` | `int` | `run_fimiston_pipeline.py:298`, `main.py:262` | Consolidates rock classes drilled in fewer than N holes into `'Other'` (keeping `min=1` preserves all 7 Fimiston classes). |
| `spatial.k_neighbors` | `32` | `32` | `int` | `run_fimiston_pipeline.py:320`, `cross_validation.py:48` | Number of anisotropic spatial neighbor tokens per query point. |
| `spatial.aniso_z_scale` | `8.0` | `2.0` | `float` | `run_fimiston_pipeline.py:321,333`, `cross_validation.py:49`, `export_3d_orebody_geometry.py:588` | Vertical distance multiplier $s_z$ inside `build_knn_context`, `build_grade_knn_context`, Stage 3 linear IDW, and alteration $k$-NN. |
| `spatial.aniso_z_scale_strat` | *(absent)* | `6.0` | `float` | `run_fimiston_pipeline.py:322,421,499` | Higher $s_z$ for flat Cover/Basement Stage 1 final training & inference (**inconsistently NOT used in Stage 1A CV**!). |
| `model.rff_dim` | `64` | `64` | `int` | `capsnet.py:189`, `grade_net.py:167` | Number of Gaussian random frequencies; `RFF` output dim = $4 + 2 \times 64 = 132$. |
| `model.rff_scale` | `2.0` | `2.0` | `float` | `capsnet.py:48`, `grade_net.py:168` | Std-dev of frequency matrix $B \in \mathbb{R}^{4 \times 64}$. |
| `model.d_model` | `128` | `128` | `int` | `capsnet.py:187`, `grade_net.py:165` | Hidden embedding dimension for projections, attention, PreNormResMLP, and fusion. |
| `model.n_heads` | `4` | `4` | `int` | `capsnet.py:215,221`, `grade_net.py:190,196` | Attention heads ($128 / 4 = 32$ dims per head). |
| `model.caps_dim` | `16` | `16` | `int` | `capsnet.py:243`, `trainer.py:122` | Output capsule vector dimension in `DigitCapsLayer` (not used by `GeoGradeResAttnNet`). |
| `model.routing_iters` | `3` | `3` | `int` | `capsnet.py:101,244`, `trainer.py:123` | Dynamic routing iterations between Primary Caps (`16 x 8D`) and Digit Caps. |
| `model.dropout` | `0.15` | `0.15` | `float` | `capsnet.py`, `grade_net.py`, active in MC-Dropout | Dropout probability inside projections, attention, MLPs, and fusion. |
| `training.batch_size` | `128` | `128` | `int` | `trainer.py:102,194`, `grade_net.py:254,345` | Train mini-batch size (**val batch=256 and grid inference batch=2048 are hardcoded**). |
| `training.epochs_strat` | `35` | `25` | `int` | `run_fimiston_pipeline.py:426`, `cross_validation.py:51` | Max training epochs for Stage 1 Cover/Basement model. |
| `training.epochs_geo_model` | `45` | `35` | `int` | `run_fimiston_pipeline.py:438`, `cross_validation.py:52` | Max training epochs for Stage 2A Lithology model. |
| `training.epochs_grade_model` | *(absent)* | `35` | `int` | `run_fimiston_pipeline.py:203,451` | Max training epochs for Stage 2B `GeoGradeResAttnNet`. |
| `training.epochs_finetune` | `8` | `8` | `int` | `run_fimiston_pipeline.py:456`, `main.py:388` | Post-selection 100%-data fine-tuning epochs at `0.2 * lr`. |
| `training.lr` | `1.5e-3` | `1.5e-3` | `float` | `trainer.py:129,195`, `grade_net.py:279,353` | AdamW base learning rate (`0.0003` during fine-tune). |
| `training.weight_decay` | `1.0e-4` | `1.0e-4` | `float` | `trainer.py:130,196`, `grade_net.py:280,354` | AdamW decoupled L2 weight decay. |
| `training.grad_clip` | `2.0` | `2.0` | `float` | `trainer.py:131,197`, `grade_net.py:281,356` | Max gradient norm via `clip_grad_norm_`. |
| `training.n_folds` | `5` | `5` | `int` | `run_fimiston_pipeline.py:202,414`, `cross_validation.py:50` | Number of `GroupKFold` hole splits (also supplies `fold_splits[0]` for Stage 2 early stopping). |
| `training.ore_cutoff_ppm` | *(absent)* | `0.5` | `float` | `run_fimiston_pipeline.py:204,324`, `grade_net.py:50,245` | Threshold defining binary ore indicator `Au >= 0.5 ppm`. |
| `grid.core_quantile_low/high`, `depth_quantile_floor` | `0.02`, `0.98`, `0.95` | Inherited unused | `float` | `src/postprocessing/volume.py:44-46` | Used by Paterson `build_3d_grid`; **bypassed** by `build_fimiston_3d_grid` (except `run_fimiston_pipeline.py:715` prints `depth_floor` from `comp_df`). |
| `grid.pad_xy_m`, `pad_z_bottom_m` | *(absent)* | `120.0`, `30.0` | `float` | `run_fimiston_pipeline.py:88-89` | Bounding box expansion around all 3-D composites. |
| `grid.max_support_dist_m`, `max_support_z_m` | `850.0`, *(none)* | `550.0`, `260.0` | `float` | `run_fimiston_pipeline.py:485-486`, `volume.py:91` | Horizontal & vertical radii of support mask around 3-D composites. |
| `grid.grid_dims` | `[80, 80, 50]` | `[80, 64, 72]` | `list[int]` | `run_fimiston_pipeline.py:90`, `volume.py:47` | Core voxel dimensions (`368,640` Fimiston; `320,000` Paterson). |
| `grid.upsample_factor` | `2` | `2` | `int` | `run_fimiston_pipeline.py:607`, `volume.py:275` | `scipy.ndimage.zoom` factor (`160x128x144` smooth export grid). |
| `postprocessing.mc_dropout_passes` | `16` | `10` | `int` | `run_fimiston_pipeline.py:508`, `volume.py:118`, `grade_net.py:381` | Number of stochastic forward passes with `Dropout` kept active. |
| `postprocessing.smooth_sigma` | `[1.1, 1.1, 0.8]` | `[1.0, 1.0, 0.8]` | `list[float]` | `run_fimiston_pipeline.py:540`, `volume.py:166` | Anisotropic 3-D Gaussian filter widths for class probability volumes. |
| `postprocessing.grade_smooth_sigma` | *(absent)* | `[0.7, 0.7, 0.5]` | `list[float]` | `run_fimiston_pipeline.py:566` | Gaussian smoothing widths for blended Au grade & ore probability volumes. |
| `postprocessing.min_component_voxels` | `8` | `8` | `int` | `run_fimiston_pipeline.py:541`, `compliance.py:16` | Connected-component size threshold below which isolated class islands are reassigned. |
| `postprocessing.slice_borehole_band_m` | `300.0` | `250.0` | `float` | `run_fimiston_pipeline.py:673`, `cross_sections.py:37` | Half-width (m) for projecting nearby drillhole points onto 2-D sections. |
| `colors` | *(in `default_config.yaml`)* | 8-entry hex dict | `dict` | `run_fimiston_pipeline.py:302`, export scripts | Overrides `FIMISTON_COLOR_MAP`. Note `fallback_palette` in `default_config.yaml` is never read in Python (uses `FALLBACK_PALETTE` constant in `labels.py:56`). |

---

### A5. Model Inventory

| Model Role & Class | File Location | Input Features & Tensor Shapes | Internal Architecture | Output Shapes & Targets | Instantiation & Consumption |
|---|---|---|---|---|---|
| **Stage 1: Cover / Basement Unconformity** (`GeoResAttnCapsNetPlus`) | [src/models/capsnet.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py#L171-L279) | `coords`: `(B, 4)` `[x_n, y_n, z_n, d_surf_n]`<br>`tokens`: `(B, 32, 8)` (`6` spatial + `2` one-hot) | `RandomFourierEncoding` (`4->132`) -> `query_proj` (`->128`), `token_proj` (`8->128`) -> 2 layers of `MultiheadAttention(4 heads)` + `PreNormResMLP` -> IDW pool (`tokens[...,5:6]`) -> `fusion(256->128)` -> `16` Primary Caps (`8D`) + `DigitCapsLayer(iters=3)` | Forward: `(B, 2, 16)` capsules<br>`predict_probs`: `(B, 2)` `[P(cover), P(basement)]` | `trainer.py:114` & `run_fimiston_pipeline.py:393`. Consumed by `apply_hierarchical_gate`, `extract_unconformity_surface`, and `hi_base_p`. |
| **Stage 2A: Multi-Class Lithology** (`GeoResAttnCapsNetPlus`) | [src/models/capsnet.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py#L171-L279) | `coords`: `(B, 4)`<br>`tokens`: `(B, 32, 6+C)` (`6 + 7 = 13` in Fimiston) | Identical backbone (`d_model=128`, `n_heads=4`, `333,312` params for `C=7`) -> `DigitCapsLayer` over `C` digit capsules (`(B, C, 16)`) | Forward: `(B, C, 16)` capsules<br>`predict_probs`: `(B, C)` softmax of $6\|\mathbf{v}_j\|$ | `trainer.py:114` & `run_fimiston_pipeline.py:397`. Gated by Stage 1 probs, smoothed, upsampled, conditioned, exported to `masked_vol` & `hi_vol`. |
| **Stage 2B: Gold Grade & Ore Indicator** (`GeoGradeResAttnNet`) | [src/models/grade_net.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py#L155-L230) | `coords`: `(B, 4)`<br>`tokens`: `(B, 32, 6+C+2)` (`15` for `C=7`)<br>`idw_log`: `(B,)` scalar baseline | Same RFF + 2-layer Cross-Attention + IDW pooling -> `fusion` concatenates `[q_attn(128), pooled_kv(128), idw_log(1)]` (`257->128`) -> `PreNormResMLP` -> Linear `grade_head` (residual over `idw_log`) + Linear `ore_head` (`303,106` params) | `pred_log_au`: `(B,)` predicted $\log_{10}(\text{Au} + 0.005)$<br>`ore_logit`: `(B,)` logit for $\text{Au} \ge 0.5\text{ ppm}$ | `grade_net.py:266` & `run_fimiston_pipeline.py:401`. Blended (`0.45` neural exp + `0.55` linear IDW), smoothed, conditioned -> `au_grade_vol`, `au_std_vol`, `ore_prob_vol`, `hi_au_vol`. |
| **Classical Non-Neural Baselines** (Paterson Validation Only) | [src/training/validation_suite.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/validation_suite.py#L51-L95) | `3D IDW`: `idw_probs`<br>`RF` / `HGB`: `[d_surf_n, query_xyz_n(3), idw_probs(C), d_min, d_mean, entropy]` | Pure anisotropic IDW, `RandomForestClassifier(250, balanced_subsample)`, `HistGradientBoostingClassifier(max_iter=200, lr=0.08)` | `(N_test, C)` probabilities | Only called in `scripts/run_validation_crosscheck.py:173`. Not executed in Fimiston pipeline. |
| **Alteration Zone Extrapolator** (Pure $k$-NN IDW) | [scripts/export_3d_orebody_geometry.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_3d_orebody_geometry.py#L568-L600) | `3D coords * [1, 1, 2.0]` against composite `Alteration` (`5` zones) | `cKDTree` (`k=16`), $w_j \propto 1/(d_j + 15.0)^2$ soft vote argmax | `alt_vol` on `160x128x144` hi-res grid | Used exclusively for `alteration_gold_association.csv` and View 7 of `interactive_3d_orebody_geometry.html`. |

---

## PART B — Geological Data and Data Engineering

### B1. Drillhole Fundamentals

A mining drillhole dataset records physical rock samples recovered along 1-D cylindrical drill holes (diamond core `DDH` or shallow aircore/interface `IAC`), **not** a 3-D solid block model. Key terms as represented in the Fimiston workbook:

- **Drillhole (`Hole_ID`)**: Unique hole identifier (e.g., `BAGD001`, `GGGD053`, or wedge branch `GGGD053B`).
- **Collar Coordinates (`AMG_E`, `AMG_N`, `Local_RL`)**: 3-D Easting, Northing, and vertical **Reduced Level (`RL`)** at the collar starting point (in Fimiston, `Local_RL` uses an underground/mine-datum negative convention between `-64.99 m` and `-51.90 m`).
- **Survey Measurements (`Dip`, `Azimuth`)**: Local borehole orientation along depth. In mining convention used here: `Azimuth` is degrees clockwise from Grid North ($0^\circ = \text{N}$, $90^\circ = \text{E}$, $180^\circ = \text{S}$, $270^\circ = \text{W}$); `Dip` is negative downward ($-90^\circ$ = straight down, $0^\circ$ = horizontal).
- **Intervals (`From`, `To`, `Interval_Length_m`, `Mid_Depth_m`)**: Downhole measured depth (`MD`, path length along the hole, not vertical elevation) bounding a geological logging/assay sample.
- **Lithology (`Lithology`)**: Logged rock type over `[From, To]` (e.g., `Basalt`, `Dolerite`, `Regolith`, `Mylonite`).
- **Assay & Gold Grade (`Au_mean_ppm`)**: Laboratory gold concentration in parts per million ($\text{1 ppm} \equiv \text{1 g/t}$).
- **Composite Samples**: Equalized sub-intervals (e.g., $\le 2.0\text{ m}$) so a 10 m uniform interval does not get under-weighted $10:1$ against ten 1 m samples during machine learning training.

**Why drillhole data is not already a 3-D model**: Drillholes cover $<0.1\%$ of subsurface volume as sparse 1-D lines, leaving large 3-D gaps between holes (`42` holes across $\sim 2.77 \times 2.17 \times 1.84\text{ km}^3$). A 3-D model must desurvey curved 1-D paths into `(X, Y, Z)` space and probabilistically infer rock types, interfaces, and grades at every supported volumetric voxel between holes.

---

### B2. Data Loading

- **Generic Paterson Loader ([src/data/loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py#L134-L193))**: Reads `.xlsx` sheet `Common_Only` (`Mastersheet_Paterson_geology_azimuth_filled.xlsx` or `_grouped_aligned.xlsx`), resolves `'Rock type'` / `'ROCK_TYPE'`, checks `validate_strat_alignment()` for misaligned row orders (`L50-80`), fills `Dip=-90`, `Azimuth=0`, drops `To <= From` or missing coordinates, and filters by `Location` according to `study_mode`.
- **Fimiston Loader ([src/data/fimiston_loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py#L67-L138))**:
  - Reads `data/Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx`, sheet `MasterSheet`.
  - Actual raw Excel dimensions (verified via pandas inspection): **`3,651` rows $\times$ `25` columns**. Zero exact duplicate rows and zero duplicate `(Hole_ID, From, To)` keys; zero overlapping intervals within any hole (`0` overlapping pairs).
  - Exact raw column list: `['Hole_ID', 'SampleID', 'From', 'To', 'Mid_Depth_m', 'Dip', 'Azimuth', 'Interval_Length_m', 'Lithology', 'Texture', 'Shear_intensity', 'Alteration', 'Alteration_intensity', 'Sulfide_Mineralogy', 'Sulfide_intensity', 'Vein_Data', 'Au_mean_ppm', 'Gold_Zone', 'AMG_E', 'AMG_N', 'Local_N', 'Local_RL', 'Lat', 'Long', 'Hole_Depth_m']`.
  - Null counts in raw sheet: `Texture` (`1,730`), `Sulfide_Mineralogy` (`2,296`), `Vein_Data` (`1,613`), `Lat` (`2,547`), `Long` (`2,547`); **0 missing** in `Hole_ID`, `From`, `To`, `Dip`, `Azimuth`, `Lithology`, `Au_mean_ppm`, `AMG_E`, `AMG_N`, `Local_RL`.
  - Column renames & domain mapping: `AMG_E -> Easting`, `AMG_N -> Northing`, `Local_RL -> RL`, `Lithology -> Raw_Lithology`. When `group_lithologies=True`, `FIMISTON_LITHOLOGY_MAP` collapses `19` raw rock names into **`7` grouped classes**; `SIMPLE_STRAT` assigns `"cover"` strictly to `Regolith` and `"basement"` to the remaining 6 Archean rock groups (`L108-110`). Missing/lower-clipped `Au_mean_ppm` defaults to `0.005` (`L119`). Rows are sorted by `["Hole_ID", "From"]`.

#### Drillhole Fleet Composition (`42` Unique Holes, `5,487.6 m` Raw Drilled Length)

| Group | Count | Hole IDs & Depth Intervals (`From` to `To` in m) | Collar `Local_RL` (m) |
|---|---|---|---|
| **Shallow Interface (`IAC*`)** | 36 | Vertical/short surface interface holes (`0.0–5.0 m` each) | Around `-51.9 m` to `-64.99 m` |
| **Mid-Depth `IAC0129`** | 1 | `IAC0129`: `0.0–50.0 m` (`50` rows) | `-51.90 m` |
| **Deep Diamond (`BAGD001`)** | 1 | `BAGD001`: `0.0–707.9 m` (`381` rows) | `-64.99 m` |
| **Deep Diamond (`CSGD016`)** | 1 | `CSGD016`: `71.9–936.7 m` (`569` rows) | `-58.97 m` |
| **Deep Diamond (`CSGD017`)** | 1 | `CSGD017`: `116.7–633.7 m` (`305` rows) | `-58.97 m` |
| **Deep Diamond (`GGGD053`)** | 1 | `GGGD053`: `69.0–1818.8 m` (`1,342` rows) | `-56.97 m` |
| **Wedge/Daughter (`GGGD053B`)** | 1 | `GGGD053B`: `748.1–2169.9 m` (`824` rows, wedges off `GGGD053`) | `-56.97 m` |

#### Lithology, Gold Grade (`Au_mean_ppm`), Gold Zone & Alteration Distributions (Raw `3,651` Rows vs. `3,852` Composites)

- **`Au_mean_ppm` raw distribution**: min `0.005`, Q25 `0.0075`, median `0.010`, Q75 `0.050`, P90 `0.380`, P95 `0.810`, P99 `3.198`, max `73.700`, arithmetic mean `0.2234`, std `1.6188` ppm.
- **`Gold_Zone` raw counts** (categorical cutoffs at `1.0` & `2.0 ppm`): `Barren` (`3,500`), `Potential` (`78`), `Prospect` (`73`). **Note:** `Gold_Zone` is **never used as a neural feature**; `run_fimiston_pipeline.py:595-600` only derives `gold_zone_vol` post-hoc from modeled `au_grade_vol`.
- **`Alteration` raw counts**: `Unaltered` (`1,910`), `Carbonate zone` (`1,139`), `Chlorite zone` (`413`), `Pyrite zone` (`106`), `Actinolite zone` (`83`).
- **Grouped Classes (`7`) & Post-Composite Counts (`3,852`)**: `Basalt` (`1,812`), `Dolerite` (`1,360`), `Regolith` (`238`), `Felsic / Volcano-sedimentary` (`195`), `Sediments` (`139`), `Shear / Vein Zone` (`58`), `Porphyry intrusive` (`50`). Stratigraphic counts: `basement = 3,614`, `cover = 238`.

---

### B3. Desurveying

**Desurveying** transforms downhole `(From, To, Dip, Azimuth)` intervals into 3-D `(X, Y, Z)` coordinates.

#### Tangent Direction Equations

Given negative-downward inclination $\delta = \text{radians}(\text{Dip})$ (so vertical down $\text{Dip} = -90^\circ \implies \delta = -\pi/2$) and clockwise-from-North bearing $\alpha = \text{radians}(\text{Azimuth})$, the unit direction vector $\mathbf{u} = (u_x, u_y, u_z)$ along increasing measured depth is:

$$u_x = \cos(\delta)\sin(\alpha), \qquad u_y = \cos(\delta)\cos(\alpha), \qquad u_z = \sin(\delta)$$

- At $\text{Dip} = -90^\circ$: $\cos(-\pi/2)=0$, $\sin(-\pi/2)=-1 \implies \mathbf{u} = (0, 0, -1)$ (purely downward, reducing `Z`).
- At $\text{Dip} = -60^\circ, \text{Azimuth} = 270^\circ$: $\cos(-60^\circ) = 0.5$, $\sin(270^\circ) = -1$, $\cos(270^\circ) = 0$, $\sin(-60^\circ) \approx -0.8660 \implies \mathbf{u} = (-0.5000, 0.0000, -0.8660)$.

#### Implementation Difference: Generic vs. Fimiston

1. **Generic Paterson (`desurvey_and_composite`, [src/data/loader.py#L251-L301](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py#L251-L301))**: Assumes a **straight ray from collar** using each interval's own Dip/Azimuth directly:
   $$(X, Y, Z) = (E_0, N_0, RL_0) + m \cdot \mathbf{u}_{\text{row}}$$
   for midpoint depth $m$. If Dip/Azimuth changes downhole, each row jumps onto a different straight ray from surface rather than bending smoothly.
2. **Fimiston (`_integrate_hole_trajectory` & `desurvey_fimiston_and_composite`, [src/data/fimiston_loader.py#L141-L271](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py#L141-L271))**:
   - Sorts holes with `hole_order = sorted(..., key=lambda h: (1 if h.endswith("B") and h[:-1] in grouped else 0, h))` so parent `GGGD053` runs before daughter `GGGD053B`.
   - **Kickoff Logic (`L158-174`)**:
     - If `parent_traj is not None` and first `From = f_0 > 0` (applied to `GGGD053B` at `f_0 = 748.1 m`): interpolates starting `(x, y, z)` linearly along the parent's `(md, X, Y, Z)` polyline (`np.interp`).
     - Otherwise starts at `(e0, n0, rl0) + f0 * u_0` (`L165-173`). *(Audit note: holes like `CSGD016`, `CSGD017`, `GGGD053` have `From[0] > 0` (`71.9`, `116.7`, `69.0`), so projecting `f0 * u_0` treats `(Easting, Northing, RL)` as the surface collar before `f0` casing rather than the position at `f0`.)*
   - **Piecewise Tangential Integration (`L178-226`)**: Uses **piecewise constant-direction straight segments (Euler/Tangential method)** rather than smooth Minimum Curvature spherical arcs. At any gap (`f_m > cur_md`), advances using the *current* row's vector $\mathbf{u}$, records composite midpoints along the segment, then advances the hole tip $(x,y,z) \leftarrow (x,y,z) + \text{seg\_len}\cdot\mathbf{u}$ and `cur_md <- t_m`. Because typical Fimiston survey/assay intervals are short ($\sim 1\text{–}2\text{ m}$), tangential integration approximates minimum curvature closely, though classical minimum curvature would average $\mathbf{u}_{i-1}$ and $\mathbf{u}_i$ over the interval.

#### Numerical Desurveying Example (Illustrative Curving Hole)

Collar $(E_0, N_0, RL_0) = (356000.0, 6594000.0, -57.0)\text{ m}$:
- Interval 1: `From=0, To=2 m`, `Dip=-60°`, `Azimuth=270°` $\implies \mathbf{u}_1 = (-0.5, 0, -0.866025)$.
  - Tip at $2\text{ m}$: $(356000 - 1.0, 6594000, -57 - 1.7321) = (355999.0, 6594000.0, -58.7321)$.
- Interval 2: `From=2, To=4 m`, `Dip=-55°`, `Azimuth=265°` $\implies \mathbf{u}_2 \approx (-0.5714, -0.0500, -0.8192)$.
  - Composite midpoint $m_{\text{rel}} = 1.0\text{ m}$: $(355999.0 - 0.5714, 6594000 - 0.0500, -58.7321 - 0.8192) = (355998.43, 6593999.95, -59.55)$.

---

### B4. Compositing

- **Why needed**: Raw assay intervals vary in length (`0.1 m` quartz veins up to multiple metres). Equal-length compositing stabilizes sample support and prevents short erratic vein logs from dominating spatial training counts equally with thick basalt units, or thick logs from being underrepresented.
- **Actual Implementation (`_integrate_hole_trajectory`, [src/data/fimiston_loader.py#L201-L220](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py#L201-L220))**:
  - Configured `composite_step_m = 2.0` (`5.0` in Paterson).
  - For each interval of length $L = t_m - \text{start\_md}$:
    $$n_{\text{steps}} = \max\left(1, \left\lceil \frac{L}{2.0} \right\rceil\right)$$
  - Splits $[0, L]$ into $n_{\text{steps}}$ equal sub-segments and places one composite point at each sub-segment midpoint `m_rel`, inheriting the parent interval's constant `Rock type`, `Raw_Lithology`, `SIMPLE_STRAT`, `Au_mean_ppm`, `Gold_Zone`, and `Alteration`.
  - **What is NOT done**: It **splits** long intervals ($> 2.0\text{ m}$), e.g., a $3.0\text{ m}$ interval splits into two $1.5\text{ m}$ composites (`3,651 -> 3,852` rows), **but never merges short adjacent intervals** ($< 2.0\text{ m}$, such as $0.4\text{ m}$ vein samples).
  - **Missing & Overlapping Intervals**: Intervals with `To <= From` or missing `(Easting, Northing, RL)` are dropped on load (`L132-135`). Unsampled downhole gaps (`f_m > cur_md`) advance the cumulative position silently without creating composite rows (`L188-194`). Overlapping intervals (`t_m <= cur_md`, hence `seg_len <= 0`) would be skipped (`L198-199`), though Fimiston has `0` overlapping interval pairs.

#### Numerical Compositing Example

Consider a single hole with two consecutive logged intervals:
1. `From=10.0, To=15.0` (`L=5.0 m`), `Lithology=Basalt`, `Au=0.20 ppm`: $n_{\text{steps}} = \lceil 5/2 \rceil = 3$. Edges $[0, 1.667, 3.333, 5.0]$, midpoints at `10.833 m`, `12.500 m`, `14.167 m` — producing **3 composite rows** (`Au=0.20`).
2. `From=15.0, To=15.6` (`L=0.6 m`), `Lithology=Quartz vein`, `Au=8.50 ppm`: $n_{\text{steps}} = \max(1, \lceil 0.6/2 \rceil) = 1$. Midpoint at `15.300 m` — producing **1 composite row** (`Au=8.50`). Note that `Au=8.50` is **not length-diluted** onto adjacent composites during training (`GeoGradeResAttnNet` weights points equally, whereas `compute_drillhole_lithology_gold_table` weights raw intervals by length).

---

### B5. Topography and Depth Features

Implemented in `TopographySurface` ([src/data/loader.py#L213-L246](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py#L213-L246)) and `add_depth_features` (`L304-318`):

- **Model**: Fits `scipy.interpolate.RBFInterpolator((xy - _mean) / _scale, RL, kernel="thin_plate_spline", smoothing=1.0)` over the unique collars in `collars_df` (`42` points in Fimiston).
- **Thin-Plate Spline (TPS)**: Minimizes bending energy $\iint (\partial_{xx}^2 f + 2\partial_{xy}^2 f + \partial_{yy}^2 f)\,dx\,dy$ subject to smoothed residuals via basis $\phi(r) = r^2 \ln(r)$ plus an affine linear trend $a_0 + a_1 x + a_2 y$.
- **Safeguard Clamping (`L238`)**: Outputs are clipped to `[_rl_min, _rl_max] = [RL.min() - 5.0, RL.max() + 5.0]` (`[-69.99 m, -46.90 m]` in Fimiston), capping extreme polynomial overshoot outside the collar convex hull (useful in Mt Sears / Fimiston when a `120 m` padded corner extends past shallow `IAC` clusters).
- **Depth Feature**:
  $$\text{Depth\_Below\_Surf}(\mathbf{x}) = \max\big(0,\; \text{Topo\_RL}(x, y) - Z\big)$$
  During 3-D grid inference (`run_fimiston_pipeline.py:494`), every grid voxel above `topo_2d[i, j]` is flagged invalid (`~below_topo`, `5,120` air voxels masked in `outputs_fimiston`) so no rock or grade is emitted above the inferred topography surface.
- **Extrapolation Risk**: TPS uses a global linear degree-1 polynomial trend. Across spatially clustered collars (37 shallow `IAC` holes clustered northwest vs. 5 sparse deep collars south/southeast, plus a shared `-56.97 m` collar RL duplicated for `GGGD053` and `GGGD053B`), the affine plane can drift sharply in undrilled corners before slamming flat against `_rl_min`/`_rl_max`.

---

## PART C — Feature Engineering and Spatial Context

### C1. Input Feature Tables Across All Three Neural Models

All three models share the same normalized 4-D query vector (`coord_dim = 4`) and differ in their $k$-NN neighbor token dimension (`k = 32`).

| Model | Query `coords` (`(B, 4)`) | Token Columns per Neighbor $j \in \{1..32\}$ | Token Dim `D` | Additional Model Input |
|---|---|---|---|---|
| **Stage 1: Stratigraphy** (`GeoResAttnCapsNetPlus`) | `[x_n, y_n, z_n, d_surf_n]` | `0..2`: `rel_x, rel_y, rel_z` (normalized diff)<br>`3`: `d_xy` (horiz norm dist)<br>`4`: `d_aniso` (aniso norm dist)<br>`5`: `w_idw_norm` (sum=1 over 32)<br>`6..7`: one-hot `y_strat` (`cover=0, basement=1`) | `8` (`6 + 2`) | None |
| **Stage 2A: Lithology** (`GeoResAttnCapsNetPlus`) | `[x_n, y_n, z_n, d_surf_n]` | `0..5`: same spatial/weight features<br>`6..6+C-1`: one-hot `y` (`7` classes in Fimiston -> `6..12`) | `6 + C` (`13` in Fimiston) | Stage 1 probabilities consumed downstream in `apply_hierarchical_gate` |
| **Stage 2B: Gold Grade** (`GeoGradeResAttnNet`) | `[x_n, y_n, z_n, d_surf_n]` | `0..5`: same spatial/weight features<br>`6..6+C-1`: one-hot `y` (`7` lith classes -> `6..12`)<br>`6+C` (`13`): neighbor `log10(Au_ppm + 0.005)`<br>`6+C+1` (`14`): binary `1(Au >= 0.5 ppm)` | `6 + C + 2` (`15` in Fimiston) | Scalar `idw_log_au` `(B,)`, computed in `build_grade_knn_context` |

*(Note: `build_knn_context` in [src/data/features.py#L148-L157](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py#L148-L157) also returns a tabular matrix `tab_feats (N, 6+C)` = `[query_xyz_norm(3), idw_probs(C), min_dist, mean_dist, entropy]` and `idw_probs (N, C)`. Neither `main.py` nor `run_fimiston_pipeline.py` feeds `tab_feats` into neural networks—it is only consumed by classical baselines in `validation_suite.py:67-68`.)*

---

### C2. Coordinate Normalization & Random Fourier Features (RFF)

Why raw UTM/AMG coordinates `(356000, 6594000, -862)` cannot be fed directly into an MLP/Transformer:
1. Magnitude mismatch across Easting ($\sim 3.5\times 10^5$), Northing ($\sim 6.6\times 10^6$), and Elevation ($\sim -10^3$) saturates linear layers and destroys isotropic gradient scaling.
2. Standard ReLU/GELU MLPs suffer from **spectral bias** (Rahimi & Recht, 2007; Tancik et al., 2020), learning overly smooth low-frequency functions that blur sharp shear zones and unconformities.

#### Step 1: `CoordinateEncoder` ([src/data/features.py#L20-L46](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py#L20-L46))

Fitted constants observed on Fimiston's `3,852` composites:
- $\boldsymbol{\mu} = [356278.80,\; 6594246.97,\; -862.25]\text{ m}$
- $s_{\text{horiz}} = \max(\sigma_X, \sigma_Y, 1.0) = 564.96\text{ m}$ (note: Z is **centered** by $\mu_Z$, but divided by **horizontal** $\max(\sigma_X, \sigma_Y)$, preserving metric aspect ratio $1:1:1$ before explicit anisotropy scaling!)
- $s_{\text{depth}} = \max(P_{95}(\text{Depth\_Below\_Surf}), 50.0) = 1653.17\text{ m}$

$$\mathbf{q} = \left[\frac{X - \mu_X}{s_{\text{horiz}}},\; \frac{Y - \mu_Y}{s_{\text{horiz}}},\; \frac{Z - \mu_Z}{s_{\text{horiz}}},\; \frac{\text{Depth\_Below\_Surf}}{s_{\text{depth}}}\right] \in \mathbb{R}^4$$

#### Step 2: `RandomFourierEncoding` ([src/models/capsnet.py#L38-L52](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py#L38-L52))

Initializes a **non-trainable** (`register_buffer`) random frequency matrix $\mathbf{B} \in \mathbb{R}^{4 \times 64}$ drawn i.i.d. from $\mathcal{N}(0, \text{scale}^2)$ with $\text{scale} = 2.0$:

$$\boldsymbol{\gamma}(\mathbf{q}) = \big[\mathbf{q},\; \sin(2\pi\,\mathbf{q}\mathbf{B}),\; \cos(2\pi\,\mathbf{q}\mathbf{B})\big] \in \mathbb{R}^{4 + 2(64)} = \mathbb{R}^{132}$$

Because $\sin$ and $\cos$ span frequencies up to Nyquist ranges governed by $\text{scale}=2.0$, the downstream `query_proj` linear layer can isolate narrow tabular lodes and horizontal unconformity contacts.

*Illustrative numeric trace*: For $\mathbf{q} = [0.20, -0.10, 0.50, 0.12]$ and first column $\mathbf{b}_1 = [1.5, -2.0, 0.8, 1.0]^\top$: $\mathbf{q}^\top \mathbf{b}_1 = 0.30 + 0.20 + 0.40 + 0.12 = 1.02$; $2\pi(1.02) = 6.4088\text{ rad}$; $\sin(6.4088) = 0.1253$, $\cos(6.4088) = 0.9921$.

---

### C3. Anisotropic $k$-NN Spatial Context

Implemented identically in `build_knn_context` ([src/data/features.py#L53-L158](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py#L53-L158)) and `build_grade_knn_context` ([src/models/grade_net.py#L39-L122](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py#L39-L122)):

- **Anisotropic Metric**: Reference and query coordinates `(x_n, y_n, z_n)` are scaled element-wise by $\mathbf{s} = [1.0, 1.0, s_z]$ (`aniso_z = 2.0` for Fimiston lithology/grade; `6.0` for Fimiston stratigraphy; `8.0` for Paterson):
  $$d_{\text{aniso}}(\mathbf{p}, \mathbf{r}_j) = \sqrt{(x_p - x_j)^2 + (y_p - y_j)^2 + \big(s_z (z_p - z_j)\big)^2}$$
  **Numerical example**: For $\Delta x = 0.1, \Delta y = 0.0, \Delta z = 0.1$ (normalized units):
  - At `aniso_z = 2.0`: $d_{\text{aniso}} = \sqrt{0.01 + (2\times 0.1)^2} = \sqrt{0.05} \approx 0.2236$.
  - At `aniso_z = 6.0`: $d_{\text{aniso}} = \sqrt{0.01 + (6\times 0.1)^2} = \sqrt{0.37} \approx 0.6083$ (vertical separations are penalized $3\times$ more strongly, enforcing flat regolith-sheet continuity!).
- **Same-Hole Exclusion & Fallback Behavior**:
  When `exclude_same_hole=True` (used during CV training and Stage 2 final training):
  1. Queries `cKDTree` for only `k_fetch = min(M, 4 * k) = 128` nearest neighbors (`L95`, `L71`).
  2. Filters `ref_holes != query_holes[i]`.
  3. **If $|v_i| \ge 32$**: takes the first 32 cross-hole neighbors.
  4. **If $0 < |v_i| < 32$**: pads remaining slots by repeating the farthest cross-hole neighbor `(vi[-1], vd[-1])`.
  5. **If $|v_i| = 0$ (all 128 nearest points belong to the query point's own hole!)**: falls back (`else`, `features.py:114-116`, `grade_net.py:90-92`) to `idxs_all[i][:k]` — **silently re-introducing same-hole target neighbors!** On Fimiston's `3,852` composites (deep long diamond holes spaced hundreds of meters apart with 2 m steps), lightweight audit verification confirmed this fallback fires **`1,683` times (`43.7%`) at `aniso_z=2.0`** and **`841` times (`21.8%`) at `aniso_z=6.0`**!

---

### C4. IDW Interpolation

The codebase implements **two distinct IDW formulations** with different exponents/smoothing constants and coordinate spaces:

1. **Neural Token & Baseline IDW (`features.py:126`, `grade_net.py:101`)**:
   Operates in normalized coordinate space with `c = 1e-3` and exponent `p = 2`:
   $$w_j = \frac{1}{(d_{\text{aniso}, j} + 10^{-3})^2}, \qquad \tilde{w}_j = \frac{w_j}{\sum_{m=1}^{32} w_m}$$
   Produces `idw_probs` (`sum_j \tilde{w}_j y_j`) and `idw_log_au = \sum_j \tilde{w}_j \log_{10}(\text{Au}_j + 0.005)`. Notice that for grid points coincident with an assay (`d = 0`), $(10^{-3})^{-2} = 10^6$ creates near-exact kriging-like snap behavior, whereas in normalized space distances $\sim 0.05\text{–}0.5$ weight nearest points sharply.
2. **Stage 3 Linear Grade IDW Blend (`run_fimiston_pipeline.py:547-555`) & Alteration $k$-NN (`export_3d_orebody_geometry.py:591-593`)**:
   Operates in **raw meters** on `k=16` neighbors with `c = 15.0 m`:
   $$w_j = \frac{1}{(d_{\text{aniso, m}, j} + 15.0)^2}, \qquad \widehat{\text{Au}}_{\text{IDW, lin}} = \sum_{j=1}^{16} \tilde{w}_j\,\text{Au}_j$$
   Why the `15.0 m` nugget/smoothing term? It acts as a semi-local nugget/regularization radius (~half a voxel width), preventing bullseye spikes on isolated high-grade (`73.7 ppm`) composite assays.

#### Worked 3-Neighbor IDW Numerical Example (Baseline Log-Grade)

Suppose query voxel has 3 normalized neighbors ($s_z=2.0$, $c=10^{-3}$) with distances $d_1=0.05, d_2=0.10, d_3=0.20$ and assays $\text{Au} = [2.00, 0.50, 0.01]\text{ ppm}$:
- Log targets $\log_{10}(\text{Au} + 0.005)$: $\ell_1 = 0.3021$, $\ell_2 = -0.2967$, $\ell_3 = -1.8239$.
- Unnormalized weights: $w_1 = 1/(0.051)^2 = 384.47$, $w_2 = 1/(0.101)^2 = 98.03$, $w_3 = 1/(0.201)^2 = 24.75$.
- Sum $\sum w = 507.25 \implies \tilde{w}_1 = 0.7579,\; \tilde{w}_2 = 0.1933,\; \tilde{w}_3 = 0.0488$.
- $\text{idw\_log} = 0.7579(0.3021) + 0.1933(-0.2967) + 0.0488(-1.8239) = 0.2290 - 0.0574 - 0.0890 = +0.0826 \implies 10^{0.0826} - 0.005 = 1.204\text{ ppm}$.

*(Notice also Jensen's inequality: linear-space weighting of those same normalized weights would yield $0.7579(2.00) + 0.1933(0.50) + 0.0488(0.01) = 1.613\text{ ppm}$, illustrating why weighted log-averages systematically underestimate arithmetic mean gold grade—precisely why `run_fimiston_pipeline.py:559-563` injects a linear IDW blend in Stage 3.)*

---

### C5. Feature Leakage & Spatial Validation Paths

| Leakage Type | Code Status in `run_fimiston_pipeline.py` & `main.py` | Code Status in `run_validation_crosscheck.py` |
|---|---|---|
| **Target / Same-Hole Leakage during Training** | **Mitigated partially, leaked when fallback hits**: `exclude_same_hole=True` drops same-hole points when found within top 128 neighbors, **but silently falls back** (`features.py:114-116`, `grade_net.py:90-92`) to same-hole neighbors (`1,683` times in Fimiston at `aniso_z=2.0`, `841` times at `aniso_z=6.0`). | Same `build_knn_context` function is called (`L140, 143`) on the 80% training set, so same-hole fallback inside training folds persists, though the **20% blind test holes** (`L141, 144`) strictly query *only* 80% train holes (`zero target leakage`). |
| **Spatial Autocorrelation / Validation Leakage** | Validation in `cross_validation.py:74-77,92-95` and `run_grade_cross_validation:220-226` strictly queries `ref = coords_3d_norm[tr_idx]` against `va_idx` from disjoint `GroupKFold` boreholes. **No held-out labels leak into validation queries.** | Strictly isolated 20% `GroupShuffleSplit` blind holes. |
| **Preprocessing & Normalization Leakage** | **CONFIRMED**: `TopographySurface(collars_df)` (`L292`), `encode_labels` + `build_domain_masks` (`L297-301`), and `CoordinateEncoder(coords_raw, depth_raw)` (`L316`) are all computed over **100% of boreholes before Stage 1 CV**. Furthermore, in **Stage 2 final training** (`L419-466`), `train_model` optimizes early stopping on `fold_splits[0]` (`va_f`), then `finetune_on_all` updates weights on 100% of data without holdout. | **CLEAN**: `TopographySurface(tr_collars)`, `build_domain_masks(comp_tr)`, and `CoordinateEncoder(comp_tr)` are fitted strictly on 80% training holes before touching 20% blind holes (`L106-125`). |

---

## PART D — Neural Network Architecture

### D1. Overall Model Hierarchy

The system decomposes 3-D subsurface prediction into three deep modules joined sequentially/parallel at inference:

```mermaid
flowchart LR
    Q["Query Voxel (4D norm) +\nk-NN Context (k=32)"] --> M1["Stage 1: GeoResAttnCapsNetPlus\n(token_dim=8, 2 classes)\nP(cover), P(basement)"]
    Q --> M2["Stage 2A: GeoResAttnCapsNetPlus\n(token_dim=13, 7 classes)\nP_raw(Lithology | q)"]
    Q --> M3["Stage 2B: GeoGradeResAttnNet\n(token_dim=15 + idw_log)\nlog10(Au+0.005), logit(Ore>=0.5)"]
    M1 -->|"strat_probs (N,2)"| GATE["Hierarchical Gate\n(apply_hierarchical_gate)"]
    M2 -->|"lith_probs (N,7)"| GATE
    M1 -->|"P(basement)"| UNCONF["Unconformity Surface\nZ(x,y) where P=0.5"]
    GATE --> LVOL["Smoothed + CC-Cleaned\nLithology Block (masked_vol)"]
    M3 -->|"0.45*neural_exp + 0.55*IDW_lin"| GVOL["Smoothed + Conditioned\nGold Grade Block (au_grade_vol)"]
```

*(Note: `GeoGradeResAttnNet` receives **true logged neighbor lithology one-hot** inside `g_tok_g` (`build_grade_knn_context`, `run_fimiston_pipeline.py:501-503`), NOT Stage 2A predicted voxel lithology! Thus Stage 2B and Stage 2A execute in parallel rather than Stage 2B conditioning on predicted voxel rock types.)*

---

### D2. Stage 1 & Stage 2A: `GeoResAttnCapsNetPlus`

Source: [src/models/capsnet.py#L171-L279](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py#L171-L279).

1. **Query Path (`L196-204`, `L251`)**:
   $$\mathbf{c}_0 \in \mathbb{R}^{B \times 4} \xrightarrow{\text{RFF}} \mathbb{R}^{B \times 132} \xrightarrow{\text{Linear}(132,128)+\text{LN}+\text{GELU}+\text{Drop}(0.15)} \mathbf{Q}_0 \in \mathbb{R}^{B \times 1 \times 128}$$
2. **Neighbor Token Path (`L205-212`, `L252`)**:
   $$\mathbf{T} \in \mathbb{R}^{B \times 32 \times D} \xrightarrow{\text{Linear}(D,128)+\text{LN}+\text{GELU}+\text{Drop}+\text{Linear}(128,128)+\text{LN}} \mathbf{KV} \in \mathbb{R}^{B \times 32 \times 128}$$
   ($D = 8$ in Stage 1 -> `322,432` params; $D = 13$ in Stage 2A -> `333,312` params).
3. **2-Layer Spatial Cross-Attention (`L214-225`, `L254-258`)**:
   For $l \in \{1, 2\}$ with $H=4$ heads ($d_h = 32$):
   $$\mathbf{Q}_l' = \text{LayerNorm}\big(\mathbf{Q}_{l-1} + \text{MHA}(\mathbf{Q}_{l-1}, \mathbf{KV}, \mathbf{KV})\big), \qquad \mathbf{Q}_l = \mathbf{Q}_l' + \text{PreNormResMLP}(\mathbf{Q}_l')$$
4. **IDW Residual Context Pooling & Fusion (`L228-234`, `L261-262`)**:
   Extracts the explicit normalized IDW weight column `tokens[..., 5:6]` ($\tilde{w}_{b,j}$) directly to compute a deterministic distance-weighted average of neighbor key-value embeddings:
   $$\mathbf{p}_{\text{IDW}} = \sum_{j=1}^{32} \tilde{w}_{b,j}\,\mathbf{KV}_{b,j} \in \mathbb{R}^{B \times 128}$$
   Concatenates `[Q_2.squeeze(1), p_IDW] -> (B, 256)` -> `Linear(256, 128) + LN + GELU + Drop + PreNormResMLP(128)` -> $\mathbf{f} \in \mathbb{R}^{B \times 128}$.
5. **Primary Capsules (`L236-238`, `L264-269`)**:
   Projects `128 -> 16 * 8` (`n_primary_caps = 16`, `primary_dim = 8`), reshapes to `(B, 16, 8)`, and applies non-linear `squash` (`L28-31`):
   $$\text{squash}(\mathbf{s}) = \frac{\|\mathbf{s}\|^2}{1 + \|\mathbf{s}\|^2}\,\frac{\mathbf{s}}{\sqrt{\|\mathbf{s}\|^2 + 10^{-8}}}$$
6. **Dynamic Routing Digit Capsules (`DigitCapsLayer`, `L69-110`)**:
   Learns transformation tensors $\mathbf{W} \in \mathbb{R}^{1 \times 16 \times C \times 16 \times 8}$. Computes vote vectors $\hat{\mathbf{u}}_{j|i} = \mathbf{W}_{ij}\mathbf{p}_i \in \mathbb{R}^{16}$. Initializes zero routing logits $b_{ij} = 0$ and runs `routing_iters = 3` iterations (`it = 0, 1, 2`):
   $$c_{ij} = \frac{\exp(b_{ij})}{\sum_k \exp(b_{ik})}, \qquad \mathbf{v}_j = \text{squash}\!\left(\sum_{i=1}^{16} c_{ij}\,\hat{\mathbf{u}}^{\text{det}}_{j|i}\right), \qquad b_{ij} \leftarrow b_{ij} + \langle \hat{\mathbf{u}}^{\text{det}}_{j|i},\, \mathbf{v}_j \rangle \;\;(\text{for } it < 2)$$
   Only the final iteration `it == routing_iters - 1` keeps gradients flowing through non-detached $\hat{\mathbf{u}}_{j|i}$ (`L103-104`). Note: if `routing_iters < 1`, `v_j` is never assigned (`UnboundLocalError`).
7. **Probability Conversion (`L272-279`)**:
   $$L_j = \sqrt{\|\mathbf{v}_j\|_2^2 + 10^{-8}} \in (0, 1), \qquad P(y = j \mid \mathbf{x}) = \text{softmax}_j(6.0 \cdot L_j)$$
   Because $\|\mathbf{v}_j\| \in [0, 1)$, multiplying by temperature `6.0` spreads softmax probabilities meaningfully instead of capping near uniform distributions.

---

### D3. Hybrid Loss Function (`FocalMarginHybridLoss`, `capsnet.py:117-164`)

Given class weights $w_c = (N_c^{-1/2}) / \overline{N^{-1/2}}$ (`trainer.py:51-60`), one-hot targets $t_{bc}$, and capsule lengths $L_{bc}$:

$$\mathcal{L}_{\text{margin}, b} = w_{y_b}\sum_{c=1}^{C}\Big[t_{bc}\,\max(0,\, 0.9 - L_{bc})^2 + 0.5\,(1 - t_{bc})\,\max(0,\, L_{bc} - 0.1)^2\Big]$$

$$\text{CE}_b = -\log\text{softmax}_{y_b}(6.0 \cdot \mathbf{L}_b) \cdot w_{y_b}, \qquad \mathcal{L}_{\text{focal}, b} = (1 - e^{-\text{CE}_b / w_{y_b}?})\text{ in code: } (1 - e^{-\text{CE}_b})^{1.5}\,\text{CE}_b$$

*(Specifically in PyTorch `L157-163`, `ce = F.cross_entropy(lengths * 6.0, targets, weight=class_weights, reduction="none")` returns the class-weighted cross-entropy scalar per sample, and `focal_ce = (((1 - torch.exp(-ce)) ** 1.5) * ce).mean()`, summed as `margin_loss + 0.35 * focal_ce`.)*

---

### D4. Stage 2B: `GeoGradeResAttnNet`

Source: [src/models/grade_net.py#L155-L230](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py#L155-L230) (`303,106` parameters for Fimiston `token_dim=15`).

- **Log-Grade Transform (`L23-36`)**:
  $$\ell(\text{Au}) = \log_{10}\big(\max(\text{Au}, 0) + 0.005\big), \qquad \widehat{\text{Au}}(\ell) = \min\!\Big(\text{max\_au\_cap},\;\max\big(0,\, 10^\ell - 0.005\big)\Big)$$
  Why `eps = 0.005`? It matches Fimiston's exact detection limit floor (`0.005 ppm`), preventing $\log_{10}(0) \to -\infty$ and spanning $[-2.301, +1.868]$ over $[0.005, 73.7]\text{ ppm}$.
- **Dual-Head Residual Architecture (`L202-230`)**:
  Reuses identical RFF (`132 -> 128`), token MLP (`15 -> 128`), 2-layer cross-attention, and IDW pooling (`p_IDW`), then concatenates the **scalar log-IDW baseline** `idw_log`:
  $$\mathbf{f}_{\text{grade}} = \text{Fusion}_{257 \to 128}\big([\mathbf{Q}_2,\; \mathbf{p}_{\text{IDW}},\; \text{idw\_log}]\big) \in \mathbb{R}^{B \times 128}$$
  $$\widehat{\ell} = \text{idw\_log} + \mathbf{w}_g^\top \mathbf{f}_{\text{grade}} + b_g, \qquad z_{\text{ore}} = \mathbf{w}_o^\top \mathbf{f}_{\text{grade}} + b_o$$
- **Joint Regression + Ore Classification Loss (`L276-294`)**:
  Let $o_b = \mathbf{1}(\text{Au}_b \ge 0.5\text{ ppm}) \in \{0, 1\}$, `pos_rate = max(mean(tr_ore), 0.02)`, `pos_weight = (1 - pos_rate) / pos_rate`:
  $$\mathcal{L}_{\text{grade}} = \text{mean}_b\Big[(1 + 1.5\,o_b)\cdot \text{SmoothL1}(\widehat{\ell}_b, \ell_b;\; \beta=0.35)\Big] + 0.25\cdot \text{BCEWithLogits}(z_{\text{ore}, b}, o_b;\; \text{pos\_weight})$$
  Up-weighting mineralized samples by $2.5\times$ (`1 + 1.5*bore`) counters heavy skewness where $\sim 93\%$ of Fimiston intervals are $<0.5\text{ ppm}$.

---

### D5. Intuitive Foundations, Trade-offs & Limitations of Building Blocks

| Module | Intuitive Analogy | Why Used in 3-D Geology | Strengths | Limitations in Current Code |
|---|---|---|---|---|
| **RFF** (`RandomFourierEncoding`) | Tuning a radio across 64 spatial wavelengths instead of reading one raw GPS coordinate. | Sharpens high-frequency contacts (unconformity surfaces, narrow shear lodes). | Exempt from spectral bias; parameter-free (`B` buffer). | Random frequency matrix `B` is unseeded across runs unless `seed_everything` precedes creation; `rff_scale=2.0` can overfit noise near drillholes (`MC` doesn't vary `B`). |
| **Multi-Head Cross-Attention** (`4 heads`, `2 layers`) | Asking 4 geological experts ("look North-South", "look along plunge", "check Basalt contacts", "check grade continuity") to interrogate the 32 closest composites simultaneously. | Learned soft anisotropic similarity beyond simple $1/d^2$ Euclidean decay. | Permutation-invariant over neighbor order; distinguishes high-angle veins from flat strata via `rel_xyz`. | Query sequence length is `1`, so neighbor–neighbor interactions (`k x k`) are never computed (no self-attention among neighbors!). |
| **Capsule Routing** (`16 x 8D -> C x 16D`) | Sixteen "structural parts" voting on which rock unit holds them; agreements amplify that class vector's length (`||v_j||`). | Intended to represent sub-facies or orientation modes within one rock class and prevent overconfident softmax saturation. | Margin loss naturally leaves uncertain boundary zones with shorter capsule lengths. | Fixed `16` primary caps regardless of class count; `lengths * 6.0` is an ad-hoc calibration multiplier; 3 routing iterations on tabular embeddings add compute without proven gain over linear+focal logits (`validation_suite` never isolated CapsNet vs ResNet head). |
| **MC-Dropout** (`p=0.15`, `10/16` passes) | Consulting the same trained model `10` times with random 15% neural blindspots to see where predictions wobble. | Quantifies model epistemic uncertainty in poorly constrained/mixed regions (Rule 7). | Requires zero retraining; generates infill drilling targets cleanly. | **Stage 1 (`strat_model`) is run deterministically (`deterministic=True`)**, leaving unconformity elevation uncertainty unquantified; and `au_std_vol` measures $\log_{10}$ standard deviation rather than linear ppm prediction intervals. |

---

## PART E — Training and Validation

### E1. Splitting, Optimizers, Schedules & Checkpoints

- **Hole-Grouped Splits (`make_hole_grouped_folds`, [src/data/features.py#L165-L173](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py#L165-L173))**: Uses `sklearn.model_selection.GroupKFold(n_splits=5)` grouped by `Hole_ID` so composites from the same borehole never sit in both train and validation of any CV fold. **Gap noted**: `GroupKFold` does **not** stratify by class labels `y_all`—on Fimiston, rare classes drilled in only 1–2 holes (`Felsic / Volcano-sedimentary` = 2 holes, `Sediments` = 4 holes, `Porphyry intrusive` = 3 holes) are absent from multiple folds!
- **Stage 2 Training Split Shortcut (`run_fimiston_pipeline.py:415-416`, `main.py:357-358`)**: Final models are trained using `tr_f, va_f = fold_splits[0]` (~80% train / 20% early-stopping fold), selecting `best_state`, and **then fine-tuned for `epochs_finetune=8` on 100% of boreholes** without validation tracking (`finetune_on_all` / `finetune_grade_on_all`).
- **Optimizer & Scheduler**:
  - `AdamW(lr=1.5e-3, weight_decay=1e-4)` with `clip_grad_norm_(..., max_norm=2.0)`.
  - `CosineAnnealingLR(opt, T_max=epochs)` decays `lr` down to `eta_min=0.0` (note: several comments/docs reference `1e-5`, which is not passed to `CosineAnnealingLR`). Fine-tuning uses constant `lr = 0.2 * 1.5e-3 = 3.0e-4` with no scheduler.
- **Model Selection Criterion**:
  - Classification (`trainer.py:157-164`): Best validation epoch maximizes $0.5 \cdot \text{Accuracy} + 0.5 \cdot \text{Macro-F1}$ (strongly rewards keeping rare rock types alive, though it can pick noisy epochs if fold 0 lacks rare classes).
  - Grade (`grade_net.py:308-311`): Best epoch minimizes validation $\text{RMSE}(\log_{10}(\text{Au} + 0.005))$.

### E2. Mathematical Evaluation Metrics & Verified Fimiston CV Results

| Metric | Definition & Purpose | Observed Fimiston 5-Fold OOF Result |
|---|---|---|
| **Stratigraphy Accuracy** | $\frac{1}{N}\sum \mathbf{1}(\hat{y}_{\text{strat}} = y_{\text{strat}})$ (Cover vs. Basement). | Fold mean `96.89%` (`100%, 100%, 100%, 91.38%, 93.06%`) |
| **Hierarchical Lithology Acc / Macro-F1 / Kappa** | Overall acc; unweighted class mean $F_1 = \frac{1}{C}\sum \frac{2P_c R_c}{P_c + R_c}$; Cohen's $\kappa = \frac{p_o - p_e}{1 - p_e}$. | Fold mean Acc = `72.67%` (pooled `0.75`); Macro-F1 = `0.3713` (pooled `0.36`); Weighted-F1 = `0.72`. **Per-class OOF F1**: `Regolith 0.85`, `Basalt 0.81`, `Dolerite 0.80`, `Porphyry 0.07`, and **`0.00` for `Felsic / Volcano-sedimentary`, `Sediments`, `Shear / Vein Zone`**. |
| **Grade $\log_{10}\text{RMSE}$, $R^2$, Ore ROC-AUC** | $\sqrt{\overline{(\hat{\ell}-\ell)^2}}$; $1 - \frac{\sum(\ell-\hat{\ell})^2}{\sum(\ell-\bar{\ell})^2}$; area under ROC of `P(Au>=0.5)` (`evaluate_grade_predictions`, `grade_net.py:417-440`). | `ALL_OOF`: `log10_rmse=0.6475`, `log10_r2=-0.0550`, `ppm_mae=0.2126`, `ppm_rmse=1.5867`, `ore_roc_auc=0.5054`, `true_mean_au_ppm=0.2146`, **`pred_mean_au_ppm=0.0466`** (`GeoGradeResAttnNet` raw log predictions systematically under-predict the arithmetic mean gold grade by ~4.6x before Stage 3 linear blending!). |

### E3. Why Independent Spatial Validation Is Stronger in `run_validation_crosscheck.py` vs. Main Pipelines

In [scripts/run_fimiston_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py) and [main.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/main.py), 5-fold CV evaluates **per-composite point predictions** using encoders (`CoordinateEncoder`, `TopographySurface`, `encode_labels`, `build_domain_masks`) pre-fitted on 100% of boreholes, and **neither pipeline evaluates the Stage 3 smoothed/blended 3-D voxel grid (`au_grade_vol`, `masked_vol`) against held-out holes**. Only Paterson's `scripts/run_validation_crosscheck.py` rebuilds an **unconditioned 80%-hole 3-D volume** without leakage and tests voxel + unconformity predictions against 20% blind holes—and that harness has not yet been adapted for Fimiston's 42-hole dataset (`5` deep holes make 5-fold splits highly volatile: e.g., Fold 4 Lith Acc drops to `37.93%` when `BAGD001`/`Dolerite`-heavy deep holes move across folds).

---

## PART F — 3D Grid and Inference

### F1. Moving from Sparse Drillholes to a Dense 3-D Prediction Block

#### Grid Definition ([scripts/run_fimiston_pipeline.py#L85-L106](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L85-L106))

- **Core Dimensions**: `grid_dims = [80, 64, 72] = 368,640` regular rectangular voxel centers (`np.meshgrid(..., indexing="ij")`).
- **Actual Fimiston Bounds & Cell Sizes** (verified directly from `outputs_fimiston/voxel_model_3d_v3.npz`):
  - **X (Easting)**: `gx` spans `355,373.26 m` to `358,138.67 m` (`80` nodes, spacing $\Delta x = 35.01\text{ m}$). Computed as `min/max(comp_df["X"]) ± 120.0 m`.
  - **Y (Northing)**: `gy` spans `6,593,320.20 m` to `6,595,485.94 m` (`64` nodes, spacing $\Delta y = 34.38\text{ m}$). Computed as `min/max(comp_df["Y"]) ± 120.0 m`.
  - **Z (Elevation)**: `gz` spans `-1,891.82 m` (`min(Z) - 30.0 m`) up to `-49.60 m` (`max(collars RL) + 2.0 m`) (`72` nodes, spacing $\Delta z = 25.95\text{ m}$).
  - **Core Voxel Volume**: $V_{\text{core}} = 35.01 \times 34.38 \times 25.95 \approx 31,223.5\text{ m}^3/\text{voxel}$.
  - *(Contrast Paterson [src/postprocessing/volume.py#L28-L65](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py#L28-L65): `build_3d_grid` trims `Easting/Northing` by `2%–98%` quantiles and floors `Z` at `median(RL) - quantile_95(Max_Depth)`.)*

#### Validity Masks & Support Regions ([scripts/run_fimiston_pipeline.py#L109-L141](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L109-L141))

Because 37 shallow `IAC` holes stop at `5–50 m` while deep hole `GGGD053B` reaches `-1862 m` in a localized corridor, Paterson's 2-D horizontal collar distance mask (`dist_xy_2d <= max_support_dist_m`) would extrapolate deep empty rock beneath 5 m surface holes! Therefore, Fimiston replaces it with an **anisotropic 3-D ellipsoidal composite distance check**:

$$\text{below\_topo}(i, j, k) \iff gz[k] \le \text{topo\_2d}[i, j]$$

$$\text{in\_support\_3d}(i, j, k) \iff \min_{\mathbf{c} \in \text{comp\_xyz}} \sqrt{\left(\frac{x_{ijk}-c_x}{550.0}\right)^2 + \left(\frac{y_{ijk}-c_y}{550.0}\right)^2 + \left(\frac{z_{ijk}-c_z}{260.0}\right)^2} \le 1.0$$

$$\text{valid\_mask\_3d} = \text{below\_topo} \;\land\; \text{in\_support\_3d}$$

- **Exact Voxel Category Counts (`outputs_fimiston`)**:
  - Total core cells: `80 * 64 * 72 = 368,640`.
  - Above-ground air voxels (`~below_topo`): `5,120`.
  - Undrilled subsurface voxels (`below_topo & ~valid_mask_3d` at Stage 4 compliance report): `265,235`.
  - **Supported voxels** after initial masking + conditioning: `98,296` (`26.7%` of box). Notice `5,120 + 265,235 + 98,296 = 368,651`—why does the sum exceed `368,640` by **`11` voxels**? See **Section F3** below!

#### Tiny 3-D Numerical Grid Example

Consider a `2 x 2 x 2` toy grid with $x \in \{0, 500\}$, $y \in \{0, 500\}$, $z \in \{-40, -100\}$, ground surface `topo_2d = -50.0 m`, and one composite at $(0, 0, -80)$ (`max_xy=550, max_z=260`):
- `(x=0, y=0, z=-40)`: $z = -40 > -50 \implies$ **air masked (`False`)**.
- `(x=0, y=0, z=-100)`: $z \le -50$ and normalized dist $\sqrt{0 + 0 + (20/260)^2} = 0.077 \le 1 \implies$ **supported (`True`)**.
- `(x=500, y=500, z=-100)`: $z \le -50$, horizontal distance $\sqrt{500^2+500^2} = 707.1\text{ m} \implies d = 707.1/550 = 1.286 > 1 \implies$ **undrilled corner masked (`False`)**.

---

### F2. Batch Inference & $2\times$ Upsampling

1. **Subsurface-Only Neural Evaluation (`run_fimiston_pipeline.py:495-532`)**:
   Only the `98,285` initially valid core voxels (`valid_flat` before conditioning) are passed through `coord_encoder`, `cKDTree` $k$-NN, and the neural networks in mini-batches of **`batch_size = 2048`** (`predict_volume` in `volume.py:119`, `predict_grade_volume` in `grade_net.py:382`):
   - **Stage 1 (`strat_model`)**: `deterministic=True` (`1` eval pass, `Dropout` OFF).
   - **Stage 2A (`lith_model`)**: `mc_dropout_passes=10` stochastic passes (`_enable_mc_dropout` sets `nn.Dropout` layers to `.train()` while keeping LayerNorm/Linear deterministic); probabilities are **averaged linearly** across the 10 passes (`accum / 10`).
   - **Stage 2B (`grade_model`)**: `mc_dropout_passes=10` passes; computes mean of $\widehat{\ell}_p$ (`mean_log`), standard deviation across passes `std_log = pass_logs.std(axis=0)` stored as **`au_std_vol`** (in $\log_{10}$ units!), back-transforms `mean_log` via `10**mean_log - 0.005` clipped at `max_au_cap = 73.70`, and averages `sigmoid(ore_logit)` (`ore_prob_vol`).
2. **Scattering Unsupported Cells**: Before gating/smoothing, invalid positions are initialized to defaults: `strat_probs[:, 1] = 1.0`, `lith_probs_mean = 1/7` uniform (`0.1429`), `au_pred_flat = 0`, `au_std_flat = 0`, `ore_prob_flat = 0`.
3. **$2\times$ Upsampling (`run_fimiston_pipeline.py:607-624`)**:
   - Interpolates probability volumes (`smooth_prob`, `smooth_base_prob`) with **cubic spline** (`scipy.ndimage.zoom(..., zoom=2, order=3)`) onto `(160, 128, 144) = 2,949,120` nodes ($\Delta x \approx 17.39\text{ m}, \Delta y \approx 17.07\text{ m}, \Delta z \approx 12.88\text{ m}$).
   - Interpolates `valid_mask_3d` and `masked_au_vol` (with NaN zero-filled) using **trilinear** (`order=1`). Notice **cubic spline `order=3` can slightly overshoot $[0,1]$** before `argmax`, though `argmax` selects classes cleanly inside `hi_valid` (`hi_vol >= 0`: `789,349` voxels).

---

### F3. Verified Conditioning / Uncertainty Masking Mismatch

Inspection of `outputs_fimiston/voxel_model_3d_v3.npz` verified a subtle inconsistency created in [scripts/run_fimiston_pipeline.py#L581-L592](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L581-L592):
1. At `L581-584`, `masked_entropy`, `masked_au_std_vol`, and `masked_ore_prob_vol` are masked to `NaN` wherever the **initial** `valid_mask_3d` (`98,285` voxels) is `False`.
2. Next, at `L587-591`, `condition_voxels_lith_and_grade` writes intersecting borehole composites (whose centroids can fall just outside `topo_2d`, e.g., when a shallow collar slightly rises above smoothed TPS topography!) into `masked_vol` and `masked_au_vol`, and **then expands `valid_mask_3d = valid_mask_3d | (masked_vol >= 0)`** (`L591`)—raising `valid_mask_3d.sum()` from `98,285` to **`98,296`** (`+11` voxels).
3. Those **11 newly valid conditioned voxels** have finite lithology (`masked_vol >= 0`) and finite grade (`au_grade_vol` finite count = `98,296`), **but retain `NaN` in `au_std_vol`, `ore_prob_vol`, and `entropy_vol`** (finite count = `98,285` each)! Also, because `valid_mask_3d` grew, `air_masked (5120) + undrilled_masked (265235) + supported (98296) = 368,651` double-counts those 11 conditioned air voxels in both `air_voxels_masked` and `supported_voxels` inside `v3_7rule_compliance_report.csv`.

---

## PART G — Post-Processing and Geological Constraints

All post-processing transforms sit between raw network probabilities and the saved `.npz`.

| Step | Function & Location | Exact Parameters (Fimiston) | Hard Constraint vs. Learned | Arrays Modified |
|---|---|---|---|---|
| **1. Hierarchical Domain Gate** | `apply_hierarchical_gate` ([src/models/gating.py#L14-L42](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/gating.py#L14-L42)) | `threshold=0.05` (`cover_mask` = Regolith only, `basement_mask` = other 6), gate floor `1e-4` | **Hard rule (soft-floored)**: `P(c) * max(P(cov)*M_cov[c] + P(bas)*M_bas[c], 1e-4)`, renormalized | `prob_vol`, derived `entropy_vol` |
| **2. Probability Smoothing** | `smooth_and_clean` ([src/postprocessing/volume.py#L163-L196](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py#L163-L196)) | `sigma = (1.0, 1.0, 0.8)` (`1.1, 1.1, 0.8` Paterson) per class probability slice | **Spatial coherence filter**: smooths *across boundaries including initialized unsupported padding* (`1/7` prior)! | `smooth_prob`, argmax `clean_vol` |
| **3. Connected-Component Cleanup** | `smooth_and_clean` ([src/postprocessing/volume.py#L184-L195](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py#L184-L195)) | `min_component_voxels = 8`, `scipy.ndimage.label` (6-connected 3-D cross kernel) | **Topology cleanup**: blobs $<8$ voxels are reassigned to argmax of remaining `smooth_prob` (reduced Fimiston outliers `1,409 -> 56`) | `clean_vol` (does **not** edit `smooth_prob`) |
| **4. Unconformity Surface Extraction** | `extract_unconformity_surface` ([src/postprocessing/volume.py#L218-L264](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py#L218-L264)) | Level `0.5` of `smooth_base_prob`, lateral NaN-aware Gaussian `sigma=0.8` | **Geometric surface extraction**: sub-voxel linear interpolation at topmost transition `P_bas >= 0.5 -> < 0.5` | `unconf_z (80, 64)` |
| **5. Grade Conditional Expectation + Linear IDW Blend** | Inline ([run_fimiston_pipeline.py#L547-L563](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L547-L563)) | `k=16` linear IDW (`+15.0 m` smoothing, `aniso_z=2.0`), `ore_mean_grade` = empirical mean of comps $\ge 0.5\text{ ppm}$ (`~2.25 ppm`), `0.45 * neural_exp + 0.55 * idw_lin` | **Geostatistical calibration**: corrects log-backtransform downward bias using `neural_exp = (1-p)*au + p*max(au, ore_mean*p)` blended 45/55 with linear IDW | Intermediate `comb_au_vol` |
| **6. NaN-Aware Grade & Ore Smoothing** | Inline ([run_fimiston_pipeline.py#L566-L579](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L566-L579)) | `grade_smooth_sigma = (0.7, 0.7, 0.5)`, `max_au_cap = 73.70` | **Normalized convolution**: divides Gaussian-blurred field by Gaussian-blurred `valid_mask_3d` so outside `0.0` does not dilute boundary grades | `smooth_au_vol` -> `masked_au_vol`, `ore_prob_vol` |
| **7. Topo + Envelope Masking** | `apply_masks` (`volume.py:199-207`) + `run_fimiston_pipeline.py:581-585` | Sets unsupported/air to `-1` (int) or `NaN` (float) | **Hard boundary clip**: removes air & undrilled space | `masked_vol`, `masked_entropy`, `masked_au_vol`, `masked_au_std_vol`, `masked_ore_prob_vol` |
| **8. Core & Hi-Res Borehole Conditioning** | `condition_voxels_lith_and_grade` (`run_fimiston_pipeline.py:144-184`) vs `condition_boreholes` (`volume.py:317-371`) | Nearest voxel rounding (`np.round((X - gx[0])/dx)`). Multiple composites per voxel take **mode** lithology and **arithmetic mean** Au grade (`96.1%` honor after; `<100%` solely because multiple composites in the same $17\text{ m}$ voxel have mixed classes!) | **Hard conditioning**: snaps modeled voxels back to observed core while implicitly updating `valid_mask_3d` on core grid | `masked_vol`, `masked_au_vol`, `valid_mask_3d`, `hi_vol`, `hi_au_vol` |
| **9. Gold Zone Post-Classification** | Inline (`run_fimiston_pipeline.py:595-600`) | `<1.0 = Barren (0)`, `1.0–2.0 = Potential (1)`, `>=2.0 = Prospect (2)` | Derived solely from `masked_au_vol` | `gold_zone_vol` |

---

## PART H — Final Outputs and Exports

### H1. Master Block Model Schema (`outputs_fimiston/voxel_model_3d_v3.npz`)

Verified directly from disk (`21` compressed arrays):

| Key | Shape & Dtype | Description |
|---|---|---|
| `gx`, `gy`, `gz` | `(80,)`, `(64,)`, `(72,) float64` | Core grid axis coordinates (m); spacings `35.01 m x 34.38 m x 25.95 m`. |
| `masked_vol` | `(80, 64, 72) int16` | Conditioned core lithology class IDs (`0..6`, `-1` masked); `98,296` active voxels. |
| `smooth_prob` | `(80, 64, 72, 7) float32` | Smoothed gated class probabilities (on core grid before conditioning overwrite). |
| `entropy_vol` | `(80, 64, 72) float32` | Normalized Shannon entropy $H / \ln(7) \in [0, 1]$, `98,285` finite values. |
| `topo_2d`, `unconf_z`, `dist_xy_2d` | `(80, 64) float64` | Ground RL, sub-voxel unconformity surface elevation (`NaN` outside support), XY dist to composites. |
| `valid_mask_3d` | `(80, 64, 72) bool` | Final subsurface validity mask (`98,296 True`). |
| `class_names` | `(7,) <U28` | Alphabetical `LabelEncoder` names: `['Basalt', 'Dolerite', 'Felsic / Volcano-sedimentary', 'Porphyry intrusive', 'Regolith', 'Sediments', 'Shear / Vein Zone']`. |
| `au_grade_vol` | `(80, 64, 72) float32` | Conditioned final blended+smoothed Au grade (ppm), `98,296` finite values. |
| `au_std_vol`, `ore_prob_vol` | `(80, 64, 72) float32` | MC-Dropout $\log_{10}(\text{Au}+\epsilon)$ std-dev and smoothed `P(Au>=0.5)`, `98,285` finite values. |
| `gold_zone_vol`, `gold_zone_names` | `(80, 64, 72) int16`, `(3,) <U9` | Discretized `['Barren', 'Potential', 'Prospect']` classes (`-1` masked). |
| `hi_gx`, `hi_gy`, `hi_gz`, `hi_vol`, `hi_au_vol` | `(160,)`, `(128,)`, `(144,)`, `(160,128,144) int16/float32` | $2\times$ upsampled & borehole-conditioned volume (`789,349` valid voxels). |

---

### H2. Cross-Sections & Grade-Tonnage Resource Calculation

Implemented in [scripts/generate_fimiston_sections_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_fimiston_sections_tonnage.py):

- **Assumed Physical Constants**:
  - Core voxel volume $V = 35.01 \times 34.38 \times 25.95 = 31,223.5\text{ m}^3$.
  - **Specific Gravity (`FIMISTON_SG_MAP`, `t/m^3`)**: `Regolith 1.95`, `Sediments 2.65`, `Porphyry intrusive 2.68`, `Felsic / Volcano-sedimentary 2.72`, `Shear / Vein Zone 2.75`, `Basalt 2.90`, `Dolerite 2.95`.
  - **1 Troy Ounce**: `TROY_OZ_G = 31.1034768 g`.
- **Formulas**:
  $$\text{Ton}_v = V \cdot \text{SG}(c_v) \quad [\text{t}], \qquad \text{Metal}_v = \text{Ton}_v \cdot \text{Au}_v \quad [\text{g}, \text{ since } 1\text{ ppm}=1\text{ g/t}]$$
  $$\overline{\text{Au}}(\ge c_0) = \frac{\sum_{v \ge c_0}\text{Metal}_v}{\sum_{v \ge c_0}\text{Ton}_v}, \qquad \text{Contained koz} = \frac{\sum \text{Metal}_v}{31.1034768 \times 1000}$$

#### Saved Fimiston Core Resource Curve (`outputs_fimiston/sections_tonnage/grade_tonnage_curve.csv`)

| Cut-off (`Au ppm`) | Active Voxels | Ore Tonnage (`Mt`) | Mean Au (`g/t`) | Contained Gold (`koz`) | % of Tonnage | % of Metal |
|---|---|---|---|---|---|---|
| **0.0** (All modeled) | `98,296` | `8,909.68` | `0.1636` | `46,875.56` | `100.00%` | `100.00%` |
| **0.3** | `15,748` | `1,433.72` | `0.4967` | `22,896.08` | `16.09%` | `48.84%` |
| **0.5** (Ore cutoff) | `5,196` | `473.06` | `0.7313` | `11,122.62` | `5.31%` | `23.73%` |
| **1.0** | `435` | `39.82` | `1.5581` | `1,994.87` | `0.45%` | `4.26%` |
| **2.0** | `114` | `10.45` | `2.3049` | `774.41` | `0.12%` | `1.65%` |
| **3.0** | `1` | `0.09` | `3.3714` | `9.98` | `0.00%` | `0.02%` |

*(Contrast `orebody_geometry_metrics.csv`, which evaluates cutoffs on the **`2x` upsampled trilinearly smoothed `hi_au_vol`**: e.g., `>= 0.5 g/t` gives `395.21 Mt @ 0.6892 g/t = 8,756.72 koz`. Linear upsampling smooths sharp voxel peaks down by ~16–21% in contained metal relative to the core block!)*

---

### H3. 3-D Orebody Geometry, Lithology-Au & Alteration Exports

Implemented in [scripts/export_3d_orebody_geometry.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_3d_orebody_geometry.py):

- **Watertight Wireframes (`L461-522`)**: Zero-pads `field_smooth` (`gaussian_filter` with `--smooth-sigma 0.55` on `hi_au >= 0`) on all 6 faces so `skimage.measure.marching_cubes(..., level=cutoff)` produces **closed manifold triangles** for cutoffs `0.3, 0.5, 1.0, 2.0 g/t`, exported as `.obj`, binary `.stl`, and vertex-colored `.ply`.
- **Closed Mesh Volume (`compute_closed_mesh_volume`, `L54-64`)**: Subtracts vertex centroid to prevent floating-point cancellation on 6.6-million Northing UTM coordinates, then integrates tetrahedra via the **Divergence Theorem**: $V = \frac{1}{6}\left|\sum_f \mathbf{v}_{f0}\cdot(\mathbf{v}_{f1}\times\mathbf{v}_{f2})\right|$.
- **Structural Strike & Plunge (`compute_pca_orientation`, `L67-81`)**: Eigendecomposition of mesh vertex covariance finds dominant axis (`0.5 g/t` shell: **PCA Strike Azimuth `056.1°`**, **Plunge `57.4°`**, span `1,729 m EW x 2,019 m NS x 1,849 m Vert`, closed mesh volume `118.42 Mm^3`).
- **3-D Lithology–Gold Endowment (`lithology_gold_association_3d_model.csv`)**: Inside `Au >= 0.5 g/t`, **`Dolerite` hosts `52.88%` of ore metal (`5,881.8 koz`, `1.50x` enrichment lift)** and **`Basalt` hosts `42.79%` (`4,759.4 koz`, `0.78x` lift)**; **`Shear / Vein Zone` shows the highest mean Au (`0.3043 g/t`, `3.26x` ore enrichment lift, `17.31%` ore hit rate)**, whereas empirically in raw drillholes **`Porphyry intrusive` has `4.50x` lift (`25.44% >=0.5 g/t`)** and `Dolerite/Basalt` hold `43.83% / 32.46%` of total drilled gold.
- **Alteration Extrapolation (`L568-645`)**: Uses pure anisotropic `k=16` IDW (outside any neural model) across `Pyrite zone`, `Carbonate zone`, `Chlorite zone`, `Actinolite zone`, `Unaltered`. Saves `alteration_gold_association.csv` showing empirical `Pyrite zone` hits **`68.87% >= 0.5 g/t` (`1.6267 g/t` drilled mean)**.
- **Interactive 7-View HTML (`interactive_3d_orebody_geometry.html`)**: Lets users switch between continuous `Au_mean_ppm` ore shells + distinct host lithologies (`View 1–4`), all `42` collars (`View 5`), `Shear / Vein Zone Only + Au` (`View 6`), and `Alteration Zones + Au` (`View 7`).

#### Saved File Inventory (`outputs_fimiston/` & Subdirectories)

- **Root `outputs_fimiston/`**: `strat_model_v3.pt`, `lith_model_v3.pt`, `au_grade_model_v3.pt`, `voxel_model_3d_v3.npz`, `v3_hierarchical_cv_results.csv`, `classification_report_v3.txt`, `au_grade_cv_metrics.csv`, `v3_7rule_compliance_report.csv`, `infill_drill_targets_v3.csv`, `01_v3_validated_cross_sections_and_uncertainty.png`, `02_v3_unconformity_and_solid_fence.png`, `interactive_3d_smooth_layers_v3.html`, `interactive_3d_fence_and_unconformity_v3.html`.
- **`outputs_fimiston/sections_tonnage/`**: `grade_tonnage_curve.csv`, `total_rock_type_grade_tonnage_summary.csv`, `gold_zone_tonnage_summary.csv`, `horizontal_sections_grade_tonnage.csv`, `vertical_ew_sections_grade_tonnage.csv`, `vertical_ns_sections_grade_tonnage.csv`, `horizontal_z_sections_lithology_and_grade.png`, `vertical_ew_sections_lithology_and_grade.png`, `vertical_ns_sections_lithology_and_grade.png`, `grade_tonnage_curves_and_summary.png`, `interactive_3d_ore_grade_tonnage.html`.
- **`outputs_fimiston/orebody_geometry/`**: `fimiston_orebody_au_{0.3,0.5,1.0,2.0}gpt.{obj,stl,ply}`, `fimiston_ore_0.5gpt_in_{basalt,dolerite,felsic_volcano_sedimentary,shear_vein_zone}.{obj,stl}`, `orebody_geometry_metrics.csv`, `lithology_gold_association_3d_model.csv`, `lithology_gold_association_drillholes_{grouped,raw19}.csv`, `alteration_gold_association.csv`, `lithology_gold_association_chart.png`, `all_42_drillholes_collar_map.png`, `interactive_3d_orebody_geometry.html`.

---

## PART I — Scientific and Code Quality Audit

Each finding below distinguishes verified code/data evidence from unexecuted hypotheses.

| # | Issue | Evidence | Severity | Status | Explanation | Impact | Verification | Recommendation |
|---|---|---|---|---|---|---|---|---|
| **1** | **Same-hole $k$-NN silent fallback leakage** | `src/data/features.py:95,114-116`; `src/models/grade_net.py:71,90-92` | **Critical** | **Confirmed** (`1,683` rows at `aniso_z=2.0`, `841` at `6.0` on Fimiston) | Queries only `k*4 = 128` nearest neighbors; when all 128 belong to `query_holes[i]`, `else:` copies `idxs_all[i][:k]` (same hole!). | Training loss memorizes 2 m downhole autocorrelation instead of cross-hole interpolation; validation generalization degrades sharply. | Verified exact count on Fimiston `3,852` composites via read-only `task-556`. | Query a separate `cKDTree` built excluding `query_holes[i]` (or query `k_fetch=len(ref)`/spatial KD-tree per complement fold). |
| **2** | **Pre-CV preprocessing & global normalization leakage** | `scripts/run_fimiston_pipeline.py:292-317`; `main.py:246-283` | **High** | **Confirmed** | `TopographySurface`, `encode_labels`, `build_domain_masks`, and `CoordinateEncoder` are fitted on 100% of holes before CV splitting. | Held-out hole topography, label existence, domain masks, and Z/XY scaling statistics subtly inform training & validation folds. | Compare CV scores against `run_validation_crosscheck.py` pattern (`L106-125`). | Fit `TopographySurface`, masks, and `CoordinateEncoder` strictly inside each training fold before encoding validation points. |
| **3** | **CV vs. final anisotropy mismatch (`Stage 1`)** | `scripts/run_fimiston_pipeline.py:333,421,499` vs `configs/fimiston_config.yaml:19-20` | **High** | **Confirmed** | `run_fimiston_pipeline.py:333` overrides `aniso_z_scale=2.0` for CV (used by **both** Stage 1 & Stage 2 inside `cross_validation.py:49`), while final Stage 1 training & inference use `aniso_z_scale_strat=6.0`. | Reported Stage 1 CV accuracy (`96.89%`) does not measure the `aniso_z=6.0` model actually deployed to Stage 3/4. | Inspect `cross_validation.py` signature & run separate Stage 1 CV with `6.0`. | Add `aniso_z_scale_strat` parameter support inside `run_cross_validation`. |
| **4** | **Unverified Stage 3 blended grade & core-vs-hi-res tonnage discrepancy** | `scripts/run_fimiston_pipeline.py:547-579` vs `au_grade_cv_metrics.csv`; `grade_tonnage_curve.csv` vs `orebody_geometry_metrics.csv` | **High** | **Confirmed** | CV (`ALL_OOF`: `log10_r2=-0.055`, `ore_roc_auc=0.505`, `pred_mean=0.0466` vs `0.2146`) tests **raw** `GeoGradeResAttnNet`, whereas Stage 3 deploys an un-cross-validated `0.45*neural_exp + 0.55*idw_lin` blend + Gauss smooth. | Final resource table (`473.1 Mt @ 0.73 g/t >= 0.5`) rests on post-hoc blending/IDW calibration not validated against blind holes, and trilinear $2\times$ zoom reduces `>=0.5 g/t` metal by 21% (`11,123` vs `8,757 koz`). | Run strict 80/20 blind-hole validation evaluating the blended Stage 3 grade predictor directly vs pure kriging/IDW. | Implement Fimiston 3-D volume grade blind-hole benchmark modeled on `validation_suite.py`. |
| **5** | **Post-conditioning `valid_mask_3d` / NaN mismatch** | `scripts/run_fimiston_pipeline.py:581-592,713-730` | **Medium** | **Confirmed** (`98,296` vs `98,285` finite counts in NPZ) | `valid_mask_3d` gains `+11` conditioned voxels at `L591` after `au_std_vol`, `ore_prob_vol`, `entropy_vol` were already NaN-masked at `L581-584`. | Downstream scripts iterating `valid_mask_3d` encounter 11 unexpected `NaN`s in uncertainty/ore-probability arrays; compliance counts sum to `368,651 > 368,640`. | Verified directly via `task-556` on saved NPZ. | Apply `condition_voxels_lith_and_grade` before finalizing `valid_mask_3d` or fill conditioned uncertainty (`0.0`) / ore prob (`0/1`) explicitly. |
| **6** | **Minority-class CV collapse (`F1 = 0.00` on 3/7 classes)** | `outputs_fimiston/classification_report_v3.txt`; `src/data/features.py:172` | **High** | **Confirmed** | Non-stratified `GroupKFold` puts `1–2`-hole classes (`Felsic`, `Sediments`, `Porphyry`, `Shear`) unevenly across folds; weighted loss uses gentle $1/\sqrt{N_c}$ while Stage 1B `GradeNet` only reports `2`-hole classes' grades indirectly. | `Felsic / Volcano-sedimentary` (`195` comps), `Sediments` (`139`), and `Shear / Vein Zone` (`58`) achieve `0.00` F1 in OOF CV—`Shear / Vein Zone` survives in 3-D mainly via Stage 2 100%-data fine-tuning & borehole conditioning (`364` core voxels total). | Inspect fold class counts (`np.bincount(y_all[va_idx])`) per split. | Use `StratifiedGroupKFold` (where multi-hole classes exist) and log fold support per class. |
| **7** | **Stage 2 single-fold early stopping + unvalidated 100% fine-tune** | `scripts/run_fimiston_pipeline.py:415-465`; `main.py:357-394` | **Medium** | **Confirmed** | Final deployed models stop strictly on `fold_splits[0]` and then train 8 unsupervised epochs on 100% of data (`finetune_on_all`) with **no validation gate** (plus CV `Lith_Acc` spans `37.93%` to `87.20%` across folds). | Checkpoint quality depends heavily on which holes landed in `fold_splits[0]`, and 8 epochs of 100% fine-tuning can overfit dense deep holes (`GGGD053`). | Compare predictions using 5-fold ensemble vs single fine-tuned checkpoint. | Replace single-split + all-data fine-tune with a **5-fold CV ensemble** for Stage 3 inference. |
| **8** | **Collar vs. non-zero `From[0]` kickoff ambiguity in `fimiston_loader.py`** | `src/data/fimiston_loader.py:156-173` vs `MasterSheet` (`CSGD016 From=71.9`, `GGGD053 From=69.0`) | **Medium** | **Needs Domain Check** | For holes without a parent hole where `From[0] > 0`, `_integrate_hole_trajectory` shifts start `(E, N, RL)` by `f0 * u0` before integrating `[From[0], To[0]]`. | If `AMG_E/N/Local_RL` in `MasterSheet` actually represent the **surface collar** (with unlogged casing `[0, From[0]]`), adding `f0 * u0` is correct; if they were already pre-offset to `From[0]`, it double-shifts by ~69–117 m. | Verify collar coordinates of `CSGD016`, `CSGD017`, `GGGD053` against site GIS/mine plan. | Document survey convention explicitly in workbook metadata & assert against known collars. |
| **9** | **Hardcoded daughter-hole `"B"` rule & duplicate TPS collar** | `src/data/fimiston_loader.py:255,264`; `build_collar_table` | **Low** | **Confirmed** | Only `h.endswith("B") and h[:-1] in grouped` is treated as a wedge hole; meanwhile `build_collar_table` emits identical `(Easting, Northing, RL)` points for both `GGGD053` and `GGGD053B` into `RBFInterpolator`. | Any future `W1`, `D1`, `_B` daughter hole naming will fail to branch from its parent; duplicate TPS points rely solely on `smoothing=1.0` to stay non-singular. | Unit test non-`B` wedge suffix / inspect TPS residual at shared collar. | Parse explicit parent-hole metadata column & deduplicate `(Easting, Northing)` before `TopographySurface` TPS fit. |
| **10** | **Cross-boundary Gaussian smoothing & $2\times$ zoom artifacts** | `src/postprocessing/volume.py:178-181`; `run_fimiston_pipeline.py:524,542,610` | **Medium** | **Confirmed** | Before `smooth_and_clean`, unsupported voxels hold `1/7` uniform prior; `gaussian_filter` blurs edge voxels against uniform `1/7` neighbors (`smooth_prob` has no NaN normalization unlike `smooth_au_vol`). Also `zoom(order=3)` on probabilities produces negative/over-1.0 spline ringing. | Supported boundary faces experience slight uniform prior bias in `smooth_prob`, while `clean_vol` has isolated `<8` islands patched in-place without updating `smooth_prob` (hence `hi_prob`/`hi_vol` come from *uncleaned* `smooth_prob`!). | Compute max-abs boundary `hi_prob.sum(-1) - 1.0` and boundary argmax shift. | Mask/normalize `smooth_prob` against `valid_mask_3d` identically to `smooth_au_vol` and clip/renormalize `hi_prob`. |
| **11** | **Non-volume-preserving compositing of short veins & grade skewness** | `src/data/fimiston_loader.py:201-203`; `src/models/grade_net.py:136` | **Medium** | **Confirmed** | `n_steps = max(1, ceil(L/2.0))` assigns **one full training sample** to a `0.1 m` vein and **one sample** to a `2.0 m` basalt, unweighted in `GeoDataset` / `GradeDataset`. | Short narrow high-grade intersections can exert disproportionate gradient weight per drilled meter compared to long uniform intercepts. | Inspect `To - From` length distribution inside `3,852` composites. | Track `sample_length_m` per composite and weight training losses by normalized support length. |
| **12** | **Topography TPS extrapolation risk across clustered collars** | `src/data/loader.py:221-238` | **Low** | **Confirmed (Mitigated)** | `RBFInterpolator(..., kernel='thin_plate_spline')` extrapolates a global affine plane across `37` tightly clustered NW `IAC` holes and `5` deep holes, clamped at `[RL.min()-5, RL.max()+5]`. | Padded grid corners hit hard flat clamp shelves at `-69.99 m` or `-46.90 m` if extrapolated linearly past hole clusters. | Plot `topo_2d` contour map overlayed with all 42 collars. | Acceptable given flat mine datum (`13 m` RL range), or use `linear` + clamped IDW topography. |
| **13** | **Parent vs. Config hyperparameter drift & unused keys** | `configs/fimiston_config.yaml:7`; `trainer.py:133`; `volume.py:119`; `grade_net.py:262,382` | **Low** | **Confirmed** | `study_mode: "FIMISTON"`, `core_quantile_*`, `depth_quantile_floor`, and `fallback_palette` are unused in Fimiston; `CosineAnnealingLR` uses `eta_min=0.0` (not `1e-5` from comments); val/inference batch sizes (`256`, `2048`) are hardcoded. | Confuses researchers auditing hyperparameters via YAML vs runtime behavior. | Already verified in source read. | Document exact active keys in `fimiston_config.yaml` and wire `eta_min=1e-5` if intended. |
| **14** | **Zero-guard runtime crashes on edge configs** | `src/models/capsnet.py:101-110`; `src/training/trainer.py:136,168`; `src/models/grade_net.py:249-316` | **Low** | **Confirmed** | `routing_iters=0` causes `UnboundLocalError: v_j`; `epochs=0` in `train_model` leaves `best_state=None` causing `load_state_dict(None)` `TypeError`. | Invalid smoke-test configs crash noisily. | Confirmed by static inspection (`capsnet.py:101-110`, `trainer.py:168`). | Add `assert routing_iters >= 1` and `if best_state is not None:` in `trainer.py`. |
| **15** | **Fixed SG / no multi-element / spatial autocorrelation in 4-D RFF** | `fimiston_loader.py:55-64`; `capsnet.py:38-52` | **Low** | **Scientific Scope** | Resource tonnage uses fixed deterministic `FIMISTON_SG_MAP` per rock type; RFF buffer `B` is randomized once under seed `42` and never marginalized; `GeoGradeResAttnNet` receives true neighbor `ref_y_lith` during CV/inference but independent of Stage 2A uncertainty during voxel inference. | Tonnage estimates carry unquantified bulk-density uncertainty, and grid voxel inference uses `coords_3d_norm` neighbor lithology without propagating lithology uncertainty (`smooth_prob`) into grade predictions. | Perturb SG by $\pm 5\%$ & pass probabilistic neighbor lithology soft-vectors into `GeoGradeResAttnNet`. | Propagate lithology softmax probabilities into grade tokens and report $\pm\sigma$ tonnage bands. |

---

## PART J — Complete End-to-End Worked Example

To make every array shape and equation concrete, below is a complete **illustrative** numerical walkthrough (using simplified assumed numbers alongside real Fimiston configuration dimensions where noted).

1. **Data Loading (Assumed Raw Excel Row)**:
   Suppose `MasterSheet` contains 1 interval in hole `DH_DEMO` (`AMG_E=356000.0, AMG_N=6594000.0, Local_RL=-55.0, From=100.0, To=103.0, Dip=-60.0, Azimuth=90.0, Lithology="Dolerite", Au_mean_ppm=1.500`).
   - Standardized: `Easting=356000`, `Northing=6594000`, `RL=-55`, `Rock type="Dolerite"`, `SIMPLE_STRAT="basement"`, `Au_mean_ppm=1.500`.
2. **Desurveying & Compositing (`step_m=2.0`, starting from hypothetical cumulative tip `(356050.0, 6594000.0, -141.60)` at `cur_md=100.0`)**:
   - Tangent vector ($\delta=-60^\circ, \alpha=90^\circ$): $u_x = \cos(-60^\circ)\sin(90^\circ)=0.50$, $u_y = 0$, $u_z = \sin(-60^\circ)=-0.8660$.
   - Interval length `seg_len = 3.0 m` $\implies n_{\text{steps}} = \lceil 3.0 / 2.0 \rceil = 2$ composites of length `1.5 m`, midpoints `m_rel = 0.75 m` and `2.25 m`.
   - **Composite A (`Depth_m = 100.75 m`)**: $X = 356050 + 0.75(0.5) = 356050.375$, $Y = 6594000.0$, $Z = -141.60 + 0.75(-0.866) = -142.25\text{ m}$, `Rock="Dolerite" (class 1)`, `y_strat=1`, `Au=1.50`.
3. **Topography & Depth (`TopographySurface`)**:
   - Evaluate TPS RBF at $(356050.375, 6594000.0)$ $\to$ say `Topo_RL = -54.25 m`.
   - `Depth_Below_Surf = max(0, -54.25 - (-142.25)) = 88.00 m`.
4. **Coordinate Normalization (`CoordinateEncoder` with Fimiston-scale constants `mu=[356278.80, 6594246.97, -862.25]`, `s_h=564.96`, `s_d=1653.17`)**:
   - $q_x = (356050.375 - 356278.80)/564.96 = -0.4043$
   - $q_y = (6594000 - 6594246.97)/564.96 = -0.4371$
   - $q_z = (-142.25 - (-862.25))/564.96 = +1.2744$
   - $q_d = 88.00 / 1653.17 = +0.0532$
   - **Query vector**: $\mathbf{q} = [-0.4043, -0.4371, 1.2744, 0.0532] \in \mathbb{R}^4$.
5. **Random Fourier Feature Encoding (`RandomFourierEncoding`)**:
   - Multiply by fixed random matrix $\mathbf{B} \in \mathbb{R}^{4 \times 64}$ ($\sigma=2.0$), apply $\sin(2\pi\mathbf{q}\mathbf{B})$ and $\cos(2\pi\mathbf{q}\mathbf{B})$, concatenate with $\mathbf{q}$ $\to$ $\boldsymbol{\gamma}(\mathbf{q}) \in \mathbb{R}^{132}$.
6. **Spatial Neighbor Selection & IDW (`build_grade_knn_context`, simplified to `k=3` illustrative neighbors from different holes at `aniso_z=2.0`)**:
   - Suppose 3 normalized neighbors have $(\Delta x, \Delta y, \Delta z)$ = `(-0.04, 0.03, 0.00)`, `(0.08, 0.00, 0.03)`, `(-0.05, 0.12, -0.05)`, classes `[Dolerite(1), Dolerite(1), Basalt(0)]`, and `Au = [2.00, 0.50, 0.05]` ($\log_{10}(\text{Au}+0.005) = [0.3021, -0.2967, -1.2596]$, ore flags `[1, 1, 0]`).
   - Anisotropic distances $d_{\text{aniso}} = \sqrt{\Delta x^2 + \Delta y^2 + (2\Delta z)^2}$:
     - $d_1 = \sqrt{0.0016 + 0.0009 + 0} = 0.0500$ ($w_1 = 1/0.051^2 = 384.47$)
     - $d_2 = \sqrt{0.0064 + 0 + 0.0036} = 0.1000$ ($w_2 = 1/0.101^2 = 98.03$)
     - $d_3 = \sqrt{0.0025 + 0.0144 + 0.0100} = 0.1640$ ($w_3 = 1/0.165^2 = 36.73$)
   - Normalized IDW weights ($\sum w = 519.23$): $\tilde{\mathbf{w}} = [0.7405,\; 0.1888,\; 0.0707]$.
   - Baseline log-IDW: $\text{idw\_log} = 0.7405(0.3021) + 0.1888(-0.2967) + 0.0707(-1.2596) = +0.0786$.
   - Token row 1 (Grade, `D=15`): `[-0.04, 0.03, 0.0, 0.05, 0.05, 0.7405, 0,1,0,0,0,0,0, 0.3021, 1.0]`.
7. **Stage 1 Stratigraphy Prediction (`GeoResAttnCapsNetPlus`)**:
   - Processes `coords (1, 4)` + `tokens (1, 32, 8)` -> two digit capsules $\mathbf{v}_0, \mathbf{v}_1 \in \mathbb{R}^{16}$.
   - Suppose capsule lengths are $\|\mathbf{v}_0\| = 0.08$ (`cover`) and $\|\mathbf{v}_1\| = 0.91$ (`basement`).
   - `softmax([6*0.08, 6*0.91]) = softmax([0.48, 5.46]) = [0.0068, 0.9932]` (`99.32% basement`).
8. **Stage 2A Lithology + Hierarchical Gate**:
   - Suppose `lith_model` outputs `P_raw = [Basalt=0.18, Dolerite=0.72, Felsic=0.03, Porphyry=0.02, Regolith=0.02, Sediments=0.01, Shear=0.02]`.
   - `cover_mask = [0,0,0,0,1,0,0]`, `basement_mask = [1,1,1,1,0,1,1]`.
   - `gate(Regolith) = 0.0068(1) + 0.9932(0) = 0.0068`; `gate(others) = 0.9932`.
   - Unnormalized `gated(Regolith) = 0.02 * 0.0068 = 0.00014`; `gated(Dolerite) = 0.72 * 0.9932 = 0.7151`. After renormalization, `Regolith` shrinks ~146x while `Dolerite` stays dominant (`~73.4%`).
9. **Stage 2B Grade Residual & Linear Blend (at a Voxel Center)**:
   - Suppose `GeoGradeResAttnNet` outputs residual $\Delta\ell = +0.040 \implies \widehat{\ell} = 0.0786 + 0.040 = 0.1186 \implies \widehat{\text{Au}}_{\text{raw}} = 10^{0.1186} - 0.005 = 1.309\text{ ppm}$, and `ore_prob = 0.62`.
   - Suppose empirical mineralized mean `ore_mean_grade = 2.25 ppm`: `max(1.309, 2.25 * 0.62) = 1.395`; `neural_exp = 0.38(1.309) + 0.62(1.395) = 1.362 ppm`.
   - Suppose `16`-NN linear IDW gives `idw_lin = 1.500 ppm` -> blended `0.45(1.362) + 0.55(1.500) = 1.438 ppm`.
10. **Post-Processing & Tonnage Calculation**:
    - Assume voxel at `(ix, iy, iz)` is valid below topography, assigned `Dolerite` (`SG = 2.95 t/m^3`), and after Gaussian smoothing + core conditioning holds `1.44 ppm`.
    - Core voxel volume $V = 31,223.5\text{ m}^3$:
      $$\text{Tonnage} = 31,223.5 \times 2.95 = 92,109.3\text{ t}, \qquad \text{Au Metal} = 92,109.3 \times 1.44 = 132,637.4\text{ g} = 4,264.4\text{ oz}$$
11. **Export**: Stored inside `voxel_model_3d_v3.npz` (`masked_vol[ix,iy,iz]=1`, `au_grade_vol[ix,iy,iz]=1.44`), tabulated by `generate_fimiston_sections_tonnage.py` (`>=1.0 ppm` bin), and enclosed inside `fimiston_orebody_au_1.0gpt.obj/.stl/.ply`.

---

## PART K — How to Read and Understand This Codebase

### K1. Recommended Beginner-to-Advanced Reading Order

1. **Entry & Control Panel**: [configs/fimiston_config.yaml](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/fimiston_config.yaml) $\to$ [src/config.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/config.py) $\to$ [scripts/run_fimiston_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py) (`main()` stages 0–4).
2. **Geological Data & Spatial Features**: [src/data/fimiston_loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py) $\to$ [src/data/loader.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py) (`TopographySurface`, `add_depth_features`) $\to$ [src/data/labels.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/labels.py) $\to$ [src/data/features.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py).
3. **Deep Learning & Gating**: [src/models/capsnet.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py) $\to$ [src/models/gating.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/gating.py) $\to$ [src/models/grade_net.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py).
4. **Training & Validation**: [src/training/trainer.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/trainer.py) $\to$ [src/training/cross_validation.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/cross_validation.py) $\to$ [scripts/run_validation_crosscheck.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_validation_crosscheck.py) + [src/training/validation_suite.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/validation_suite.py).
5. **Post-Processing & Resource Exports**: [src/postprocessing/volume.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py) $\to$ [src/visualization/compliance.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/visualization/compliance.py) $\to$ [scripts/generate_fimiston_sections_tonnage.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/generate_fimiston_sections_tonnage.py) $\to$ [scripts/export_3d_orebody_geometry.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/export_3d_orebody_geometry.py).

#### Subsystem Domain Map

- **Geology**: `FIMISTON_LITHOLOGY_MAP`, `FIMISTON_SG_MAP`, `SIMPLE_STRAT`, `build_domain_masks`, `apply_hierarchical_gate`, `Alteration`, `Gold_Zone`.
- **Spatial Computation**: `_integrate_hole_trajectory`, `TopographySurface` (TPS RBF), `CoordinateEncoder`, `cKDTree` anisotropic $k$-NN, 3-D ellipsoidal support mask.
- **Machine Learning**: `RandomFourierEncoding`, `MultiheadAttention`, `PreNormResMLP`, `DigitCapsLayer`, `FocalMarginHybridLoss`, `GeoGradeResAttnNet`, `MC-Dropout`, `GroupKFold`.
- **Visualization & Export**: `plot_cross_sections`, `marching_cubes`, Divergence Theorem volume, PCA plunge/azimuth, Plotly HTML fence/shells, Grade-Tonnage CSVs.

---

### K2. Glossary

| Term | Domain | Meaning in This Codebase |
|---|---|---|
| **AMG_E / AMG_N** | Geodesy | Australian Map Grid Easting/Northing (meters), mapped to `X` and `Y`. |
| **Anisotropy (`aniso_z_scale`)** | Spatial | Vertical multiplier weighting $\Delta z$ more heavily than $\Delta x, \Delta y$ inside $k$-NN trees (`6.0` flat regolith vs `2.0` Archean lodes). |
| **Au_mean_ppm** | Geochemistry | Gold assay grade in parts per million (`1 ppm = 1 g/t`), detection floor `0.005`. |
| **Collar / RL** | Drilling | Surface/mine-datum entry `(Easting, Northing, Reduced Level)`; negative in Fimiston (`-65` to `-52 m`). |
| **Composite** | Geostatistics | Regularized $\le 2\text{ m}$ (Fimiston) or $\le 5\text{ m}$ (Paterson) segment midpoint along a desurveyed trace. |
| **Cover vs. Basement** | Stratigraphy | Unconsolidated weathered surface `Regolith` (`y_strat=0`) separated from hard Archean bedrock (`y_strat=1`) by an unconformity surface. |
| **Desurveying** | Drilling | Converting 1-D `(From, To, Dip, Azimuth)` measurements into 3-D `(X, Y, Z)` positions. |
| **Dynamic Routing** | Deep Learning | Iterative cosine-agreement update between 16 primary capsules and $C$ digit capsules inside `DigitCapsLayer`. |
| **Ellipsoidal Support Mask** | Geostatistics | 3-D mask keeping voxels within $(550\text{ m horiz}, 260\text{ m vert})$ ellipsoid of real composites (`valid_mask_3d`). |
| **Hierarchical Gating** | Physics/ML | Multiplying lithology probs by Stage 1 Cover/Basement domain probs & compatibility masks (`gating.py`). |
| **IDW (Inverse Distance Weighting)** | Geostatistics | Weighted average using $w_j \propto 1/(d_j + c)^2$; used in tokens (`c=1e-3`) and linear grade blending (`c=15 m`). |
| **Marching Cubes** | Geometry | Algorithm extracting triangulated 3-D isosurfaces from regularized voxel grids (`.obj`/`.stl`/`.ply`). |
| **MC-Dropout** | Uncertainty | Keeping `Dropout(0.15)` active across 10/16 forward passes to estimate predictive variance & Shannon entropy. |
| **RFF (Random Fourier Features)** | Deep Learning | Fixed sinusoidal projection $[\mathbf{q}, \sin(2\pi\mathbf{q}\mathbf{B}), \cos(2\pi\mathbf{q}\mathbf{B})]$ defeating MLP spectral smoothing. |
| **Wedge / Daughter Hole** | Drilling | Deep branch (`GGGD053B`) kicked off from a parent diamond hole (`GGGD053`) at depth `748.1 m`. |

---

### K3. 20 Research Supervisor Questions & Implementation-Grounded Answers

1. **Q: How does this model enforce stratigraphic superposition?**
   **A:** Stage 1 `GeoResAttnCapsNetPlus` predicts `[P(cover), P(basement)]` (`aniso_z_strat=6.0`), and `apply_hierarchical_gate` ([src/models/gating.py#L14-L42](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/gating.py#L14-L42)) multiplies Stage 2 lithology probabilities by `[P(cover)*M_cover + P(basement)*M_base]` (floored at `1e-4`), yielding `0.09%` cover-in-basement leakage.
2. **Q: Why does Stage 2B grade modeling predict a residual over `idw_log` instead of raw `Au_mean_ppm`?**
   **A:** `Au_mean_ppm` spans 4 orders of magnitude (`0.005–73.7 ppm`, skew mean `0.223` vs median `0.010`). `GeoGradeResAttnNet` (`grade_net.py:228`) adds a learned residual `grade_head(fused)` to the log-space baseline `idw_log`, stabilizing gradient updates and guaranteeing near-data convergence.
3. **Q: Why did the 5-fold CV for `GeoGradeResAttnNet` show negative $R^2$ (`-0.055`) and `0.505` AUC, yet the Stage 3 block model still matches drillhole gold zones?**
   **A:** Wait—there are two reasons: (a) Stage 1B CV evaluates **uncalibrated raw `GeoGradeResAttnNet`**, which under-predicts mean grade (`0.0466` vs `0.2146 ppm`) due to Jensen's inequality in $\log_{10}$ space across sparse 42-hole folds; (b) Stage 3 overrides raw log outputs using an indicator-guided expectation blended **`45%` neural + `55%` linear 16-NN IDW**, followed by exact borehole conditioning (`run_fimiston_pipeline.py:554-589`).
4. **Q: Does `exclude_same_hole=True` guarantee zero same-hole training leakage?**
   **A:** No. In `features.py:95,114-116` and `grade_net.py:71,90-92`, if none of the first `k*4 = 128` nearest neighbors come from another hole, it silently falls back to same-hole neighbors (`1,683` times in Fimiston at `aniso_z=2.0`).
5. **Q: How are daughter/wedge holes like `GGGD053B` prevented from starting at surface collar RL?**
   **A:** `desurvey_fimiston_and_composite` (`fimiston_loader.py:253-266`) orders holes without `"B"` suffixes first, stores their cumulative `(md, X, Y, Z)` polylines, and `_integrate_hole_trajectory` (`L158-163`) linearly interpolates `GGGD053`'s 3-D coordinates at `GGGD053B`'s kickoff `From=748.1 m`.
6. **Q: Why did Fimiston replace Paterson's `compute_masks` with `compute_fimiston_masks`?**
   **A:** Paterson uses a pure 2-D XY collar distance (`dist_xy_2d <= max_support_dist`), which would extrapolate subsurface blocks down to `-1892 m` directly beneath shallow `5 m` `IAC` holes. `compute_fimiston_masks` (`run_fimiston_pipeline.py:123-140`) queries a 3-D ellipsoidal `cKDTree` (`550 m XY, 260 m Z`) around **all 3-D composites**, keeping `98,296` well-constrained voxels.
7. **Q: Why are 3 minority classes (`Felsic`, `Sediments`, `Shear / Vein Zone`) scoring `0.00` F1 in `classification_report_v3.txt`?**
   **A:** They occur in very few holes (`2`, `4`, `5` holes, with `195`, `139`, `58` composites vs `1,812` `Basalt`). Non-stratified `GroupKFold` drops whole classes out of individual training folds while $1/\sqrt{N_c}$ weights are still dominated by `Basalt/Dolerite` gradient volume.
8. **Q: Does Stage 2B grade modeling use Stage 2A's predicted 3-D lithology?**
   **A:** At inference (`run_fimiston_pipeline.py:501-503`), `g_tok_g` supplies the **32 nearest drillhole neighbors' true logged lithologies** (and true neighbor grades) via `build_grade_knn_context`. Stage 2B does **not** consume Stage 2A's predicted voxel rock class or entropy.
9. **Q: Why is `Gold_Zone` excluded from model inputs?**
   **A:** Because `Gold_Zone` (`Barren <1, Potential 1–2, Prospect >=2`) is just a lossy discretization of `Au_mean_ppm`. Feeding it as a feature would cause trivial target leakage; instead it is derived cleanly post-hoc (`L595-600`).
10. **Q: Why does core tonnage (`11,123 koz` at $\ge 0.5\text{ g/t}$) differ from mesh table tonnage (`8,757 koz`)?**
    **A:** `generate_fimiston_sections_tonnage.py` integrates over the core grid (`80x64x72`, `masked_au_vol`), whereas `export_3d_orebody_geometry.py` integrates over `hi_au_vol` (`160x128x144`), which was smoothed by **trilinear `zoom(order=1)`** (`L617`), attenating isolated high-grade peaks before re-conditioning.
11. **Q: How is closed wireframe volume calculated accurately at 6.6-million-meter UTM coordinates?**
    **A:** `compute_closed_mesh_volume` (`export_3d_orebody_geometry.py:54-64`) subtracts `verts.mean(axis=0)` first to avoid `float32/float64` catastrophic cancellation in cross products, then applies the signed tetrahedron Divergence Theorem sum on zero-padded closed Marching-Cubes manifolds.
12. **Q: How is the Cover–Basement unconformity elevation extracted without stair-stepping?**
    **A:** `extract_unconformity_surface` (`volume.py:218-264`) scans each vertical column for the highest voxel crossing `smooth_base_prob >= 0.5 -> < 0.5`, computes exact sub-voxel linear interpolation $t \in [0,1]$, and applies NaN-aware lateral Gaussian smoothing (`sigma=0.8`).
13. **Q: Is epistemic uncertainty quantified for the unconformity and for gold grades?**
    **A:** Unconformity (`Stage 1`) runs **`deterministic=True`** (`run_fimiston_pipeline.py:506`), so unconformity elevation has zero uncertainty estimate. Lithology uncertainty (`entropy_vol`) uses 10 MC-Dropout passes; grade uncertainty (`au_std_vol`) stores MC-Dropout std-dev in **$\log_{10}(\text{Au}+0.005)$ space**, not linear ppm, and is **before** Stage 3 linear IDW blending.
14. **Q: Why are 11 conditioned voxels `NaN` in `entropy_vol`, `au_std_vol`, and `ore_prob_vol`?**
    **A:** `run_fimiston_pipeline.py:591` expands `valid_mask_3d` with borehole-conditioned voxels *after* those three uncertainty/probability arrays were already masked at `L581-584`.
15. **Q: Does `CoordinateEncoder` leak validation ranges into CV?**
    **A:** Yes in `main.py` and `run_fimiston_pipeline.py`, because `CoordinateEncoder`, `TopographySurface`, `encode_labels`, and `build_domain_masks` fit on 100% of boreholes before `run_cross_validation`. Only `scripts/run_validation_crosscheck.py` isolates all four strictly inside the 80% split.
16. **Q: Why use `CosineAnnealingLR` vs fixed LR, and what is the actual `eta_min`?**
    **A:** `trainer.py:133` and `grade_net.py:283` construct `CosineAnnealingLR(opt, T_max=epochs)` with default **`eta_min=0.0`** (contrary to some older doc comments saying `1e-5`), followed by constant-LR `0.2 * lr = 3e-4` during 8-epoch all-data fine-tuning.
17. **Q: How does connected-component cleanup avoid leaving empty `-1` holes inside the subsurface?**
    **A:** Inside `smooth_and_clean` (`volume.py:191-194`), for any component of class $c$ smaller than `8` voxels (`cc_label`), class $c$ is masked (`-1.0`) in a copy of `smooth_prob` and those voxels are reassigned to the **second-highest** smoothed probability class (`alt[mask].argmax(-1)`). However, `smooth_prob` itself is not mutated!
18. **Q: Why aren't `Texture`, `Sulfide_Mineralogy`, `Alteration`, and `Vein_Data` fed to the neural network?**
    **A:** In `MasterSheet`, `Texture` (`1,730` nulls), `Vein_Data` (`1,613` nulls), and `Sulfide_Mineralogy` (`2,296` nulls) are sparse qualitative logs (~44–63% missing) and cannot be observed at arbitrary undrilled 3-D voxel centers during inference. `Alteration` (`0` nulls) is modeled separately via 3-D $k=16$ IDW in `export_3d_orebody_geometry.py`.
19. **Q: Why is `Dolerite` dominant in modeled ore metal (`52.9%`) even though `Porphyry` & `Shear / Vein Zone` have higher drillhole hit rates?**
    **A:** Volume $\times$ enrichment interplay: `Dolerite` (`2,781 Mt`, `222.2 Mt >= 0.5 g/t`) and `Basalt` (`5,594 Mt`, `232.7 Mt >= 0.5 g/t`) make up `94%` of rock mass, whereas `Shear / Vein Zone` (`31.3 Mt`, `3.26x` enrichment lift) and `Porphyry intrusive` (`0.08 Mt` modeled) are volumetrically minor or too thin/sparse (`50` composites) to dominate a $35\text{ m}$ grid block.
20. **Q: What single architectural/validation upgrade would make this research publication-grade for Fimiston?**
    **A:** Eliminate the $k$-NN same-hole fallback (`k_fetch`), bring `scripts/run_validation_crosscheck.py` (strict 80/20 leakage-isolated 3-D volume evaluation) to Fimiston—benchmarking raw `GeoGradeResAttnNet`, linear IDW, Ordinary Kriging, and the 45/55 Stage 3 blend on held-out deep diamond holes—and propagate Stage 2A soft lithology probabilities + 5-fold ensemble uncertainty end-to-end.
