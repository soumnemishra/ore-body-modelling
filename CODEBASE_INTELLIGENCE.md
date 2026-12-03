# CODEBASE_INTELLIGENCE.md — Paterson Province 3D Geological Modeling (`Geo-ResAttnCapsNet+ v3`)

> **Analysis Mode:** Read-only, evidence-based repository audit.  
> **Epistemic Tagging Convention:** Throughout this report, claims are marked as **[Verified]** (directly observed in source files), **[Inferred]** (deduced from observed code structure and standard library behavior), or **[Unknown]** (not observable from the inspected files alone, e.g., unexecuted runtime artifacts or external raw data provenance).

---

## 1. Executive Summary

This repository implements **Geo-ResAttnCapsNet+ v3 (Rule-Guided)**, a two-stage hierarchical deep-learning and geostatistical post-processing pipeline for **3D lithological and stratigraphic geological modeling** of the Paterson Province (Western Australia), with a default focus on the Mt Sears prospect (`MT_SEARS`) and support for province-wide modeling (`FULL_PROVINCE`).

**[Verified]** The core system is written in **Python** using **PyTorch** (neural capsule-attention network), **SciPy / scikit-learn** (Thin-Plate Spline RBF topography, anisotropic `cKDTree` k-NN, Gaussian smoothing, connected-component filtering, 3D cubic-spline upsampling, classical ML baselines, GroupKFold CV), **pandas / openpyxl** (Excel borehole interval ingestion), **Matplotlib** (2D cross-sections and 3D fence figures), and **Plotly / scikit-image** (Marching-Cubes 3D interactive HTML viewers).

**[Verified]** Architecturally, the pipeline enforces seven geological modeling rules inspired by Wellmann & Caumon (2018):
1. **Stage 1 (Cover/Basement Unconformity):** Binary classification of composite intervals into Cover (`0`) vs. Basement (`1`) using `GeoResAttnCapsNetPlus`.
2. **Stage 2 (Multi-Class Lithology + Domain Gating):** Multi-class lithology classification gated by Stage 1 probabilities (`apply_hierarchical_gate`) so Cover rocks cannot appear below the unconformity (and vice versa) unless they are shared/ambiguous units.
3. **Stage 3 (3D Grid Inference & Post-Processing):** Anisotropic 3D grid k-NN context construction, MC-Dropout epistemic uncertainty estimation, 3D Gaussian smoothing, connected-component outlier removal, topography & lateral support masking, sub-voxel unconformity surface extraction, 2x cubic-spline upsampling, and exact hard-data borehole voxel locking.
4. **Stage 4 (Visualization, Validation & Compliance):** 2D cross-sections, 3D interactive HTML viewers, top-10 entropy-based infill drill targets, and a 7-rule quantitative compliance report.

**[Verified]** A separate blind-hole validation suite (`scripts/run_validation_crosscheck.py` + `src/training/validation_suite.py`) evaluates an unconditioned 80%/20% hole-grouped split against classical baselines (3D Anisotropic IDW, Random Forest, HistGradientBoosting), unconformity elevation residuals, uncertainty calibration, and stratigraphic column inversion.

---

## 2. Project Purpose

### 2.1 Problem Solved
**[Verified]** Exploration drillhole logs provide sparse, 1D point-interval observations (`Hole_ID`, `From`, `To`, `Dip`, `Azimuth`, `Easting`, `Northing`, `RL`, `SIMPLE_STRAT`, `Rock type` / `ROCK_TYPE`). The project reconstructs a continuous, geologically consistent **3D voxel lithology model**, a **2D Cover–Basement unconformity surface** $Z_{\text{unconf}}(x, y)$, and a **3D predictive uncertainty volume** (normalized Shannon entropy) for drillhole targeting.

### 2.2 Expected Inputs and Outputs
- **Inputs ([Verified]):**
  - Borehole interval Excel workbook in `data/` (default `Mastersheet_Paterson_geology_azimuth_filled.xlsx`, sheet `Common_Only`, or `Mastersheet_Paterson_geology_grouped_aligned.xlsx`).
  - YAML configuration file in `configs/` (default `configs/default_config.yaml`).
  - CLI flags in `main.py` (`--config`, `--study-mode`, `--data-dir`, `--output-dir`, `--skip-cv`, `--from-checkpoints`).
- **Outputs ([Verified] from `main.py:216,305-306,395-402,414-500` and `README.md:94-105`):**
  - `voxel_model_3d_v3.npz`: Compressed NumPy archive (`gx`, `gy`, `gz`, `masked_vol`, `smooth_prob`, `entropy_vol`, `topo_2d`, `unconf_z`, `dist_xy_2d`, `class_names`).
  - `strat_model_v3.pt`, `lith_model_v3.pt`: PyTorch `state_dict` checkpoints.
  - `v3_hierarchical_cv_results.csv`, `classification_report_v3.txt`: Cross-validation metrics.
  - `v3_7rule_compliance_report.csv`: 7-rule audit summary.
  - `infill_drill_targets_v3.csv`: Top-10 local maxima of column-averaged Shannon entropy.
  - `01_v3_validated_cross_sections_and_uncertainty.png`, `02_v3_unconformity_and_solid_fence.png`.
  - `interactive_3d_smooth_layers_v3.html`, `interactive_3d_fence_and_unconformity_v3.html`.

### 2.3 Scientific vs. Engineering Objectives
| Dimension | Scientific Objectives **[Verified]** | Engineering Objectives **[Verified]** |
|---|---|---|
| **Domain Fidelity** | Enforce stratigraphic superposition across the Cover–Basement unconformity; honor spatial anisotropy (`aniso_z_scale = 8.0`); quantify epistemic uncertainty via MC-Dropout. | Modularize notebook prototype (`ipynb/Paterson_3D_Geological_Modeling_GeoResAttnCapsNet_v3_RuleGuided.ipynb`) into testable Python packages (`src/`). |
| **Generalization** | Prevent borehole spatial leakage via hole-grouped CV (`GroupKFold`) and same-hole neighbor exclusion (`exclude_same_hole=True`). | Support YAML-driven configs for CPU-scaled runs (`fast_cpu_config.yaml`, `full_province_cpu_config.yaml`) and checkpoint resumption (`--from-checkpoints`). |
| **Validation** | Benchmark against classical spatial/ML baselines on strictly blind boreholes (`validation_suite.py`). | Automate 2D/3D publication figures, compliance CSVs, and printable PDF reports (`scripts/export_*_pdf.py`). |

### 2.4 Current Implementation Status & High-Level Assumptions
**[Verified]** The codebase is functional and modularized with unit tests (`tests/test_pipeline.py`), multiple YAML profiles, pre-generated outputs (`outputs/`, `outputs_full_province/`, `outputs_grouped_mt_sears/`, `outputs_validation/`), and documentation (`docs/`).  
**Key Assumptions ([Verified]):**
- Borehole trajectories are straight-line segments per interval using collar `Easting`, `Northing`, `RL`, `Dip`, and `Azimuth` (no downhole curvature survey table; `desurvey_and_composite` in `src/data/loader.py:251-301`).
- Stratigraphy reduces to a **two-domain hierarchy** (`cover` vs. `basement` in `SIMPLE_STRAT`), where `cover` is younger/shallower than `basement`.
- Ground topography is well-approximated by a Thin-Plate Spline RBF over drillhole collars (`TopographySurface` in `src/data/loader.py:213-246`).

---

## 3. Annotated Repository Tree

**[Verified]** Directory structure observed from recursive workspace listing (`steps/554/output.txt`) and inspected files:

```text
ore-body-mdoelling/
├── main.py                                  # Primary CLI entry point orchestrating Stages 0–4 (511 lines)
├── README.md                                # Project overview, 7-rule table, quick-start, output inventory
├── requirements.txt                         # Python package floor versions (torch>=2.0, scipy>=1.10, etc.)
├── 3d-modelling.pdf                         # Reference literature PDF (Wellmann & Caumon, 2018) [contents not read in this session]
│
├── configs/
│   ├── default_config.yaml                  # Canonical hyperparameters, grid dims [64,64,40], 24-class color map
│   ├── fast_cpu_config.yaml                 # Smaller MT_SEARS CPU profile (grid [48,48,32], fewer epochs)
│   ├── full_province_cpu_config.yaml        # FULL_PROVINCE CPU profile (3 folds, batch 1024, 6000m support)
│   ├── grouped_mt_sears_config.yaml         # MT_SEARS using Mastersheet_Paterson_geology_grouped_aligned.xlsx
│   └── grouped_full_province_config.yaml    # FULL_PROVINCE using Mastersheet_Paterson_geology_grouped_aligned.xlsx
│
├── data/
│   ├── Mastersheet_Paterson_geology_azimuth_filled.xlsx       # Primary borehole interval workbook (sheet: Common_Only)
│   ├── Mastersheet_Paterson_geology_azimuth_filled_2.xlsx     # Secondary workbook (noted in scripts/build_aligned_grouped_dataset.py as row-misaligned)
│   ├── Mastersheet_Paterson_geology_grouped_aligned.xlsx      # Generated 20-class grouped ROCK_TYPE aligned workbook
│   └── hole_level_table.csv                                   # Hole-level metadata table
│
├── src/
│   ├── __init__.py
│   ├── config.py                            # _DEFAULTS dict, _deep_merge(), load_config()
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py                        # Excel cleaning, strat alignment check, RBF topography, 5m desurveying
│   │   ├── labels.py                        # Rare-class "Other" collapsing, domain masks, discrete colormaps
│   │   └── features.py                      # 4D CoordinateEncoder, anisotropic cKDTree k-NN context, GroupKFold splits
│   ├── models/
│   │   ├── __init__.py
│   │   ├── capsnet.py                       # GeoResAttnCapsNetPlus, DigitCapsLayer, RandomFourierEncoding, FocalMarginHybridLoss
│   │   └── gating.py                        # apply_hierarchical_gate() for Stage 1 -> Stage 2 probability gating
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                       # GeoDataset, compute_class_weights, train_model, finetune_on_all, evaluate
│   │   ├── cross_validation.py              # run_cross_validation() 5-fold hole-grouped hierarchical CV
│   │   └── validation_suite.py              # Blind-hole holdout, classical baselines, 3D residuals, calibration, strat audit
│   ├── postprocessing/
│   │   ├── __init__.py
│   │   └── volume.py                        # 3D grid, topo/support masks, MC-Dropout inference, smoothing, upsampling, borehole lock
│   └── visualization/
│       ├── __init__.py
│       ├── cross_sections.py                # 4-panel E-W, N-S, Plan, Uncertainty/Infill PNG figure
│       ├── interactive_3d.py                # Plotly Marching-Cubes HTML layers, 3D fence HTML, Matplotlib 3D fence PNG
│       └── compliance.py                    # Connected-component outlier counter, infill target finder, 7-rule CSV report
│
├── scripts/
│   ├── build_aligned_grouped_dataset.py     # Generates Mastersheet_Paterson_geology_grouped_aligned.xlsx
│   ├── run_validation_crosscheck.py         # Runs 5-layer blind-hole validation & benchmark suite
│   ├── export_study_notes_pdf.py            # Renders docs/3D_MODELLING_STUDY_NOTES.md -> HTML -> Chrome PDF
│   └── export_validation_report_pdf.py      # Renders docs/3D_Model_Validation_CrossCheck_Report.md -> HTML -> Chrome PDF
│
├── tests/
│   └── test_pipeline.py                     # 6 pytest unit tests on synthetic 12-hole data
│
├── docs/                                    # Generated Markdown, HTML, and PDF study notes & validation reports
├── ipynb/                                   # Exploratory & v3 prototype notebooks
└── outputs*/                                # Generated run artifacts (outputs/, outputs_full_province/, outputs_grouped_mt_sears/, outputs_validation/)
```

---

## 4. Configuration Reference

**[Verified]** Configuration is loaded via `src/config.py:load_config` (lines 83–111), which deep-copies `_DEFAULTS` (`src/config.py:22-69`), merges a YAML file via `_deep_merge` (`src/config.py:72-80`), and applies optional programmatic overrides. Note that **no explicit schema or range validation** is performed in `load_config`.

| Parameter Path | Default (`src/config.py` / `default_config.yaml`) | Type | Purpose & Consumed Where | Effect of Changing & Failure Conditions |
|---|---|---|---|---|
| `seed` | `42` | `int` | Global RNG seed (`main.py:114`, `run_validation_crosscheck.py:69`) | Changes CV splits, RFF matrix init, weight init, MC-Dropout sampling. |
| `study_mode` | `"MT_SEARS"` | `str` | Filters `Location` in `load_and_clean` (`src/data/loader.py:20-29,157-166`) | Valid keys: `"MT_SEARS"`, `"FULL_PROVINCE"`. Unknown string falls back to `FULL_PROVINCE` (no filter) **[Verified]** (`loader.py:165-166`). |
| `device` | `"auto"` | `str` | PyTorch device selection (`main.py:117-120`) | `"auto"` picks CUDA if available else CPU. Invalid string raises `RuntimeError` in `torch.device()`. |
| `data.excel_filename` | `"Mastersheet_Paterson_geology_azimuth_filled.xlsx"` | `str` | Excel filename under `data_dir` (`main.py:126-130`) | Missing file raises `FileNotFoundError` in `pd.read_excel`. |
| `data.sheet_name` | `"Common_Only"` | `str` | Excel worksheet name (`main.py:126-130`) | Missing sheet raises `ValueError` in `pd.read_excel`. |
| `data.composite_step_m` | `5.0` | `float` | Downhole compositing step (`main.py:139`, `loader.py:251`) | Smaller step increases $N$ quadratically/linearly in k-NN and training time; `<= 0` causes infinite loop or `ZeroDivisionError` in `np.arange` (`loader.py:276`). |
| `data.min_holes_per_class` | `5` | `int` | Threshold to collapse rare lithologies into `"Other"` (`main.py:146`, `labels.py:62-98`) | Higher value reduces `num_classes`, improving Macro-F1 at the expense of lithological granularity. |
| `spatial.k_neighbors` | `32` | `int` | Neighborhood size $k$ (`main.py:163`, `features.py:53`) | Directly sizes token tensor `(N, k, 6+C)` and attention memory. Must be `>= 1`. |
| `spatial.aniso_z_scale` | `8.0` | `float` | Vertical coordinate multiplier in k-NN distance (`features.py:86-93`) | Higher values favor laterally nearby samples over vertically nearby ones (layered continuity). |
| `model.rff_dim` | `64` | `int` | Random Fourier Features pairs (`capsnet.py:38-52`) | Output width is `2 * rff_dim`. Must be `>= 1`. |
| `model.rff_scale` | `2.0` | `float` | Gaussian std-dev for `B` matrix in `RandomFourierEncoding` (`capsnet.py:45`) | Controls spatial frequency sensitivity of coordinate encoding. |
| `model.d_model` | `128` | `int` | Hidden width of encoders, attention, and MLPs (`capsnet.py:175`) | Must be divisible by `model.n_heads` (`nn.MultiheadAttention` requirement). |
| `model.n_heads` | `4` | `int` | Attention heads in `nn.MultiheadAttention` (`capsnet.py:203`) | `d_model % n_heads != 0` raises `AssertionError` inside PyTorch `MultiheadAttention`. |
| `model.caps_dim` | `16` | `int` | Output capsule vector dimension (`capsnet.py:82,179`) | Higher values increase `DigitCapsLayer` weight tensor `(1, n_primary, num_classes, primary_dim, caps_dim)`. |
| `model.routing_iters` | `3` | `int` | Dynamic routing iterations (`capsnet.py:84,96`) | `< 1` skips routing loop, returning `None` or uninitialized `v_j` (`UnboundLocalError` if `0`!). **[Verified]** (`capsnet.py:96-109`). |
| `model.dropout` | `0.15` | `float` | Dropout probability in MLPs, attention, and MC-Dropout (`capsnet.py:180`, `volume.py:105`) | If `0.0`, MC-Dropout produces zero epistemic variance. |
| `training.batch_size` | `256` | `int` | DataLoader batch size (`trainer.py:95-96`) | Larger batches speed up CPU/GPU epochs (e.g. `1024` in `full_province_cpu_config.yaml`). |
| `training.epochs_strat` | `35` | `int` | Max epochs for Stage 1 (`main.py:279`, `cross_validation.py:51`) | `0` causes `best_state` to remain `None` in `train_model` (`trainer.py:168` crashes on `load_state_dict(None)`). |
| `training.epochs_geo_model` | `45` | `int` | Max epochs for Stage 2 (`main.py:292`, `cross_validation.py:52`) | Same `epochs == 0` hazard as above. |
| `training.epochs_finetune` | `8` | `int` | Full-data fine-tuning epochs (`main.py:298`, `trainer.py:183`) | Uses `lr * 0.2` without early stopping. |
| `training.lr` | `1.5e-3` | `float` | AdamW initial learning rate (`trainer.py:105`) | Too high destabilizes capsule squashing; cosine-annealed to `1e-5`. |
| `training.weight_decay` | `1.0e-4` | `float` | AdamW L2 regularization (`trainer.py:105`) | Standard weight decay. |
| `training.grad_clip` | `2.0` | `float` | Max gradient norm (`trainer.py:128`) | Prevents exploding gradients in routing/attention. |
| `training.n_folds` | `5` | `int` | `GroupKFold` folds (`features.py:165-173`, `cross_validation.py:50`) | Fails in `GroupKFold` if unique `Hole_ID` count `< n_folds`. |
| `grid.core_quantile_low` | `0.02` | `float` | Lower X/Y collar quantile for core box (`volume.py:45`) | Trims spatial outliers from the 3D grid bounds. |
| `grid.core_quantile_high` | `0.98` | `float` | Upper X/Y collar quantile for core box (`volume.py:46`) | Must be `> core_quantile_low`. |
| `grid.depth_quantile_floor` | `0.95` | `float` | `Max_Depth` quantile for `z_min` (`volume.py:52-55`) | Higher values extend the grid deeper into sparsely drilled basement. |
| `grid.max_support_dist_m` | `850.0` | `float` | Max horizontal distance (m) from nearest collar (`volume.py:68-98`) | `6000.0` for `FULL_PROVINCE`. Too small masks out inter-hole zones; too large causes extrapolation blowouts. |
| `grid.grid_dims` | `[64, 64, 40]` | `List[int]` | Base `(nx, ny, nz)` voxel resolution (`volume.py:56`) | Total voxels = `nx * ny * nz`; scales inference time and memory linearly. |
| `grid.upsample_factor` | `2` | `int` | Cubic-spline zoom factor (`volume.py:267-314`) | `<= 1` disables upsampling. `2` increases voxel count by `8x` (`128x128x80` = `1,310,720` voxels). |
| `postprocessing.mc_dropout_passes` | `16` | `int` | Stochastic forward passes for Stage 2 grid (`main.py:350`, `volume.py:113`) | Linearly multiplies Stage 2 3D inference time. |
| `postprocessing.smooth_sigma` | `[1.1, 1.1, 0.8]` | `List[float]` | 3D Gaussian filter sigmas `(sx, sy, sz)` (`volume.py:163-196`) | Over-smoothing erases thin beds; under-smoothing leaves noisy voxels. |
| `postprocessing.min_component_voxels` | `8` | `int` | Minimum 26-connected component size (`volume.py:185-193`) | Isolated islands `< min_component_voxels` are reassigned to the smoothed majority class. |
| `postprocessing.slice_borehole_band_m` | `300.0` | `float` | Projection corridor width (m) for cross-section overlays (`cross_sections.py:58,76`) | `3500.0` in `full_province_cpu_config.yaml` due to wider regional spacing. |
| `colors` / `fallback_palette` | 24 hex strings / 10 hex strings | `dict` / `list` | Lithology visualization colors (`labels.py:132-155`) | Falls back to `GEOLOGY_COLOR_MAP` / `FALLBACK_PALETTE` in `labels.py:19-59` if omitted (e.g., `grouped_mt_sears_config.yaml`). |

---

## 5. High-Level Architecture

### 5.1 Component Architecture Diagram

```mermaid
flowchart TB
    subgraph CLI["Entry Points"]
        MAIN["main.py (Stages 0–4)"]
        VAL["scripts/run_validation_crosscheck.py"]
        DATA_SCR["scripts/build_aligned_grouped_dataset.py"]
    end

    subgraph CFG["Configuration"]
        CONF["src/config.py (load_config)"]
        YAML["configs/*.yaml"]
    end

    subgraph DATA["Data & Feature Engineering (src/data/)"]
        LOAD["loader.py: load_and_clean, TopographySurface, desurvey_and_composite"]
        LAB["labels.py: encode_labels, build_domain_masks, make_colormap"]
        FEAT["features.py: CoordinateEncoder, build_knn_context, make_hole_grouped_folds"]
    end

    subgraph ML["Deep Learning & Domain Gating (src/models/, src/training/)"]
        CAPS["capsnet.py: GeoResAttnCapsNetPlus, FocalMarginHybridLoss"]
        GATE["gating.py: apply_hierarchical_gate"]
        TRAIN["trainer.py: train_model, finetune_on_all, evaluate"]
        CV["cross_validation.py: run_cross_validation"]
        VSUITE["validation_suite.py: baselines, blind 3D eval, calibration, strat audit"]
    end

    subgraph POST["3D Volume & Visualization (src/postprocessing/, src/visualization/)"]
        VOL["volume.py: build_3d_grid, compute_masks, predict_volume, smooth_and_clean, upsample_volume, condition_boreholes"]
        XSEC["cross_sections.py: plot_cross_sections"]
        I3D["interactive_3d.py: build_interactive_3d_layers, build_interactive_3d_fence, plot_fence_and_unconformity"]
        COMP["compliance.py: count_isolated_voxels, compute_infill_targets, generate_compliance_report"]
    end

    YAML --> CONF --> MAIN & VAL
    MAIN --> LOAD --> LAB --> FEAT
    FEAT --> CV --> TRAIN --> CAPS
    CV --> GATE
    MAIN --> TRAIN --> CAPS
    MAIN --> VOL --> GATE
    VOL --> XSEC & I3D & COMP
    VAL --> LOAD & LAB & FEAT & TRAIN & GATE & VOL & VSUITE
```

### 5.2 Module Dependency Graph

```mermaid
flowchart LR
    main["main.py"] --> config["src/config.py"]
    main --> loader["src/data/loader.py"]
    main --> labels["src/data/labels.py"]
    main --> features["src/data/features.py"]
    main --> capsnet["src/models/capsnet.py"]
    main --> gating["src/models/gating.py"]
    main --> trainer["src/training/trainer.py"]
    main --> cv["src/training/cross_validation.py"]
    main --> volume["src/postprocessing/volume.py"]
    main --> xsec["src/visualization/cross_sections.py"]
    main --> i3d["src/visualization/interactive_3d.py"]
    main --> compliance["src/visualization/compliance.py"]

    cv --> features
    cv --> gating
    cv --> trainer
    trainer --> capsnet
    volume --> capsnet
    vsuite["src/training/validation_suite.py"] --> features
    vsuite --> trainer
```

### 5.3 Data-Flow Diagram

```mermaid
flowchart LR
    XLSX["Excel Workbook (.xlsx)"] -->|"load_and_clean"| DF["Cleaned Intervals DataFrame"]
    DF -->|"build_collar_table"| COLLARS["Collars (Hole_ID, E, N, RL, Max_Depth)"]
    COLLARS -->|"TopographySurface (TPS-RBF)"| TOPO["topo_surface(x, y)"]
    DF -->|"desurvey_and_composite (5m)"| COMP["Composites (X, Y, Z, Depth_m)"]
    COMP -->|"add_depth_features + TOPO"| COMP2["+ Topo_RL, Depth_Below_Surf"]
    COMP2 -->|"encode_labels + build_domain_masks"| LABS["y (0..C-1), y_strat (0/1), cover_mask, basement_mask"]
    LABS -->|"CoordinateEncoder"| C4D["coords_4d (N, 4)"]
    C4D -->|"build_knn_context (cKDTree)"| TOK["tokens (N, k, 6+C)"]
    C4D & TOK -->|"Stage 1 & 2 GeoResAttnCapsNetPlus"| PROBS["strat_probs (N,2), lith_probs (N,C)"]
    PROBS -->|"apply_hierarchical_gate"| HIER["hier_probs (N,C)"]
    HIER -->|"smooth_and_clean + upsample + condition_boreholes"| HIVOL["hi_vol (2nx, 2ny, 2nz)"]
    HIVOL --> OUT["NPZ, PNGs, Plotly HTMLs, CSVs"]
```

### 5.4 External System Boundaries
**[Verified]**
- **Filesystem Input:** Reads local `.xlsx` files via `pandas`/`openpyxl` and `.yaml` configs via `PyYAML`.
- **Compute Hardware:** Local CPU or CUDA GPU via PyTorch (`device: "auto"`).
- **Filesystem Output:** Writes `.pt`, `.npz`, `.csv`, `.txt`, `.png`, and standalone `.html` files.
- **External Binary (Scripts only):** `scripts/export_study_notes_pdf.py` and `scripts/export_validation_report_pdf.py` invoke local Google Chrome (`C:\Program Files\Google\Chrome\Application\chrome.exe`) headlessly to print HTML to PDF. No network APIs or databases are accessed at runtime.

---

## 6. Dependency Map

**[Verified]** From `requirements.txt` and source imports:
- **Numerical & Data:** `numpy>=1.24`, `pandas>=2.0`, `openpyxl>=3.1`, `pyyaml>=6.0`.
- **Spatial & Scientific:** `scipy>=1.10` (`scipy.interpolate.RBFInterpolator`, `RegularGridInterpolator`; `scipy.spatial.cKDTree`; `scipy.ndimage.gaussian_filter`, `label`, `zoom`, `maximum_filter`).
- **Classical ML & Metrics:** `scikit-learn>=1.3` (`LabelEncoder`, `GroupKFold`, `GroupShuffleSplit`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `accuracy_score`, `balanced_accuracy_score`, `f1_score`, `cohen_kappa_score`, `classification_report`).
- **Deep Learning:** `torch>=2.0` (`nn`, `optim.AdamW`, `optim.lr_scheduler.CosineAnnealingLR`, `utils.data.Dataset`/`DataLoader`, `nn.MultiheadAttention`).
- **Visualization & Meshing:** `matplotlib>=3.7`, `seaborn>=0.12`, `plotly>=5.15` (optional guarded import in `interactive_3d.py:20-24`), `scikit-image>=0.21` (`marching_cubes`, optional guarded import in `interactive_3d.py:26-30`).

---

## 7. End-to-End Execution Trace

Representative trace of `python main.py` with default configuration (`MT_SEARS`, `configs/default_config.yaml`), starting at `main.py:main()` (`main.py:112-508`).

| Step | File & Function | Caller | Input Values / Shapes | Transformation | Returned / Side-Effect Output | Next Invoked | Failure Conditions |
|---|---|---|---|---|---|---|---|
| 1 | `main.py:parse_args` (`80-109`), `src/config.py:load_config` (`83-111`) | `main()` | CLI args, YAML path | Deep-merges `_DEFAULTS` + YAML; applies `--study-mode` override | `cfg: dict`, `output_dir`, `device` | `seed_everything` | Missing/malformed YAML (`yaml.YAMLError`), invalid CUDA device |
| 2 | `src/data/loader.py:load_and_clean` (`134-193`) | `main()` (`126`) | `data_dir`, `excel_filename`, `sheet_name="Common_Only"`, `study_mode="MT_SEARS"` | Reads Excel, resolves `ROCK_TYPE`/`Rock type`, filters valid coords/strat, filters `Location=="Mt Sears"` | `df: DataFrame`, `area_label="Mt Sears Prospect"` | `build_collar_table` | `FileNotFoundError`, `ValueError` if neither `Rock type` nor `ROCK_TYPE` exists |
| 3 | `src/data/loader.py:build_collar_table` (`196-208`) | `main()` (`134`) | `df` | Groups by `Hole_ID`: first `Easting, Northing, RL`, max `To` | `collars_df` (`H` holes) | `TopographySurface` | Missing required columns |
| 4 | `src/data/loader.py:TopographySurface.__init__` (`218-238`) | `main()` (`137`) | `collars_df` (`H` rows) | Fits `RBFInterpolator(xy, rl, kernel="thin_plate_spline", smoothing=5.0)` | `topo_surface` callable | `desurvey_and_composite` | Singular matrix if duplicate collar XY with zero smoothing |
| 5 | `src/data/loader.py:desurvey_and_composite` (`251-301`) + `add_depth_features` (`304-317`) | `main()` (`139-140`) | `df`, `step_m=5.0`, `topo_surface` | Converts `(Dip, Azimuth)` to unit vector, samples 5m midpoints `(X,Y,Z)`, computes `Depth_Below_Surf = max(0, Topo_RL - Z)` | `comp_df` (`N` composites) | `encode_labels` | `step_m <= 0` |
| 6 | `src/data/labels.py:encode_labels` (`62-98`), `build_domain_masks` (`101-129`), `make_colormap` (`132-155`) | `main()` (`145-152`) | `comp_df`, `min_holes_per_class=5` | Collapses classes in `<5` holes to `"Other"`, `LabelEncoder` -> `y`, maps `SIMPLE_STRAT` -> `y_strat`, builds domain masks (`>= 0.05` share) | `y` `(N,)`, `y_strat` `(N,)`, `cover_mask` `(C,)`, `basement_mask` `(C,)`, colormaps | `CoordinateEncoder` | `SIMPLE_STRAT` missing `"cover"`/`"basement"` |
| 7 | `src/data/features.py:CoordinateEncoder` (`20-46`) | `main()` (`156-160`) | `xyz` `(N,3)`, `depth` `(N,)` | Z-score normalizes X,Y,Z and `log1p(depth)` | `coords_4d` `(N,4)`, `coords_3d_norm` `(N,3)` | `run_cross_validation` (unless `--skip-cv`) | Zero std-dev guarded by `+1e-8` |
| 8 | *(Normal branch)* `src/training/cross_validation.py:run_cross_validation` (`22-125`) | `main()` (`187`) | `coords_4d`, `coords_3d_norm`, `y_all`, `y_strat_all`, `holes_all`, masks, `cfg` | 5-fold `GroupKFold`; per fold builds train k-NN (`exclude_same_hole=True`) & val k-NN, trains Stage 1 & Stage 2 `GeoResAttnCapsNetPlus`, applies `apply_hierarchical_gate` | `oof_strat` `(N,2)`, `oof_lith_hier` `(N,C)`, `cv_df` | `train_model` (Stage 2 full) | `unique(holes) < n_folds` |
| 9 | *(Optional branch `--skip-cv` / `--from-checkpoints`)* `main.py:219-265` | `main()` | CLI flags | Skips CV (reads prior CSV if `--from-checkpoints`); loads `.pt` checkpoints if present | Loaded `strat_model`, `lith_model` | Stage 3 (`build_3d_grid`) | Checkpoint shape mismatch if `num_classes` or `d_model` changed |
| 10 | *(Normal Stage 2)* `main.py:266-307` -> `build_knn_context`, `train_model`, `finetune_on_all` | `main()` | `coords_4d`, `y_strat_all`, `y_all` | Uses `fold_splits[0]` for early stopping, then fine-tunes `epochs_finetune=8` on 100% data at `lr*0.2`, saves `.pt` | `strat_model_v3.pt`, `lith_model_v3.pt` | `build_3d_grid` | `epochs == 0` -> `best_state=None` crash |
| 11 | `src/postprocessing/volume.py:build_3d_grid` (`28-65`), `compute_masks` (`68-98`) | `main()` (`319-327`) | `collars_df`, `topo_surface`, `cfg` | Builds `(64,64,40)` grid (`262,144` voxels), computes `topo_2d`, `dist_xy_2d`, `valid_mask_3d` (`Z <= topo` & `dist <= 850m`) | `grid_xyz` `(262144,3)`, `valid_mask_3d` | `CoordinateEncoder.encode` + `build_knn_context` | Insufficient collars |
| 12 | `src/postprocessing/volume.py:predict_volume` (`113-156`) + `apply_hierarchical_gate` (`gating.py:14-42`) | `main()` (`345-358`) | `grid_4d`, `g_tok_s` `(V,32,8)`, `g_tok_l` `(V,32,6+C)` | Stage 1 deterministic; Stage 2 `mc_passes=16` MC-Dropout; gates Stage 2 probs with Stage 1 probs | `prob_vol` `(64,64,40,C)`, `base_prob_vol`, `entropy_vol` | `smooth_and_clean` | OOM if `grid_dims` or `k` very large |
| 13 | `volume.py:smooth_and_clean` (`163-196`), `apply_masks` (`199-207`), `extract_unconformity_surface` (`218-264`), `upsample_volume` (`267-314`), `condition_boreholes` (`317-371`) | `main()` (`367-392`) | `prob_vol`, `base_prob_vol`, `valid_mask_3d`, `comp_df` | 3D Gaussian smooth, 26-conn island cleanup (`<8` voxels), mask air/undrilled, extract $P(\text{base})=0.5$ surface, 2x cubic spline zoom (`128x128x80`), lock borehole voxels | `hi_vol`, `hi_prob`, `unconf_z`, `masked_vol`, `voxel_model_3d_v3.npz` | Stage 4 visualization & compliance | `hi_vol` shape mismatch if `upsample_factor <= 0` |
| 14 | `cross_sections.py`, `interactive_3d.py`, `compliance.py` | `main()` (`414-501`) | `hi_vol`, `hi_prob`, `unconf_z`, `masked_entropy`, metrics | Saves 2D PNG, 3D fence PNG, 2 Plotly HTMLs, `infill_drill_targets_v3.csv`, `v3_7rule_compliance_report.csv` | All Stage 4 artifacts | Program exit | Missing `plotly`/`skimage` skips HTML export gracefully |

---

## 8. Low-Level Design

### 8.1 `src/data/loader.py`
- **`_resolve_rock_column(df)` (`36-47`):** Normalizes `"Rock type"` vs `"ROCK_TYPE"` column names.
- **`validate_strat_alignment(df)` (`50-80`):** Checks known cover/basement unit names against `SIMPLE_STRAT` and emits `warnings.warn(...)` if any unit has `>= 20` rows and `> 20%` opposite-domain assignment.
- **`TopographySurface` (`213-246`):** Wraps `scipy.interpolate.RBFInterpolator(xy, rl, kernel="thin_plate_spline", smoothing=5.0)`. `__call__(x, y)` evaluates $Z_{\text{topo}}(x, y)$.
- **`desurvey_and_composite(df, step_m=5.0)` (`251-301`):** Converts `Dip` (degrees; negative = downward) and `Azimuth` (degrees clockwise from North) into direction cosines:
  `dx = cos(dip) * sin(az)`, `dy = cos(dip) * cos(az)`, `dz = sin(dip)`.
  Samples interval midpoints every `step_m`. **Complexity:** $O(\sum_i \lceil L_i / \text{step\_m} \rceil)$.

### 8.2 `src/data/features.py`
- **`CoordinateEncoder` (`20-46`):** Stores `mean_xyz`, `std_xyz` (`+1e-8`), `mean_d`, `std_d` (`+1e-8`) over `log1p(np.maximum(0.0, depth))`. `encode(xyz, depth)` returns `(N, 4)` `float32`.
- **`build_knn_context(...)` (`53-158`):**
  - Scales `Z` by `aniso_z` (`8.0`) before building `cKDTree` on `ref_xyz_norm`.
  - Queries `k_fetch = min(len(ref), k * 4 if exclude_same_hole else k)`.
  - For each query $i$, filters out `ref_holes == query_holes[i]` if `exclude_same_hole=True`. Falls back to `idxs_all[i][:k]` if zero non-same-hole neighbors exist in `4k`, or repeats `vi[-1]` if `0 < len(vi) < k`.
  - Computes IDW weights $w_j = 1 / (d_{\text{aniso},j} + 0.05)^2$, normalized to sum to 1.
  - Builds `tokens` `(N, k, 6 + num_classes)`: `[rel_dx, rel_dy, rel_dz, d_xy, d_aniso, w_idw_norm, onehot(y_neighbor)]`.
  - Builds `tab_feats` `(N, 5 + num_classes)`: `[d_xy_min, d_aniso_min, d_aniso_mean, depth_std, entropy_idw, idw_probs]`.

### 8.3 `src/models/capsnet.py`
- **`squash(s, dim=-1, eps=1e-8)` (`28-31`):** Sabour et al. (2017) capsule squashing: $\frac{\|s\|^2}{1+\|s\|^2} \frac{s}{\|s\| + \epsilon}$.
- **`RandomFourierEncoding(in_dim, rff_dim=64, scale=2.0)` (`38-52`):** Registers non-trainable buffer `B ~ N(0, scale^2)` `(in_dim, rff_dim)` and outputs `[sin(2π x B), cos(2π x B)]` `(B, 2*rff_dim)`.
- **`PreNormResMLP(dim, dropout=0.15)` (`55-66`):** `x + Dropout(Linear(GELU(Linear(LayerNorm(x)))))`.
- **`DigitCapsLayer(n_primary, primary_dim, num_classes, caps_dim, routing_iters=3)` (`69-110`):**
  - Learnable transform `W` `(1, n_primary, num_classes, primary_dim, caps_dim)`.
  - Dynamic routing by agreement (`routing_iters=3`): initializes `b = 0`, softmaxes across `num_classes`, sums weighted predictions `u_hat`, squashes to `v_j`, updates `b += (u_hat * v_j).sum(-1)`.
- **`FocalMarginHybridLoss(m_plus=0.9, m_minus=0.1, down_weight=0.5, gamma=2.0, ce_weight=0.5)` (`117-164`):**
  - Capsule lengths `v_len = ||caps_out||_2`.
  - Margin loss: $T_c \max(0, m_+ - v_c)^2 + \lambda (1 - T_c) \max(0, v_c - m_-)^2$.
  - Focal-weighted Cross-Entropy on `logits = v_len * 6.0` with optional per-class weights.
  - Total loss: `margin_loss + ce_weight * focal_ce`.
- **`GeoResAttnCapsNetPlus` (`171-279`):**
  - Encodes `coords` via `RFF + coord_proj` and `PreNormResMLP` (`x_coord`, `(B, d_model)`).
  - Encodes `tokens` via `tok_proj` + `PreNormResMLP` (`tok_emb`, `(B, k, d_model)`).
  - `nn.MultiheadAttention(batch_first=True)` with `query = x_coord.unsqueeze(1)`, `key = value = tok_emb`.
  - **Hardcoded IDW skip connection (`261`):** `w_idw = tokens[..., 5:6]`, `pooled_kv = (tok_emb * w_idw).sum(dim=1)`.
  - Fuses `[x_coord, attn_out, pooled_kv]` `(B, 3*d_model)` through `fuse_net` -> `primary_proj` -> `16` primary capsules of dim `8` -> `squash` -> `DigitCapsLayer`.
  - `predict_probs` (`275-279`): returns `softmax(v_len * 6.0, dim=-1)`.

### 8.4 `src/models/gating.py`
- **`apply_hierarchical_gate(lith_probs, strat_probs, cover_mask, basement_mask)` (`14-42`):**
  - Computes `gate = P(cover) * cover_mask + P(basement) * basement_mask`.
  - Floors `gate = np.maximum(gate, 1e-4)` and renormalizes `lith_probs * gate` to sum to 1.0.

### 8.5 `src/training/trainer.py` & `cross_validation.py`
- **`compute_class_weights(y, num_classes, power=0.35)` (`trainer.py:51-60`):** Sub-linear inverse-frequency weights `(max_cnt / counts) ** power`, normalized to mean 1.0, clamped to `[0.5, 4.0]`.
- **`train_model(...)` (`trainer.py:67-176`):** `AdamW` + `CosineAnnealingLR(T_max=epochs, eta_min=1e-5)` + `clip_grad_norm_`. Tracks `best_score = 0.5 * acc + 0.5 * macro_f1` on `va` loader and restores `best_state`.
- **`finetune_on_all(...)` (`trainer.py:183-219`):** Fine-tunes on 100% data for `epochs` at `lr * 0.2`.

### 8.6 `src/postprocessing/volume.py`
- **`build_3d_grid` (`28-65`):** Uses `[0.02, 0.98]` XY quantiles and `[z_min_floor, z_max_ceil]` (`max(RL) + 2m`, `min(RL) - quantile(Max_Depth, 0.95) - 5m`).
- **`compute_masks` (`68-98`):** `valid_mask_3d = (Z <= topo_2d) & (dist_xy_2d <= max_support_dist)`.
- **`predict_volume` (`113-156`):** Batched inference (`batch_size=8192`); deterministic or `mc_passes` stochastic passes with `_enable_mc_dropout`.
- **`smooth_and_clean` (`163-196`):** 3D Gaussian filter per class, renormalizes, argmaxes, then removes 26-connected components (`np.ones((3,3,3))`) smaller than `min_component_voxels` by replacing them with the argmax of `smooth_prob` excluding that class.
- **`extract_unconformity_surface` (`218-264`):** Scans each vertical column below `topo_2d`, finds the highest `z` index where `P(basement) >= 0.5`, linearly interpolates sub-voxel crossing, and applies NaN-aware Gaussian smoothing (`sigma=0.8`).
- **`upsample_volume` (`267-314`):** `scipy.ndimage.zoom(..., order=3)` for probabilities, `order=1` for `topo_2d` and `dist_xy_2d`.
- **`condition_boreholes` (`317-371`):** Maps composite `(X, Y, Z)` to nearest upsampled voxel indices and overwrites `hi_vol[ix, iy, iz] = y_true`.

---

## 9. Data and ML Pipeline

### 9.1 Data Collection, Preprocessing & Feature Engineering
**[Verified]**
- Raw data: `data/Mastersheet_Paterson_geology_azimuth_filled.xlsx` (and `grouped_aligned.xlsx` generated by `scripts/build_aligned_grouped_dataset.py`).
- Cleaning (`src/data/loader.py:153-189`): drops rows missing `Hole_ID, From, To, Easting, Northing, RL, SIMPLE_STRAT, Rock type`; filters `To > From`; fills missing `Dip` with `-90.0` and `Azimuth` with `0.0`.
- Targets: `y_strat` (`cover` -> `0`, `basement` -> `1`) and `y` (`LabelEncoder` after collapsing rare classes `< min_holes_per_class` into `"Other"`).
- Spatial features: 4D standardized coordinates `(X, Y, Z, log1p(Depth_Below_Surf))` plus $k=32$ anisotropic (`aniso_z=8.0`) neighbor tokens.

### 9.2 Validation, Baselines, and Scientific Claims
| Claim | Status | Supporting Evidence |
|---|---|---|
| Two-stage hierarchical gating prevents Cover units below unconformity | **[Verified]** | `apply_hierarchical_gate` (`gating.py:14-42`) + Rule 1 audit (`main.py:451-460`). |
| Hole-grouped CV prevents borehole-to-borehole interval leakage | **[Verified with Caveats]** | `GroupKFold` (`features.py:165-173`) + `exclude_same_hole=True` in train k-NN. **Caveat:** Early stopping in CV selects best epoch on `va_idx` (the test fold), and `encode_labels` / `CoordinateEncoder` / `TopographySurface` are fit on all data before CV in `main.py`. |
| Strict blind-hole holdout suite tests unconditioned 3D generalization | **[Verified]** | `scripts/run_validation_crosscheck.py` splits 80%/20% holes *before* fitting `TopographySurface`, `CoordinateEncoder`, `build_domain_masks`, and `k-NN`, and evaluates `hi_vol` *before* `condition_boreholes`. |
| Classical baselines (IDW, RF, HistGB) & calibration are evaluated fairly | **[Verified]** | `validation_suite.py:51-95` uses identical `tr_4d[:,3:4] + tr_tab` features. |
| Raw `3d-modelling.pdf` compliance / specific numerical accuracy claims in docs | **[Partially Verified]** | Compliance report logic exists in `compliance.py`; actual run metrics in `outputs*/` were not all re-executed in this read-only audit. |

---

## 10. Algorithm and Complexity Inventory

Let $N$ = composite intervals, $H$ = boreholes, $k$ = k-NN neighbors, $C$ = lithology classes, $V = n_x n_y n_z$ = base grid voxels, $f$ = `upsample_factor`, $M$ = MC-Dropout passes.

| Component | Algorithm | Time Complexity | Space Complexity | Source |
|---|---|---|---|---|
| `TopographySurface` | Thin-Plate Spline RBF (`RBFInterpolator`) | $O(H^3)$ fit, $O(Q \cdot H)$ eval | $O(H^2)$ | `src/data/loader.py:228-246` |
| `desurvey_and_composite` | Straight-line trigonometric sampling | $O(N)$ | $O(N)$ | `src/data/loader.py:251-301` |
| `build_knn_context` | `cKDTree` build + $4k$ query + Python loop | $O(N_{\text{ref}} \log N_{\text{ref}} + N_q k \log N_{\text{ref}})$ | $O(N_q \cdot k \cdot (6+C))$ | `src/data/features.py:53-158` |
| `GeoResAttnCapsNetPlus` | RFF + 2x ResMLP + 1-query MHA + Dynamic Routing | $O(B \cdot (k d + \text{iters} \cdot 16 C \cdot 8 \cdot d_{\text{caps}}))$ / batch | $O(B \cdot k \cdot d)$ | `src/models/capsnet.py:171-279` |
| `predict_volume` | Batched forward (+ MC-Dropout) | $O(M \cdot V \cdot \text{forward})$ | $O(V \cdot C)$ | `src/postprocessing/volume.py:113-156` |
| `smooth_and_clean` | $C$x 3D Gaussian + $C$x `ndimage.label` (26-conn) | $O(C \cdot V \cdot \sigma + C \cdot V)$ | $O(C \cdot V)$ | `src/postprocessing/volume.py:163-196` |
| `upsample_volume` | Cubic-spline `ndimage.zoom` | $O(C \cdot f^3 V)$ | $O(C \cdot f^3 V)$ | `src/postprocessing/volume.py:267-314` |
| `Marching Cubes` | `skimage.measure.marching_cubes` per class | $O(C \cdot f^3 V)$ | Mesh vertices/faces | `src/visualization/interactive_3d.py:125` |

---

## 11. Testing and Quality Assessment

**[Verified]**
- **Test Suite:** `tests/test_pipeline.py` contains **6 unit tests** using synthetic 12-hole borehole data (`_make_synthetic_intervals`):
  1. `test_load_config_defaults_and_override` (`46-57`)
  2. `test_desurvey_topo_and_labels` (`59-79`)
  3. `test_features_and_exclude_same_hole` (`82-109`)
  4. `test_hierarchical_gating_and_capsnet` (`111-135`)
  5. `test_postprocessing_and_compliance` (`137-214`)
  6. `test_rock_type_column_and_alignment_warning` (`216-238`)
  7. `test_validation_suite_helpers` (`240-272`) *(Note: 7 `test_*` functions total in `tests/test_pipeline.py`!)*
- **Coverage Gaps:**
  - `main.py` CLI end-to-end (`--skip-cv`, `--from-checkpoints`) is not covered by unit tests.
  - `src/training/cross_validation.py` and `src/training/trainer.py` (`train_model`, `finetune_on_all`) have no dedicated unit tests.
  - `src/visualization/cross_sections.py` and `src/visualization/interactive_3d.py` have no unit tests.
  - Edge cases (`epochs=0`, `routing_iters=0`, `n_folds > n_holes`, single-class folds) are untested.

---

## 12. Research Validity and Reproducibility

**[Verified]**
1. **Early-Stopping Model Selection Leakage in CV (`main.py` -> `cross_validation.py:78-83,96-101` -> `trainer.py:135-169`):** `train_model` uses `dl_va` (the held-out CV test fold `va_idx`) both to compute per-epoch early-stopping `score = 0.5*acc + 0.5*macro_f1` and to restore `best_state`. Thus CV out-of-fold metrics slightly overestimate true generalization compared to an inner validation split. *(Contrast: `scripts/run_validation_crosscheck.py:137` properly carves an inner 15% hole-grouped validation split `in_va_i` from `tr_holes`.)*
2. **Pre-Split Preprocessing in `main.py` (`137-160`):** `TopographySurface`, `encode_labels` (`min_holes_per_class`), `build_domain_masks`, and `CoordinateEncoder` are fit on 100% of boreholes before `run_cross_validation`. In `FULL_PROVINCE` or sparse areas, global z-score stats and rare-class thresholding leak minor distributional info across folds. *(Again, `run_validation_crosscheck.py` avoids this for topography, masks, and `CoordinateEncoder`, though `encode_labels` at line 110 still runs on `comp_all`.)*
3. **Reproducibility:** `seed_everything` (`main.py:73-77`) seeds Python `random`, `np.random`, `torch.manual_seed`, and `torch.cuda.manual_seed_all`, but does not set `torch.use_deterministic_algorithms(True)` or `cudnn.deterministic = True`. On CPU, runs are deterministic given fixed thread scheduling.

---

## 13. Identified Risks and Limitations

> **Note:** Per strict analysis rules, these issues are documented for learning/audit purposes and are **not** fixed in source code.

| ID | Severity | Confidence | Category | Evidence (File & Lines) | Description & Impact |
|---|---|---|---|---|---|
| **R1** | **High** | Verified | Scientific Validity (CV Leakage) | `src/training/cross_validation.py:78-101`, `src/training/trainer.py:135-169` | `train_model` selects `best_state` using the CV evaluation fold `va_idx` directly. Inflates reported `v3_hierarchical_cv_results.csv` scores. |
| **R2** | **High** | Verified | Logical / Crash Edge Case | `src/training/trainer.py:109-168` | If `epochs == 0`, the training loop never runs, `best_state` remains `None`, and `model.load_state_dict(best_state)` raises `AttributeError`/`TypeError`. |
| **R3** | **High** | Verified | Logical / Crash Edge Case | `src/models/capsnet.py:96-109` | If `routing_iters <= 0`, `v_j` is never assigned inside the `for` loop, causing `UnboundLocalError` at `return v_j`. |
| **R4** | **Medium** | Verified | Tight Coupling | `src/models/capsnet.py:261` vs `src/data/features.py:132-141` | `GeoResAttnCapsNetPlus.forward` hardcodes `tokens[..., 5:6]` as the IDW attention weight. Any change to token feature ordering silently corrupts the skip connection. |
| **R5** | **Medium** | Verified | Spatial / Boundary Artifact | `src/postprocessing/volume.py:163-196` | `smooth_and_clean` applies `gaussian_filter` across the entire unmasked `prob_vol` *before* `apply_masks`, allowing probabilities near the topography or 850m support boundary to bleed across masked air/undrilled voxels. |
| **R6** | **Medium** | Verified | Scalability / Memory | `src/data/loader.py:228-238` | `TopographySurface` fits a dense `RBFInterpolator` over all collars ($O(H^3)$ time, $O(H^2)$ memory). For `FULL_PROVINCE` (thousands of holes), this becomes a major bottleneck. |
| **R7** | **Medium** | Verified | Performance Bottleneck | `src/data/features.py:95-130` | `build_knn_context` iterates over all $N$ query points in pure Python when `exclude_same_hole=True` or building `idw_probs`/`tab_feats`. Slow for `FULL_PROVINCE` grid queries ($129,600$ voxels). |
| **R8** | **Medium** | Verified | Logical Edge Case | `src/data/features.py:100-112` | When `exclude_same_hole=True`, `cKDTree.query` only fetches `k_fetch = 4*k`. In densely sampled deep holes, all `4*k` nearest neighbors may belong to the same hole, triggering fallback to `idxs_all[i][:k]` (which **re-introduces same-hole leakage**). |
| **R9** | **Low** | Verified | Configuration / Silent Fallback | `src/data/loader.py:165-166` | Unrecognized `study_mode` strings silently fall back to `FULL_PROVINCE` (no filter) instead of raising a `ValueError`. |
| **R10** | **Low** | Verified | Checkpoint Fragility | `main.py:245-263` | `--from-checkpoints` assumes `strat_model_v3.pt` and `lith_model_v3.pt` match current `d_model`, `n_heads`, `rff_dim`, `caps_dim`, and `num_classes` without storing hyperparameters inside the checkpoint dict. |
| **R11** | **Low** | Verified | Code Duplication | `main.py:319-392` vs `scripts/run_validation_crosscheck.py:181-209` | Grid creation, masking, k-NN grid query, 2-stage prediction, gating, smoothing, and upsampling are duplicated between `main.py` and the validation script. |
| **R12** | **Low** | Verified | Testing Gap | `tests/test_pipeline.py` | No tests for `train_model`, `run_cross_validation`, `plot_cross_sections`, `build_interactive_3d_*`, or `main.py` CLI flags. |

---

## 14. Prioritized Learning Roadmap

A prerequisite-ordered curriculum from beginner to advanced:

1. **Unit 1 — Configuration & Project Entry (`src/config.py`, `configs/*.yaml`)**: How YAML configs override Python defaults.
2. **Unit 2 — Borehole Ingestion & 3D Desurveying (`src/data/loader.py`)**: Tabular cleaning, trigonometry of drillhole orientation, and TPS-RBF surfaces.
3. **Unit 3 — Geological Labels, Domain Masks & Colormaps (`src/data/labels.py`)**: Rare-class collapsing, stratigraphic domain masks, and discrete plotting norms.
4. **Unit 4 — 4D Encoding, Anisotropic k-NN & GroupKFold (`src/data/features.py`)**: Spatial anisotropy, KD-trees, IDW weighting, and leakage-free splitting.
5. **Unit 5 — Hierarchical Domain Gating (`src/models/gating.py`)**: Probabilistic superposition enforcement.
6. **Unit 6 — GeoResAttnCapsNet+ & Hybrid Loss (`src/models/capsnet.py`)**: Random Fourier Features, Multi-Head Attention, Capsule dynamic routing, and Focal+Margin loss.
7. **Unit 7 — Training Loop, Early Stopping & Hole-Grouped CV (`src/training/trainer.py`, `cross_validation.py`)**: Class weighting, AdamW/CosineAnnealingLR, fine-tuning, and OOF evaluation.
8. **Unit 8 — 3D Volume Reconstruction & Post-Processing (`src/postprocessing/volume.py`)**: Grid construction, MC-Dropout, 3D Gaussian/connected-component cleanup, unconformity extraction, upsampling, and hard-data conditioning.
9. **Unit 9 — Visualization, Compliance & Blind-Hole Validation (`src/visualization/*.py`, `src/training/validation_suite.py`, `main.py`)**: End-to-end orchestration, Marching Cubes, and scientific cross-checking.

---

## 15. Practical Exercises

*(Solutions are intentionally omitted per training guidelines.)*

### Unit 1: Configuration & Overrides
- **Objective:** Understand recursive dictionary merging and config isolation.
- **Prerequisites:** Python dicts, YAML, `copy.deepcopy`.
- **Files & Lines:** `src/config.py:22-111`, `configs/default_config.yaml:1-82`.
- **Functions:** `_deep_merge`, `load_config`.
- **CS / Math Concepts:** Recursion, structural sharing vs. deep copying.
- **Tracing Exercise:** Trace `load_config("configs/fast_cpu_config.yaml", overrides={"training": {"lr": 1e-4}})` and list the final values of `training.batch_size`, `training.lr`, and `postprocessing.mc_dropout_passes`.
- **Debugging Exercise:** Remove `copy.deepcopy` on `src/config.py:98` mentally and explain why `tests/test_pipeline.py:56` would fail.
- **Coding Exercise:** Write a standalone validation function `validate_config(cfg)` that checks `d_model % n_heads == 0`, `routing_iters >= 1`, `epochs_strat >= 1`, and `core_quantile_low < core_quantile_high`.
- **Comprehension Questions:**
  1. Why does `_deep_merge` copy lists/scalars by replacement rather than appending lists?
  2. What happens if a YAML file omits the `colors` key (as in `configs/grouped_mt_sears_config.yaml`)?
  3. How do CLI flags in `main.py:80-109` take precedence over YAML values?

### Unit 2: Borehole Desurveying & Topography
- **Objective:** Convert 1D drillhole intervals into 3D points and fit a 2D ground surface.
- **Prerequisites:** 3D trigonometry, pandas `groupby`.
- **Files & Lines:** `src/data/loader.py:134-317`.
- **Functions:** `load_and_clean`, `build_collar_table`, `TopographySurface`, `desurvey_and_composite`, `add_depth_features`.
- **CS / Math Concepts:** Spherical-to-Cartesian projection, Thin-Plate Spline Radial Basis Functions.
- **Tracing Exercise:** Compute `(X, Y, Z)` for a 10m interval (`From=0`, `To=10`, `step_m=5.0`) at collar `(500000, 7450000, 400)` with `Dip=-60` and `Azimuth=90`.
- **Debugging Exercise:** Explain what happens in `desurvey_and_composite` (`loader.py:276-286`) if `From=0.0`, `To=2.0`, and `step_m=5.0`.
- **Coding Exercise:** Extend `validate_strat_alignment` to return a structured summary DataFrame of misalignment counts per rock type instead of only emitting a warning.
- **Comprehension Questions:**
  1. Why is `Depth_Below_Surf` clipped at `0.0` in `add_depth_features` (`loader.py:315`)?
  2. Why does `TopographySurface` use `smoothing=5.0` instead of `0.0`?
  3. What happens if `study_mode` is misspelled as `"MT_SEAR"`?

### Unit 3: Labels, Domain Masks & Colormaps
- **Objective:** Map geological names to integer class IDs and stratigraphic domain masks.
- **Prerequisites:** `LabelEncoder`, NumPy boolean indexing.
- **Files & Lines:** `src/data/labels.py:19-155`.
- **Functions:** `encode_labels`, `build_domain_masks`, `make_colormap`.
- **CS / Math Concepts:** One-to-many frequency thresholding, discrete color normalization (`BoundaryNorm`).
- **Tracing Exercise:** Given a rock type appearing in 40 `cover` composites and 10 `basement` composites with `threshold=0.05`, trace `cover_mask[c]` and `basement_mask[c]` in `build_domain_masks`.
- **Debugging Exercise:** Explain why `encode_labels` counts `nunique()` of `Hole_ID` (`labels.py:78`) rather than raw composite row count.
- **Coding Exercise:** Write a helper that checks whether `class_names` contains `"Other"` and logs which original rock types were collapsed into it.
- **Comprehension Questions:**
  1. Why is `threshold=0.05` used in `build_domain_masks` instead of `0.0`?
  2. How does `make_colormap` assign colors when `colors` in YAML is `None`?
  3. Why is `encode_labels` a potential cross-validation leakage vector if run before splitting?

### Unit 4: 4D Coordinate Encoding & Anisotropic k-NN
- **Objective:** Build spatial-contextual feature tensors for irregular 3D point clouds.
- **Prerequisites:** KD-trees, z-score standardization, GroupKFold.
- **Files & Lines:** `src/data/features.py:20-173`.
- **Functions:** `CoordinateEncoder`, `build_knn_context`, `make_hole_grouped_folds`.
- **CS / Math Concepts:** $O(N \log N)$ spatial indexing, anisotropic Euclidean metric, Inverse Distance Weighting (IDW), Shannon entropy.
- **Tracing Exercise:** Compute the exact shape and channel meanings of `tokens` and `tab_feats` when `N=100`, `k=32`, and `num_classes=12`.
- **Debugging Exercise:** Trace `features.py:99-112` when a query hole has 150 closely spaced composites and `k=32` (`k_fetch=128`). Identify the leakage bug (Risk R8).
- **Coding Exercise:** Vectorize the `w_idw` and `idw_probs` calculation in `build_knn_context` (`features.py:118-130`) using NumPy broadcasting without the `for i in range(n_q)` loop.
- **Comprehension Questions:**
  1. Why is `Depth_Below_Surf` transformed with `np.log1p` before standardization?
  2. Why does `aniso_z_scale=8.0` stretch Z rather than X and Y?
  3. Why must `make_hole_grouped_folds` group by `Hole_ID` instead of using `StratifiedKFold`?

### Unit 5: Hierarchical Domain Gating
- **Objective:** Couple Stage 1 unconformity probabilities with Stage 2 lithology probabilities.
- **Prerequisites:** Conditional probability, NumPy broadcasting.
- **Files & Lines:** `src/models/gating.py:14-42`.
- **Functions:** `apply_hierarchical_gate`.
- **CS / Math Concepts:** Multiplicative probabilistic masking, numerical stability flooring.
- **Tracing Exercise:** Compute `gated` for `lith_probs=[0.4, 0.6]`, `strat_probs=[0.9, 0.1]`, `cover_mask=[1, 0]`, `basement_mask=[0, 1]`.
- **Debugging Exercise:** Explain what would happen if `1e-4` floor (`gating.py:39`) were `0.0` and `lith_probs` had `0.0` on all allowed classes.
- **Coding Exercise:** Write a unit test verifying `apply_hierarchical_gate` preserves probability simplex invariants (`>= 0`, row sum `== 1.0`) for random inputs.
- **Comprehension Questions:**
  1. What happens to a rock type that has `cover_mask[c]=1.0` AND `basement_mask[c]=1.0`?
  2. Why is gating applied *after* Stage 2 inference rather than during Stage 2 softmax?
  3. How does Stage 4 (`main.py:452-458`) audit Rule 1 violations?

### Unit 6: `GeoResAttnCapsNetPlus` & `FocalMarginHybridLoss`
- **Objective:** Understand the neural architecture combining RFF, attention, and dynamic capsule routing.
- **Prerequisites:** PyTorch `nn.Module`, Multi-Head Attention, Capsule Networks.
- **Files & Lines:** `src/models/capsnet.py:28-279`.
- **Classes/Functions:** `squash`, `RandomFourierEncoding`, `PreNormResMLP`, `DigitCapsLayer`, `FocalMarginHybridLoss`, `GeoResAttnCapsNetPlus`.
- **CS / Math Concepts:** Bochner's theorem / Fourier features, scaled dot-product attention, routing-by-agreement, focal loss.
- **Tracing Exercise:** Trace tensor shapes from `(B, 4)` and `(B, 32, 18)` through `GeoResAttnCapsNetPlus.forward` (`capsnet.py:239-273`) to `(B, 12, 16)`.
- **Debugging Exercise:** Explain why `capsnet.py:261` (`tokens[..., 5:6]`) breaks silently if a new scalar feature is inserted at index 3 of `tokens` in `features.py`.
- **Coding Exercise:** Modify `DigitCapsLayer` in a scratch test to raise a `ValueError` if `routing_iters < 1`, and verify capsule output norms lie in `[0, 1)`.
- **Comprehension Questions:**
  1. Why is `B` in `RandomFourierEncoding` a `register_buffer` instead of an `nn.Parameter`?
  2. Why does `FocalMarginHybridLoss` multiply `v_len` by `6.0` before `F.cross_entropy`?
  3. What is the role of `pooled_kv` alongside `attn_out`?

### Unit 7: Training Loop & Cross-Validation
- **Objective:** Master class imbalance handling, optimization, and CV orchestration.
- **Prerequisites:** PyTorch `DataLoader`, AdamW, Macro-F1.
- **Files & Lines:** `src/training/trainer.py:32-252`, `src/training/cross_validation.py:22-125`.
- **Functions:** `compute_class_weights`, `train_model`, `finetune_on_all`, `run_cross_validation`.
- **CS / Math Concepts:** Sub-linear inverse class weighting, cosine annealing, early stopping, out-of-fold aggregation.
- **Tracing Exercise:** Trace `compute_class_weights` for 3 classes with counts `[1000, 100, 10]` and `power=0.35`.
- **Debugging Exercise:** Trace `cross_validation.py:78-83` and `trainer.py:135-169` to explain why `oof_strat` and `oof_lith_hier` suffer from early-stopping selection bias (Risk R1).
- **Coding Exercise:** Sketch how `run_cross_validation` could carve an inner validation fold from `tr_idx` using `GroupShuffleSplit` (matching `scripts/run_validation_crosscheck.py:137`) without touching `va_idx`.
- **Comprehension Questions:**
  1. Why does `compute_class_weights` use `power=0.35` and clamp to `[0.5, 4.0]` instead of full `1/count` weighting?
  2. Why does `finetune_on_all` use `lr * 0.2`?
  3. Why is `evaluate` called with `0.5*acc + 0.5*macro_f1` as the early-stopping criterion?

### Unit 8: 3D Volume Post-Processing & Hard-Data Conditioning
- **Objective:** Turn point-cloud network outputs into a smooth, topographically clipped, borehole-honoring 3D volume.
- **Prerequisites:** 3D NumPy indexing, Gaussian filtering, connected components.
- **Files & Lines:** `src/postprocessing/volume.py:28-371`.
- **Functions:** `build_3d_grid`, `compute_masks`, `predict_volume`, `smooth_and_clean`, `extract_unconformity_surface`, `upsample_volume`, `condition_boreholes`.
- **CS / Math Concepts:** MC-Dropout Bayesian approximation, 26-connectivity morphology, linear root finding, cubic B-spline interpolation.
- **Tracing Exercise:** Trace `extract_unconformity_surface` (`volume.py:242-256`) on a 5-voxel column with `gz = [-100, -50, 0, 50, 100]`, `topo=120`, and `col_p = [0.95, 0.80, 0.60, 0.30, 0.10]`.
- **Debugging Exercise:** Explain how `smooth_and_clean` (`volume.py:163-196`) allows air-voxel probabilities above `topo_2d` to influence shallow subsurface voxels (Risk R5).
- **Coding Exercise:** Write a function that computes the volume percentage of each rock type inside `hi_vol >= 0` and checks whether the sum equals 100%.
- **Comprehension Questions:**
  1. Why does `_enable_mc_dropout` (`volume.py:105-110`) set only `nn.Dropout` modules to `.train()` while keeping the rest of the model in `.eval()`?
  2. Why is `condition_boreholes` applied *after* `upsample_volume` rather than before?
  3. What happens in `extract_unconformity_surface` if a column has no voxel with `P(basement) >= 0.5`?

### Unit 9: Visualization, Validation Suite & Orchestration
- **Objective:** Understand 2D/3D rendering, 7-rule auditing, and strict blind-hole cross-checking.
- **Prerequisites:** Matplotlib, Plotly, Marching Cubes.
- **Files & Lines:** `main.py:112-508`, `src/visualization/*.py`, `src/training/validation_suite.py:1-467`.
- **Functions:** `main`, `plot_cross_sections`, `build_interactive_3d_layers`, `generate_compliance_report`, `evaluate_blind_3d_volume`.
- **CS / Math Concepts:** Isosurface extraction (Marching Cubes), quantile entropy calibration, stratigraphic column monotonicity.
- **Tracing Exercise:** Trace `build_interactive_3d_layers` (`interactive_3d.py:115-148`) and explain why a rock class present in `class_names` might not appear as a 3D mesh shell (`max_p < 0.18`).
- **Debugging Exercise:** Inspect `audit_stratigraphic_columns` (`validation_suite.py:267-277`) and verify why `seen_cover_below` followed by `pure_base` detects stratigraphic inversion (`hi_vol` is ordered bottom-to-top in `z`).
- **Coding Exercise:** Add a summary metric in a scratch script that computes the fraction of `hi_valid` voxels whose Shannon entropy exceeds `0.7`.
- **Comprehension Questions:**
  1. Why does `evaluate_blind_3d_volume` evaluate the *unconditioned* `hi_vol`?
  2. How are the top-10 infill drill targets selected in `compute_infill_targets` (`compliance.py:27-45`)?
  3. Why does `run_validation_crosscheck.py` fit `TopographySurface` only on `tr_collars`?

---

## 16. Unresolved Questions

**[Unknown]**
1. **Exact contents of `3d-modelling.pdf` and `docs/3D_MODELLING_STUDY_NOTES.md`:** Not re-read in this session; specific literature page/equation citations beyond `README.md` and code docstrings are unverified here.
2. **Latest runtime metrics in `outputs*/`:** Because this audit is strictly read-only and did not re-execute `main.py` or `scripts/run_validation_crosscheck.py`, exact numerical accuracy/F1 values stored in `outputs*/` CSV/JSON files were not verified against current code.
3. **Provenance of `data/Mastersheet_Paterson_geology_azimuth_filled_2.xlsx`:** Referenced as row-misaligned in `scripts/build_aligned_grouped_dataset.py:3-4`, but the Excel file contents were not directly inspected.
4. **Notebook parity:** Whether `ipynb/Paterson_3D_Geological_Modeling_GeoResAttnCapsNet_v3_RuleGuided.ipynb` diverges from `src/` is unverified.

---

## Single Best File and Function to Study First

- **Recommended File:** [`main.py`](file:///E:/vikram-sodhi-project/ore-body-mdoelling/main.py)
- **Recommended Function:** `main()` ([`main.py:112-508`](file:///E:/vikram-sodhi-project/ore-body-mdoelling/main.py#L112-L508))

**Why start here?**
1. **Complete Vertical Spine:** `main()` reads like a numbered table of contents for the entire system—Stage 0 (data, topography, compositing, labels, 4D encoding), Stage 1 (hole-grouped CV), Stage 2 (final training & fine-tuning), Stage 3 (3D grid, MC-Dropout, gating, smoothing, upsampling, borehole conditioning), and Stage 4 (cross-sections, interactive 3D, compliance audit).
2. **Explicit Shape & Contract Visibility:** Almost every major tensor (`coords_4d`, `full_tok_s`, `full_tok_l`, `prob_vol`, `hi_vol`, `unconf_z`) is constructed and passed between modules inside `main()`, letting a learner grasp the data shapes and geological rules *before* diving into PyTorch or SciPy internals.
3. **Zero Hidden Magic:** All CLI flags (`--skip-cv`, `--from-checkpoints`, `--study-mode`) and output artifacts are visible in one linear flow, making it trivial to pick any single stage to inspect next.
