# Paterson Province & Fimiston 3D Geological and Orebody Modeling

## Geo-ResAttnCapsNet+ v3 & GeoGradeResAttnNet — Rule-Guided Hierarchical 3D Modeling

A modular Python framework for **3D lithological, stratigraphic, alteration, and gold-grade orebody modeling** across:
1. **Paterson Province (Western Australia)** — 3D lithology & Cover/Basement stratigraphy (`main.py`)
2. **Fimiston Gold Deposit (Kalgoorlie)** — 3D lithology, continuous gold grade (`Au_mean_ppm`), horizontal/vertical sections, grade–tonnage curves, alteration zoning, and CAD-ready 3D orebody meshes (`scripts/run_fimiston_pipeline.py`)

Both workflows enforce 7 geological modeling rules inspired by Wellmann & Caumon (2018) (*3-D Structural Geological Models: Concepts, Methods, and Uncertainties*).

---

## Key Features & Architecture

The pipeline uses a **two-stage hierarchical deep learning + geostatistical post-processing** architecture (`GeoResAttnCapsNetPlus`):

1. **Stage 1 — Cover / Basement Unconformity:** A depth-aware `GeoResAttnCapsNetPlus` (Random Fourier Features + PreNorm Residual MLPs + Multi-Head Attention + Capsule Dynamic Routing) classifies intervals into **Cover** (`0`) vs. **Basement** (`1`) and extracts a continuous sub-voxel 3D unconformity surface $Z_{\text{unconf}}(x, y)$.
2. **Stage 2 — Multi-Class Lithology with Hierarchical Domain Gating:** A multi-class lithology `GeoResAttnCapsNetPlus` trained with `FocalMarginHybridLoss` whose predicted probabilities are gated by Stage 1 (`apply_hierarchical_gate`) to enforce stratigraphic superposition.
3. **Stage 3 — 3D Volume Reconstruction & Post-Processing:** Anisotropic 3D `cKDTree` k-NN context (`aniso_z_scale = 8.0`), MC-Dropout epistemic uncertainty (normalized Shannon entropy), 3D Gaussian smoothing, 26-connected component outlier cleanup, Thin-Plate Spline RBF topography clipping, lateral data-support masking, $2\times$ cubic-spline upsampling, and exact hard-data borehole voxel locking.
4. **Stage 4 — Visualization, Infill Targeting & Auditing:** Generates 2D validated cross-sections, 3D fence diagrams, interactive Plotly Marching-Cubes HTML viewers, top-10 entropy-based infill drill targets, and a quantitative 7-rule compliance report.

### Model Inputs & Outputs at a Glance

- **Inputs (`GeoResAttnCapsNetPlus` & `GeoGradeResAttnNet`):**
  - `coords` `(B, 4)`: Normalized 4D query coordinates `[x_norm, y_norm, z_norm, depth_below_surf_norm]` (`CoordinateEncoder` in `src/data/features.py`).
  - `tokens` `(B, k, token_dim)`: Anisotropic 3D $k$-NN borehole context (`k = 32` neighbors) containing relative vectors `(dx, dy, dz)`, horizontal distance `d_xy`, anisotropic distance `d_aniso`, normalized IDW weight `w_idw_norm`, and neighbor one-hot stratigraphy/lithology (`token_dim = 8` for Stage 1 Cover/Basement; `6 + C` for Stage 2A Lithology; `6 + C + 2` including neighbor `log10(Au + 0.005)` and ore indicator `Au >= 0.5 g/t` plus scalar `idw_log` for Stage 2B Gold Grade).
- **Outputs:**
  - `Stratigraphy & Lithology`: Capsule vectors `(B, C, 16)` $\rightarrow$ calibrated probabilities `(B, C)`, hierarchical gating across the unconformity, normalized Shannon entropy, and conditioned 3D voxel blocks (`voxel_model_3d_v3.npz`).
  - `Gold Grade (Fimiston)`: Continuous `au_grade_vol` (`Au_mean_ppm` g/t), MC-Dropout `au_std_vol`, `ore_prob_vol` $P(\text{Au} \ge 0.5\text{ g/t})$, horizontal & vertical grade–tonnage section tables, and closed 3D `.obj` / `.stl` / `.ply` orebody wireframes (`marching_cubes` on the 2× upsampled volume).

### 7 Geological Rules Enforced

| Rule | Description | Implementation |
|---|---|---|
| **1** | Stratigraphic Superposition & Unconformities | Two-stage hierarchical domain gating (`src/models/gating.py`) |
| **2** | 3D Topology & Spatial Coherence | 3D Gaussian smoothing + 26-connected component cleanup (`src/postprocessing/volume.py`) |
| **3** | Spatial Anisotropy (Layered Continuity) | Anisotropic 3D k-NN (`aniso_z_scale=8.0`) + 4D `log1p(depth)` features (`src/data/features.py`) |
| **4** | Topographic Boundary (No Rock in Air) | Thin-Plate Spline RBF ground surface clipping (`TopographySurface` in `src/data/loader.py`) |
| **5** | Data-Support Envelope (No Extrapolation Blowouts) | Horizontal collar-distance mask (`max_support_dist_m`) + 95th-percentile depth floor |
| **6** | Hard-Data Conditioning & Validation | Hole-grouped CV (`GroupKFold`) + exact borehole voxel locking (`condition_boreholes`) |
| **7** | Uncertainty & Structural Scope | MC-Dropout Shannon entropy volume + local-maxima infill drilling targets (`src/visualization/compliance.py`) |

---

## Repository Structure

```text
ore-body-mdoelling/
├── main.py                                  # Paterson Province pipeline entry point (Stages 0–4)
├── requirements.txt                         # Python dependencies
├── README.md                                # Project overview, structure & usage guide
├── configs/                                 # YAML modeling profiles (Paterson & Fimiston v1/v2)
│   ├── default_config.yaml                  # Canonical MT_SEARS config (grid [64,64,40])
│   ├── fast_cpu_config.yaml                 # Fast CPU MT_SEARS profile (grid [48,48,32])
│   ├── fimiston_config.yaml                 # Fimiston v1 7-class + 0.5 ppm profile
│   ├── fimiston_modelling_config.yaml       # Fimiston v2 8-class host + veins + 2.0 ppm profile
│   ├── full_province_cpu_config.yaml        # CPU-scaled FULL_PROVINCE profile (3 folds)
│   ├── grouped_mt_sears_config.yaml         # MT_SEARS using aligned 20-class grouped ROCK_TYPE
│   └── grouped_full_province_config.yaml    # FULL_PROVINCE using aligned 20-class grouped ROCK_TYPE
├── data/                                    # Source borehole Excel mastersheets & collar tables
│   ├── Fimiston_mastersheet_for_modelling.xlsx
│   ├── Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx
│   ├── Mastersheet_Paterson_geology_azimuth_filled.xlsx
│   ├── Mastersheet_Paterson_geology_azimuth_filled_2.xlsx
│   ├── Mastersheet_Paterson_geology_grouped_aligned.xlsx
│   └── hole_level_table.csv
├── src/                                     # Core Python/PyTorch modeling library
│   ├── config.py                            # YAML config loader with deep-merged defaults
│   ├── data/                                # Loaders, desurveying, labels, 4D coords & k-NN tokens
│   ├── models/                              # GeoResAttnCapsNetPlus, Gating, GeoGradeResAttnNet, GeoHighGradeNet
│   ├── training/                            # Trainer, hole-grouped/segment CV, blind validation suite
│   ├── postprocessing/                      # Grid, masks, MC-Dropout, smoothing, upsampling, conditioning
│   └── visualization/                       # Cross-sections, interactive 3D HTML & 7-rule compliance
├── scripts/                                 # Fimiston pipeline, 2ppm classifier, SHAP, validation, tonnage & CAD scripts
├── tests/                                   # Automated pytest unit test suite (12 tests)
├── ipynb/                                   # Reference & exploratory Jupyter notebooks
├── docs/                                    # Study notes & blind-hole validation reports (MD/HTML/PDF)
├── reports/                                 # Project technical reports, codebase audits & report diagrams
│   ├── PROJECT_TECHNICAL_REPORT.{md,docx,pdf}
│   ├── COMPLETE_ORE_BODY_MODELLING_TECHNICAL_REPORT.md
│   ├── CODEBASE_INTELLIGENCE.md
│   ├── CODEBASE_FILE_REFERENCE.md
│   ├── SCIENTIFIC_AUDIT_AND_OPEN_QUESTIONS.md
│   ├── 3d-modelling.pdf
│   └── technical_report_diagrams/
├── outputs/                                 # Unified Paterson & Fimiston v1 model outputs
│   ├── paterson/
│   │   ├── mt_sears/                        # Raw Mt Sears 3D model & sections_tonnage/
│   │   ├── grouped_mt_sears/                # Grouped 20-class Mt Sears 3D model
│   │   ├── full_province/                   # Full Paterson Province regional 3D model
│   │   └── validation/                      # Strict 20% blind-hole holdout benchmarks
│   └── fimiston_v1/
│       ├── model/                           # Fimiston v1 7-class + 0.5 ppm model, sections & CAD geometry
│       ├── highgrade_2ppm/                  # Dedicated 2.0 ppm GeoHighGradeNet benchmark & exclusive associations
│       ├── shap/                            # Exact Coalition Shapley (GeoHighGradeNet + v1 GradeNet) & 18-feat KernelSHAP
│       └── validation/                      # 4-fold stratified blind-hole lithology & 0.5 ppm grade benchmarks
└── work_fimiston_modelling/                 # Production Fimiston v2 workspace (8 pure hosts + veins + 2.0 ppm)
    ├── README.md                            # Fimiston v2 workspace guide
    ├── run_pipeline.ps1                     # End-to-end PowerShell pipeline runner
    ├── reports/                             # Final modelling, research methodology & mineralization classification reports
    │   ├── FINAL_FIMISTON_MODELLING_REPORT.{md,docx}
    │   ├── RESEARCH_METHODOLOGY_REPORT.{md,docx}
    │   ├── MINERALIZATION_CLASSIFICATION_REPORT.{md,docx}
    │   └── figures/                         # Multi-model benchmark & SHAP synthesis charts
    ├── outputs/                             # v2 CV metrics, compliance audit, sections_tonnage/ & orebody_geometry/
    └── shap/                                # v2 512-coalition Exact Shapley, 24-feat KernelSHAP & Uncertainty SHAP
```

---

## Quick Start

### 1. Environment Setup

```bash
# Create / activate virtual environment
python -m venv env
.\env\Scripts\activate          # Windows
# source env/bin/activate       # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Modeling Pipeline

```bash
# Default Mt Sears study area
python main.py

# Fast CPU configuration
python main.py --config configs/fast_cpu_config.yaml

# Full Paterson Province (CPU-scaled)
python main.py --config configs/full_province_cpu_config.yaml --study-mode FULL_PROVINCE --output-dir outputs_full_province

# Grouped 20-class Mt Sears run
python main.py --config configs/grouped_mt_sears_config.yaml --output-dir outputs_grouped_mt_sears

# Skip cross-validation for faster iteration, or reuse saved checkpoints
python main.py --skip-cv
python main.py --skip-cv --from-checkpoints
```

### 3. Run the Fimiston 3D Gold Orebody & Grade–Tonnage Pipeline

Trains fresh Cover/Basement, 7-class Lithology, and 3D Gold Grade (`Au_mean_ppm`) models on the Fimiston dataset (`42` holes, `3,852` 2.0 m composites including cumulative desurveying of downhole surveys and wedge hole `GGGD053B`), then generates horizontal/vertical sections, grade–tonnage curves, 3D `.obj`/`.stl`/`.ply` orebody solids, and interactive 3D HTML viewers into `outputs_fimiston/`:

```bash
# 1. Train fresh 3D Lithology + Gold Grade models & save 3D voxel block (outputs_fimiston/)
python scripts/run_fimiston_pipeline.py

# Or regenerate 3D volumes/visuals from saved checkpoints:
python scripts/run_fimiston_pipeline.py --from-checkpoints

# 2. Generate Horizontal (Z-bench) & Vertical (E-W, N-S) sections + Grade-Tonnage tables & 3D explorer
python scripts/generate_fimiston_sections_tonnage.py

# 3. Extract 3D CAD meshes (.obj/.stl/.ply), Shear/Vein & Alteration Zone associations + 3D Geometry viewer
python scripts/export_3d_orebody_geometry.py
```

**Fimiston 3D Model Summary (`outputs_fimiston/`):**
- **7-Rule Compliance:** `96.89%` Cover/Basement CV Acc (`0.09%` cover-in-basement leakage), `96.1%` borehole honor rate across `3,852` composites, `98,296` data-supported subsurface voxels.
- **Grade–Tonnage (`outputs_fimiston/sections_tonnage/grade_tonnage_curve.csv`):** `8,909.68 Mt @ 0.1636 g/t Au` total modeled (`>= 0.0 g/t`), `473.06 Mt @ 0.7313 g/t Au` (`11,122.6 koz`) at `>= 0.5 g/t`, `39.82 Mt @ 1.5581 g/t Au` (`1,994.9 koz`) at `>= 1.0 g/t`, and `10.45 Mt @ 2.3049 g/t Au` (`774.4 koz`) at `>= 2.0 g/t`.
- **Interactive 3D Viewers:**
  - `outputs_fimiston/sections_tonnage/interactive_3d_ore_grade_tonnage.html` (cut-off shells, host rocks, interactive H/E–W/N–S grade slices)
  - `outputs_fimiston/orebody_geometry/interactive_3d_orebody_geometry.html` (7 interactive views: `Au_mean_ppm` orebody shells, high-contrast host lithologies, `Shear / Vein Zone` + Au assays, 5 `Alteration` zones + Au assays, and all `42` drillholes)

### 4. Run Blind-Hole Validation & Baselines (Paterson)

Evaluates an **unconditioned** 3D model trained on 80% of boreholes against a strictly hidden 20% blind-hole holdout set, benchmarking against 3D Anisotropic IDW, Random Forest, and HistGradientBoosting:

```bash
python scripts/run_validation_crosscheck.py --config configs/grouped_mt_sears_config.yaml --output-dir outputs_validation
```

**Verified Mt Sears Blind-Hole Summary (`outputs_validation/validation_summary.json`):**
- **Split:** 198 modeling holes (3,130 composites) vs. 50 strictly blind holes (888 composites)
- **Stage 1 (Cover/Basement) Blind Accuracy:** `90.99%`
- **Unconditioned 3D Voxel Accuracy / Macro-F1 / Kappa:** `70.95%` / `0.5267` / `0.5297`
- **Unconformity Elevation Residual (46 contact wells):** `MAE = 4.84 m`, `RMSE = 7.01 m`, `97.83%` within `±15 m`
- **Stratigraphic Inversion Audit:** `0.73%` of valid columns (`42 / 5,790`)

### 5. Run Unit Tests

```bash
pytest tests/ -v
```

*(Runs all 10 unit tests across `tests/test_pipeline.py` and `tests/test_fimiston.py`.)*

---

## Key Outputs

| File | Description |
|---|---|
| `voxel_model_3d_v3.npz` | Compressed 3D voxel model, smoothed probabilities, entropy, topography & unconformity surface (plus `au_grade_vol` & 2× `hi_*` grids in Fimiston) |
| `strat_model_v3.pt`, `lith_model_v3.pt`, `au_grade_model_v3.pt` | Trained Stage 1 Cover/Basement, Stage 2A Lithology & Stage 2B Gold Grade PyTorch checkpoints |
| `v3_hierarchical_cv_results.csv`, `au_grade_cv_metrics.csv` | Per-fold hole-grouped cross-validation metrics |
| `classification_report_v3.txt` | Per-class CV precision, recall, and F1 report |
| `v3_7rule_compliance_report.csv` | Quantitative 7-rule geological compliance audit |
| `infill_drill_targets_v3.csv` | Top-10 recommended infill drilling coordinates ranked by Shannon entropy |
| `01_v3_validated_cross_sections_and_uncertainty.png` | 4-panel E–W, N–S, Plan & Uncertainty/Infill figure |
| `02_v3_unconformity_and_solid_fence.png` | 3D unconformity surface & solid fence diagram |
| `interactive_3d_smooth_layers_v3.html` | Interactive Plotly 3D Marching-Cubes stratigraphic layer viewer |
| `interactive_3d_fence_and_unconformity_v3.html` | Interactive Plotly 3D fence diagram, unconformity & borehole viewer |
| `sections_tonnage/` | Horizontal (`Z`) & vertical (`E–W`, `N–S`) section CSVs/PNGs, `grade_tonnage_curve.csv`, and `interactive_3d_ore_grade_tonnage.html` |
| `orebody_geometry/` | Exported `.obj` / `.stl` / `.ply` 3D orebody meshes (`0.3/0.5/1.0/2.0 g/t` & per host rock), lithology/alteration Au association CSVs, 42-hole collar map & `interactive_3d_orebody_geometry.html` |

---

## Documentation & References

- [`CODEBASE_INTELLIGENCE.md`](CODEBASE_INTELLIGENCE.md) — Detailed architecture, configuration reference, execution trace, risk register, and learning roadmap.
- [`docs/3D_MODELLING_STUDY_NOTES.md`](docs/3D_MODELLING_STUDY_NOTES.md) / [`docs/3D_Modelling_Comprehensive_Study_Notes.pdf`](docs/3D_Modelling_Comprehensive_Study_Notes.pdf) — Technical notes on Wellmann & Caumon (2018) and system design.
- [`docs/3D_Model_Validation_CrossCheck_Report.md`](docs/3D_Model_Validation_CrossCheck_Report.md) / [`docs/3D_Model_Validation_CrossCheck_Report.pdf`](docs/3D_Model_Validation_CrossCheck_Report.pdf) — Blind-hole validation cross-check report.
- **References:**
  - He et al. (*Measurement*, 2025) — Geo-ResAttnCapsNet+ for geological classification
  - Wellmann & Caumon (*Advances in Geophysics*, 2018) — *3-D Structural Geological Models: Concepts, Methods, and Uncertainties*
