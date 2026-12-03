# Paterson Province 3D Geological Modeling

## Geo-ResAttnCapsNet+ v3 — Rule-Guided Hierarchical 3D Model

A modular Python framework for high-resolution **3D lithological and stratigraphic modeling** of the Paterson Province (Western Australia), implementing 7 core geological modeling rules inspired by Wellmann & Caumon (2018) (*3-D Structural Geological Models: Concepts, Methods, and Uncertainties*).

---

## Key Features & Architecture

The pipeline uses a **two-stage hierarchical deep learning + geostatistical post-processing** architecture (`GeoResAttnCapsNetPlus`):

1. **Stage 1 — Cover / Basement Unconformity:** A depth-aware `GeoResAttnCapsNetPlus` (Random Fourier Features + PreNorm Residual MLPs + Multi-Head Attention + Capsule Dynamic Routing) classifies intervals into **Cover** (`0`) vs. **Basement** (`1`) and extracts a continuous sub-voxel 3D unconformity surface $Z_{\text{unconf}}(x, y)$.
2. **Stage 2 — Multi-Class Lithology with Hierarchical Domain Gating:** A multi-class lithology `GeoResAttnCapsNetPlus` trained with `FocalMarginHybridLoss` whose predicted probabilities are gated by Stage 1 (`apply_hierarchical_gate`) to enforce stratigraphic superposition.
3. **Stage 3 — 3D Volume Reconstruction & Post-Processing:** Anisotropic 3D `cKDTree` k-NN context (`aniso_z_scale = 8.0`), MC-Dropout epistemic uncertainty (normalized Shannon entropy), 3D Gaussian smoothing, 26-connected component outlier cleanup, Thin-Plate Spline RBF topography clipping, lateral data-support masking, $2\times$ cubic-spline upsampling, and exact hard-data borehole voxel locking.
4. **Stage 4 — Visualization, Infill Targeting & Auditing:** Generates 2D validated cross-sections, 3D fence diagrams, interactive Plotly Marching-Cubes HTML viewers, top-10 entropy-based infill drill targets, and a quantitative 7-rule compliance report.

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
├── main.py                                  # Primary end-to-end pipeline entry point (Stages 0–4)
├── requirements.txt                         # Python dependencies
├── CODEBASE_INTELLIGENCE.md                 # Comprehensive architecture, trace & learning report
├── configs/
│   ├── default_config.yaml                  # Canonical MT_SEARS config (grid [64,64,40], 24-class palette)
│   ├── fast_cpu_config.yaml                 # Fast CPU MT_SEARS profile (grid [48,48,32])
│   ├── full_province_cpu_config.yaml        # CPU-scaled FULL_PROVINCE profile (3 folds, 6000m support)
│   ├── grouped_mt_sears_config.yaml         # MT_SEARS using aligned 20-class grouped ROCK_TYPE
│   └── grouped_full_province_config.yaml    # FULL_PROVINCE using aligned 20-class grouped ROCK_TYPE
├── data/
│   ├── Mastersheet_Paterson_geology_azimuth_filled.xlsx
│   ├── Mastersheet_Paterson_geology_azimuth_filled_2.xlsx
│   ├── Mastersheet_Paterson_geology_grouped_aligned.xlsx
│   └── hole_level_table.csv
├── src/
│   ├── config.py                            # YAML config loader with deep-merged defaults
│   ├── data/
│   │   ├── loader.py                        # Cleaning, strat-alignment check, TPS-RBF topo, 5m desurveying
│   │   ├── labels.py                        # Rare-class collapsing ("Other"), domain masks, colormaps
│   │   └── features.py                      # 4D CoordinateEncoder, anisotropic cKDTree k-NN, GroupKFold
│   ├── models/
│   │   ├── capsnet.py                       # GeoResAttnCapsNetPlus, DigitCapsLayer, FocalMarginHybridLoss
│   │   └── gating.py                        # Hierarchical Cover/Basement probability gating
│   ├── training/
│   │   ├── trainer.py                       # GeoDataset, class weights, AdamW training & fine-tuning
│   │   ├── cross_validation.py              # Hole-grouped hierarchical cross-validation
│   │   └── validation_suite.py              # Blind-hole holdout, classical baselines, calibration, strat audit
│   ├── postprocessing/
│   │   └── volume.py                        # Grid, masks, MC-Dropout, smoothing, upsampling, conditioning
│   └── visualization/
│       ├── cross_sections.py                # 4-panel E–W, N–S, Plan & Uncertainty PNG figure
│       ├── interactive_3d.py                # Plotly 3D Marching-Cubes & fence HTML + Matplotlib 3D fence
│       └── compliance.py                    # 7-rule compliance CSV & infill drill target ranking
├── scripts/
│   ├── build_aligned_grouped_dataset.py     # Generates Mastersheet_Paterson_geology_grouped_aligned.xlsx
│   ├── run_validation_crosscheck.py         # Runs strict 20% blind-hole cross-check & baseline benchmarks
│   ├── export_study_notes_pdf.py            # Exports study notes Markdown -> HTML -> PDF
│   └── export_validation_report_pdf.py      # Exports validation report Markdown -> HTML -> PDF
├── tests/
│   └── test_pipeline.py                     # Pytest unit tests on synthetic 12-hole borehole data
├── docs/                                    # Study notes & blind-hole validation reports (MD/HTML/PDF)
├── ipynb/                                   # Reference & exploratory Jupyter notebooks
└── outputs*/                                # Generated models, figures, HTML viewers & CSV audits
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

### 3. Run Blind-Hole Validation & Baselines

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

### 4. Run Unit Tests

```bash
pytest tests/test_pipeline.py -v
```

---

## Key Outputs

| File | Description |
|---|---|
| `voxel_model_3d_v3.npz` | Compressed 3D voxel model, smoothed probabilities, entropy, topography & unconformity surface |
| `strat_model_v3.pt`, `lith_model_v3.pt` | Trained Stage 1 & Stage 2 PyTorch model checkpoints |
| `v3_hierarchical_cv_results.csv` | Per-fold hole-grouped cross-validation metrics |
| `classification_report_v3.txt` | Per-class CV precision, recall, and F1 report |
| `v3_7rule_compliance_report.csv` | Quantitative 7-rule geological compliance audit |
| `infill_drill_targets_v3.csv` | Top-10 recommended infill drilling coordinates ranked by Shannon entropy |
| `01_v3_validated_cross_sections_and_uncertainty.png` | 4-panel E–W, N–S, Plan & Uncertainty/Infill figure |
| `02_v3_unconformity_and_solid_fence.png` | 3D unconformity surface & solid fence diagram |
| `interactive_3d_smooth_layers_v3.html` | Interactive Plotly 3D Marching-Cubes stratigraphic layer viewer |
| `interactive_3d_fence_and_unconformity_v3.html` | Interactive Plotly 3D fence diagram, unconformity & borehole viewer |

---

## Documentation & References

- [`CODEBASE_INTELLIGENCE.md`](CODEBASE_INTELLIGENCE.md) — Detailed architecture, configuration reference, execution trace, risk register, and learning roadmap.
- [`docs/3D_MODELLING_STUDY_NOTES.md`](docs/3D_MODELLING_STUDY_NOTES.md) / [`docs/3D_Modelling_Comprehensive_Study_Notes.pdf`](docs/3D_Modelling_Comprehensive_Study_Notes.pdf) — Technical notes on Wellmann & Caumon (2018) and system design.
- [`docs/3D_Model_Validation_CrossCheck_Report.md`](docs/3D_Model_Validation_CrossCheck_Report.md) / [`docs/3D_Model_Validation_CrossCheck_Report.pdf`](docs/3D_Model_Validation_CrossCheck_Report.pdf) — Blind-hole validation cross-check report.
- **References:**
  - He et al. (*Measurement*, 2025) — Geo-ResAttnCapsNet+ for geological classification
  - Wellmann & Caumon (*Advances in Geophysics*, 2018) — *3-D Structural Geological Models: Concepts, Methods, and Uncertainties*
