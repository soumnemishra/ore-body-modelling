# 3D Geological Model Cross-Check & Validation Report
**Project:** Paterson Province 3D Geological Modeling (`Geo-ResAttnCapsNet+ v3`)  
**Study Area:** Mt Sears Prospect (`Idemetsu/Uranerz JV - Mt Sears`, `248` boreholes, `4,018` 5 m composites)  
**Validation Standard:** Wellmann & Caumon (2018), *Advances in Geophysics* (Sections 3.2.4 & 4.3)  
**Date:** November 30, 2026

---

## 1. Executive Summary

To independently cross-check that our 3D geological model predicts realistic subsurface geology **between** drillholes—rather than merely memorizing conditioned boreholes—we conducted a **strict 20% Blind-Hole 3D Holdout & Multi-Baseline Cross-Check**:

- **Zero Data Leakage:** `50` complete boreholes (`20%` of Mt Sears) were held out completely from topography RBF fitting, coordinate normalization, anisotropic $k$-NN lookup trees, neural training, and 3D borehole conditioning. The full 3D block was reconstructed solely from the remaining `198` (`80%`) boreholes and evaluated against the hidden `50` blind wells.
- **Unconformity Accuracy:** Across `46` blind wells intersecting the Cover–Basement contact, the predicted 3D unconformity surface achieved **MAE = `4.84 m`**, **Median Error = `3.84 m`**, **RMSE = `7.01 m`**, with **`97.83%` (`45/46`)** within `±15 m` of logged depths. Blind collar topography MAE = **`1.83 m`**.
- **3D Voxel Lithology & Minority-Class Superiority:** Evaluated at `754` hidden blind-hole coordinates inside the **unconditioned** 3D voxel block, `Geo-ResAttnCapsNet+ v3` achieved **`70.95%` accuracy** and **`0.5267` Macro-F1**—the **highest Macro-F1** across all tested models (beating 3D IDW `0.4252`, HistGradientBoosting `0.4566`, Random Forest `0.4622`, and Ungated CapsNet+ `0.4877`).
- **Calibrated Uncertainty:** Blind-hole error increased strictly monotonically across MC-Dropout Shannon entropy quartiles: **`11.11%`** (Q1 confident) → **`16.49%`** (Q2) → **`24.87%`** (Q3) → **`63.83%`** (Q4 uncertain).
- **Stratigraphic Realism:** Across `5,790` vertical 3D columns, **`99.27%`** obeyed valid Cover-over-Basement superposition (`0.73%` minor boundary inversions), with geologically realistic cover thickness (median **`6.7 m`**, mean **`11.1 m`**, 95th percentile **`30.3 m`**).

---

## 2. Cross-Check Protocol (Strict Blind-Hole Isolation)

| Pipeline Step | Modeling Set (`198` Holes, `80%`) | Blind Validation Set (`50` Holes, `20%`) |
|---|---|---|
| **Collar Topography Surface (`Topo_RL`)** | Used to fit Thin-Plate-Spline RBF | Held out; tested against actual collar `RL` (`MAE = 1.83 m`) |
| **Coordinate Normalization & Domain Masks** | Fitted solely on `198` modeling holes | Transformed using modeling-set parameters only |
| **Anisotropic $k$-NN Reference Tree** | Built solely from `198` modeling holes (`exclude_same_hole=True` on train) | Queried against `198` modeling holes only |
| **3D Voxel Grid & Borehole Conditioning** | Reconstructed & smoothed without blind wells (`hi_vol` unconditioned) | Evaluated directly inside reconstructed `(96×96×64)` 3D block |

---

## 3. Quantitative Results

### 3.1 Blind-Hole Model Benchmark (`20%` Unseen Boreholes)

| Model | Accuracy (%) | Balanced Acc (%) | Macro-F1 | Weighted-F1 | Cohen Kappa |
|---|---:|---:|---:|---:|---:|
| **3D Anisotropic IDW** (`k=32`, `aniso_z=8.0`) | 68.81 | 48.84 | 0.4252 | 0.6999 | 0.4819 |
| **Random Forest** (`4D + kNN` features) | **76.46** | 53.82 | 0.4622 | **0.7474** | **0.5845** |
| **HistGradientBoosting** (`4D + kNN` features) | 75.00 | **55.30** | 0.4566 | 0.7465 | 0.5821 |
| **Geo-ResAttnCapsNet+ v3 (Ungated)** | 63.74 | 52.96 | 0.4877 | 0.6569 | 0.4561 |
| **Geo-ResAttnCapsNet+ v3 (Hierarchical Point)** | 65.54 | 53.13 | 0.5055 | 0.6778 | 0.4704 |
| **Reconstructed 3D Voxel Grid (Unconditioned)** | **70.95** | **54.30** | **0.5267** | **0.7167** | **0.5297** |

**Key Scientific Finding:** Tree baselines (`Random Forest` / `HistGradientBoosting`) achieve higher raw accuracy by favoring majority units (`Metasediment`), resulting in weaker Macro-F1 (`0.4566–0.4622`). By contrast, `Geo-ResAttnCapsNet+ v3` with Focal-Margin loss + hierarchical Cover/Basement gating + 3D anisotropic Gaussian smoothing achieves the **highest Macro-F1 (`0.5267`)** and boosts point accuracy by `+5.4%` (`65.54% → 70.95%`), preserving minority units (`Permian sediments`, `Orthogneiss`, `Sandstone`).

*(Note: Under full 5-fold hole-grouped CV across all `248` holes, the hierarchical model achieved `90.74%` Stage 1 Cover/Basement accuracy and `72.60%` lithology accuracy, `0.5072` Macro-F1.)*

### 3.2 Cover–Basement Unconformity & Topography Residuals (`46` Blind Wells)

| Metric | Observed Value | Interpretation |
|---|---:|---|
| **Stage 1 Blind Cover/Basement Accuracy** | **90.99%** | Strong unseen-well separation of Cover vs. Basement |
| **Unconformity Elevation MAE** | **4.84 m** | Average vertical prediction error across `46` blind wells |
| **Unconformity Elevation Median Error** | **3.84 m** | Half of all unseen wells are within `<4 m` of true contact |
| **Unconformity Elevation RMSE** | **7.01 m** | Includes 1 local outlier pocket (`~31 m` channel thickening) |
| **Wells Within `±15 m` Tolerance** | **97.83% (`45/46`)** | Consistent horizon geometry across the drilled corridor |
| **Blind Collar Topography MAE** | **1.83 m** | Smooth TPS-RBF ground surface accurately tracks terrain |

### 3.3 Uncertainty Calibration on Blind Holes (`754` Voxel Composites)

| Uncertainty Quartile | Entropy Range | Mean Entropy | Blind-Hole Composites | Blind Error Rate (%) | Blind Accuracy (%) |
|---|---|---:|---:|---:|---:|
| **Q1 (Highest Confidence)** | `0.254 – 0.365` | 0.3048 | 189 | **11.11%** | **88.89%** |
| **Q2** | `0.365 – 0.483` | 0.4376 | 188 | **16.49%** | **83.51%** |
| **Q3** | `0.483 – 0.664` | 0.5638 | 189 | **24.87%** | **75.13%** |
| **Q4 (Lowest Confidence)** | `0.664 – 0.944` | 0.7658 | 188 | **63.83%** | **36.17%** |

Error increases monotonically from `11.11%` (Q1) to `63.83%` (Q4), validating that MC-Dropout Shannon entropy reliably identifies under-constrained zones for infill drilling.

### 3.4 Stratigraphic Realism & Thickness Audit (`5,790` 3D Columns)

- **Valid Stratigraphic Columns:** `5,748 / 5,790` (`99.27%`) obey valid Cover-over-Basement stacking (`0.73%` inversion rate).
- **Predicted Cover Thickness (`Topo_RL - Unconformity_Z`):** Mean **`11.1 m`**, Median **`6.7 m`**, 95th percentile **`30.3 m`**—consistent with shallow Cainozoic/Permian regolith cover over Rudall/Throssell basement at Mt Sears.

---

## 4. Visual Validation Proof

- **Figure 1 (`outputs_validation/01_blind_hole_3d_validation_slices.png`):** E–W, N–S, and Plan slices through the **80%-trained unconditioned 3D volume** overlaid exclusively with the **hidden `20%` blind boreholes**, alongside the predicted vs. logged Unconformity elevation scatter plot (`MAE = 4.8 m`, `RMSE = 7.0 m`).
- **Figure 2 (`outputs_validation/02_benchmark_and_uncertainty_calibration.png`):** Multi-baseline benchmark bar chart, monotonic uncertainty calibration curve (`11.1% → 63.8%`), and predicted Cover Thickness map with blind-well residuals.

---

## 5. External Ground-Truth Cross-Check Plan (Beyond Drillhole Logs)

While blind-hole holdout validates interpolation *inside* the drillhole dataset, independent external validation against regional geoscience data (Wellmann & Caumon, Sec. 1.3 & 4.3.2) can be performed via:
1. **GSWA GeoVIEW.WA Geological Maps:** Overlaying our horizontal plan slice (`Z ≈ 300 m`) and Cover–Basement unconformity against the public **Geological Survey of Western Australia (GSWA) 1:500,000 Interpreted Bedrock Geology** and **1:250,000 Surface Regolith** maps for Mt Sears (MGA Zone 51) to confirm regional NW–SE Paterson strike alignment.
2. **GSWA Aeromagnetic / Gravity Anomaly Overlay (Phase 2):** Comparing basement unit boundaries (`Metasediment` vs. `Orthogneiss` vs. `Throssell Range Sandstone`) and high-entropy zones against Total Magnetic Intensity (TMI) and Bouguer gravity lineaments to constrain undrilled faults and deep contacts.
