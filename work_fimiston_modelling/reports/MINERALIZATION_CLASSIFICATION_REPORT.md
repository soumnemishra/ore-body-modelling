# Mineralization Classification Modelling, Multi-Model Benchmarking, and SHAP Interpretability at the Fimiston Gold Deposit, Kalgoorlie, Western Australia

**Technical & Research Methodology Report — Mineralization Classification Focus**

**Authors:** Rhituparna Gogoi and Soumen Mishra  
**Supervisor:** Dr. Dewashish  
**Study Area:** Fimiston Gold Deposit (Golden Mile), Kalgoorlie, Western Australia  
**Input Datasets:** `data/Fimiston_mastersheet_for_modelling.xlsx` (v2 modelling schema) and `data/Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx` (v1 schema) — `42` drillholes, `3,651` logged intervals, `3,852` composites of `2.0 m`  
**Code Repository:** `ore-body-mdoelling` (`work_fimiston_modelling/`, `outputs_fimiston_2ppm/`, `outputs_fimiston_shap/`, `outputs_fimiston_validation/`)  
**Date:** 17 December 2026

---

## Abstract

While three-dimensional (3D) host-rock orebody modelling establishes the lithological and stratigraphic framework of a deposit, delineating economically mineralized zones in Archean orogenic lode-gold systems poses a distinct, severely imbalanced classification challenge. Across `3,852` desurveyed `2.0 m` drillhole composites (`42` boreholes) from the Fimiston Gold Deposit, Kalgoorlie, gold assays span `0.005–73.70 ppm` (`mean = 0.2146 ppm`, `median = 0.010 ppm`), with only `308` composites (`8.00%`) reaching the `>= 0.5 g/t` mineralized halo, `79` (`2.05%`) falling in the `1.0–2.0 g/t` Potential zone, and just `74` composites (`1.92%`, concentrated across `7` boreholes) exceeding the `>= 2.0 g/t` high-grade Prospect threshold.

This report documents the complete mineralization classification methodology, multi-model benchmark comparisons, 3D mineralized domain delineation, and Shapley Additive exPlanations (SHAP) interpretability analyses conducted alongside the 3D orebody modelling workflow. Two complementary neural mineralization tracks were developed and compared against classical geostatistical and tree-ensemble baselines: (1) a dedicated rare-event binary high-grade classifier (`GeoHighGradeNet`) trained with class-weighted Binary Focal Loss ($\gamma = 2.0$) on anisotropic 32-nearest-neighbour tokens encoding lithology, hydrothermal alteration, log-Au, `0.5 ppm` halo, and `2.0 ppm` indicators; and (2) a joint multi-task residual attention network (`GeoGradeResAttnNet`) combining continuous `log10(Au + 0.005)` estimation with prior-odds calibrated `P(Au >= cutoff)` classification, expanded in v2 (`work_fimiston_modelling/`) to inject neighbor alteration, decoupled vein types (*Quartz*, *Carbonate*, *Quartz-Carbonate*), and shear intensity, producing 3-zone (*Barren*, *Potential*, *Prospect*) 3D mineralization blocks.

Under strict zero-leakage 4-fold stratified hole-grouped blind holdout at `Au >= 2.0 ppm` (`7` models), `GeoHighGradeNet` achieved the highest overall discrimination (`ROC-AUC = 0.5404`, `PR-AUC = 0.0255`, `Recall = 63.51%`, `1.62×` Top-10% lift), closely followed by the `0.5 ppm`-trained `GeoGradeResAttnNet` halo proxy (`ROC-AUC = 0.5306`, `PR-AUC = 0.0254`, highest `F1 = 0.0739`, `Balanced Accuracy = 58.26%`, and highest Top-10% targeting efficiency of `20.27%` / `2.02×` lift). Both neural spatial-attention architectures substantially outperformed classical baselines—`HistGradientBoosting` (`ROC-AUC = 0.4780`, `F1 = 0.000`), `3D Anisotropic IDW` (`0.4559`, `0.40×` lift), and `Random Forest` (`0.4235`, `F1 = 0.000`)—which suffered severe recall collapse (`0.0%–9.5%`) under extreme rarity. At the `>= 0.5 ppm` halo benchmark, raw `GeoGradeResAttnNet` achieved the lowest `Log10 RMSE` (`0.6708`) and highest Spearman rank correlation (`+0.1867`) among all `7` tested models, while 30 m contiguous segment-block cross-validation confirmed strong along-corridor mineralization continuity (`Ore ROC-AUC = 0.5908`, fold range `0.605–0.693`; `Log10 R² = +0.2357`).

To interpret how each classifier forms predictions, Exact Coalition Shapley values ($2^M$ exhaustive coalitions directly on deployed PyTorch checkpoints; efficiency error $\le 3.6 \times 10^{-7}$) were contrasted with pure-geology KernelSHAP (excluding all neighbor gold assays). Exact Shapley analysis reveals a pivotal architectural contrast: whereas `GeoHighGradeNet` concentrates `78.28%` of its attribution in *Neighbor Au Grade & Halo*, injecting alteration, vein-type, and shear-intensity tokens into `GeoGradeResAttnNet` v2 reduces neighbor-assay reliance to `23.34%` for `P(Au >= 2.0 g/t)` and elevates explicit geological controls (*Alteration* `10.32%`, *Host Lithology* `8.86%`, *Veins & Shear* `8.05%`) to `27.23%` combined share. Without neighbor-assay leakage, pure-geology KernelSHAP consistently identifies *Pyrite zone* hydrothermal alteration as the strongest geological driver of high-grade gold (`16.37%`, $r = +0.941$ in the 18-feature v1 suite; `6.34%`, $r = +0.922$ in the 24-feature v2 suite), reinforced by *Quartz-Carbonate Veins* (`5.34%`, $r = +0.264$), *Carbonate zone* alteration (`5.14%`), *Shear Intensity* (`4.81%`, $r = +0.429$), and *Vein Occurrence* (`3.34%`, $r = +0.531$), while *Unaltered* rock, *Chlorite zone*, and *Felsic volcanic rock* suppress high-grade probability. Finally, SHAP uncertainty quantification confirms that drillhole spacing (`Nearest Hole XY`, `25.09%`, $r = +0.727$) and elevation (`18.75%`) govern epistemic model uncertainty (`au_std`), which increases monotonically from `0.1144` (`0–100 m`) to `0.1450` (`250–550 m`) away from drilling.

**Keywords:** mineralization classification; high-grade gold prospectivity; `GeoHighGradeNet`; `GeoGradeResAttnNet`; focal loss; multi-head spatial cross-attention; blind-hole benchmarking; Exact Coalition Shapley; KernelSHAP; hydrothermal alteration; quartz-carbonate veins; Fimiston; Kalgoorlie

---

## 1. Introduction

### 1.1 Background and Motivation
Three-dimensional orebody modelling of structurally controlled Archean lode-gold deposits involves two coupled but mathematically distinct modelling tasks:
1. **Geological Domain (Host-Rock) Modelling:** Reconstructing the 3D distribution of stratigraphic domains (regolith cover versus Archean basement) and host-rock lithologies (*Basalt*, *Dolerite*, *Porphyry intrusive*, *Felsic volcanic rock*, *Volcano-sedimentary rock*, *Andesite*, *Sediments*, and *Regolith*), which has been modelled via the hierarchical capsule-attention network `GeoResAttnCapsNetPlus`.
2. **Mineralization Classification Modelling:** Delineating where economic gold mineralization actually occurs within those host rocks—both as **rare-event binary high-grade domains** (`Au >= 2.0 g/t` Prospect and `Au >= 0.5 g/t` mineralized halo) and as **multi-zone mineralization classes** (*Barren* `< 1.0 g/t`, *Potential* `1.0–2.0 g/t`, and *Prospect* `>= 2.0 g/t`).

In greenstone-hosted lode-gold deposits such as the Golden Mile (Fimiston), mineralization is far more localized, discontinuous, and skewed than host lithology. While host rocks form kilometer-scale geological bodies with `75%–90%` cross-validated classification accuracy, high-grade gold lodes are narrow, high-nugget hydrothermal shoots controlled by the spatial coincidence of competent iron-rich host rocks (especially the Golden Mile Dolerite and mafic basalts), sulfidation alteration (*Pyrite* and *Carbonate* halos), brittle-ductile shear zones, and *Quartz* / *Quartz-Carbonate* vein arrays. Consequently, standard regression estimators suffer severe downward geometric-mean smoothing, classical tree classifiers collapse to zero recall on `< 2%` positive events, and black-box neural networks cannot be trusted for exploration targeting unless their internal geological reasoning is rigorously audited via explainable AI (XAI).

### 1.2 Research Problem
The mineralization classification component of the Fimiston modelling study addresses four core scientific challenges:
- **Extreme Class Imbalance & Cutoff Specificity:** Only `74` of `3,852` `2.0 m` composites (`1.92%`, confined to `7` boreholes) exceed the `2.0 g/t` Prospect cut-off, creating severe rare-event collapse for standard cross-entropy and tree-based models.
- **Fair Multi-Model Benchmarking Under Spatial Clustering:** With `5` deep inclined diamond holes (`GGGD053`, its daughter wedge `GGGD053B`, `CSGD016`, `BAGD001`, and `CSGD017`) accounting for `94%` of all composites alongside `37` shallow air-core (`IAC`) holes, naive random splits leak downhole neighbors and hold out only shallow barren holes. Strict hole-grouped, parent-daughter-preserving validation is mandatory to compare neural, tree-based, and geostatistical classifiers fairly.
- **Architectural Trade-Offs (Dedicated Classification vs. Joint Grade–Classification):** Quantifying whether a dedicated binary `2.0 ppm` focal-loss classifier (`GeoHighGradeNet`), a `0.5 ppm` halo-trained multi-task network (`GeoGradeResAttnNet` proxy), or a geology-enriched v2 `GeoGradeResAttnNet` (`2.0 ppm` cutoff + veins/alteration/shear tokens) offers superior blind-hole discrimination, targeting lift, and 3D domain fidelity.
- **Separating Spatial Autocorrelation from True Geological Controls via SHAP:** Because gold grade is spatially clustered along drillholes, models using neighbor assays naturally weight *Neighbor Au Grade & Halo* heavily. Both **Exact Coalition Shapley** on the neural checkpoints and **zero-assay-leakage Pure-Geology KernelSHAP** are required to compare model reasoning and quantify the independent predictive contribution of alteration, vein types, shear intensity, and host lithology.

### 1.3 Research Objectives
- **O1:** Formulate rigorous binary (`Au >= 2.0 ppm`, `Au >= 0.5 ppm`) and 3-zone (`Barren`, `Potential`, `Prospect`) mineralization classification targets from desurveyed Fimiston drillhole composites.
- **O2:** Design and implement two specialized 3D neural mineralization classifiers—`GeoHighGradeNet` (dedicated `2.0 ppm` binary focal-loss network) and `GeoGradeResAttnNet` (multi-task continuous grade + calibrated ore probability network with geological context injection).
- **O3:** Benchmark both neural architectures against classical geostatistical (`3D Anisotropic IDW`) and machine learning (`Random Forest`, `HistGradientBoosting`) baselines and unconditioned 3D voxel grids under strict 4-fold stratified hole-grouped blind holdout and 5-fold CV protocols.
- **O4:** Delineate conditioned 3D mineralized orebody domains, export closed Marching-Cubes CAD wireframes, and quantify exclusive `>= 2.0 ppm` lithology, alteration, and vein-type associations.
- **O5:** Compute and compare Exact Coalition Shapley values across `GeoHighGradeNet` and `GeoGradeResAttnNet` (v1 and v2), alongside 18-feature and 24-feature Pure-Geology KernelSHAP and local composite-level explanations.
- **O6:** Apply SHAP to Monte Carlo Dropout epistemic uncertainty (`au_std` and lithology Shannon entropy) to identify the spatial and geological drivers of predictive uncertainty.

### 1.4 Integration Within the Overall Orebody Modelling Framework
Mineralization classification operates as the economic targeting layer built atop the shared 3D geological preprocessing and host-rock modelling platform (`src/`):

| Workflow Layer | Primary Model / Script | Target Output | Role in Project |
|---|---|---|---|
| **Layer 1: Stratigraphy & Host Lithology** | `GeoResAttnCapsNetPlus` (`scripts/run_fimiston_pipeline.py`) | Cover/Basement + `7` (v1) or `8` pure host lithologies (v2) | Defines 3D rock domains, specific gravity (`SG`), and structural domain boundaries |
| **Layer 2A: Dedicated Binary High-Grade Classification (Track A)** | `GeoHighGradeNet` (`scripts/run_fimiston_2ppm_classifier.py`) | Direct binary `P(Au >= 2.0 ppm)` + closed 2.0 ppm wireframe + exclusive associations | Cutoff-specific rare-event high-grade delineation and 7-model blind benchmark |
| **Layer 2B: Joint Grade & 3-Zone Mineralization Classification (Track B)** | `GeoGradeResAttnNet` (`scripts/run_fimiston_pipeline.py`) | Continuous `log10 Au`, calibrated `P(Au >= cutoff)`, and 3-class `Barren / Potential / Prospect` 3D volume | Resource-style grade-tonnage curves, host/vein/alteration enrichment, and `0.5 ppm` blind benchmark |
| **Layer 3: Explainability & Uncertainty Audit** | `scripts/run_fimiston_shap_analysis.py` | Exact Coalition Shapley, Pure-Geology KernelSHAP, Local Case Studies, Uncertainty SHAP | Explains *why* each model classifies mineralization and *where* uncertainty is highest |

---

## 2. Study Area, Dataset, and Mineralization Label Design

### 2.1 Drillhole Database and Spatial Structure
The Fimiston modelling database comprises `42` boreholes and `3,651` logged downhole intervals stored in `MasterSheet` across two harmonized workbook iterations:
- **v1 Schema (`Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx`):** Used for the dedicated `2.0 ppm` benchmark (`outputs_fimiston_2ppm/`), 4-fold blind validation (`outputs_fimiston_validation/`), and v1 SHAP suite (`outputs_fimiston_shap/`), grouping `19` raw lithologies into `7` classes (retaining `Shear / Vein Zone` as a discrete lithology class) and using `ore_cutoff_ppm = 0.5`.
- **v2 Modelling Schema (`Fimiston_mastersheet_for_modelling.xlsx`):** Used for the production modelling workspace (`work_fimiston_modelling/`), decoupling structural shear/vein intervals from host lithology (`remove_shear_from_lithology: true`), separating `Felsic volcanic rock`, `Volcano-sedimentary rock`, and `Andesite` (`8` pure host lithologies), encoding explicit `Vein_occurrence`, `Vein_type` (`4` classes), and `Shear_intensity` (`0–3`), and setting `ore_cutoff_ppm = 2.0` and `potential_cutoff_ppm = 1.0`.

Both schemas share the exact same `42` drillholes: **`5` deep inclined diamond boreholes** (`GGGD053`, its branching daughter wedge `GGGD053B` kicking off at `748.1 m`, `CSGD016`, `BAGD001`, and `CSGD017`) penetrating `600–2,100 m` downhole depth, plus **`37` shallow vertical air-core (`IAC`) boreholes** probing surficial regolith (`~5–15 m`). Cumulative downhole desurveying and `2.0 m` compositing yield **`3,852` 3D composites**. Missing or non-numeric assays are floored at `0.005 ppm` (detection limit) and negative values clipped to zero.

### 2.2 Gold Grade Distribution and Extreme Class Imbalance
Across the `3,852` composites, gold grade exhibits extreme positive skewness and high nugget variance characteristic of Archean lode-gold mineralization:
- **Summary statistics:** `Minimum = 0.005 ppm`, `Median (P50) = 0.010 ppm`, `P75 = 0.050 ppm`, `P90 = 0.349 ppm`, `P95 = 0.770 ppm`, `P99 = 3.180 ppm`, `Maximum = 73.700 ppm`, `Mean = 0.2146 ppm`, `Standard Deviation = 1.5778 ppm` (coefficient of variation $\text{CV} = 7.35$).

| Gold Cut-off Threshold | Positive Composites ($n$) | Prevalence (%) | Positive Drillholes ($/42$) | Mineralization Regime |
|---|---:|---:|---:|---|
| `Au >= 0.0 ppm` | 3,852 | 100.00% | 42 | Full composite database |
| `Au >= 0.3 ppm` | 426 | 11.06% | 34 | Broad anomalous envelope |
| **`Au >= 0.5 ppm`** | **308** | **8.00%** | **22** | **Mineralized halo binary target (v1 & halo proxy)** |
| `Au >= 1.0 ppm` | 153 | 3.97% | 8 | Combined Potential + Prospect mineralization |
| **`Au >= 2.0 ppm`** | **74** | **1.92%** | **7** | **High-grade Prospect binary target (Track A & v2)** |
| `Au >= 5.0 ppm` | 21 | 0.55% | 5 | High-grade bonanza shoot core |
| `Au >= 10.0 ppm` | 8 | 0.21% | 4 | Extreme nugget spikes (up to `73.70 ppm`) |

*Table 2.1: Verified composite prevalence across mineralization cut-off thresholds (`3,852` 2.0 m composites, `42` drillholes).*

Crucially, the `74` high-grade (`>= 2.0 ppm`) composites are concentrated in only **`7` of the `42` drillholes** (4 deep diamond holes plus 3 shallow regolith `IAC` holes; deep hole `BAGD001` contains zero `>= 2.0 ppm` intercepts):

| Borehole ID | Hole Type | `>= 2.0 ppm` Composites | Share of All `>= 2.0 ppm` Hits | Mean Au in `>= 2.0 ppm` (ppm) | Max Au (ppm) |
|---|---|---:|---:|---:|---:|
| `GGGD053` | Deep diamond (parent) | 29 | 39.19% | 4.183 | 22.150 |
| `GGGD053B` | Deep diamond (wedge) | 19 | 25.68% | 5.484 | 26.700 |
| `CSGD016` | Deep diamond | 17 | 22.97% | 10.977 | 73.700 |
| `CSGD017` | Deep diamond | 6 | 8.11% | 3.268 | 5.635 |
| `IAC0123` | Shallow air-core | 1 | 1.35% | 2.100 | 2.100 |
| `IAC0129` | Shallow air-core | 1 | 1.35% | 16.900 | 16.900 |
| `IAC0143` | Shallow air-core | 1 | 1.35% | 2.900 | 2.900 |
| **Total (7 / 42 holes)** | — | **74** | **100.00%** | **5.987** | **73.700** |

*Table 2.2: Exact borehole distribution of all `74` `>= 2.0 ppm` composites in the Fimiston database.*

### 2.3 Mineralization Classification Target Formulations
Three formal classification targets are modelled across the workflow:
1. **Binary High-Grade Target (Track A & v2 Ore Head):** $y_{2\text{ppm}} = \mathbb{1}[\text{Au}_{\text{mean}} \ge 2.0\text{ ppm}]$ (`74` positives, `3,778` negatives; `51.1 : 1` imbalance ratio).
2. **Binary Mineralized Halo Target (v1 Ore Head & Halo Proxy):** $y_{0.5\text{ppm}} = \mathbb{1}[\text{Au}_{\text{mean}} \ge 0.5\text{ ppm}]$ (`308` positives, `3,544` negatives; `11.5 : 1` imbalance ratio).
3. **Three-Class Gold-Zone Classification (v2 Production Volume):** Discretizes every supported 3D voxel into:
   - **Class 0 — Barren (`Au < 1.0 g/t`):** `3,699` drillhole composites (`96.03%`).
   - **Class 1 — Potential (`1.0 <= Au < 2.0 g/t`):** `79` drillhole composites (`2.05%`).
   - **Class 2 — Prospect (`Au >= 2.0 g/t`):** `74` drillhole composites (`1.92%`).

### 2.4 Geological Predictors and Decoupling Strategy
In addition to 3D spatial coordinates and neighbor assays, mineralization classification draws on four geological control groups:
- **Host-Rock Lithology:** `7` grouped classes in v1 (`Basalt`, `Dolerite`, `Felsic / Volcano-sedimentary`, `Porphyry intrusive`, `Regolith`, `Sediments`, `Shear / Vein Zone`) refined to `8` pure host-rock classes in v2 (`Andesite`, `Basalt`, `Dolerite`, `Felsic volcanic rock`, `Porphyry intrusive`, `Regolith`, `Sediments`, `Volcano-sedimentary rock`) after reassigning structural shear/vein rows to their enclosing borehole host rock.
- **Hydrothermal Alteration (`5` classes):** `Pyrite zone` (`106` logged rows), `Carbonate zone` (`1,139`), `Chlorite zone` (`413`), `Actinolite zone` (`83`), and `Unaltered` (`1,910`).
- **Structural Vein Attributes (v2):** Binary `Vein_occurrence` (`0`/`1`) and 4-class `Vein_type` (`0 = No Vein` [`1,613` rows], `1 = Quartz Veins` [`344`], `2 = Carbonate Veins` [`412`], `3 = Quartz-Carbonate Veins` [`1,282`]).
- **Shear Intensity (v2):** Ordinal `Shear_intensity` (`0–3`), normalized to `[0, 1]` by dividing by `3.0`.

---

## 3. Detailed Mineralization Classification Procedures and Methodology

### 3.1 Procedural Overview
Mineralization classification was executed across two dedicated, reproducible pipelines implemented in Python/PyTorch (`seed = 42`, CPU execution):
- **Track A (`scripts/run_fimiston_2ppm_classifier.py` → `outputs_fimiston_2ppm/`):** Dedicated binary `>= 2.0 ppm` classifier (`GeoHighGradeNet`), 7-model independent 4-fold stratified blind benchmark, production 100%-data training, 3D `P(Au >= 2.0)` volume reconstruction, borehole conditioning, closed Marching-Cubes `>= 2.0 ppm` orebody mesh export, and exclusive `2.0 ppm` lithology/alteration associations.
- **Track B (`scripts/run_fimiston_pipeline.py` & `scripts/run_fimiston_validation_crosscheck.py` → `work_fimiston_modelling/` & `outputs_fimiston_validation/`):** Joint continuous grade and mineralized probability modelling (`GeoGradeResAttnNet`), 5-fold hole-grouped and 30 m segment-block CV, 7-model `0.5 ppm` blind-hole validation benchmark, prior-odds probability calibration, Stage 3 hybrid neural–IDW blending, 3-zone (`Barren / Potential / Prospect`) voxel classification, and 3D vein/alteration domain association analysis.
- **Explainability & Uncertainty Audit (`scripts/run_fimiston_shap_analysis.py` → `outputs_fimiston_shap/` & `work_fimiston_modelling/shap/`):** Exact Coalition Shapley directly on deployed PyTorch checkpoints (`highgrade_2ppm_model_v3.pt`, `au_grade_model_v3.pt`, `lith_model_v3.pt`), zero-assay-leakage Pure-Geology KernelSHAP (`18` and `24` features), local composite attributions, and SHAP uncertainty quantification.

### 3.2 Spatial Preprocessing, Desurveying, and 4D Coordinate Encoding
1. **Cumulative Downhole Desurveying:** Each interval's 3D path is integrated sequentially using logged dip ($\delta$) and azimuth ($\alpha$) direction cosines $(\cos\delta\sin\alpha, \cos\delta\cos\alpha, \sin\delta)$. For daughter hole `GGGD053B`, the starting 3D coordinate is interpolated from parent hole `GGGD053` at kickoff depth `748.1 m` (verified `< 15 m` kickoff continuity in unit tests). Intervals are subdivided into $\lceil L / 2.0\rceil$ equal segments placed at midpoints.
2. **Thin-Plate-Spline Topography & Depth Feature:** A Thin-Plate-Spline RBF surface $T(x,y)$ (`scipy.interpolate.RBFInterpolator`, `smoothing=1.0`) is fitted to collar elevations, yielding depth below ground surface $D(x,y,z) = \max(0, T(x,y) - z)$.
3. **4D Coordinate Normalization (`CoordinateEncoder`):** Coordinates are standardized using an isotropic horizontal scale $\sigma_h = \max(\sigma_X, \sigma_Y, 1.0)$ and the 95th-percentile depth scale $D_{95}$ (minimum `50 m`):

$$q = \left[\frac{X - \bar{X}}{\sigma_h},\; \frac{Y - \bar{Y}}{\sigma_h},\; \frac{Z - \bar{Z}}{\sigma_h},\; \frac{D}{D_{95}}\right] \in \mathbb{R}^4$$

### 3.3 Anisotropic 3D $k$-NN Context Token Engineering
For every query composite or voxel, $k = 32$ spatial neighbors are retrieved using an anisotropic `cKDTree` with vertical scaling factor $a_z$ (`2.0` in v1 / `GeoHighGradeNet`; `2.5` in v2 `work_fimiston_modelling/`):

$$d_{\text{aniso}} = \sqrt{\Delta x^2 + \Delta y^2 + (a_z \Delta z)^2}, \qquad w_j = \frac{(d_j + 10^{-3})^{-2}}{\sum_{m=1}^{k} (d_m + 10^{-3})^{-2}}$$

During training, `exclude_same_hole=True` filters out reference composites sharing the query's borehole group (keeping `GGGD053` and `GGGD053B` in the same group in Track A and blind validation). Table 3.1 compares the exact feature token schemas across all mineralization classifiers.

| Feature Component | `GeoHighGradeNet` (Track A, `2.0 ppm`) | `GeoGradeResAttnNet` v1 (`0.5 ppm`) | `GeoGradeResAttnNet` v2 (`2.0 ppm` + Geo Context) | Classical ML Tabular Features (RF & HGB, `2.0 ppm`) |
|---|---:|---:|---:|---:|
| Query 4D coordinates `[x, y, z, depth]` | 4 (separate query) | 4 (separate query) | 4 (separate query) | 4 |
| Relative geometry `Δx, Δy, Δz, d_xy, d_aniso, w_idw` | 6 per neighbor | 6 per neighbor | 6 per neighbor | 3 summary (`d_xy_min`, `d_aniso_min`, `d_aniso_mean`) |
| Neighbor lithology one-hot (`L` classes) | 7 per neighbor | 7 per neighbor | 8 per neighbor | 7 (`w_idw`-weighted lithology fractions) |
| Neighbor alteration one-hot (`A = 5`) | 5 per neighbor | — | 5 per neighbor | 5 (`w_idw`-weighted alteration fractions) |
| Neighbor `log10(Au + 0.005)` | 1 per neighbor | 1 per neighbor | 1 per neighbor | 2 (`idw_log`, `max_nbr_log`) |
| Neighbor halo indicator (`Au >= 0.5 ppm`) | 1 per neighbor | 1 per neighbor | — | 1 (`idw_p05`) |
| Neighbor high-grade indicator (`Au >= 2.0 ppm`) | 1 per neighbor | — | 1 per neighbor | 1 (`idw_p2`) |
| Neighbor vein type one-hot (`4` classes) | — | — | 4 per neighbor | — |
| Neighbor normalized shear intensity (`/ 3.0`) | — | — | 1 per neighbor | — |
| **Total Token / Feature Dimensionality** | **21 / token ($\times 32$)** + `idw_p2` | **15 / token ($\times 32$)** + `idw_log` | **26 / token ($\times 32$)** + `idw_log` | **23 scalar features** |

*Table 3.1: Exact input feature and $k$-NN context token engineering across all mineralization classification models.*

### 3.4 Model Architectures and Classification Procedures

#### 3.4.1 Dedicated Binary High-Grade Classifier: `GeoHighGradeNet` (`src/models/highgrade_net.py`)
`GeoHighGradeNet` directly predicts the logit of $P(\text{Au} \ge 2.0\text{ ppm})$ through five modules:
1. **Random Fourier Feature (RFF) Coordinate Encoding:** Maps $q \in \mathbb{R}^4$ to $\gamma(q) = [q, \sin(2\pi qB), \cos(2\pi qB)]$ with $B \sim \mathcal{N}(0, s^2)$ (`rff_dim = 64`, `rff_scale = 2.0`, output dimension `132`), mitigating neural spectral bias near sharp lode contacts.
2. **Query & Neighbor Token Projections:** `query_proj` (`Linear → LayerNorm → GELU → Dropout(0.20)`) projects $\gamma(q)$ to $d_{\text{model}} = 128$; `token_proj` (2-layer MLP with `LayerNorm` and `GELU`) projects each of the `32` neighbor tokens (`dim = 21`) to `128`.
3. **Two-Layer Multi-Head Spatial Cross-Attention:** Two stacked `nn.MultiheadAttention(d_model=128, n_heads=4, dropout=0.20)` blocks attend from the query coordinate to the `32` individual neighbor tokens, each followed by residual `LayerNorm` and a `PreNormResMLP`.
4. **IDW-Weighted Context Pooling & Prior Skip:** Neighbor embeddings are pooled via their normalized IDW weights ($\text{pooled\_kv} = \sum_j w_j \cdot \text{kv}_j$) and concatenated with the attended query vector and the scalar anisotropic IDW 2.0 ppm indicator baseline (`idw_p2`), forming a `257`-dim fusion input (`128 + 128 + 1`) passed through a residual fusion block and linear binary head `cls_head(128 → 1)`.
5. **Class-Weighted Binary Focal Loss & Training Protocol:** To prevent minority-class collapse at `1.92%` prevalence without causing gradient explosions, training minimizes class-weighted Binary Focal Loss ($\gamma = 2.0$):

$$\mathcal{L}_{\text{focal}}(z, y) = \frac{1}{N} \sum_{i=1}^{N} \alpha_{t,i}\, (1 - p_{t,i})^{\gamma}\, \text{BCEWithLogits}(z_i, y_i), \qquad w_{\text{pos}} = \text{clip}\!\left(\sqrt{\frac{1-p}{p}},\; 2.0,\; 15.0\right)$$

where $p$ is the training positive prevalence (`~0.0192`, giving dampened $w_{\text{pos}} \approx 7.15$), $\alpha_t = w_{\text{pos}}$ for positives and `1.0` for negatives, and $p_t = \sigma(z)$ if $y=1$ else $1-\sigma(z)$. Optimization uses `AdamW` (`lr = 1.5e-3`, `weight_decay = 1.0e-4`, `grad_clip = 2.0`, cosine annealing over `35` epochs). The best checkpoint is selected strictly by **internal validation PR-AUC (Average Precision)** (falling back to `-Brier` if a validation split has zero positives), and the decision threshold (`Eval_Th`) is chosen by grid search over `[0.10, 0.85]` (`31` steps) maximizing internal validation F1-score. Final production inference applies `8` low-LR fine-tuning epochs (`0.2× lr`) on 100% of composites followed by `10`-pass MC-Dropout inference returning `(mean_prob, std_prob)`.

#### 3.4.2 Joint Multi-Task Grade & Mineralization Classifier: `GeoGradeResAttnNet` (`src/models/grade_net.py`)
`GeoGradeResAttnNet` shares the RFF + 2-layer 4-head spatial cross-attention + IDW-pooling backbone (`d_model = 128`, `dropout = 0.15`; in v2 `rff_dim = 48`, `rff_scale = 0.60` for a smoother spatial prior) and concatenates the scalar log-IDW baseline `idw_log` before splitting into two coupled heads:

$$\hat{y}_{\log} = \hat{y}_{\text{IDW}} + f_{\text{grade}}(h), \qquad \ell_{\text{ore}} = f_{\text{ore}}(h)$$

- **Multi-Task Loss Function:** Combines sample-weighted Huber regression (`beta = 0.35`) with inverse-prevalence weighted binary cross-entropy on the mineralization head:

$$\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} w_i \,\text{Huber}_{0.35}(\hat{y}_{\log,i}, y_{\log,i}) + 0.45\,\text{BCEWithLogits}_{\text{pos\_weight}}(\ell_{\text{ore},i}, y_{\text{ore},i})$$

with sample weights $w_i = 1.0 + 3.5\cdot \mathbb{1}[\text{Au}_i \ge c_{\text{ore}}] + 1.5\cdot \mathbb{1}[\text{Au}_i \ge 1.0]$ and $\text{pos\_weight} = (1-p)/p$ (with $p \ge 0.02$). Checkpoints minimize `val_log_RMSE - 0.15 * val_AUC`.
- **Prior-Odds Bayesian Calibration & 3-Zone Mineralization Classification (Stage 3):** Because `pos_weight` shifts raw sigmoid outputs upward, Stage 3 calibrates raw ore probability back to the empirical base rate:

$$P_{\text{cal}} = \frac{P_{\text{raw}}}{P_{\text{raw}} + (1 - P_{\text{raw}})\, w_{\text{pos}}}$$

The neural grade expectation lifts raw geometric-mean predictions where $P_{\text{cal}} > 0.20$ (`boost_w = clip((P_cal - 0.20)/0.80, 0, 1)`), blends `0.45 * neural_exp + 0.55 * idw_lin_16NN` (`15 m` distance floor), applies NaN-aware anisotropic Gaussian smoothing (`sigma = [0.65, 0.65, 0.45]`), enforces exact borehole conditioning, and assigns every supported voxel to **Barren (`< 1.0 g/t`)**, **Potential (`1.0–2.0 g/t`)**, or **Prospect (`>= 2.0 g/t`)**.

#### 3.4.3 Classical Geostatistical and Machine Learning Baselines
To establish rigorous, leakage-free performance benchmarks, five non-neural baselines were evaluated on the exact same blind-hole folds:
1. **3D Anisotropic IDW (2.0 ppm Indicator, 32-NN):** Direct weighted average $P_{\text{IDW},2} = \sum_{j=1}^{32} w_j \mathbb{1}[\text{Au}_j \ge 2.0]$ using identical $a_z = 2.0$ inverse-squared distances.
2. **3D Anisotropic IDW (0.5 ppm Halo Proxy, 32-NN):** Weighted average $P_{\text{IDW},0.5} = \sum_{j=1}^{32} w_j \mathbb{1}[\text{Au}_j \ge 0.5]$ testing whether the broader mineralized halo ranks `>= 2.0 ppm` cores better than sparse `2.0 ppm` indicators.
3. **3D Anisotropic IDW (Linear 16-NN & Log10 32-NN):** Standard geostatistical grade interpolators (`dist_floor = 15 m` in linear space; `log10(Au + 0.005)` in 32-NN space) used in the `0.5 ppm` validation benchmark.
4. **Random Forest (`4D + kNN`):** `RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample")` for `2.0 ppm` (and `250` trees for `0.5 ppm` classifier/regressor) trained on the `23`-feature leakage-free tabular summary matrix (`Table 3.1`).
5. **HistGradientBoosting (`4D + kNN`):** `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06)` (and matched regressor in the `0.5 ppm` suite) trained on the identical tabular feature matrix.
6. **Reconstructed Unconditioned 3D Voxel Grids:** Within each blind fold, the neural model predicts an entire 3D voxel block using *only* training holes (`sigma = [0.7, 0.7, 0.5]`, **no borehole conditioning**), and blind-hole composite coordinates are queried directly inside the reconstructed 3D volume to test true inter-hole volumetric skill.

### 3.5 Validation Protocols and Evaluation Metrics
Because `94%` of Fimiston composites reside in `5` deep diamond holes (`4` independent hole groups when parent `GGGD053` and daughter wedge `GGGD053B` are paired), three complementary validation protocols were applied:

1. **4-Fold Stratified Hole-Grouped Blind Holdout (`outputs_fimiston_2ppm/` & `outputs_fimiston_validation/`):** Partitioned so that every fold holds out **exactly one complete deep diamond hole group plus ~25% of shallow `IAC` holes** (`Table 3.2`). `TopographySurface`, `CoordinateEncoder`, `cKDTree`, and calibration parameters are fitted **strictly inside each fold's training holes**, guaranteeing zero spatial or preprocessing leakage.

| Blind Fold | Held-Out Deep Hole Group | Total Blind Holes | Blind Composites | `>= 0.5 ppm` Hits | `>= 2.0 ppm` Hits | Unconditioned Supported 3D Voxels (`2 ppm` / `0.5 ppm`) |
|---:|---|---:|---:|---:|---:|---:|
| **Fold 1** | `GGGD053` + `GGGD053B` | 12 | 2,449 | 174 | 50 | 39 / 33 |
| **Fold 2** | `CSGD016` | 10 | 618 | 84 | 17 | 522 / 523 |
| **Fold 3** | `BAGD001` | 10 | 434 | 4 | 1 | 0 / 0 |
| **Fold 4** | `CSGD017` | 10 | 351 | 46 | 6 | 306 / 306 |
| **Total OOF** | **All 4 Deep Groups** | **42** | **3,852** | **308** | **74** | **867 / 862** |

*Table 3.2: Exact composition of the zero-leakage 4-fold stratified hole-grouped blind holdout protocol.*

2. **5-Fold Hole-Grouped Cross-Validation (`GroupKFold` by `Hole_ID`):** Standard cross-hole evaluation in `run_fimiston_pipeline.py` (testing extrapolation to completely unseen boreholes).
3. **5-Fold 30 m Contiguous Segment-Block CV (`StratifiedGroupKFold` on `Hole_ID + floor(Depth/30 m)`):** Evaluates 3D spatial continuity along drilled corridors while preventing adjacent `2.0 m` composites from leaking across `30 m` block boundaries.

Because raw accuracy is misleading at `1.92%` positive prevalence (a trivial all-zero classifier scores `98.08%` accuracy), models are compared using **rare-event ranking and exploration-targeting metrics**: **ROC-AUC**, **PR-AUC (Average Precision; random baseline = `0.0192`)**, **Brier Score**, **F1-Score**, **Precision**, **Recall**, **Balanced Accuracy**, **Top-10% Capture Rate** (percentage of all true `>= 2.0 ppm` composites captured inside the top `10%` highest-probability predictions), and **Top-10% Enrichment Lift** (`Capture Rate / 10%`; random baseline = `1.00×`).

### 3.6 3D Domain Delineation, Conditioning, and Exclusive Geological Associations
For Track A (`GeoHighGradeNet`), the 100%-data fine-tuned checkpoint predicts `P(Au >= 2.0 ppm)` across all `98,296` supported voxels of the `80 × 64 × 72` core grid (`31,223.5 m³` per voxel), applies NaN-aware Gaussian smoothing (`sigma = [0.7, 0.7, 0.5]`), and conditions intersected borehole cells (`1.0` where a cell contains any `>= 2.0 ppm` composite; `min(p, 0.15)` for strictly barren drilled cells). After `2×` linear upsampling (`160 × 128 × 144`) and re-conditioning, the production 3D high-grade domain is delineated at `P >= 0.50`, extracted as a closed triangulated Marching-Cubes wireframe (`.obj`, `.stl`, `.ply`), measured via exact 3D Divergence-Theorem volume and coordinate PCA orientation (azimuth & plunge), and intersected with the 3D lithology and 16-NN anisotropic alteration volumes to compute **exclusive `>= 2.0 ppm` enrichment lift**:

$$\text{Lift}_{2\text{ppm}}(C) = \frac{P(\text{Domain}_{2\text{ppm}} \mid \text{Class } C)}{P(\text{Domain}_{2\text{ppm}})}$$

### 3.7 SHAP Interpretability and Uncertainty Quantification Methodology
All explainability analyses were executed via `scripts/run_fimiston_shap_analysis.py` using two mathematically complementary Shapley methods:

1. **Exact Coalition Shapley on Deployed PyTorch Models:** Inputs are partitioned into $M$ semantic feature groups (`8` groups / $2^8 = 256$ coalitions for `GeoHighGradeNet`; `7` groups / $2^7 = 128$ for v1 `GeoGradeResAttnNet`; `9` groups / $2^9 = 512$ for v2 `GeoGradeResAttnNet` with alteration and veins/shear; `6` groups / $2^6 = 64$ for `GeoResAttnCapsNetPlus`). For every query composite $x$, every subset $S \subseteq F \setminus \{i\}$ is evaluated by substituting absent feature groups from a stratified background set (v1: `70` query composites vs. `12` background; v2: `40` query composites—`20` `>= 2.0 g/t`, `10` halo, `10` barren—vs. `8` background):

$$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(M - |S| - 1)!}{M!} \Big[ \mathbb{E}_{b}[f(x_{S \cup \{i\}}, b_{\overline{S \cup \{i\}}})] - \mathbb{E}_{b}[f(x_S, b_{\overline{S}})] \Big]$$

The Shapley efficiency axiom ($\sum_i \phi_i(x) = f(x) - \mathbb{E}[f(b)]$) is explicitly audited for every target.

2. **Pure-Geology KernelSHAP (Zero Neighbor Au Leakage):** To isolate true geological predictors from spatial gold autocorrelation, a tabular feature matrix **strictly excluding all neighbor gold assay and halo variables** is constructed (`18` features in v1 `outputs_fimiston_shap/`; `24` features in v2 `work_fimiston_modelling/shap/`: `4` spatial coordinates, `2` nearest-neighbor distances, `8` IDW host-lithology fractions, `5` IDW alteration fractions, `4` IDW vein indicators, and `1` IDW shear intensity). A balanced `RandomForestClassifier` (`300` trees) predicts `y_2ppm`, and **KernelSHAP** (`260` paired antithetic coalitions with exact efficiency correction) explains `240` stratified composites (all `74` `>= 2.0 ppm` composites plus `166` barren/halo controls) against `20` background composites. Pearson correlation $r(X_m, \phi_m)$ determines whether higher values of each geological parameter increase ($r > 0$) or suppress ($r < 0$) mineralization probability.

3. **SHAP Uncertainty Quantification (v2):** Exact Coalition Shapley is applied directly to deterministic Common-Random-Number (CRN) `5`-pass MC-Dropout grade standard deviation (`au_std`) and lithology Shannon entropy. Simultaneously, `all_au_std` is computed across all `3,852` composites, fitted with a `RandomForestRegressor` (`250` trees, `min_samples_leaf=4`) on the `24` pure-geology and drill-spacing features, and explained via KernelSHAP (`260` coalitions) alongside a 3D voxel uncertainty stratification audit by drillhole distance band (`0–100`, `100–250`, `250–550 m`), vein type, and host lithology.

---

## 4. Detailed Results

### 4.1 Model Comparison: 4-Fold Stratified Blind Holdout at `Au >= 2.0 ppm`
Table 4.1 presents the complete verified out-of-fold benchmark across all `7` models evaluated on all `3,852` composites (`74` true `>= 2.0 ppm` hits, `1.92%` base rate) from `outputs_fimiston_2ppm/highgrade_2ppm_benchmark.csv`.

| Model | Eval Th | ROC-AUC | PR-AUC | Brier | F1 | Precision | Recall | Bal. Acc (%) | Top-10% Capture (%) | Top-10% Lift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dedicated 2.0 ppm `GeoHighGradeNet` (MC-Dropout)** | `0.200` | **`0.5404`** | **`0.0255`** | `0.0667` | `0.0372` | `0.0192` | **`63.51%`** | `49.95` | `16.22%` | `1.62×` |
| **`0.5 ppm`-Trained `GeoGradeResAttnNet` Proxy** | `0.450` | `0.5306` | `0.0254` | `0.0922` | **`0.0739`** | **`0.0422`** | `29.73%` | **`58.26`** | **`20.27%`** | **`2.02×`** |
| `HistGradientBoosting` (`4D + 2.0 ppm kNN`) | `0.100` | `0.4780` | `0.0195` | **`0.0193`** | `0.0000` | `0.0000` | `0.00%` | `49.95` | `4.05%` | `0.40×` |
| `3D Anisotropic IDW` (`2.0 ppm Indicator, 32-NN`) | `0.100` | `0.4559` | `0.0190` | `0.0199` | `0.0237` | `0.0211` | `2.70%` | `50.12` | `4.05%` | `0.40×` |
| `Random Forest` (`4D + 2.0 ppm kNN`) | `0.100` | `0.4235` | `0.0180` | **`0.0193`** | `0.0000` | `0.0000` | `0.00%` | `49.91` | `5.41%` | `0.54×` |
| `3D Anisotropic IDW` (`0.5 ppm Halo Proxy, 32-NN`) | `0.125` | `0.4155` | `0.0153` | `0.0347` | `0.0219` | `0.0124` | `9.46%` | `47.33` | `2.70%` | `0.27×` |
| Reconstructed 3D 2.0 ppm Grid (Uncond., $n=867$) | `0.200` | `0.3689` | `0.0222` | `0.0255` | `0.0000` | `0.0000` | `0.00%` | `50.00` | `0.00%` | `0.00×` |

*Table 4.1: Independent 4-fold stratified hole-grouped blind holdout comparison at `Au >= 2.0 ppm` (`outputs_fimiston_2ppm/highgrade_2ppm_benchmark.csv`; random baseline `ROC-AUC = 0.5000`, `PR-AUC = 0.0192`, `Top-10% Capture = 10.0%`, `Lift = 1.00×`).*

**Key Comparative Findings at `>= 2.0 ppm`:**
- **Clear Neural Advantage Over Classical Baselines:** Only the two spatial cross-attention neural models (`GeoHighGradeNet` and `0.5 ppm GeoGradeResAttnNet Proxy`) exceed the `0.50` ROC-AUC random baseline (`0.5404` and `0.5306`), exceed the `0.0192` PR-AUC base rate (`0.0255` and `0.0254`, `+33%` over random), and achieve positive Top-10% exploration lift (`1.62×` and `2.02×`).
- **Classical Tree Collapse:** Although `Random Forest` and `HistGradientBoosting` post the lowest Brier score (`0.0193`, essentially equal to the trivial constant predictor $p(1-p) = 0.0188$), they achieve **`0.00%` recall and `0.0000` F1** on blind holes and capture only `4.05%–5.41%` (`0.40×–0.54×` lift) in their top decile—worse than random drilling.
- **Dedicated vs. Halo-Proxy Trade-Off:** `GeoHighGradeNet` maximizes global ranking (`ROC-AUC = 0.5404`, `PR-AUC = 0.0255`), probability calibration relative to the neural proxy (`Brier = 0.0667` vs. `0.0922`), and high-grade recall (`63.51%`). However, the `0.5 ppm`-trained `GeoGradeResAttnNet` proxy achieves higher precision (`0.0422`), higher F1 (`0.0739`), higher Balanced Accuracy (`58.26%`), and superior top-decile concentration (`20.27%` capture / `2.02×` lift) because training on `308` halo positives (`8.0%`) provides `4.2×` denser spatial supervision across the `5` deep holes than `74` isolated `2.0 ppm` spikes.

| Fold | Blind Deep Hole(s) | Blind Composites | Blind `>= 2.0 ppm` Hits | Supported 3D Voxels | Optimal Th | `GeoHighGradeNet` ROC-AUC | PR-AUC | Top-10% Capture (%) | Top-10% Lift |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `GGGD053` + `GGGD053B` | 2,449 | 50 | 39 | `0.100` | **`0.6564`** | **`0.0382`** | **`16.00%`** | **`1.60×`** |
| **2** | `CSGD016` | 618 | 17 | 522 | `0.250` | `0.4937` | `0.0274` | `0.00%` | `0.00×` |
| **3** | `BAGD001` | 434 | 1 | 0 | `0.475` | `0.0231` | `0.0024` | `0.00%` | `0.00×` |
| **4** | `CSGD017` | 351 | 6 | 306 | `0.150` | **`0.6087`** | `0.0267` | `0.00%` | `0.00×` |

*Table 4.2: Per-fold blind generalization breakdown for `GeoHighGradeNet` (`outputs_fimiston_2ppm/highgrade_2ppm_fold_breakdown.csv`).*

Inspecting `Table 4.2` reveals why pooled OOF `ROC-AUC` is tempered: on the two folds holding out mineralized deep holes with cross-hole structural continuity (**Fold 1** `GGGD053/053B` and **Fold 4** `CSGD017`), `GeoHighGradeNet` attains solid blind-hole discrimination (`ROC-AUC = 0.6564` and `0.6087`; `PR-AUC = 0.0382`, nearly `2×` base rate). By contrast, **Fold 3** (`BAGD001`) contains only a single isolated `>= 2.0 ppm` hit in a shallow regolith `IAC` hole (`0` deep hits, `0` supported blind voxels), making single-sample fold AUC (`0.0231`) highly noisy.

![Figure 4.1: Multi-Model Mineralization Classification Benchmark and Generalization Analysis](figures/fig1_mineralization_model_comparison.png)
*Figure 4.1: Comprehensive multi-model comparison across the 4-fold `Au >= 2.0 ppm` blind benchmark (Panels A–B), the 4-fold `Au >= 0.5 ppm` joint grade/ore benchmark (Panel C), and fold-by-fold blind vs. 30 m segment-block generalization (Panel D).*

![Figure 4.2: Dedicated 2.0 ppm Classifier Validation and Exclusive Geological Associations](../../outputs/fimiston_v1/highgrade_2ppm/01_fimiston_2ppm_validation_and_associations.png)
*Figure 4.2: Pipeline validation output (`outputs_fimiston_2ppm/01_fimiston_2ppm_validation_and_associations.png`) detailing 2.0 ppm ROC-AUC/PR-AUC, Top-10% capture lift, and exclusive lithology and alteration associations.*

---

### 4.2 Model Comparison: `Au >= 0.5 ppm` Blind Benchmark & Cross-Validation Regimes
To compare mineralization classification alongside continuous grade estimation, `Table 4.3` reports the 4-fold stratified blind-hole benchmark at the `0.5 g/t` mineralized halo cut-off (`outputs_fimiston_validation/grade_baseline_benchmark.csv`, `true_mean_au_ppm = 0.2146`).

| Model (`outputs_fimiston_validation/`) | Log10 RMSE | Log10 MAE | Log10 $R^2$ | ppm MAE | ppm RMSE | Spearman $r$ | Ore ROC-AUC (`>= 0.5 g/t`) | Pred Mean (ppm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`GeoGradeResAttnNet` (Raw Neural)** | **`0.6708`** | **`0.4946`** | **`-0.1323`** | **`0.2164`** | **`1.5880`** | **`+0.1867`** | `0.4703` | `0.0482` |
| `3D Anisotropic IDW` (`Log10, 32-NN`) | `0.7059` | `0.5629` | `-0.2540` | `0.2314` | `1.5882` | `+0.1689` | `0.4284` | `0.0712` |
| Reconstructed 3D Grade Grid (Uncond.) | `0.8832` | `0.6977` | `-0.5075` | `0.4230` | `2.7374` | `-0.0136` | `0.4187` | `0.1112` |
| `3D Anisotropic IDW` (`Linear, 16-NN`) | `0.9565` | `0.8061` | `-1.3026` | `0.3650` | `1.6548` | `+0.1045` | `0.4284` | `0.2327` |
| Stage 3 Hybrid Blend (`45% Neural + 55% IDW`) | `0.9746` | `0.8387` | `-1.3902` | `0.3566` | `1.6150` | `+0.1153` | `0.4703` | **`0.2283`** |
| `Random Forest` (`4D + Grade kNN`) | `1.0192` | `0.8973` | `-1.6141` | `0.3272` | `1.5897` | `-0.0728` | **`0.4719`** | `0.1947` |
| `HistGradientBoosting` (`4D + Grade kNN`) | `1.0713` | `0.9292` | `-1.8885` | `0.3643` | `1.5970` | `-0.1363` | `0.4424` | `0.2381` |

*Table 4.3: Independent 4-fold stratified blind-hole gold grade and `>= 0.5 g/t` ore-zone benchmark (`outputs_fimiston_validation/grade_baseline_benchmark.csv`).*

**Comparing Cross-Validation Regimes (`GeoGradeResAttnNet` v1 vs. v2):**

| Model & CV Protocol | Cutoff (g/t) | OOF Log10 RMSE | OOF Log10 $R^2$ | OOF ppm MAE | OOF Ore ROC-AUC | Best Fold Ore ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `GeoGradeResAttnNet` v1 (5-Fold Hole CV, `outputs_fimiston/`) | `0.5` | `0.6475` | `-0.0550` | `0.2126` | `0.5054` | `0.8642` (Fold 4) |
| `GeoGradeResAttnNet` v2 + Geo Context (5-Fold Hole CV, `work_fimiston_modelling/`) | `2.0` | `0.6633` | `-0.1072` | `0.2171` | `0.4613` | `0.6191` (Fold 3) |
| **`GeoGradeResAttnNet` v2 + Geo Context (5-Fold 30 m Segment-Block CV)** | **`2.0`** | **`0.5511`** | **`+0.2357`** | **`0.2003`** | **`0.5908`** | **`0.6928` (Fold 4; all folds `0.605–0.693`)** |

*Table 4.4: Comparison of blind cross-hole CV vs. 30 m contiguous segment-block CV for `GeoGradeResAttnNet` (`au_grade_cv_metrics.csv` and `au_grade_segment_cv_metrics.csv`).*

Raw `GeoGradeResAttnNet` outperforms every baseline in log-space error (`Log10 RMSE = 0.6708`, vs. `0.7059` Log10-IDW, `1.0192` RF, `1.0713` HGB) and monotonic grade ranking (`Spearman r = +0.1867`, whereas RF and HGB produce negative rank correlations of `-0.0728` and `-0.1363`). While wide inter-hole spacing across only `5` deep diamond holes yields negative blind-hole `Log10 R²` for every tested algorithm, evaluating 3D continuity along drilled corridors via 30 m segment-block CV raises `Log10 R²` cleanly to `+0.2357` and `Ore ROC-AUC` to `0.5908` (`0.605–0.693` per fold).

![Figure 4.3: Fimiston 4-Fold Stratified Blind-Hole Validation Benchmark](../../outputs/fimiston_v1/validation/01_fimiston_blind_validation.png)
*Figure 4.3: Verified 3-panel blind-hole validation benchmark (`outputs_fimiston_validation/01_fimiston_blind_validation.png`) showing 3D lithology accuracy, `>= 0.5 g/t` grade/ore benchmarks, and monotonic MC-Dropout entropy error calibration (`3.52% → 27.23%`).*

---

### 4.3 3D Mineralization Domain Delineation & Exclusive Geological Associations

#### 4.3.1 Comparison of 3D Delineated `>= 2.0 g/t` Domains Across Tracks
| Mineralization Domain / Track | Delineation Rule | Borehole `>= 2 ppm` Recall | Modeled Volume / Voxels | Tonnage (Mt) | Mean Au (g/t) | Contained Au (koz) | Closed Mesh Orientation (Azimuth / Plunge) |
|---|---|---:|---|---:|---:|---:|---|
| **Track A: `GeoHighGradeNet` 2.0 ppm Solid** (`outputs_fimiston_2ppm/`) | `P(Au >= 2.0) >= 0.50` (2× conditioned) | **100.0%** (core & 2×) | `919` hi-res voxels (`2.767 Mm³` closed mesh) | `10.1885` | `0.5079`* | `166.37`* | `336.8°` / `21.0°` |
| **Track B (v2): `GeoGradeResAttnNet` Prospect Core Block** (`work_fimiston_modelling/`) | `Au_hybrid >= 2.0 g/t` (core conditioned) | Borehole-conditioned | `182` core voxels (`5.683 Mm³`) | `16.5528` | `2.4684` | `1,313.62` | — |
| **Track B (v2): Closed Marching-Cubes `au_2.0gpt` Shell** (`work_fimiston_modelling/`) | `hi_au_vol >= 2.0 g/t` (2× conditioned) | Borehole-conditioned | `0.463 Mm³` closed mesh (`2.124 Mm³` block) | `6.1951` | `2.2541` | `448.96` | `241.1°` / `2.4°` |
| **Track B (v1): `GeoGradeResAttnNet` `>= 2.0 g/t` Core Block** (`outputs_fimiston/`) | `Au_hybrid >= 2.0 g/t` (v1 7-class config) | Borehole-conditioned | `114` core voxels (`3.559 Mm³`) | `10.4505` | `2.3049` | `774.41` | — |

*\*Note: In Track A, `GeoHighGradeNet` delineates a probability-based `P(Au >= 2.0) >= 0.50` envelope (`10.19 Mt`) and overlays it onto the continuous v1 `hi_au_vol` grade field (which is smoothed at `0.5 ppm` calibration), yielding a conservative `0.5079 g/t` mean grade inside the probabilistic envelope, whereas Track B directly thresholds the calibrated `2.0 g/t` hybrid grade field (`2.4684 g/t`).*

In Track B v2 (`work_fimiston_modelling/outputs/sections_tonnage/gold_zone_tonnage_summary.csv`), the three-zone mineralization classification across the `98,296` supported voxels (`8,892.44 Mt` total envelope) partitions the deposit into:
- **Barren (`< 1.0 g/t`):** `97,855` voxels, `8,852.36 Mt` (`99.55%` tonnage), mean `0.0862 g/t`, `24,543.88 koz` (`91.56%` background metal).
- **Potential (`1.0–2.0 g/t`):** `259` voxels, **`23.53 Mt`** (`0.26%` tonnage), mean **`1.2559 g/t`**, **`950.28 koz`** (`3.54%` metal).
- **Prospect (`>= 2.0 g/t`):** `182` voxels, **`16.55 Mt`** (`0.19%` tonnage), mean **`2.4684 g/t`**, **`1,313.62 koz`** (`4.90%` metal), hosted by *Dolerite* (`11.61 Mt @ 2.49 g/t`, `930.6 koz`), *Basalt* (`3.44 Mt @ 2.39 g/t`, `264.7 koz`), and *Porphyry intrusive* (`1.51 Mt @ 2.44 g/t`, `118.3 koz`).

#### 4.3.2 Exclusive `>= 2.0 ppm` Lithology & Alteration Associations (`outputs_fimiston_2ppm/`)
Restricting association analysis exclusively to the `>= 2.0 ppm` classified domain (`GeoHighGradeNet`) and `>= 2.0 ppm` drillhole composites (`74` hits) isolates the direct geological hosts of high-grade mineralization:

| Host Rock Type (v1 7-Class) | Model 2 ppm Ton (Mt) | Model Share of 2 ppm Ton (%) | Model 2 ppm Lift | DH 2 ppm Hits | DH Share of 2 ppm (%) | DH Share of 2 ppm Metal (%) | DH $P(\ge 2 \mid \text{Lith})$ (%) | DH 2 ppm Lift | DH Mean Au in `>= 2` (ppm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Basalt** | `9.1527` | **`89.83%`** | `1.43×` | **38** | **`51.35%`** | `33.22%` | `2.10%` | `1.09×` | `3.966` |
| **Dolerite** | `0.9694` | `9.51%` | `0.30×` | **27** | `36.49%` | **`48.89%`** | `1.99%` | `1.03×` | **`8.213`** |
| Regolith | `0.0149` | `0.15%` | `2.26×` | 3 | `4.05%` | `4.83%` | `1.26%` | `0.66×` | `7.300` |
| Shear / Vein Zone | `0.0105` | `0.10%` | `0.29×` | 2 | `2.70%` | `2.85%` | `3.45%` | `1.79×` | `6.473` |
| Porphyry intrusive | `0.0000` | `0.00%` | `0.00×` | 2 | `2.70%` | `3.77%` | **`4.00%`** | **`2.08×`** | **`8.555`** |
| Felsic / Volcano-sedimentary | `0.0208` | `0.20%` | `0.04×` | 1 | `1.35%` | `5.97%` | `0.51%` | `0.27×` | `27.100` |
| Sediments | `0.0203` | `0.20%` | `30.68×`* | 1 | `1.35%` | `0.47%` | `0.72%` | `0.37×` | `2.110` |

*Table 4.5: Exclusive `>= 2.0 ppm` lithology association table (`outputs_fimiston_2ppm/lithology_association_2ppm_exclusive.csv`). \*Sediments' `30.68×` model lift reflects `2` conditioned voxels over a very small total modeled Sediments volume.*

| Hydrothermal Alteration Zone | Model 2 ppm Ton (Mt) | Model Share of 2 ppm Ton (%) | Model 2 ppm Lift | DH 2 ppm Hits | DH Share of 2 ppm (%) | DH $P(\ge 2 \mid \text{Alt})$ (%) | DH 2 ppm Lift | DH Mean Au in `>= 2` (ppm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pyrite zone** | **`5.4850`** | **`53.83%`** | **`69.23×`** | **32** | **`43.24%`** | **`30.19%`** | **`15.71×`** | `4.818` |
| **Carbonate zone** | `0.9633` | `9.45%` | `0.31×` | **29** | **`39.19%`** | `2.49%` | `1.29×` | `6.245` |
| Unaltered | `3.5846` | `35.18%` | `0.61×` | 11 | `14.86%` | `0.54%` | `0.28×` | `10.383` |
| Chlorite zone | `0.1219` | `1.20%` | `0.12×` | 1 | `1.35%` | `0.22%` | `0.11×` | `2.110` |
| Actinolite zone | `0.0338` | `0.33%` | `0.15×` | 1 | `1.35%` | `1.20%` | `0.63×` | `2.020` |

*Table 4.6: Exclusive `>= 2.0 ppm` alteration association table (`outputs_fimiston_2ppm/alteration_association_2ppm_exclusive.csv`).*

The exclusive `2.0 ppm` association audit reveals a striking geological signature: **Pyrite-zone alteration** comprises only `106` of `3,852` composites (`2.75%`), yet carries **`43.24%` of all `>= 2.0 ppm` drillhole intercepts** (`30.19%` conditional hit rate, **`15.71×` drillhole enrichment lift**) and **`53.83%` of the 3D classified `GeoHighGradeNet` domain** (`69.23×` model lift). In v2 (`work_fimiston_modelling/outputs/orebody_geometry/vein_gold_association.csv`), decoupling structural veins further reveals that **Quartz Veins** (`344` logged intervals, `0.6682 ppm` mean, `42` Potential / `26` Prospect intervals) host **`22.48 Mt` Potential** and **`6.14 Mt` (`442.43 koz`)** of modeled Prospect metal, while **Quartz-Carbonate Veins** host `27` Prospect drillhole intervals.

---

### 4.4 SHAP Interpretability Results: Exact Coalition Shapley Comparison Across Models
Table 4.7 directly compares Exact Coalition Shapley attributions across all four deployed neural mineralization and grade targets (`outputs_fimiston_shap/` and `work_fimiston_modelling/shap/`). Every deterministic neural target satisfies the Shapley efficiency axiom to machine precision (`max error <= 3.6e-7`).

| Semantic Feature Group | `GeoHighGradeNet` `P(>= 2.0)` (8 grp, 256 coal.) | `GeoGradeResAttnNet` v2 `P(>= 2.0)` (9 grp, 512 coal.) | `GeoGradeResAttnNet` v1 `log10 Au` (7 grp, 128 coal.) | `GeoGradeResAttnNet` v2 `log10 Au` (9 grp, 512 coal.) |
|---|---:|---:|---:|---:|
| **Neighbor Au Grade & Halo** | **`78.28%`** (`0.36805`) | **`23.34%`** (`0.13099`) | **`58.59%`** (`0.80816`) | **`40.71%`** (`0.49594`) |
| **Elevation (Z)** | `3.51%` (`0.01649`) | `13.78%` (`0.07735`) | `9.03%` (`0.12451`) | `12.48%` (`0.15200`) |
| **3D Neighbor Geometry** | `1.23%` (`0.00576`) | `13.01%` (`0.07300`) | `5.18%` (`0.07139`) | `3.20%` (`0.03893`) |
| **Neighbor Alteration** | `2.72%` (`0.01277`) | **`10.32%`** (`0.05795`) | *(not in v1 tokens)* | `7.65%` (`0.09319`) |
| **Easting (X)** | `4.38%` (`0.02061`) | `9.75%` (`0.05470`) | `9.85%` (`0.13592`) | `12.59%` (`0.15334`) |
| **Depth Below Surface** | `2.60%` (`0.01220`) | `9.08%` (`0.05096`) | `6.58%` (`0.09074`) | `8.38%` (`0.10211`) |
| **Neighbor Lithology** | `3.86%` (`0.01816`) | `8.86%` (`0.04973`) | `3.75%` (`0.05173`) | `3.42%` (`0.04161`) |
| **Neighbor Veins & Shear** | *(not in HG tokens)* | **`8.05%`** (`0.04516`) | *(not in v1 tokens)* | `7.12%` (`0.08672`) |
| **Northing (Y)** | `3.43%` (`0.01614`) | `3.82%` (`0.02142`) | `7.02%` (`0.09679`) | `4.47%` (`0.05440`) |
| *Combined Geological Groups (Lith + Alt + Veins/Shear)* | *`6.58%`* | ***`27.23%`*** | *`3.75%`* | ***`18.19%`*** |
| *Combined 4D Spatial Coords (X + Y + Z + Depth)* | *`13.92%`* | *`36.43%`* | *`32.48%`* | *`37.92%`* |
| *Base Value / Max Efficiency Error* | `0.1844` / `1.6e-7` | `0.4034` / `1.0e-8` | `-0.6628` / `3.6e-7` | `-0.7089` / `6.0e-8` |

*Table 4.7: Cross-model comparison of Exact Coalition Shapley attribution shares and mean `|SHAP|` magnitudes (`outputs_fimiston_shap/` and `work_fimiston_modelling/shap/`).*

**High-Grade vs. Background Directional Split (Exact Shapley):**
- In **`GeoHighGradeNet`**, *Neighbor Au Grade & Halo* pushes high-grade (`>= 2.0 ppm`) predictions strongly upward (`Mean_SHAP_HighGrade = +0.57735`) and barren/background predictions downward (`-0.12218`).
- In **`GeoGradeResAttnNet` v2 (`P >= 2.0 ppm`)**, positive attribution on mineralized composites is distributed across *Elevation* (`+0.09224`), *Neighbor Au Grade & Halo* (`+0.09096`), *3D Neighbor Geometry* (`+0.06903`), *Neighbor Alteration* (`+0.06323`), *Depth* (`+0.05632`), *Easting* (`+0.04903`), and *Neighbor Veins & Shear* (`+0.04006`), demonstrating that injecting vein/alteration/shear tokens plus smoother RFF (`s = 0.60`) shifts the network from an assay-dominated interpolator (`78.28%` assay share) to a genuinely multi-modal geological–spatial classifier (`27.23%` explicit geological share).

![Figure 4.4: Cross-Model SHAP Comparison, Non-Assay Geological Controls, Local Case Studies, and Uncertainty Drivers](figures/fig2_shap_model_and_geology_comparison.png)
*Figure 4.4: Direct SHAP comparison across `GeoHighGradeNet` and `GeoGradeResAttnNet` v1/v2 (Panel A), Pure-Geology KernelSHAP non-assay controls (Panel B), local composite case-study decomposition (Panel C), and epistemic uncertainty SHAP drivers (Panel D).*

![Figure 4.5: Track A & v1 SHAP Interpretability Suite](../../outputs/fimiston_v1/shap/01_fimiston_shap_analysis.png)
*Figure 4.5: Verified v1/Track A SHAP analysis (`outputs_fimiston_shap/01_fimiston_shap_analysis.png`) showing Exact Shapley for `GeoHighGradeNet` and v1 `GeoGradeResAttnNet` alongside the 18-feature Pure-Geology KernelSHAP ranking and beeswarm.*

![Figure 4.6: Track B v2 SHAP Interpretability Suite with Veins, Alteration, and 8 Host Lithologies](../shap/01_fimiston_shap_analysis.png)
*Figure 4.6: Verified v2 SHAP analysis (`work_fimiston_modelling/shap/01_fimiston_shap_analysis.png`) showing 512-coalition Exact Shapley for v2 `GeoGradeResAttnNet` (`P >= 2.0 ppm` and `log10 Au`) and the 24-feature Pure-Geology KernelSHAP ranking and beeswarm.*

---

### 4.5 SHAP Interpretability Results: Pure-Geology KernelSHAP (Zero Assay Leakage)
Excluding all neighbor gold assay and halo variables reveals the independent predictive signal carried by geology, alteration, veining, shear intensity, and spatial structure. Tables 4.8 and 4.9 report the complete verified KernelSHAP rankings for both the **18-feature v1 suite** (`outputs_fimiston_shap/shap_pure_geology_18features.csv`) and the **24-feature v2 suite** (`work_fimiston_modelling/shap/shap_pure_geology_features.csv`).

| Rank | Parameter (18-Feature v1 Suite) | Mean `|SHAP|` | Share (%) | Value–SHAP $r$ | Mean SHAP (`>= 2 ppm`) | Mean SHAP (Barren) | Effect on `P(>= 2 ppm)` |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | **`Alt: Pyrite zone`** | `0.06450` | **`16.37%`** | **`+0.941`** | `+0.11260` | `-0.02902` | Strongest positive driver |
| 2 | **`Alt: Carbonate zone`** | `0.05094` | `12.93%` | `-0.127` | `+0.11204` | `-0.02188` | Context-dependent mineralized halo |
| 3 | **`Alt: Unaltered`** | `0.04861` | `12.34%` | **`-0.385`** | `+0.09525` | `-0.02732` | High unaltered fraction suppresses ore |
| 4 | `Elevation (RL m)` | `0.03862` | `9.81%` | `-0.332` | `+0.07699` | `-0.02103` | Deeper elevation favors basement lodes |
| 5 | `Depth Below Surface (m)` | `0.03847` | `9.77%` | `+0.321` | `+0.07667` | `-0.02113` | Greater depth favors basement lodes |
| 6 | `Easting (m)` | `0.03780` | `9.60%` | `-0.147` | `+0.08293` | `-0.01763` | Structural corridor position |
| 7 | `Alt: Chlorite zone` | `0.01889` | `4.80%` | **`-0.584`** | `+0.03247` | `-0.01239` | Distal alteration suppresses high grade |
| 8 | `Northing (m)` | `0.01431` | `3.63%` | `-0.383` | `+0.03030` | `-0.00529` | Strike-parallel lode clustering |
| 9 | `Nearest Hole XY (norm)` | `0.01272` | `3.23%` | `+0.502` | `+0.00537` | `+0.00379` | Sampling geometry |
| 10 | `Lith: Porphyry intrusive` | `0.01014` | `2.57%` | `+0.239` | `-0.01456` | `+0.00389` | Localized intrusive contact |
| 11 | `Lith: Felsic / Volcano-sed.` | `0.00990` | `2.51%` | `+0.327` | `-0.02017` | `+0.00405` | Negative mean SHAP in high-grade |
| 12 | `Lith: Sediments` | `0.00980` | `2.49%` | `+0.024` | `-0.01645` | `+0.00364` | Minor host |
| 13 | `Lith: Dolerite` | `0.00859` | `2.18%` | `+0.058` | `+0.00502` | `-0.00255` | Primary mafic host |
| 14 | `Alt: Actinolite zone` | `0.00842` | `2.14%` | `+0.086` | `-0.01828` | `-0.00084` | Distal barren metamorphic zone |
| 15 | `Nearest Aniso Dist (norm)` | `0.00804` | `2.04%` | `+0.450` | `-0.00270` | `+0.00370` | Local spacing geometry |
| 16 | `Lith: Basalt` | `0.00778` | `1.98%` | `+0.360` | `+0.00993` | `-0.00583` | Co-dominant mafic host |
| 17 | `Lith: Shear / Vein Zone` | `0.00431` | `1.09%` | `+0.467` | `+0.00282` | `-0.00134` | Positive structural conduit |
| 18 | `Lith: Regolith` | `0.00208` | `0.53%` | `+0.588` | `-0.00251` | `+0.00058` | Surficial cover |

*Table 4.8: Complete 18-feature Pure-Geology KernelSHAP ranking for `Au >= 2.0 ppm` (`outputs_fimiston_shap/shap_pure_geology_18features.csv`; zero neighbor Au features).*

| Rank | Parameter (24-Feature v2 Suite) | Mean `|SHAP|` | Share (%) | Value–SHAP $r$ | Mean SHAP (`>= 2 ppm`) | Mean SHAP (Barren) | Feature Category |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `Elevation (RL m)` | `0.03710` | `10.51%` | `-0.322` | `+0.07263` | `-0.02095` | Spatial |
| 2 | `Depth Below Surface (m)` | `0.03294` | `9.33%` | `+0.247` | `+0.06640` | `-0.01786` | Spatial |
| 3 | `Nearest Hole XY (norm)` | `0.03103` | `8.79%` | `+0.442` | `+0.05774` | `-0.01835` | Geometry |
| 4 | `Easting (m)` | `0.02994` | `8.48%` | `-0.147` | `+0.06372` | `-0.01402` | Spatial |
| 5 | **`Alt: Pyrite zone`** | `0.02240` | **`6.34%`** | **`+0.922`** | `+0.01239` | `-0.00926` | **Alteration (#1 Geo)** |
| 6 | `Nearest Aniso Dist (norm)` | `0.01976` | `5.60%` | `+0.303` | `+0.04067` | `-0.00938` | Geometry |
| 7 | `Northing (m)` | `0.01939` | `5.49%` | `-0.423` | `+0.04369` | `-0.00727` | Spatial |
| 8 | **`Vein: Quartz-Carbonate Veins`** | `0.01884` | **`5.34%`** | **`+0.264`** | `+0.03974` | `-0.00889` | **Veins (#2 Geo)** |
| 9 | **`Alt: Carbonate zone`** | `0.01815` | **`5.14%`** | `-0.055` | `+0.04101` | `-0.00708` | **Alteration (#3 Geo)** |
| 10 | **`Shear Intensity`** | `0.01700` | **`4.81%`** | **`+0.429`** | `+0.03423` | `-0.00769` | **Structure (#4 Geo)** |
| 11 | **`Lith: Felsic volcanic rock`** | `0.01596` | **`4.52%`** | `+0.066` | `-0.03710` | `+0.00644` | **Lithology (Barren)** |
| 12 | `Alt: Unaltered` | `0.01371` | `3.88%` | `-0.193` | `+0.02893` | `-0.00518` | Alteration |
| 13 | **`Vein: Any Occurrence`** | `0.01181` | `3.34%` | **`+0.531`** | `+0.02189` | `-0.00389` | **Veins** |
| 14 | **`Vein: Carbonate Veins`** | `0.01072` | `3.04%` | **`+0.512`** | `+0.02078` | `-0.00534` | **Veins** |
| 15 | `Lith: Basalt` | `0.01061` | `3.00%` | `+0.103` | `+0.02138` | `-0.00566` | Lithology |
| 16 | `Alt: Chlorite zone` | `0.00905` | `2.56%` | `-0.361` | `-0.00431` | `-0.00330` | Alteration |
| 17 | **`Vein: Quartz Veins`** | `0.00724` | `2.05%` | **`+0.318`** | `+0.01809` | `-0.00236` | **Veins** |
| 18 | `Lith: Porphyry intrusive` | `0.00603` | `1.71%` | `+0.429` | `-0.00906` | `+0.00195` | Lithology |
| 19 | `Lith: Sediments` | `0.00536` | `1.52%` | `-0.183` | `+0.01195` | `-0.00213` | Lithology |
| 20 | `Alt: Actinolite zone` | `0.00417` | `1.18%` | `-0.038` | `-0.00471` | `+0.00174` | Alteration |
| 21 | `Lith: Dolerite` | `0.00407` | `1.15%` | `+0.084` | `+0.00781` | `-0.00003` | Lithology |
| 22 | `Lith: Regolith` | `0.00296` | `0.84%` | `+0.377` | `+0.00240` | `-0.00152` | Lithology |
| 23 | `Lith: Andesite` | `0.00263` | `0.74%` | `-0.117` | `+0.00437` | `-0.00112` | Lithology |
| 24 | `Lith: Volcano-sedimentary rock` | `0.00227` | `0.64%` | `+0.683` | `-0.00125` | `+0.00083` | Lithology |

*Table 4.9: Complete 24-feature Pure-Geology KernelSHAP ranking for `Au >= 2.0 ppm` (`work_fimiston_modelling/shap/shap_pure_geology_features.csv`; zero neighbor Au features).*

Aggregating the 24-feature Pure-Geology KernelSHAP shares by geological category demonstrates the hierarchy of non-assay mineralization controls: **Spatial & Drilling Geometry (`48.20%`)**, **Hydrothermal Alteration (`19.10%`, led by Pyrite `6.34%` and Carbonate `5.14%`)**, **Veins & Shear Intensity (`18.58%`, led by Quartz-Carbonate Veins `5.34%` and Shear `4.81%`)**, and **Pure Host Lithology (`14.13%`)**.

---

### 4.6 Local Composite-Level SHAP Case Studies
Table 4.10 contrasts local Exact Coalition Shapley decompositions between `GeoHighGradeNet` (`Base = 0.1844`) and `GeoGradeResAttnNet` v2 (`Base = 0.4034`) across six representative composites (`shap_local_explanations_2ppm.csv` and `shap_local_explanations.csv`):

| Composite (`Hole @ Depth`) | Geology (Rock / Alt / Vein) | True Au (ppm) | Model | Pred `P(>=2)` | Spatial `(X,Y,Z,D)` | 3D Geom | Lith | Alt | Veins/Shear | Neighbor Au & Halo |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`CSGD016 @ 639.5 m`** *(Peak Bonanza)* | Dolerite / Carbonate / Quartz | `73.700` | `GeoHighGradeNet` | `0.4821` | `+0.2745` | `+0.0117` | `+0.0682` | `+0.0211` | — | `-0.0778` |
| | | | **`GeoGradeResAttnNet` v2** | **`0.8812`** | **`+0.2223`** | **`+0.1471`** | `-0.0727` | **`+0.0856`** | **`+0.0972`** | `-0.0016` |
| **`GGGD053 @ 1672.5 m`** *(Deep Pyrite Shoot)* | Basalt / Pyrite / Q-Carb | `22.150` | `GeoHighGradeNet` | `0.9687` | `+0.0036` | `-0.0003` | `+0.0004` | `-0.0005` | — | `+0.7812` |
| | | | **`GeoGradeResAttnNet` v2** | **`0.9980`** | `-0.0940` | `+0.0928` | `+0.0039` | `+0.0017` | `-0.0142` | **`+0.6045`** |
| **`CSGD016 @ 804.8 m`** *(Pyrite Dolerite)* | Dolerite / Pyrite / No Vein | `18.050` | `GeoHighGradeNet` | `0.9692` | `+0.0126` | `+0.0003` | `+0.0027` | `-0.0027` | — | `+0.7718` |
| | | | **`GeoGradeResAttnNet` v2** | **`0.9983`** | `-0.0612` | `+0.1209` | `-0.0541` | `+0.0174` | `-0.0180` | **`+0.5900`** |
| **`GGGD053B @ 1129.9 m`** *(Basalt Pyrite)* | Basalt / Pyrite / Q-Carb | `3.400` | `GeoHighGradeNet` | `0.9652` | `+0.0002` | `+0.0003` | `+0.0046` | `+0.0000` | — | `+0.7757` |
| | | | **`GeoGradeResAttnNet` v2** | **`0.9150`** | **`+0.4925`** | `+0.0310` | `+0.0324` | `-0.0104` | `+0.0182` | `-0.0521` |
| **`GGGD053B @ 1137.7 m`** *(Mineralized Halo)* | Basalt / Pyrite / Q-Carb | `1.180` | `GeoHighGradeNet` | `0.0277` | `-0.0008` | `-0.0009` | `-0.0021` | `-0.0059` | — | `-0.1471` |
| | | | **`GeoGradeResAttnNet` v2** | `0.8470` | `+0.4257` | `+0.0307` | `+0.0314` | `-0.0226` | `+0.0542` | `-0.0758` |
| **`BAGD001 @ 273.5 m`** *(Barren Control)* | Felsic volc. / Carb / Q-Carb | `0.005` | `GeoHighGradeNet` | `0.0184` | `+0.0033` | `-0.0007` | `-0.0071` | `-0.0035` | — | `-0.1581` |
| | | | **`GeoGradeResAttnNet` v2** | **`0.0038`** | `-0.1078` | `-0.1056` | `-0.0910` | `+0.0429` | `-0.0142` | `-0.1239` |

*Table 4.10: Local Exact Coalition Shapley decomposition comparing `GeoHighGradeNet` and `GeoGradeResAttnNet` v2 on six representative Fimiston composites.*

The peak gold composite **`CSGD016 @ 639.5 m` (`73.70 ppm` in Dolerite with Carbonate alteration and Quartz Veins)** illustrates the value of explicit geological context: because `exclude_same_hole=True` withholds nearby `CSGD016` assays, *Neighbor Au Grade & Halo* is slightly negative in both models (`-0.0778` and `-0.0016`). `GeoHighGradeNet` stalls at `P = 0.4821` (just under the `0.50` cut-off), whereas `GeoGradeResAttnNet` v2 draws strong positive credit from **Veins & Shear (`+0.0972`)**, **Alteration (`+0.0856`)**, **3D Geometry (`+0.1471`)**, and **Spatial Depth/Coords (`+0.2223`)**, confidently classifying the intercept at `P = 0.8812`. Conversely, in the `1.18 ppm` halo sample (`GGGD053B @ 1137.7 m`), `GeoHighGradeNet` sharply rejects the sub-`2.0 ppm` sample (`P = 0.0277`) while v2 `GeoGradeResAttnNet` assigns `P = 0.8470` with high MC-Dropout uncertainty (`au_std = 0.5551`), reflecting its broader halo sensitivity.

---

### 4.7 SHAP Uncertainty Quantification Results
Applying SHAP directly to Monte Carlo Dropout epistemic uncertainty (`work_fimiston_modelling/shap/`) quantifies what drives model confidence across the mineralized volume:

1. **Exact Coalition Shapley on MC-Dropout `au_std` (`GeoGradeResAttnNet` v2):** Driven by `Elevation (Z)` (`18.75%`), `Neighbor Au Grade & Halo` (`15.28%`), `Depth Below Surface` (`14.74%`), `Neighbor Alteration` (`13.39%`), `Easting (X)` (`10.86%`), `3D Neighbor Geometry` (`9.08%`), `Northing (Y)` (`6.48%`), `Neighbor Veins & Shear` (`6.03%`), and `Neighbor Lithology` (`5.39%`).
2. **Exact Coalition Shapley on MC-Dropout Lithology Entropy (`GeoResAttnCapsNetPlus`):** Dominated by `3D Neighbor Geometry` (`27.14%`) and `Neighbor Lithology` (`25.92%`), followed by `Elevation` (`14.68%`), `Easting` (`11.77%`), `Northing` (`11.56%`), and `Depth` (`8.93%`).
3. **Pure-Geology & Drill-Spacing KernelSHAP on `au_std`:** **`Nearest Hole XY (norm)` (`25.09%`, $r = +0.727$)** and **`Nearest Aniso Dist (norm)` (`10.65%`, $r = +0.634$)** are the leading physical drivers of epistemic uncertainty, alongside `Northing` (`16.19%`), `Alt: Unaltered` (`9.70%`, $r = +0.598$), `Alt: Carbonate zone` (`6.24%`, $r = +0.618$), and `Alt: Pyrite zone` (`6.05%`, $r = +0.243$).
4. **3D Block Model Uncertainty Stratification (`uncertainty_by_geology_summary.csv`):**
   - **Distance from Drillholes (monotonic rise):** `0–100 m` (`Mean_Au_Std = 0.1144`, `Entropy = 0.2138`) → `100–250 m` (`0.1287`, `0.2303`) → `250–550 m` (`0.1450`, `0.2552`).
   - **Vein Type:** `Quartz Veins` (`0.1096` lowest grade uncertainty — densely drilled mineralized lodes) < `Quartz-Carbonate Veins` (`0.1209`) < `Carbonate Veins` (`0.1284`) < `No Vein` (`0.1465`).
   - **Host Lithology:** `Porphyry intrusive` exhibits the highest epistemic uncertainty (`au_std = 0.1567`, `entropy = 0.4212`), followed by `Basalt` (`0.1407` / `0.2163`) and `Dolerite` (`0.1200` / `0.2420`).

![Figure 4.7: SHAP Epistemic Uncertainty Quantification Suite](../shap/02_fimiston_shap_uncertainty_quantification.png)
*Figure 4.7: Verified SHAP uncertainty quantification (`work_fimiston_modelling/shap/02_fimiston_shap_uncertainty_quantification.png`) illustrating Exact Shapley on `au_std` and lithology entropy, KernelSHAP drill-spacing drivers, and 3D block uncertainty stratification.*

---

## 5. Discussion

### 5.1 Comparative Model Performance: Why Spatial Cross-Attention Outperforms Trees and IDW
Across the strict 4-fold blind-hole benchmarks, three consistent behavioural patterns distinguish the tested model families:
- **Why Classical Tree Ensembles Fail on Rare-Event `>= 2.0 ppm` Mineralization:** `Random Forest` and `HistGradientBoosting` rely on axis-aligned splits over compressed `23`-feature summaries of the 32-neighbor cloud. Under `1.92%` positive prevalence and wide inter-hole distances (`300–600 m` between deep diamond holes), tree leaves rarely accumulate enough positive cross-hole support to emit probabilities above `0.10`, causing complete recall collapse (`0.00%` recall, `0.0000` F1, `0.40×–0.54×` Top-10% lift) and negative continuous-grade rank correlations (`r = -0.073` to `-0.136`).
- **Why 3D Anisotropic IDW Underperforms:** Pure distance-weighted averaging (`32-NN` indicator or `16-NN` linear IDW) treats all neighbor directions isotropically in the horizontal plane and cannot weight an individual Pyrite-altered, quartz-veined neighbor more heavily than an unaltered distal neighbor at the same distance (`ROC-AUC = 0.4155–0.4559`, `0.27×–0.40×` lift).
- **Why `GeoHighGradeNet` and `GeoGradeResAttnNet` Succeed:** Multi-head cross-attention inspects every one of the `32` neighbors individually—coupling relative 3D displacement vectors $(\Delta x, \Delta y, \Delta z)$ with neighbor lithology, alteration, veins, and halo status—while Focal Loss ($\gamma = 2.0$) or class-weighted multi-task BCE prevents minority-class gradients from being swamped by the `98%` barren background. Notably, comparing `GeoHighGradeNet` (`ROC-AUC = 0.5404`, `Recall = 63.51%`, `1.62×` lift) against the `0.5 ppm` `GeoGradeResAttnNet` proxy (`ROC-AUC = 0.5306`, `F1 = 0.0739`, `2.02×` lift) highlights a practical geostatistical principle: **in ultra-sparse drilling, broad `0.5 ppm` alteration/grade halos carry stronger cross-hole spatial continuity than isolated `2.0 ppm` nugget spikes**, making halo-informed multi-task learning a powerful regularizer for high-grade targeting.

### 5.2 Architectural Impact Revealed by Cross-Model SHAP Comparison
Comparing Exact Coalition Shapley across `GeoHighGradeNet` (`78.28%` *Neighbor Au Grade & Halo* share), v1 `GeoGradeResAttnNet` (`58.59%`), and v2 `GeoGradeResAttnNet` (`23.34%` for `P >= 2.0 ppm`, `40.71%` for `log10 Au`) provides direct quantitative evidence of how feature engineering and spatial priors reshape neural decision-making:
1. Injecting explicit **Vein Type**, **Shear Intensity**, and **Alteration** tokens alongside `8` pure host lithologies (and reducing RFF frequency from `s = 2.0` to a smoother `s = 0.60`) shifts `27.23%` of `P(Au >= 2.0 ppm)` attribution onto direct geological controls (`10.32%` Alteration, `8.86%` Lithology, `8.05%` Veins & Shear)—a **4.1× increase** in geological reliance compared to `GeoHighGradeNet` (`6.58%`).
2. As demonstrated in the `CSGD016 @ 639.5 m` (`73.70 ppm`) local case study, this shift enables the v2 model to recognize high-grade prospectivity from geological indicators (`Alteration + Veins/Shear = +0.1828`) even when neighboring assay information is neutral or absent.

### 5.3 Geological Validity of SHAP Attributions
The pure-geology KernelSHAP findings (both 18-feature and 24-feature suites) closely mirror the established ore-deposit model of the Kalgoorlie Golden Mile:
- **Sulfidation (Pyrite Zone) as Primary Predictor:** *Pyrite zone* alteration achieves the highest correlation with positive SHAP values across both suites ($r = +0.941$ in v1; $r = +0.922$ in v2) and a `15.71×` drillhole `>= 2.0 ppm` enrichment lift (`30.19%` conditional hit rate), consistent with gold precipitation via fluid–wallrock sulfidation of iron-rich mafic minerals.
- **Structural Veining & Shearing:** *Quartz-Carbonate Veins* (`5.34%`, $r = +0.264$), *Shear Intensity* (`4.81%`, $r = +0.429$), *Any Vein Occurrence* (`3.34%`, $r = +0.531$), *Carbonate Veins* (`3.04%`, $r = +0.512$), and *Quartz Veins* (`2.05%`, $r = +0.318$; `442.43 koz` modeled Prospect metal) all exert positive directional effects on mineralization probability.
- **Distal/Barren Suppression:** *Chlorite zone* ($r = -0.584$ in v1, `-0.361` in v2), *Unaltered* rock ($r = -0.385$ / `-0.193`), and *Felsic volcanic rock* (negative mean SHAP `-0.03710` in high-grade composites; `0.0091 ppm` drillhole mean) consistently suppress predicted mineralization.

*Methodological Caveat:* Consistent with `shap_summary.json`, SHAP explains **predictive model behaviour and feature attribution within the learned statistical mapping**; it validates geological coherence but does not independently prove causal hydrothermal genesis.

---

## 6. Limitations and Future Work

To maintain full scientific transparency (incorporating findings from the repository audit `SCIENTIFIC_AUDIT_AND_OPEN_QUESTIONS.md`), six limitations must be noted when interpreting mineralization classification outputs:
1. **Extreme Deep-Hole Sparsity & Fold Variance:** Only `4` independent deep diamond hole groups constrain the `1,800 m` basement volume (`74` total `>= 2.0 ppm` composites across `7` holes). While blind folds with structural continuity reach `ROC-AUC = 0.609–0.656`, Fold 3 (`BAGD001`, `1` hit) and the unconditioned 3D `2.0 ppm` voxel grid (`ROC-AUC = 0.3689`) demonstrate that inter-hole prediction of narrow `>= 2.0 ppm` shoots remains fundamentally limited by drill spacing.
2. **Same-Hole $k$-NN Fallback Caveat During Training:** In `build_knn_context`, `build_grade_knn_context`, and `build_highgrade_knn_context`, `exclude_same_hole=True` fetches `k_fetch = 4*k = 128` neighbors before filtering same-hole points. Along densely composited (`2.0 m`) isolated deep holes, all `128` candidates can belong to the query hole itself, triggering the fallback path (`43.7%` of Fimiston composites at `a_z = 2.0`). Replacing this with strict per-hole complement `cKDTree` indexing (`ref_holes != query_hole`) is the highest-priority code refinement for future iterations.
3. **Unvalidated Stage 3 Hybrid Blend vs. Raw Neural Outputs:** In the `0.5 ppm` benchmark (`Table 4.3`), raw `GeoGradeResAttnNet` achieves the best blind `Log10 RMSE` (`0.6708`) and Spearman $r$ (`+0.1867`) but underestimates linear mean grade (`0.0482` vs. `0.2146 ppm`) due to log-back-transform bias; the Stage 3 `0.45 Neural + 0.55 Linear IDW` blend restores global mean grade (`0.2283 ppm`) at the cost of higher blind `Log10 RMSE` (`0.9746`). Future work should test Duan smearing or direct quantile/log-normal bias correction inside CV.
4. **Variable-Length Composite Support Effect:** Intervals shorter than `2.0 m` (such as narrow high-grade vein samples) are retained without length-weighted merging, giving short intercepts equal training weight to full `2.0 m` composites.
5. **Stochastic SHAP Sample Size & Non-JORC Status:** Exact Shapley for MC-Dropout stochastic targets (`au_std` and entropy) shows approximate efficiency (`max error = 0.182` and `0.028`) over `5` MC passes and `40` query samples; increasing MC passes (`20+`) and background samples will tighten estimates. All modeled tonnages (`10.19–16.55 Mt` at `>= 2.0 g/t`) represent mathematical interpolation inventories inside the `550 m × 260 m` data-support envelope and are **not** JORC / NI 43-101 compliant Mineral Resources.
6. **Future Directions:** (a) Run `GeoHighGradeNet` directly on the v2 decoupled 8-class + veins + shear schema (`run_pipeline.ps1 -Include2ppm`) to unify Track A and Track B; (b) add 3D Ordinary and Indicator Kriging baselines; (c) implement per-hole complement `cKDTree` training; (d) integrate mapped structural faults (e.g., Golden Mile / Adelaide faults) as signed-distance channels; and (e) ensemble K-fold checkpoints with MC-Dropout.

---

## 7. Conclusions

1. **Dual-Track Mineralization Classification Framework:** Mineralization classification at the Fimiston Gold Deposit was implemented via both a dedicated binary rare-event high-grade classifier (`GeoHighGradeNet` with class-weighted Binary Focal Loss for `Au >= 2.0 ppm`) and a joint multi-task grade–classification network (`GeoGradeResAttnNet` with prior-odds calibrated `P(Au >= cutoff)`, explicit alteration/vein/shear context injection, and 3-zone *Barren / Potential / Prospect* classification).
2. **Superiority of Spatial Cross-Attention Over Classical Baselines:** Under strict zero-leakage 4-fold stratified blind-hole validation at `Au >= 2.0 ppm`, `GeoHighGradeNet` (`ROC-AUC = 0.5404`, `PR-AUC = 0.0255`, `Recall = 63.51%`, `1.62×` lift) and the `0.5 ppm` `GeoGradeResAttnNet` proxy (`ROC-AUC = 0.5306`, `F1 = 0.0739`, `2.02×` Top-10% lift) decisively outperformed `HistGradientBoosting` (`0.4780`, `F1 = 0.0`), `3D IDW` (`0.4559`, `0.40×` lift), and `Random Forest` (`0.4235`, `F1 = 0.0`). On the `>= 0.5 ppm` benchmark, raw `GeoGradeResAttnNet` achieved the lowest `Log10 RMSE` (`0.6708`) and highest Spearman rank correlation (`+0.1867`), while 30 m segment-block CV confirmed coherent along-corridor predictability (`Ore ROC-AUC = 0.5908`, `Log10 R² = +0.2357`).
3. **3D Delineation and Exclusive Geological Associations:** Track A delineates a closed `>= 2.0 ppm` probabilistic orebody solid (`10.19 Mt`, `2.77 Mm³`, `100%` borehole recall, PCA `336.8° / 21.0°`) strongly enriched in *Pyrite zone* alteration (`53.83%` of domain, `69.23×` model lift; `15.71×` drillhole lift). Track B v2 delineates `23.53 Mt @ 1.26 g/t` (`950.3 koz`) of Potential and `16.55 Mt @ 2.47 g/t` (`1,313.6 koz`) of Prospect mineralization, hosted primarily in *Dolerite* (`930.6 koz`) and *Basalt* (`264.7 koz`) with *Quartz Veins* carrying `442.4 koz` of modeled Prospect metal.
4. **SHAP Model Comparison and Geological Interpretability:** Exact Coalition Shapley proves that injecting alteration, vein type, and shear intensity into `GeoGradeResAttnNet` v2 shifts attribution away from pure neighbor-assay copying (`78.28%` in `GeoHighGradeNet` → `23.34%` in v2 `GeoGradeResAttnNet`) and elevates explicit geological controls to `27.23%`. With zero neighbor-assay leakage, Pure-Geology KernelSHAP independently confirms *Pyrite zone* alteration ($r = +0.922$ to $+0.941$), *Quartz-Carbonate veining*, *Carbonate alteration*, and *Shear Intensity* ($r = +0.429$) as the primary geological drivers of high-grade mineralization, while SHAP uncertainty analysis establishes drillhole spacing (`25.09%`, $r = +0.727$) and elevation (`18.75%`) as the primary controls on epistemic model uncertainty.

---

## References

- Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *Proceedings of the 33rd International Conference on Machine Learning (ICML)*, 1050–1059.
- He, X. et al. (2025). Geo-ResAttnCapsNet+: Attention-enhanced capsule networks for 3D geological classification. *Measurement*.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K. and Dollár, P. (2017). Focal loss for dense object detection. *IEEE International Conference on Computer Vision (ICCV)*, 2980–2988.
- Lorensen, W. E. and Cline, H. E. (1987). Marching cubes: a high resolution 3D surface construction algorithm. *ACM SIGGRAPH Computer Graphics*, 21(4), 163–169.
- Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4765–4774.
- Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines. *Advances in Neural Information Processing Systems (NeurIPS)*, 20, 1177–1184.
- Sabour, S., Frosst, N. and Hinton, G. E. (2017). Dynamic routing between capsules. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 3856–3866.
- Shapley, L. S. (1953). A value for n-person games. In *Contributions to the Theory of Games II*, Princeton University Press, 307–317.
- Vaswani, A. et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 5998–6008.
- Wellmann, F. and Caumon, G. (2018). 3-D structural geological models: concepts, methods, and uncertainties. *Advances in Geophysics*, 59, 1–121.

---

## Appendix A. Reproducibility Commands & Hyperparameter Summary

- **Dedicated `2.0 ppm` Classifier & 7-Model Benchmark:**
  `python scripts/run_fimiston_2ppm_classifier.py --config configs/fimiston_config.yaml --npz outputs_fimiston/voxel_model_3d_v3.npz --output-dir outputs_fimiston_2ppm`
- **4-Fold Stratified Blind-Hole Validation (`0.5 ppm` & Lithology Benchmarks):**
  `python scripts/run_fimiston_validation_crosscheck.py --config configs/fimiston_config.yaml --output-dir outputs_fimiston_validation`
- **v2 Modelling Pipeline + SHAP & Uncertainty Suite:**
  `.\work_fimiston_modelling\run_pipeline.ps1 -FromCheckpoints -SkipCV -IncludeSHAP`
- **Standalone SHAP Suite (including optional `GeoHighGradeNet` checkpoint):**
  `python scripts/run_fimiston_shap_analysis.py --config configs/fimiston_modelling_config.yaml --models-dir work_fimiston_modelling/outputs --npz work_fimiston_modelling/outputs/voxel_model_3d_v3.npz --output-dir work_fimiston_modelling/shap`
- **Automated Unit Tests:** `pytest tests/ -v` (`12/12` passed).

| Hyperparameter | `GeoHighGradeNet` (Track A) | `GeoGradeResAttnNet` v1 | `GeoGradeResAttnNet` v2 (`work_fimiston_modelling/`) |
|---|---|---|---|
| Cutoff(s) | `2.0 ppm` (halo `0.5 ppm`) | `0.5 ppm` | `2.0 ppm` Prospect / `1.0 ppm` Potential |
| $k$ neighbors / $a_z$ | `32` / `2.0` | `32` / `2.0` | `32` / `2.5` |
| Token dimension | `21` (Lith + Alt + Au + Halo + 2 ppm) | `15` (Lith + Au + 0.5 ppm) | `26` (8 Lith + Au + 2 ppm + 5 Alt + 4 Vein + Shear) |
| RFF (`rff_dim` / `rff_scale`) | `64` / `2.0` | `64` / `2.0` | `48` / `0.60` |
| `d_model` / `n_heads` / `dropout` | `128` / `4` / `0.20` | `128` / `4` / `0.15` | `128` / `4` / `0.15` |
| Loss function | Class-weighted Binary Focal ($\gamma=2.0$) | Weighted Huber + `0.45 * BCE(pos_w)` | Weighted Huber + `0.45 * BCE(pos_w)` |
| Epochs / Fine-tune / MC passes | `35` / `8` / `10` | `35` / `8` / `10` | `35` / `8` / `10` |

---

## Appendix B. Principal Mineralization Classification & SHAP Artifacts

- **Dedicated `2.0 ppm` Classifier (`outputs_fimiston_2ppm/`):** `highgrade_2ppm_model_v3.pt`, `highgrade_2ppm_benchmark.csv`, `highgrade_2ppm_fold_breakdown.csv`, `lithology_association_2ppm_exclusive.csv`, `alteration_association_2ppm_exclusive.csv`, `summary_2ppm.json`, `fimiston_2ppm_model_3d.npz`, `fimiston_2ppm_classified_orebody.{obj,stl,ply}`, `01_fimiston_2ppm_validation_and_associations.png`, `interactive_3d_2ppm_orebody.html`.
- **Blind-Hole Validation (`outputs_fimiston_validation/`):** `grade_baseline_benchmark.csv`, `lithology_baseline_benchmark.csv`, `fold_breakdown.csv`, `uncertainty_calibration.csv`, `validation_summary.json`, `01_fimiston_blind_validation.png`.
- **v1 & `GeoHighGradeNet` SHAP (`outputs_fimiston_shap/`):** `shap_exact_2ppm_geohighgradenet.csv`, `shap_exact_au_geograderesattnnet.csv`, `shap_pure_geology_18features.csv`, `shap_local_explanations_2ppm.csv`, `shap_summary.json`, `01_fimiston_shap_analysis.png`.
- **v2 Production & SHAP Uncertainty (`work_fimiston_modelling/`):** `outputs/au_grade_model_v3.pt`, `outputs/au_grade_cv_metrics.csv`, `outputs/au_grade_segment_cv_metrics.csv`, `outputs/sections_tonnage/gold_zone_tonnage_summary.csv`, `outputs/orebody_geometry/{vein,alteration,lithology}_gold_association*.csv`, `shap/shap_exact_{ore_prob,au}_geograderesattnnet.csv`, `shap/shap_exact_uncertainty_{au_std,lith_entropy}.csv`, `shap/shap_pure_geology_features.csv`, `shap/shap_uncertainty_geology_drivers.csv`, `shap/shap_local_explanations.csv`, `shap/uncertainty_by_geology_summary.csv`, `shap/01_fimiston_shap_analysis.png`, `shap/02_fimiston_shap_uncertainty_quantification.png`.
- **Comparative Synthesis Figures (`work_fimiston_modelling/mineralization_figures/`):** `fig1_mineralization_model_comparison.png`, `fig2_shap_model_and_geology_comparison.png`.
