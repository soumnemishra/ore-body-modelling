# Explainable Hierarchical 3D Deep Learning for Geological, Vein-Hosted Gold Prospectivity and Epistemic Uncertainty Modelling at the Fimiston Gold Deposit, Kalgoorlie, Western Australia

**Research Methodology Report**

**Authors:** Rhituparna Gogoi and Soumen Mishra  
**Supervisor:** Dr. Dewashish  
**Study Area:** Fimiston Gold Deposit (Golden Mile), Kalgoorlie, Western Australia  
**Dataset:** `Fimiston_mastersheet_for_modelling.xlsx` (42 drillholes, 3,651 logged intervals, 3,852 composites of 2.0 m)  
**Code Repository:** `ore-body-mdoelling` (working folder `work_fimiston_modelling/`)  
**Date:** 15 December 2026

---

## Abstract

Three-dimensional modelling of structurally controlled Archean lode-gold systems requires capturing strong spatial anisotropy, host-rock heterogeneity, hydrothermal alteration and vein networks, while also quantifying where the model can and cannot be trusted. This report documents the complete methodology of a hierarchical, explainable 3D deep-learning workflow developed for the Fimiston Gold Deposit, Kalgoorlie. Drillhole data (42 holes, 3,651 intervals) were desurveyed cumulatively along measured dip and azimuth, composited to 2.0 m (3,852 composites), and encoded as 4D normalised coordinates (Easting, Northing, Elevation and depth below a thin-plate-spline topographic surface). Each composite or voxel is represented by anisotropic 32-nearest-neighbour context tokens containing relative geometry, inverse-distance weights, neighbour lithology, gold assay, hydrothermal alteration, vein type and shear intensity.

A two-stage capsule-attention network (`GeoResAttnCapsNetPlus`) models the regolith cover versus Archean basement domain and eight host-rock lithologies (Basalt, Dolerite, Porphyry intrusive, Felsic volcanic rock, Volcano-sedimentary rock, Andesite, Sediments and Regolith), after structural vein and shear intervals were decoupled from lithology and modelled separately as vein-occurrence and vein-type domains (Quartz, Carbonate and Quartz-Carbonate veins). A residual attention network (`GeoGradeResAttnNet`) predicts continuous gold grade as a correction over an anisotropic inverse-distance baseline together with the probability of exceeding the 2.0 g/t prospect cut-off. Geological plausibility was enforced through hierarchical domain gating, topographic clipping, a 3D data-support envelope, anisotropic smoothing, connected-component cleaning and exact borehole conditioning, and audited against seven geological modelling rules. Epistemic uncertainty was quantified with Monte Carlo (MC) Dropout as normalised Shannon entropy for lithology and the standard deviation of predicted log10 grade.

The 3D model delineates 23.53 Mt at 1.26 g/t Au (950.3 koz) in the Potential zone (1.0–2.0 g/t) and 16.55 Mt at 2.47 g/t Au (1,313.6 koz) in the Prospect zone (≥2.0 g/t). Exact coalition Shapley values and 24-feature pure-geology KernelSHAP show that, after excluding neighbouring gold assays, pyrite alteration (r = +0.922), quartz-carbonate veining, carbonate alteration and shear intensity are the dominant geological drivers of high-grade mineralisation. SHAP applied to the uncertainty outputs shows that drillhole spacing (nearest-hole distance, 25.09% share, r = +0.727) and elevation govern epistemic uncertainty, which rises monotonically from 0.1144 (0–100 m from drilling) to 0.1450 (250–550 m).

**Keywords:** 3D geological modelling; orebody modelling; capsule networks; cross-attention; gold prospectivity; hydrothermal alteration; quartz-carbonate veins; MC Dropout; uncertainty quantification; SHAP; explainable AI; Fimiston; Kalgoorlie

---

## 1. Introduction

### 1.1 Background and Motivation
Orebody modelling turns sparse, one-dimensional downhole observations into a continuous 3D block model of rock domains, mineralisation grade, uncertainty and tonnage. In greenstone-hosted Archean lode-gold systems such as Fimiston, gold is controlled by host-rock competency (particularly the Golden Mile Dolerite and associated basalts), by hydrothermal alteration halos (carbonate and pyrite-rich zones) and by structurally controlled vein and shear networks. Conventional interpolation (inverse distance weighting or kriging) handles one variable at a time and cannot easily combine categorical geology, alteration, veining and grade, while purely data-driven models may produce geologically implausible geometry and give no indication of where predictions are poorly constrained.

### 1.2 Research Problem
The work addresses four linked problems:
- Building a geologically plausible 3D model of host-rock lithology from sparse, inclined and branched drillholes.
- Estimating 3D gold grade and the probability of exceeding a 2.0 g/t prospect cut-off while respecting the strong nugget effect typical of lode-gold systems.
- Representing structural veins, shear zones and hydrothermal alteration as separate geological controls instead of mixing them into lithology classes.
- Explaining both the predictions and the predictive uncertainty in geologically meaningful terms.

### 1.3 Research Objectives
- **O1:** Prepare a harmonised, desurveyed and composited 3D drillhole database from `Fimiston_mastersheet_for_modelling.xlsx`.
- **O2:** Develop a hierarchical capsule-attention network for regolith cover versus basement and eight host-rock lithologies.
- **O3:** Develop a residual attention grade network conditioned on lithology, alteration, vein type and shear intensity, using a 2.0 g/t prospect cut-off.
- **O4:** Enforce and audit geological plausibility using a seven-rule framework following Wellmann and Caumon (2018).
- **O5:** Quantify epistemic uncertainty with MC Dropout and relate it to drilling density and geology.
- **O6:** Interpret model behaviour and uncertainty with exact Shapley values and KernelSHAP, isolating hydrothermal alteration and vein controls.
- **O7:** Produce resource-style outputs (grade-tonnage curves, gold-zone tonnage, closed orebody meshes, geological associations and interactive 3D viewers).

### 1.4 Main Contributions
- Decoupling structural vein and shear intervals from lithology, producing eight pure host-rock classes plus separate 3D vein-occurrence and vein-type volumes.
- Injecting neighbour alteration, vein type and shear intensity directly into the grade network's spatial context tokens.
- A combined neural–IDW grade estimator with prior-odds calibrated ore probability.
- SHAP-based uncertainty quantification: Shapley attribution applied not only to grade and prospectivity but also to MC-Dropout grade standard deviation and lithology entropy.

---

## 2. Study Area and Dataset

### 2.1 Study Area
The Fimiston deposit lies in the Golden Mile at Kalgoorlie in the Eastern Goldfields of the Yilgarn Craton, Western Australia. Mineralisation is hosted mainly by Archean mafic rocks (dolerite and basalt) with associated porphyry intrusions, felsic volcanic and volcano-sedimentary units, overlain by a regolith cover. The model area is defined by the extent of the 42 drillholes used here.

### 2.2 Source Data
The modelling workbook `Fimiston_mastersheet_for_modelling.xlsx` (sheet `MasterSheet`) contains 3,651 logged downhole intervals from 42 drillholes. The fields used are:
- **Collar and survey:** `Hole_ID`, `Easting (X)`, `Northing (Y)`, `Z collar` (RL), `From`, `To`, `Interval Length_m`, `Dip`, `Azimuth`.
- **Geology:** `Rock type` (raw logged lithology), `Alteration zone`, `Vein data`, `Vein occurance`, `Vein type`, shear and intensity attributes.
- **Assay:** `Au (ppm)`.

Missing or non-numeric gold assays were set to 0.005 ppm (the detection-level floor used throughout) and negative values clipped to zero. Daughter/wedge holes (for example `GGGD053B`, branching from `GGGD053`) are supported by the desurveying algorithm (Section 3.3).

### 2.3 Composite Statistics
After desurveying and 2.0 m compositing, the database contains 3,852 composites. Composite gold ranges from 0.005 to 73.70 ppm, with a mean of 0.2146 ppm, which is a strongly positively skewed distribution typical of lode gold. Only 74 composites reach the ≥2.0 g/t prospect threshold and 79 composites fall in the 1.0–2.0 g/t potential range.

| Host Lithology (8 classes) | Composites | Share of Composites |
|---|---:|---:|
| Basalt | 1,829 | 47.5% |
| Dolerite | 1,385 | 36.0% |
| Regolith | 238 | 6.2% |
| Sediments | 139 | 3.6% |
| Felsic volcanic rock | 135 | 3.5% |
| Porphyry intrusive | 57 | 1.5% |
| Volcano-sedimentary rock | 37 | 1.0% |
| Andesite | 32 | 0.8% |
| **Total** | **3,852** | **100.0%** |

The class distribution is strongly imbalanced: Basalt and Dolerite make up 83.5% of composites, while four units each account for less than 2%.

---

## 3. Methodology

### 3.1 Workflow Overview
The workflow is implemented in Python (PyTorch, NumPy, SciPy, scikit-learn, scikit-image and Plotly) and runs end to end with `work_fimiston_modelling/run_pipeline.ps1`. It has eight stages:
1. **Stage 0 – Data preparation:** schema harmonisation, lithology grouping, vein decoupling, cumulative desurveying, 2.0 m compositing, topographic surface and depth features.
2. **Stage 1 – Validation:** 5-fold hole-grouped cross-validation (stratigraphy, lithology and grade) and 5-fold 30 m segment-block cross-validation.
3. **Stage 2 – Final training:** cover/basement model, eight-class lithology model and grade model, followed by fine-tuning on 100% of the composites.
4. **Stage 3 – 3D inference:** voxel grid, support envelope, MC-Dropout prediction, hierarchical gating, smoothing, grade blending, borehole conditioning, vein and alteration volumes, and 2x upsampling.
5. **Stage 4 – Audit and visualisation:** seven-rule compliance report, cross-sections, fence diagrams and interactive 3D viewers.
6. **Resource estimation:** horizontal and vertical sections, grade-tonnage curves and gold-zone tonnage.
7. **Orebody geometry and associations:** closed Marching-Cubes shells, PCA orientation, and lithology, alteration and vein–gold associations.
8. **Explainability and uncertainty quantification:** exact coalition Shapley, KernelSHAP, SHAP on uncertainty outputs and a voxel-level uncertainty audit.

### 3.2 Data Pre-processing and Geological Class Design
**Schema harmonisation.** The loader (`src/data/fimiston_loader.py`) maps the modelling workbook's column names (for example `Easting (X)`, `Au (ppm)`, `Alteration zone`, `Vein occurance`) to a single internal schema shared with earlier versions of the workbook.

**Lithology grouping.** Logged rock names are grouped into geologically coherent host units. Two configuration options control the class design:
- `remove_shear_from_lithology: true` — intervals logged as shear or vein zones are not treated as a lithology. Each one is reassigned to the enclosing host rock within the same borehole, and the structural information is kept in separate vein and shear attributes.
- `separate_felsic_volcano_sed: true` — Felsic volcanic rock, Volcano-sedimentary rock and Andesite are kept as separate classes instead of being merged.

This gives eight pure host-rock lithologies. Regolith forms the cover domain and the remaining seven units form the Archean basement domain.

**Structural and alteration attributes.** Each composite keeps:
- `Vein_occurrence` (0/1) and `Vein_type` (0 = No Vein, 1 = Quartz Veins, 2 = Carbonate Veins, 3 = Quartz-Carbonate Veins).
- `Shear_intensity` (ordinal 0–3).
- Hydrothermal `Alteration`, encoded into five classes: Pyrite zone, Carbonate zone, Chlorite zone, Actinolite zone and Unaltered.

### 3.3 Cumulative Downhole Desurveying and Compositing
Hole trajectories are integrated cumulatively, interval by interval, using the logged dip (δ) and azimuth (α) of each interval. For an interval with direction cosines:

> dx = cos(δ)·sin(α),  dy = cos(δ)·cos(α),  dz = sin(δ)

the position at measured depth *m* within the interval is:

> X(m) = X₀ + (m − m₀)·dx,  Y(m) = Y₀ + (m − m₀)·dy,  Z(m) = Z₀ + (m − m₀)·dz

where (X₀, Y₀, Z₀) is the cumulative position at the top of the interval (m₀). Gaps between logged intervals are bridged along the current direction. For daughter/wedge holes, the starting coordinates are interpolated from the parent hole's trajectory at the kickoff depth instead of from the collar.

Each interval is split into ⌈L / 2.0⌉ equal segments, and each composite is placed at its segment midpoint. It inherits the interval's lithology, gold grade, alteration, vein and shear attributes. This produces 3,852 composites that follow the true curved 3D hole paths.

### 3.4 Topographic Surface and Depth Feature
A collar table (one RL per hole) is used to fit a thin-plate-spline radial basis function surface (`scipy.interpolate.RBFInterpolator`, kernel `thin_plate_spline`) as the ground surface *T(x, y)*. Each composite and voxel then gets a depth-below-surface feature:

> D(x, y, z) = max(0, T(x, y) − z)

This feature separates shallow regolith from deep basement and removes vertical striping artefacts. The same surface is used to clip voxels above ground.

### 3.5 4D Coordinate Encoding
Raw coordinates are standardised with a single isotropic horizontal scale so that distances keep their shape:

> q = [ (X − X̄)/σ_h , (Y − Ȳ)/σ_h , (Z − Z̄)/σ_h , D / D₉₅ ]

Here σ_h = max(σ_X, σ_Y, 1) and D₉₅ is the 95th percentile of depth below surface (minimum 50 m). The resulting 4D vector *q* is the query input to every network.

### 3.6 Anisotropic k-Nearest-Neighbour Context Tokens
Each query point receives a set of k = 32 neighbouring composites, found with an anisotropic distance in which vertical separation is amplified by a factor *a_z*:

> d_aniso = √( Δx² + Δy² + (a_z·Δz)² )

Different values of *a_z* are used for each target: a_z = 6.0 for the flat-lying regolith/basement interface and a_z = 2.5 for the steeply dipping greenstone and lode geometry. During training, neighbours from the same borehole are excluded (`exclude_same_hole=True`) so the network cannot copy labels from the hole it is predicting. Neighbour weights are normalised inverse squared distances:

> w_j = (d_j + 10⁻³)⁻² / Σ_k (d_k + 10⁻³)⁻²

| Token Component | Lithology Tokens | Grade Tokens |
|---|---|---|
| Relative position Δx, Δy, Δz | 3 | 3 |
| Horizontal distance d_xy | 1 | 1 |
| Anisotropic distance d_aniso | 1 | 1 |
| Normalised IDW weight w_j | 1 | 1 |
| Neighbour lithology one-hot | 8 | 8 |
| Neighbour log10(Au + 0.005) | – | 1 |
| Neighbour ore indicator (Au ≥ 2.0 g/t) | – | 1 |
| Neighbour alteration one-hot | – | 5 |
| Neighbour vein type one-hot | – | 4 |
| Neighbour shear intensity / 3 | – | 1 |
| **Token dimension** | **14** | **26** |

The grade network also receives a scalar IDW baseline estimate in log space: ŷ_IDW = Σ w_j · log10(Au_j + 0.005).

### 3.7 Lithology and Stratigraphy Model: GeoResAttnCapsNetPlus
The same architecture is used for Stage 1 (two classes: cover/basement) and Stage 2A (eight host lithologies). It has five parts:

**(a) Random Fourier Feature (RFF) encoding** (Rahimi and Recht, 2007) of the 4D query:

> γ(q) = [ q, sin(2π qB), cos(2π qB) ],  B ~ N(0, s²),  B ∈ ℝ^(4×48)

The frequency scale is s = 0.60, giving a smooth spatial prior that prevents memorisation of sparse deep-hole coordinates.

**(b) Two-layer multi-head spatial cross-attention.** The projected query (d_model = 128, 4 heads) attends over the 32 projected neighbour tokens. Each layer is followed by a residual connection, LayerNorm and a pre-norm residual MLP.

**(c) IDW-weighted context pooling.** Projected tokens are pooled with their IDW weights (Σ w_j · kv_j) and fused with the attended query.

**(d) Capsule head with dynamic routing** (Sabour et al., 2017). The fused vector is reshaped into 16 primary capsules of dimension 8 and routed (three routing-by-agreement iterations) to one 16-dimensional output capsule per class. Capsule lengths, scaled by 6 and passed through a softmax, give class probabilities.

**(e) Focal–margin hybrid loss.** Combines the capsule margin loss (m⁺ = 0.9, m⁻ = 0.1, λ = 0.5) with a focal cross-entropy term (γ = 1.5, weight 0.35; Lin et al., 2017). Both terms are weighted by inverse-power class weights.

### 3.8 Handling Class Imbalance
Three mechanisms work together:
- A `WeightedRandomSampler` draws training samples with probability proportional to n_c^(−0.60) (`sampler_power = 0.60`).
- Loss class weights are proportional to n_c^(−0.25) (`class_weight_power = 0.25`).
- The best checkpoint is selected on a combined validation score, S = 0.4·Accuracy + 0.6·Macro-F1 (`macro_f1_weight = 0.60`), which rewards correct prediction of minority units.

### 3.9 Gold Grade Model: GeoGradeResAttnNet
The grade network uses the same RFF encoder, two-layer cross-attention and IDW pooling as the lithology model. The scalar IDW baseline is concatenated before fusion. Two output heads are used:

> ŷ_log = ŷ_IDW + f_grade(h),   ℓ_ore = f_ore(h)

where ŷ_log is predicted log10(Au + 0.005) (a learned residual correction to the IDW baseline) and σ(ℓ_ore) is the probability that Au ≥ 2.0 g/t.

**Loss function.** A sample-weighted Huber loss on log grade is combined with a class-balanced binary cross-entropy:

> L = mean[ w_i · Huber_β=0.35(ŷ_log,i, y_log,i) ] + 0.45 · BCE_pos_weight(ℓ_ore, 1[Au ≥ 2.0])

with sample weights w_i = 1 + 3.5·1[Au ≥ 2.0] + 1.5·1[Au ≥ 1.0]. The positive weight is (1 − p)/p, where p is the training prevalence (at least 0.02). The best checkpoint minimises validation log-RMSE − 0.15 × ore ROC-AUC.

### 3.10 Training Protocol and Hyperparameters
All models use AdamW with cosine-annealing learning-rate decay, gradient clipping and a fixed random seed (42), running on CPU. Final models are trained with an 80/20 split by drillhole for checkpoint selection, then fine-tuned for 8 epochs on 100% of the composites at 0.2× the learning rate.

| Hyperparameter | Value |
|---|---|
| k nearest neighbours | 32 |
| Anisotropy a_z (stratigraphy / lithology and grade) | 6.0 / 2.5 |
| RFF frequencies / scale | 48 / 0.60 |
| d_model / attention heads | 128 / 4 |
| Capsule dimension / routing iterations | 16 / 3 |
| Dropout | 0.15 |
| Batch size | 128 |
| Epochs (stratigraphy / lithology / grade / fine-tune) | 25 / 35 / 35 / 8 |
| Learning rate / weight decay / gradient clip | 1.5×10⁻³ / 1.0×10⁻⁴ / 2.0 |
| Cross-validation folds | 5 |
| Prospect / potential cut-offs | 2.0 / 1.0 g/t |
| MC-Dropout passes | 10 |
| Composite length | 2.0 m |

### 3.11 Validation Design
Two complementary cross-validation schemes are used:
- **5-fold hole-grouped CV** (`GroupKFold` by `Hole_ID`). Whole drillholes are held out, which tests extrapolation to unseen drillholes. Within each fold, k-NN reference trees are built from training holes only. The hierarchical model (Stage 1 + Stage 2A + gating) is evaluated with accuracy, macro-F1, Cohen's κ and per-class precision, recall and F1.
- **5-fold 30 m contiguous segment-block CV** (`StratifiedGroupKFold` on groups `Hole_ID + ⌊depth / 30 m⌋`). This tests 3D continuity along the drilled corridor and lets rare units, which occur in only one or two holes, appear in both training and validation folds.

Grade is evaluated with 5-fold hole-grouped CV using log10 RMSE, MAE and R², linear-ppm MAE and RMSE, and ore ROC-AUC.

### 3.12 3D Voxel Grid, Support Envelope and MC-Dropout Inference
**Grid.** The block covers all composites with 120 m horizontal padding and 30 m bottom padding, up to the highest collar RL. The core grid is 80 × 64 × 72 = 368,640 voxels (dx = 35.01 m, dy = 34.38 m, dz = 25.95 m; 31,223.5 m³ per voxel).

**Masks.** Two masks restrict prediction to supported ground:
- Rule 4: voxels above the thin-plate-spline topographic surface are removed.
- Rule 5: a 3D ellipsoidal support envelope keeps only voxels whose normalised distance to the nearest composite, √((Δx/550)² + (Δy/550)² + (Δz/260)²), is at most 1. This stops shallow holes from extrapolating to great depth while keeping inclined deep holes supported.

Only the 98,296 supported voxels (26.7% of the grid) are predicted.

**Inference.** Voxel tokens are built against all composites. The cover/basement model is evaluated deterministically. The lithology and grade models are evaluated with 10 MC-Dropout passes (dropout active, LayerNorm in evaluation mode; Gal and Ghahramani, 2016).

### 3.13 Hierarchical Domain Gating, Smoothing and Cleaning
**Rule 1 (superposition).** Lithology probabilities are gated by the Stage 1 domain probability and renormalised:

> P_gated(c) ∝ P(c) · [ P(cover)·M_cover(c) + P(basement)·M_basement(c) ]

so that cover units cannot appear in basement and basement units cannot appear in cover.

**Rule 2 (topology).** Class probability volumes are smoothed with an anisotropic Gaussian filter (σ = 0.60, 0.60, 0.45 voxels) and the argmax is taken. Connected components smaller than 3 voxels are reassigned to their next most probable class.

### 3.14 3D Gold Grade Volume
**Prior-odds calibration.** Because the binary cross-entropy uses a positive weight, the raw ore probability is calibrated back to the empirical base rate:

> P_cal = P / [ P + (1 − P)·w_pos ],   w_pos = (1 − p)/p

**Neural expectation.** The neural grade is lifted towards the mean ore grade where calibrated ore probability is high (the blending weight rises linearly from 0 at P_cal = 0.20 to 1 at P_cal = 1.0).

**Final estimate.** The neural expectation is blended with an anisotropic 16-nearest-neighbour linear-space IDW estimate (weights (d + 15 m)⁻²):

> Au = 0.45 · Au_neural + 0.55 · Au_IDW

The result is smoothed with a NaN-aware anisotropic Gaussian filter (σ = 0.65, 0.65, 0.45 voxels) and capped at the maximum observed assay. Each voxel is then classified as Barren (< 1.0 g/t), Potential (1.0–2.0 g/t) or Prospect (≥ 2.0 g/t).

### 3.15 Borehole Conditioning and Upsampling
**Rule 6 (hard data).** Voxels intersected by composites are overwritten with the most frequent composite lithology and the mean composite grade. The borehole-honour rate (the percentage of composites whose voxel matches the logged lithology) is reported before and after conditioning.

**Upsampling.** For visualisation and mesh extraction, the volumes are upsampled 2× (160 × 128 × 144) using cubic-spline probability interpolation for lithology and linear interpolation for grade. The upsampled volumes are conditioned again.

### 3.16 Vein and Alteration Volumes
Vein occurrence is interpolated with anisotropic 16-nearest-neighbour IDW (weights (d + 15 m)⁻²). Vein type and alteration are assigned by IDW-weighted class voting, producing 3D domains for Quartz, Carbonate and Quartz-Carbonate veins and for the five alteration zones. These volumes are used for vein–gold and alteration–gold association analysis.

### 3.17 Epistemic Uncertainty Quantification
Two MC-Dropout uncertainty measures are computed for every supported voxel:
- **Lithology uncertainty:** normalised Shannon entropy of the mean class probabilities, H = −Σ p_c log p_c / log C, ranging from 0 (certain) to 1 (maximally uncertain).
- **Grade uncertainty:** standard deviation of predicted log10(Au + 0.005) across the MC passes (`au_std`).

Rule 7 is implemented by ranking the most uncertain supported voxels as infill drilling targets (`infill_drill_targets_v3.csv`).

### 3.18 Resource Estimation and Orebody Geometry
- **Tonnage:** voxel volume × rock-specific specific gravity (`FIMISTON_SG_MAP`). Contained metal = tonnage × grade, converted to troy ounces.
- **Grade-tonnage curve:** tonnage, mean grade and contained gold above cut-offs of 0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0 and 3.0 g/t, plus summaries by gold zone and by rock type.
- **Sections:** horizontal (Z), east–west and north–south sections showing paired lithology and grade, with per-section grade-tonnage tables.
- **Closed orebody shells:** Marching Cubes (Lorensen and Cline, 1987) applied at 0.3, 0.5, 1.0 and 2.0 g/t on the padded upsampled grade field, exported as OBJ, PLY and STL. Mesh volume is computed with the divergence theorem, and principal component analysis of the vertices gives azimuth and plunge.
- **Geological associations:** for both the 3D model and the drillhole composites, gold enrichment by lithology, alteration and vein type is reported as P(ore | class), enrichment lift relative to the average and share of contained metal.

### 3.19 Explainability: SHAP Interpretability and SHAP Uncertainty Quantification
All analyses run directly on the deployed checkpoints (`au_grade_model_v3.pt` and `lith_model_v3.pt`) with `scripts/run_fimiston_shap_analysis.py`.

**(a) Exact coalition Shapley values on neural models.** Inputs are grouped into semantic feature groups. For the grade network there are nine groups:
- Easting, Northing, Elevation, Depth below surface
- 3D neighbour geometry
- Neighbour lithology
- Neighbour Au grade and halo (tokens plus IDW baseline)
- Neighbour alteration
- Neighbour veins and shear

For the lithology network there are six groups (the four coordinate groups, neighbour geometry and neighbour lithology). Shapley values are computed exactly over all 2^M coalitions (512 for grade, 64 for lithology). Features outside a coalition are replaced by values from a background set:

> φ_i = Σ_{S ⊆ F∖{i}} [ |S|! (M − |S| − 1)! / M! ] · [ f(S ∪ {i}) − f(S) ]

The query set is stratified: 20 composites ≥ 2.0 g/t, 10 halo composites (0.5–2.0 g/t) and 10 barren composites. The background set has 8 composites (2 high-grade, 4 halo, 2 barren). Four targets are explained:
- Predicted log10 Au
- P(Au ≥ 2.0 g/t)
- MC-Dropout grade standard deviation `au_std` (5 passes with common random numbers)
- MC-Dropout lithology entropy (5 passes)

Explaining the last two is the SHAP uncertainty quantification component of this work.

**(b) Pure-geology KernelSHAP (24 individual parameters).** To isolate geological controls from the influence of neighbouring assays, a feature matrix excluding all neighbour gold information was built. It contains:
- Easting, Northing, Elevation and depth (4)
- Nearest-hole horizontal distance and nearest anisotropic distance (2)
- IDW neighbour fractions of the 8 lithologies (8) and 5 alteration zones (5)
- IDW vein occurrence and Quartz, Carbonate and Quartz-Carbonate vein fractions (4)
- IDW shear intensity (1)

Two surrogate models were fitted on these features: a Random Forest classifier (300 trees, balanced subsampling) for Au ≥ 2.0 g/t, and a Random Forest regressor (250 trees, minimum leaf size 4) for the neural `au_std` computed on all 3,852 composites. KernelSHAP (Lundberg and Lee, 2017) with 260 paired antithetic coalitions and an exact efficiency correction explains 240 stratified composites (all 74 ≥ 2.0 g/t plus 166 others) against 20 background composites. The correlation between each feature value and its SHAP value gives the direction of the effect.

**(c) Voxel uncertainty audit.** Mean `au_std` and entropy over the 3D block are summarised by distance band from drilling (0–100, 100–250 and 250–550 m), by vein type and by host lithology.

### 3.20 Software, Reproducibility and Quality Assurance
- **Configuration:** `configs/fimiston_modelling_config.yaml`. **Runner:** `work_fimiston_modelling/run_pipeline.ps1`, with switches `-SkipCV`, `-FromCheckpoints`, `-IncludeValidation`, `-Include2ppm` and `-IncludeSHAP`.
- **Fixed random seed (42)**. Trained checkpoints and the full 3D model (`voxel_model_3d_v3.npz`) are saved so that every downstream output can be regenerated without retraining.
- **Automated tests:** `pytest tests/` (12 tests covering loading, desurveying, labels, features, gating, the capsule network, the grade network, post-processing and compliance) all pass.

---

## 4. Results

### 4.1 Lithology Cross-Validation
| Protocol | Accuracy | Macro-F1 | Weighted-F1 | Notes |
|---|---:|---:|---:|---|
| 5-fold hole-grouped CV (pooled out-of-fold) | 0.78 | 0.33 | 0.75 | Fold-mean accuracy 75.04%, fold-mean macro-F1 0.4923 |
| 5-fold 30 m segment-block CV (pooled out-of-fold) | 0.90 | 0.76 | 0.90 | All eight units learned |

**Per-class F1 under hole-grouped CV:** Regolith 0.85, Basalt 0.83, Dolerite 0.83, Sediments 0.12 and Porphyry intrusive 0.04. Andesite, Felsic volcanic rock and Volcano-sedimentary rock score 0.00 because each occurs in very few holes and is missing from the training data of the fold that holds it out.

**Per-class F1 under segment-block CV:** Regolith 0.94, Basalt 0.93, Felsic volcanic rock 0.93, Dolerite 0.92, Andesite 0.86, Volcano-sedimentary rock 0.75, Porphyry intrusive 0.44 and Sediments 0.30.

**Hole-grouped fold results:**

| Fold | Stratigraphy Accuracy | Lithology Accuracy | Macro-F1 | Cohen κ |
|---:|---:|---:|---:|---:|
| 1 | 100.00% | 83.70% | 0.5362 | 0.6597 |
| 2 | 100.00% | 81.08% | 0.4374 | 0.6578 |
| 3 | 100.00% | 84.64% | 0.3558 | 0.6703 |
| 4 | 91.38% | 36.42% | 0.2459 | 0.2430 |
| 5 | 93.06% | 89.37% | 0.8862 | 0.8392 |

Fold 4 holds out the drillholes with the most unusual lithological sequences and shows the limit of cross-hole extrapolation with 42 holes.

### 4.2 Gold Grade Cross-Validation
| Fold | log10 RMSE | log10 R² | ppm MAE | Ore ROC-AUC |
|---:|---:|---:|---:|---:|
| 1 | 0.6276 | −0.253 | 0.1571 | 0.556 |
| 2 | 0.7006 | −0.267 | 0.2156 | 0.449 |
| 3 | 0.8077 | −0.215 | 0.4868 | 0.619 |
| 4 | 0.3364 | 0.524 | 0.0350 | 0.305 |
| 5 | 0.7437 | −0.167 | 0.2586 | 0.492 |
| All out-of-fold | 0.6633 | −0.107 | 0.2171 | 0.461 |

Predicting grade in completely unseen drillholes is difficult at Fimiston. The strong nugget effect and the scarcity of ≥ 2.0 g/t intercepts (74 of 3,852 composites) limit blind-hole skill. This is why the final grade volume combines neural and IDW estimates, is conditioned to drillhole assays and comes with explicit uncertainty.

### 4.3 Geological Plausibility Audit (Seven Rules)
| Rule | Status | Verified Evidence |
|---|---|---|
| 1. Stratigraphic superposition and unconformity | Enforced | Cover/basement CV accuracy 96.89%; cover leakage into basement 0.01% |
| 2. 3D topology and spatial coherence | Enforced | Isolated voxels (< 3 connected) reduced from 308 to 18 |
| 3. Spatial anisotropy | Enforced | a_z = 2.5 plus depth feature; hole-grouped CV accuracy 75.04%, macro-F1 0.4923 |
| 4. Topographic boundary (no rock in air) | Enforced | 5,120 air voxels clipped; 0 voxels predicted above topography |
| 5. Data-support envelope | Enforced | 265,235 unsupported voxels masked; 98,296 supported voxels modelled |
| 6. Hard-data conditioning | Enforced | Borehole-honour rate raised from 89.0% to 96.8% over 3,852 composites |
| 7. Uncertainty and structural scope | Enforced (lithology) / scoped (faults) | Mean 3D entropy 0.239; top 10 infill targets saved; explicit fault surfaces planned for a later phase |

### 4.4 Grade-Tonnage and Gold-Zone Resources
| Cut-off (g/t) | Tonnage (Mt) | Mean Au (g/t) | Contained Au (koz) | Tonnage (%) | Metal (%) |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 8,892.44 | 0.0938 | 26,807.78 | 100.00 | 100.00 |
| 0.1 | 2,007.27 | 0.3114 | 20,097.14 | 22.57 | 74.97 |
| 0.2 | 1,057.63 | 0.4669 | 15,876.55 | 11.89 | 59.22 |
| 0.3 | 662.47 | 0.6014 | 12,809.52 | 7.45 | 47.78 |
| 0.5 | 313.16 | 0.8497 | 8,555.44 | 3.52 | 31.91 |
| 0.8 | 117.77 | 1.1611 | 4,396.26 | 1.32 | 16.40 |
| 1.0 | 40.09 | 1.7566 | 2,263.90 | 0.45 | 8.44 |
| 1.5 | 20.72 | 2.3395 | 1,558.28 | 0.23 | 5.81 |
| 2.0 | 16.55 | 2.4684 | 1,313.62 | 0.19 | 4.90 |
| 3.0 | 0.09 | 3.3714 | 9.98 | 0.00 | 0.04 |

| Gold Zone | Tonnage (Mt) | Mean Au (g/t) | Contained Au (koz) | Metal (%) |
|---|---:|---:|---:|---:|
| Barren (< 1.0 g/t) | 8,852.36 | 0.0862 | 24,543.88 | 91.56 |
| Potential (1.0–2.0 g/t) | 23.53 | 1.2559 | 950.28 | 3.54 |
| Prospect (≥ 2.0 g/t) | 16.55 | 2.4684 | 1,313.62 | 4.90 |

**Prospect (≥ 2.0 g/t) by host rock:** Dolerite 11.61 Mt at 2.49 g/t (930.6 koz), Basalt 3.44 Mt at 2.39 g/t (264.7 koz) and Porphyry intrusive 1.51 Mt at 2.44 g/t (118.3 koz).

### 4.5 Closed Orebody Shells
| Shell | Mesh Volume (m³) | Tonnage (Mt) | Mean Au (g/t) | Contained Au (koz) | PCA Azimuth | PCA Plunge |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 g/t | 238,222,591 | 679.61 | 0.5402 | 11,803.69 | 26.1° | 48.1° |
| 0.5 g/t | 89,559,064 | 289.97 | 0.7497 | 6,989.79 | 25.3° | 49.1° |
| 1.0 g/t | 10,268,731 | 30.26 | 1.6241 | 1,580.11 | 60.6° | 3.2° |
| 2.0 g/t | 463,374 | 6.20 | 2.2541 | 448.96 | 241.1° | 2.4° |

The lower-grade envelopes (0.3–0.5 g/t) trend NNE (about 25°) and plunge moderately (about 48–49°). The higher-grade shells form more compact, shallow-plunging bodies.

### 4.6 Lithology, Alteration and Vein Associations with Gold
| Rock Type (Drillholes) | Drilled Length (m) | Mean Au (ppm) | Max Au (ppm) | P(Au ≥ 0.5) (%) | Enrichment Lift | Share of Metal (%) |
|---|---:|---:|---:|---:|---:|---:|
| Dolerite | 2,092.7 | 0.1808 | 73.70 | 6.62 | 1.17 | 46.07 |
| Basalt | 2,524.3 | 0.1061 | 22.15 | 4.38 | 0.77 | 32.61 |
| Regolith | 278.0 | 0.2681 | 16.90 | 11.51 | 2.04 | 9.08 |
| Porphyry intrusive | 57.0 | 0.5890 | 14.85 | 22.72 | 4.02 | 4.09 |
| Volcano-sedimentary rock | 37.7 | 0.8673 | 27.10 | 7.96 | 1.41 | 3.98 |
| Sediments | 199.6 | 0.1590 | 2.11 | 6.51 | 1.15 | 3.87 |
| Felsic volcanic rock | 239.2 | 0.0091 | 0.06 | 0.00 | 0.00 | 0.27 |
| Andesite | 59.0 | 0.0053 | 0.01 | 0.00 | 0.00 | 0.04 |

| Alteration Zone | Drillhole Samples | Drillhole Mean Au (ppm) | Hit Rate ≥ 0.5 g/t (%) | Model ≥ 0.5 g/t Au (koz) |
|---|---:|---:|---:|---:|
| Pyrite zone | 106 | 1.6267 | 68.87 | 453.45 |
| Carbonate zone | 1,139 | 0.2099 | 13.43 | 4,412.48 |
| Unaltered | 1,910 | 0.0969 | 3.56 | 1,957.39 |
| Chlorite zone | 413 | 0.0346 | 2.18 | 166.47 |
| Actinolite zone | 83 | 0.0509 | 1.20 | 0.00 |

| Vein Type | Drillhole Intervals | Mean Au (ppm) | Potential / Prospect Intervals | Model Prospect ≥ 2.0 g/t (Mt / koz) |
|---|---:|---:|---:|---:|
| Quartz Veins | 344 | 0.6682 | 42 / 26 | 6.139 / 442.43 |
| Quartz-Carbonate Veins | 1,282 | 0.1230 | 17 / 27 | 0.033 / 3.27 |
| Carbonate Veins | 412 | 0.0471 | 2 / 3 | 0.000 / 0.00 |
| No Vein | 1,613 | 0.1121 | 17 / 17 | 0.023 / 3.26 |

### 4.7 SHAP Interpretability
**Exact Shapley values for P(Au ≥ 2.0 g/t) and log10 Au (GeoGradeResAttnNet):**

| Feature Group | P(Au ≥ 2.0 g/t) Share | log10 Au Share |
|---|---:|---:|
| Neighbour Au grade and halo | 23.34% | 40.71% |
| Elevation (Z) | 13.78% | 12.48% |
| 3D neighbour geometry | 13.01% | 3.20% |
| Neighbour alteration | 10.32% | 7.65% |
| Easting (X) | 9.75% | 12.59% |
| Depth below surface | 9.08% | 8.38% |
| Neighbour lithology | 8.86% | 3.42% |
| Neighbour veins and shear | 8.05% | 7.12% |
| Northing (Y) | 3.82% | 4.47% |

The Shapley efficiency property holds to numerical precision for the deterministic targets (maximum error 5.96×10⁻⁸ for log10 Au and 1.28×10⁻⁸ for ore probability). Neighbour alteration, lithology, veins and shear together account for 27.2% of the attribution for P(Au ≥ 2.0 g/t).

**Pure-geology KernelSHAP (no neighbour assays), leading geological parameters:**

| Parameter | Share | Value–SHAP Correlation |
|---|---:|---:|
| Alteration: Pyrite zone | 6.34% | +0.922 |
| Vein: Quartz-Carbonate Veins | 5.34% | +0.264 |
| Alteration: Carbonate zone | 5.14% | −0.055 |
| Shear intensity | 4.81% | +0.429 |
| Lithology: Felsic volcanic rock | 4.52% | +0.066 (negative mean SHAP in high-grade samples) |
| Vein: Any occurrence | 3.34% | +0.531 |
| Vein: Carbonate Veins | 3.04% | +0.512 |
| Lithology: Basalt | 3.00% | +0.103 |
| Vein: Quartz Veins | 2.05% | +0.318 |

Spatial and drilling-geometry features (elevation 10.51%, depth 9.33%, nearest-hole distance 8.79%, Easting 8.48%) remain important, reflecting the spatial clustering of high-grade lodes.

### 4.8 SHAP Uncertainty Quantification
| Feature Group | Share of Grade Uncertainty (`au_std`) | Share of Lithology Entropy |
|---|---:|---:|
| Elevation (Z) | 18.75% | 14.68% |
| Neighbour Au grade and halo | 15.28% | – |
| Depth below surface | 14.74% | 8.93% |
| Neighbour alteration | 13.39% | – |
| Easting (X) | 10.86% | 11.77% |
| 3D neighbour geometry | 9.08% | 27.14% |
| Northing (Y) | 6.48% | 11.56% |
| Neighbour veins and shear | 6.03% | – |
| Neighbour lithology | 5.39% | 25.92% |

**Geological and drill-spacing drivers of grade uncertainty (KernelSHAP):**
- Nearest-hole horizontal distance: 25.09%, r = +0.727
- Northing: 16.19%
- Nearest anisotropic distance: 10.65%, r = +0.634
- Alteration, Unaltered: 9.70%
- Alteration, Carbonate zone: 6.24%
- Alteration, Pyrite zone: 6.05%

| 3D Block Stratum | Voxels | Mean Grade Uncertainty (`au_std`) | Mean Lithology Entropy |
|---|---:|---:|---:|
| 0–100 m from drilling | 18,642 | 0.1144 | 0.2138 |
| 100–250 m from drilling | 34,653 | 0.1287 | 0.2303 |
| 250–550 m from drilling | 44,990 | 0.1450 | 0.2552 |
| Quartz Veins | 5,476 | 0.1096 | 0.2544 |
| Quartz-Carbonate Veins | 34,641 | 0.1209 | 0.2264 |
| Carbonate Veins | 10,846 | 0.1284 | 0.2539 |
| No Vein | 47,322 | 0.1465 | 0.2421 |
| Porphyry intrusive | 6,029 | 0.1567 | 0.4212 |
| Basalt | 58,299 | 0.1407 | 0.2163 |
| Dolerite | 31,582 | 0.1200 | 0.2420 |

Across the whole supported block, mean grade uncertainty is 0.1335 and mean lithology entropy is 0.2386.

---

## 5. Discussion

### 5.1 Geological Interpretation
The results agree with the established lode-gold model for the Golden Mile:
- **Host rocks:** Dolerite is the dominant host, carrying 46.07% of drilled metal and about 71% of modelled prospect-grade metal (930.6 of 1,313.6 koz), consistent with competent, iron-rich mafic rocks acting as chemical and mechanical traps.
- **Alteration:** pyrite alteration is the strongest geological predictor (68.87% drillhole hit rate at ≥ 0.5 g/t; KernelSHAP r = +0.922), consistent with sulfidation of iron-rich wall rocks during gold deposition. Carbonate alteration forms the broad halo that holds most lower-grade metal in the model (4,412 koz at ≥ 0.5 g/t).
- **Veins and shear:** quartz and quartz-carbonate veins and shear intensity add positively to high-grade probability. Quartz veins show the highest mean vein-hosted grade (0.6682 ppm) and carry most of the modelled vein-hosted prospect metal (442.4 koz).
- **Barren units:** Felsic volcanic rock and Andesite are almost barren (mean Au ≤ 0.009 ppm), and Felsic volcanic rock lowers high-grade probability in the SHAP analysis.

### 5.2 Model Behaviour
Neighbouring assays dominate the neural grade attribution (23–41%), which is expected for a spatially autocorrelated variable. Running KernelSHAP without any neighbour assay information was therefore essential to show that the geological controls (alteration, veins, shear and lithology) carry independent predictive signal. Decoupling veins and shear from lithology made the lithology model cleaner and turned structural controls into separate, interpretable inputs to the grade model.

### 5.3 Uncertainty
Uncertainty behaves in a geologically and statistically sensible way. It rises monotonically with distance from drilling, is highest in the thin and discontinuous Porphyry intrusive bodies (entropy 0.4212), and its SHAP drivers are drilling density and depth. These are exactly the factors that can be improved with infill drilling. The uncertainty volumes and the ranked infill targets therefore give a direct, defensible basis for planning further drilling.

---

## 6. Limitations and Future Work
- **Blind-hole grade skill:** grade prediction in unseen holes is limited (out-of-fold log10 R² of −0.107 and ore ROC-AUC of 0.461). Grade outputs should be read as conditioned, uncertainty-qualified estimates and not as a classified Mineral Resource under the JORC Code.
- **Rare lithologies:** units present in only one or two holes (Andesite, Felsic volcanic rock and Volcano-sedimentary rock) cannot be validated by hole-grouped CV. More drillholes or geological map constraints are needed.
- **Supported volume:** the 8,892 Mt total corresponds to the full data-support envelope, not to a mineable resource.
- **Faults:** explicit fault surfaces are not yet modelled (Rule 7 is scoped for a later phase). Adding mapped structures (for example the Golden Mile and Adelaide faults) as hard constraints is a priority.
- **SHAP sample and stochastic targets:** the exact Shapley analysis uses 40 query and 8 background composites. Shapley values for the stochastic MC-Dropout targets satisfy efficiency only approximately (maximum error 0.18 for `au_std` and 0.03 for entropy). Larger query and background sets and more MC passes would tighten these estimates.
- **Future directions:**
  - Dedicated ≥ 2.0 g/t classifier with blind-hole validation (`-Include2ppm`).
  - Geostatistical benchmarks (ordinary and indicator kriging).
  - Conditional simulation for resource risk.
  - Integration of geophysical data (magnetics and gravity) as additional input channels.

---

## 7. Conclusions
1. A complete, reproducible and explainable 3D deep-learning workflow was developed and applied to 42 drillholes (3,852 composites) at the Fimiston Gold Deposit.
2. Separating veins and shear from lithology produced eight pure host-rock classes and separate 3D vein-type domains. With hierarchical gating and the seven-rule audit, the final model honours 96.8% of borehole composites and predicts no rock above topography.
3. The model delineates 23.53 Mt at 1.26 g/t (950.3 koz) of Potential and 16.55 Mt at 2.47 g/t (1,313.6 koz) of Prospect mineralisation, hosted mainly in Dolerite.
4. SHAP analysis identifies pyrite alteration, quartz-carbonate veining, carbonate alteration and shear intensity as the main geological drivers of ≥ 2.0 g/t gold. SHAP uncertainty quantification shows that drillhole spacing and elevation control epistemic uncertainty, which gives a quantitative basis for infill drilling.

---

## References
- Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *Proceedings of the 33rd International Conference on Machine Learning (ICML).*
- He et al. (2025). Capsule networks for geological classification. *Measurement.* (Architecture reference cited in the codebase.)
- Lin, T.-Y., Goyal, P., Girshick, R., He, K. and Dollár, P. (2017). Focal loss for dense object detection. *IEEE International Conference on Computer Vision (ICCV).*
- Lorensen, W. E. and Cline, H. E. (1987). Marching cubes: a high resolution 3D surface construction algorithm. *ACM SIGGRAPH Computer Graphics, 21(4).*
- Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS) 30.*
- Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines. *Advances in Neural Information Processing Systems (NeurIPS) 20.*
- Sabour, S., Frosst, N. and Hinton, G. E. (2017). Dynamic routing between capsules. *Advances in Neural Information Processing Systems (NeurIPS) 30.*
- Shapley, L. S. (1953). A value for n-person games. In *Contributions to the Theory of Games II*, Princeton University Press.
- Vaswani, A. et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS) 30.*
- Wellmann, F. and Caumon, G. (2018). 3-D structural geological models: concepts, methods, and uncertainties. *Advances in Geophysics, 59.*

---

## Appendix A. Reproducibility Commands
- Full pipeline: `.\work_fimiston_modelling\run_pipeline.ps1`
- Regenerate outputs from saved checkpoints: `.\work_fimiston_modelling\run_pipeline.ps1 -FromCheckpoints -SkipCV`
- Include SHAP and uncertainty quantification: `.\work_fimiston_modelling\run_pipeline.ps1 -FromCheckpoints -SkipCV -IncludeSHAP`
- Unit tests: `pytest tests/ -v` (12 passed)

## Appendix B. Principal Output Files
- **Models and 3D volume:** `outputs/strat_model_v3.pt`, `lith_model_v3.pt`, `au_grade_model_v3.pt`, `voxel_model_3d_v3.npz`
- **Validation:** `v3_hierarchical_cv_results.csv`, `classification_report_v3.txt`, `segment_block_cv_results.csv`, `classification_report_segment_cv.txt`, `au_grade_cv_metrics.csv`, `v3_7rule_compliance_report.csv`, `infill_drill_targets_v3.csv`
- **Resources:** `sections_tonnage/grade_tonnage_curve.csv`, `gold_zone_tonnage_summary.csv`, `total_rock_type_grade_tonnage_summary.csv`, section CSVs and PNGs, `interactive_3d_ore_grade_tonnage.html`
- **Geometry and associations:** `orebody_geometry/*.obj|ply|stl`, `orebody_geometry_metrics.csv`, `lithology_gold_association_*.csv`, `alteration_gold_association.csv`, `vein_gold_association.csv`, `interactive_3d_orebody_geometry.html`, `interactive_3d_block_studio.html`
- **Explainability:** `shap/01_fimiston_shap_analysis.png`, `02_fimiston_shap_uncertainty_quantification.png`, `shap_exact_*.csv`, `shap_pure_geology_features.csv`, `shap_uncertainty_geology_drivers.csv`, `uncertainty_by_geology_summary.csv`, `shap_summary.json`
