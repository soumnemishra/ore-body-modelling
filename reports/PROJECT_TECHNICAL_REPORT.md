# Project Technical Report

## Hierarchical Rule-Guided 3D Geological and Orebody Modeling Platform (`Geo-ResAttnCapsNet+ v3`, `GeoGradeResAttnNet`, and `GeoHighGradeNet`)

---

| Document Metadata | Details |
|---|---|
| **Project Name** | Paterson Province & Fimiston 3D Geological and Orebody Modeling Platform |
| **Repository Root** | `ore-body-mdoelling` |
| **Package Version** | `3.0.0` (`src/__init__.py`) |
| **Primary Study Domains** | Paterson Province (Western Australia — Mt Sears, Rudall Region, Full Province) and Fimiston Gold Deposit (Kalgoorlie, Western Australia) |
| **Core Architecture** | Modular Python/PyTorch Batch Scientific Pipeline (Hierarchical Deep Learning + Geostatistical Post-Processing + Interactive WebGL & CAD Export) |
| **Theoretical Foundation** | He et al. (*Measurement*, 2025) — Geo-ResAttnCapsNet+; Wellmann & Caumon (*Advances in Geophysics*, 2018) — 3D Structural Geological Modeling Rules |
| **Verified Runtime Environment** | Windows, Python `3.11.9`, PyTorch `2.15.0+cpu`, NumPy `2.4.6`, SciPy `1.17.1`, scikit-learn `1.9.1`, Plotly `7.2.0`, pytest `9.2.0` (`12/12` passing) |
| **Supporting Diagrams Folder** | [`technical_report_diagrams/`](technical_report_diagrams/) |
| **Document Purpose** | Academic Submission, Technical Review, Software Engineering Documentation, and Developer Handover |

---

## Executive Summary

This technical report presents a complete, source-verified architectural, algorithmic, empirical, and operational analysis of the **Paterson Province & Fimiston 3D Geological and Orebody Modeling Platform** (`v3.0.0`). The repository implements a modular Python and PyTorch scientific computing framework that reconstructs continuous three-dimensional (3D) stratigraphic, lithological, vein-type, and continuous gold-grade (`Au_mean_ppm`) voxel block models directly from sparse, irregular exploration drillhole records.

Rather than relying on unconstrained black-box neural networks or purely linear geostatistical interpolators, the implemented system couples **depth-aware spatial cross-attention neural networks** (`GeoResAttnCapsNetPlus`, `GeoGradeResAttnNet`, and `GeoHighGradeNet`) with **seven explicit geological modeling constraints** derived from Wellmann & Caumon (2018). The platform supports two distinct geoscientific workflows sharing a unified core library (`src/`):

1. **Paterson Province Regional & Prospect-Scale Lithological Modeling (`main.py`):** Processes up to `14,042` logged intervals across `4,246` boreholes (`248` holes / `4,018` 5 m composites in the Mt Sears prospect; `72,236` composites across the Full Paterson Province), modeling the regional Cover–Basement unconformity surface and multi-class lithology (`6`–`24` classes) with hierarchical probability gating, Thin-Plate Spline (TPS) topography clipping, lateral data-support masking, Monte Carlo Dropout (MC-Dropout) epistemic uncertainty quantification, and entropy-driven infill drill targeting.
2. **Fimiston Gold Deposit Orebody, Grade–Tonnage & High-Grade Modeling (`scripts/run_fimiston_pipeline.py` and companion scripts):** Processes `3,651` assay/geology intervals across `42` boreholes (`5` deep diamond drillholes including cumulative downhole trajectory integration for wedge/daughter hole `GGGD053B`, plus `37` shallow air-core `IAC` holes; `3,852` 2.0 m composites). It extends the stratigraphic–lithological pipeline with continuous 3D gold-grade estimation (`GeoGradeResAttnNet`), dedicated rare-event `>= 2.0 g/t` high-grade orebody classification (`GeoHighGradeNet`), 3D vein-type interpolation, horizontal/vertical grade–tonnage sectioning, closed 3D CAD wireframe export (`.obj`, `.stl`, `.ply`), studio cutaway rendering, volumetric ray-cast heatmaps, and Shapley explainability (`Exact Coalition Shapley` and pure-geology `KernelSHAP`).

Independent execution of the repository test suite confirmed **`12 / 12` unit tests passing** in `70.14 s`. Analysis of verified validation artifacts demonstrates strong stratigraphic generalization (Mt Sears blind-hole unconformity `MAE = 4.84 m`, `97.83%` within `±15 m`; monotonic blind-hole error vs. Shannon entropy calibration from `11.11%` in Q1 to `63.83%` in Q4) and competitive 3D lithological Macro-F1 (`0.5267` on Mt Sears unconditioned 3D voxels; `74.95%` point accuracy and `88.05%` unconditioned voxel accuracy on Fimiston 4-fold stratified blind holdout). At the same time, rigorous source-code inspection highlights critical scientific and engineering limitations—including a same-hole $k$-NN fallback bug under `exclude_same_hole=True`, pre-CV normalization leakage in the main pipelines, weak out-of-fold continuous gold-grade generalization across sparse deep holes (`Log10 R² = -0.1323` on blind holdout), and scoped-out explicit 3D fault-plane modeling—which are documented transparently alongside concrete remediation pathways.

---

## Table of Contents

- [Chapter 1: Introduction](#chapter-1-introduction)
- [Chapter 2: Existing System and Proposed System](#chapter-2-existing-system-and-proposed-system)
- [Chapter 3: Requirement Analysis](#chapter-3-requirement-analysis)
- [Chapter 4: Technology Stack](#chapter-4-technology-stack)
- [Chapter 5: System Architecture and Design](#chapter-5-system-architecture-and-design)
- [Chapter 6: Detailed Implementation](#chapter-6-detailed-implementation)
- [Chapter 7: Database and Data Persistence Design](#chapter-7-database-and-data-persistence-design)
- [Chapter 8: Testing and Validation](#chapter-8-testing-and-validation)
- [Chapter 9: Results and Discussion](#chapter-9-results-and-discussion)
- [Chapter 10: Limitations and Future Enhancements](#chapter-10-limitations-and-future-enhancements)
- [Chapter 11: Conclusion](#chapter-11-conclusion)
- [References](#references)

---

## Chapter 1: Introduction

### 1.1 Project Overview

Three-dimensional (3D) subsurface geological and orebody modeling is a foundational engineering activity in mineral exploration, resource estimation, geotechnical design, and mine planning. In practice, subsurface characterization must reconstruct continuous 3D rock-unit boundaries, stratigraphic horizons, structural corridors, and metal grade distributions from sparse, unevenly spaced one-dimensional drillhole intersections.

The **Paterson Province & Fimiston 3D Geological and Orebody Modeling Platform** is a modular, rule-guided Python and PyTorch software system developed to automate and standardize 3D lithological, stratigraphic, and gold-grade block modeling from tabular borehole mastersheets. Building on the Capsule Network geological classification architecture of He et al. (2025) and the structural geological modeling principles codified by Wellmann & Caumon (2018), the platform implements a multi-stage computational pipeline that ingests raw borehole Excel workbooks, fits continuous ground-surface topography, desurveys vertical and inclined drillholes (including branching daughter/wedge holes), trains depth-aware spatial cross-attention neural models, reconstructs regular and 2× upsampled 3D voxel volumes, audits quantitative compliance against seven geological modeling rules, and exports both interactive browser-based 3D WebGL visualizations and industry-standard CAD wireframe meshes.

### 1.2 Background and Motivation

Exploration campaigns in Western Australian mineral provinces—such as the Proterozoic **Paterson Province** (host to world-class copper–gold and uranium mineralization concealed beneath Cainozoic and Permian cover) and the Archean **Fimiston Gold Deposit** in Kalgoorlie (an orogenic lode-gold system hosted in metamorphosed basalt, dolerite, felsic volcanics, porphyry intrusives, and shear/vein corridors)—produce heterogeneous drillhole datasets characterized by:

- **Severe spatial sparsity and clustering:** Dense shallow air-core (`IAC`) drilling across cover regolith juxtaposed against a handful of deep inclined diamond drillholes probing `1,000–1,800 m` vertical depth.
- **Strong geological anisotropy:** Flat-lying horizontal cover sequences contrasting sharply with steeply dipping Archean greenstone stratigraphy and hydrothermal ore shoots.
- **Extreme class and grade imbalance:** Dominant background host units (e.g., `Sandstone`, `Schist`, `Basalt`, `Dolerite`) outnumber economically vital minority domains (`Shear / Vein Zone`, `Porphyry intrusive`, `Orthogneiss`, and high-grade `Au >= 2.0 g/t` intervals at `1.92%` prevalence) by one to two orders of magnitude.
- **Strict physical and stratigraphic invariants:** Unconstrained machine learning models frequently predict rock above the ground surface, extrapolate unphysical rock "blowouts" into undrilled corners, generate salt-and-pepper isolated voxel speckles, or invert stratigraphic superposition by placing younger Cainozoic cover sediments beneath older crystalline basement.

These real-world challenges motivate an integrated engineering framework that embeds domain-specific geological rules directly into feature engineering, neural gating, loss formulation, 3D volumetric post-processing, and automated compliance auditing.

### 1.3 Problem Statement

Conventional 3D geological modeling workflows suffer from a persistent trade-off between **manual geometric labor** (explicit CAD wireframing), **oversimplified spatial smoothness** (linear IDW and Kriging), and **geologically unconstrained statistical inference** (naive machine learning classifiers). Specifically, the repository addresses five concrete technical problems:

1. **Stratigraphic Inversion:** Preventing younger Cover units (e.g., Quaternary sediments, Regolith) from leaking into older Basement domains below the unconformity surface.
2. **Spatial Anisotropy and Trajectory Distortion:** Representing multi-scale horizontal-to-vertical continuity differences (`aniso_z_scale = 2.0` to `8.0`) and accurately reconstructing 3D coordinates of deviated deep holes and branching wedge holes (`GGGD053B` kicking off `GGGD053` at `748.1 m`).
3. **Minority Lithology and High-Grade Collapse:** Countering severe class imbalance in lithology classification and extreme skew/zero-inflation in gold assay distributions (`0.005` to `> 30 g/t Au`).
4. **Topographic and Data-Support Violations:** Eliminating rock predictions above actual collar topography and preventing uncontrolled extrapolation beyond drilled corridors.
5. **Quantifiable Uncertainty and Auditable Validation:** Moving beyond unverified visual models to produce calibrated 3D epistemic uncertainty maps, prioritized infill drill targets, strict blind-hole holdout benchmarks, and feature-level explainability.

### 1.4 Project Objectives

Based on the actual implemented modules and scripts across the repository, the system fulfills the following primary objectives:

1. **Unified Multi-Deposit Data Ingestion & Desurveying:** Standardize both Paterson Province (`Common_Only`) and Fimiston (`MasterSheet`, v1 and v2 modelling schemas) borehole datasets, validate stratigraphic column alignment, fit TPS-RBF topography surfaces, and generate regular 3D desurveyed composites.
2. **Hierarchical Two-Stage Neural Classification:** Train `GeoResAttnCapsNetPlus` models for Stage 1 Cover/Basement separation and Stage 2A multi-class lithology classification, coupled via explicit probabilistic hierarchical gating (`apply_hierarchical_gate`).
3. **3D Gold Grade, High-Grade Domain & Vein Modeling:** Estimate continuous 3D gold grade (`Au_mean_ppm`), mineralized probability (`P(Au >= cutoff)`), dedicated `>= 2.0 g/t` high-grade domains (`GeoHighGradeNet`), and 3D vein-type distributions for the Fimiston deposit.
4. **Rule-Guided 3D Volumetric Post-Processing:** Enforce all seven geological modeling rules through anisotropic 3D Gaussian smoothing, connected-component speckle removal, sub-voxel unconformity extraction, topographic and ellipsoidal/horizontal support masking, 2× cubic-spline upsampling, and hard-data borehole conditioning.
5. **Resource Reporting, CAD Export & Interactive 3D Visualization:** Generate horizontal/vertical geological and grade sections, specific-gravity (SG) weighted grade–tonnage curves, closed triangulated `.obj`/`.stl`/`.ply` orebody solids with exact Divergence-Theorem volumes and PCA plunge orientations, studio cutaway renders, and self-contained interactive Plotly WebGL HTML viewers.
6. **Rigorous Verification, Benchmarking & Explainability:** Provide automated unit testing (`pytest`), hole-grouped and segment-block cross-validation, strict blind-hole holdout benchmarks against classical baselines (3D IDW, Random Forest, HistGradientBoosting), uncertainty calibration checks, and exact/kernel SHAP interpretability.

### 1.5 Scope of the Project

To maintain strict fidelity to repository evidence, Table 1.1 distinguishes features that are **fully implemented**, **partially implemented**, and **scoped/unimplemented** in the current codebase.

| Capability Area | Implementation Status | Repository Evidence & Notes |
|---|---|---|
| Paterson 3D Stratigraphy & Lithology Pipeline (`MT_SEARS`, `RUDALL_REGION`, `FULL_PROVINCE`) | **Fully Implemented** | `main.py`, `src/data/loader.py`, `src/models/capsnet.py`, `configs/*.yaml` |
| Fimiston 3D Lithology, Continuous Au Grade, Vein & Gold-Zone Pipeline | **Fully Implemented** | `scripts/run_fimiston_pipeline.py`, `src/data/fimiston_loader.py`, `src/models/grade_net.py` |
| Dedicated `>= 2.0 ppm` High-Grade Classifier & Exclusive Associations | **Fully Implemented** | `src/models/highgrade_net.py`, `scripts/run_fimiston_2ppm_classifier.py` |
| 7-Rule Geological Compliance Audit & Top-10 Infill Targeting | **Fully Implemented** (Rules 1–6 & 7a) | `src/visualization/compliance.py`, `v3_7rule_compliance_report.csv` |
| Horizontal/Vertical Sections, SG Tonnage & Grade–Tonnage Curves | **Fully Implemented** | `scripts/generate_sections_and_tonnage.py`, `scripts/generate_fimiston_sections_tonnage.py` |
| Closed 3D CAD Wireframe Export (`.obj`, `.stl`, `.ply`), PCA Strike/Plunge & Studio/Heatmap Renders | **Fully Implemented** | `scripts/export_3d_orebody_geometry.py`, `scripts/render_3d_block_model.py`, `scripts/generate_fimiston_3d_heatmap.py` |
| Strict Blind-Hole Holdout Validation & Classical Baseline Benchmarking | **Fully Implemented** | `src/training/validation_suite.py`, `scripts/run_validation_crosscheck.py`, `scripts/run_fimiston_validation_crosscheck.py` |
| Exact Coalition Shapley & Pure-Geology KernelSHAP Interpretability | **Fully Implemented** | `scripts/run_fimiston_shap_analysis.py` |
| Automated Unit Tests (`pytest`) | **Partially Implemented** | `12` tests in `tests/test_pipeline.py` & `tests/test_fimiston.py` (all pass); does not cover `highgrade_net.py`, `interactive_3d.py`, `export_3d_orebody_geometry.py`, or end-to-end CLI smoke tests |
| Explicit 3D Fault-Plane & Structural Displacement Modeling (Rule 7b) | **Scoped / Unimplemented** | Explicitly marked `"SCOPED (Faults)"` in `src/visualization/compliance.py#L137` ("Phase 2") |
| Geostatistical Kriging Benchmark (Ordinary / Indicator Kriging) | **Planned / Unimplemented** | Mentioned in audit recommendations; not implemented in `validation_suite.py` |
| Web Backend Server, REST API, Multi-User Authentication, or RDBMS | **Not Applicable / Absent** | Local batch CLI scientific application with file-based storage and client-side static Plotly HTML viewers |

*Table 1.1: Scope and verified implementation status matrix of the repository.*

### 1.6 Intended Users

The platform is engineered for four primary technical user personas:

- **Exploration Geologists:** Use 2D cross-sections, interactive 3D stratigraphic layer and fence viewers, unconformity maps, and Top-10 entropy-ranked infill drilling coordinates to design follow-up drilling campaigns.
- **Resource Geologists & Mining Engineers:** Consume Fimiston horizontal/vertical grade–tonnage tables, cut-off curves (`0.0` to `3.0 g/t Au`), rock-type metal allocations, and CAD-ready `.obj`/`.stl`/`.ply` orebody wireframes for downstream mine planning software (e.g., Leapfrog, Surpac, Vulcan, Blender).
- **Geoscience Machine Learning Researchers:** Extend or benchmark the PyTorch spatial cross-attention architectures (`GeoResAttnCapsNetPlus`, `GeoGradeResAttnNet`, `GeoHighGradeNet`), inspect blind-hole generalization against classical ML baselines, and analyze exact Shapley attributions.
- **Technical Evaluators & QA Auditors:** Review the automated 7-rule geological compliance reports, blind-hole unconformity residuals, monotonic uncertainty calibration curves, and reproducible YAML/checkpoint configurations.

### 1.7 Expected Outcomes

Executing the platform against compliant borehole mastersheets produces:
1. Reproducible, versioned PyTorch checkpoints (`.pt`) and compressed multi-layer 3D voxel block models (`voxel_model_3d_v3.npz`).
2. Quantitative validation evidence demonstrating out-of-fold generalization, baseline competitiveness, stratigraphic realism, and calibrated epistemic uncertainty.
3. Publication-ready 2D cross-section figures, 3D cutaway studio renders, self-contained WebGL HTML explorers, resource grade–tonnage CSV inventories, and closed 3D CAD solids.

---

## Chapter 2: Existing System and Proposed System

### 2.1 Existing Approaches and Their Limitations

In contemporary mineral exploration and subsurface engineering, 3D geological and orebody modeling typically relies on one of four established paradigms, each exhibiting structural limitations when confronted with sparse, multi-scale borehole datasets:

1. **Explicit Wireframe CAD Modeling:** Geologists manually digitize lithological and orebody polygons on sequential 2D sections and stitch them into 3D triangulated solids. While this captures expert geological intuition, it is labor-intensive, subjective, non-reproducible across interpreters, slow to update as new drillholes arrive, and incapable of yielding calibrated probabilistic uncertainty volumes.
2. **Implicit Potential-Field Interpolation & Classical Geostatistics (IDW, Ordinary Kriging, Indicator Kriging):** Distance-weighted or variogram-based linear estimators smoothly interpolate scalar fields and grades. However, inverse-distance weighting (IDW) ignores complex non-linear interactions between depth-below-surface, structural orientation, alteration zoning, and multi-class lithology; variogram modeling breaks down when sparse deep diamond holes (`5` holes in Fimiston) provide insufficient pairs for directional variography; and linear estimators struggle to enforce multi-stage hierarchical stratigraphic rules without manual domaining.
3. **Standard Tabular Machine Learning (Random Forest, Gradient Boosted Decision Trees):** Tree ensembles trained on raw `(X, Y, Z)` coordinates or summary neighborhood statistics achieve competitive pointwise accuracy on majority rock classes (verified in Chapter 8, where Random Forest reaches `76.46%` raw accuracy on Mt Sears). However, axis-aligned decision trees generate blocky, staircase-like 3D artifacts, underperform on minority geological units (Macro-F1 `0.4622` vs. `0.5267` for the proposed 3D system on Mt Sears), lack native spatial cross-attention over individual neighbor vectors, and degrade sharply on steeply dipping sparse deposits (`41.04%` accuracy for Random Forest vs. `74.95%` for `Geo-ResAttnCapsNet+ v3` on Fimiston blind holdout).
4. **Unconstrained Deep Learning (Standard MLPs, 3D CNNs, Ungated CapsNets):** Regular 3D convolutional networks require dense volumetric inputs rather than irregular drillhole point clouds, whereas coordinate-only MLPs suffer from spectral bias (oversmoothing sharp contacts) and frequently violate physical boundaries—predicting rock above topography, inverting cover below basement, or extrapolating unverified rock units across undrilled grid corners.

### 2.2 Problems with Existing Solutions

Synthesizing these limitations reveals five recurring operational failures in legacy workflows:
- **Violation of Geological Superposition:** Flat-lying surficial cover units leak below basement unconformities in unconstrained classifiers.
- **Unbounded Extrapolation and Air Artifacts:** Predictions above the topographic surface or kilometers outside drilled footprints distort volume and tonnage calculations.
- **Class-Imbalance Blindness:** Economic or structurally critical minor units (e.g., `Shear / Vein Zone`, `Orthogneiss`, `Au >= 2.0 g/t` shoots) are suppressed by standard cross-entropy or squared-error objectives.
- **Lack of Calibrated Spatial Uncertainty:** Deterministic models provide no defensible quantitative map of where additional drilling would most reduce geological ambiguity.
- **Fragmented Toolchains:** Separate proprietary tools are typically required for desurveying, modeling, tonnage slicing, CAD export, and validation, preventing reproducible single-command auditing.

### 2.3 Proposed Solution

The repository implements an end-to-end **Rule-Guided Hierarchical Deep Learning and Geostatistical Post-Processing System** designed around a unified spatial representation and explicit physical constraints:

1. **4D Depth-Aware Spatial Representation + Anisotropic $k$-NN Context:** Every query location is represented by normalized 4D coordinates `[x_norm, y_norm, z_norm, depth_below_surf_norm]` (computed relative to a fitted Thin-Plate-Spline RBF ground surface) paired with `k = 32` anisotropic nearest-neighbor drillhole tokens encoding relative 3D displacement vectors, horizontal and anisotropic distances, normalized IDW weights, and neighbor geological/assay attributes.
2. **Shared Cross-Attention Backbone with Task-Specific Heads:**
   - **Random Fourier Feature (RFF) Encoding** mitigates neural spectral bias and resolves sharp stratigraphic boundaries.
   - **Two-Layer Multi-Head Spatial Cross-Attention + PreNorm Residual MLPs** dynamically attend to individual neighbor borehole samples rather than collapsing them to fixed isotropic averages.
   - **IDW-Weighted Context Pooling** preserves strong local spatial anchoring alongside global attention.
   - **Dynamic-Routing Capsule Head (`GeoResAttnCapsNetPlus`)** trained with `FocalMarginHybridLoss` classifies Cover/Basement (Stage 1) and multi-class lithology (Stage 2A).
   - **Residual Grade + Mineralized Probability Head (`GeoGradeResAttnNet`)** predicts `log10(Au + 0.005)` residuals over an anisotropic IDW prior alongside `P(Au >= cutoff)` using sample-weighted Huber + class-weighted BCE loss.
   - **Dedicated Rare-Event Classifier (`GeoHighGradeNet`)** directly models `P(Au >= 2.0 ppm)` using class-weighted Binary Focal Loss (`gamma = 2.0`) and alteration/lithology/halo k-NN tokens.
3. **Explicit Seven-Rule Geological Enforcement:** Hierarchical domain probability gating (Rule 1), anisotropic 3D Gaussian smoothing and connected-component cleanup (Rule 2), anisotropic 3D $k$-NN and 4D depth encoding (Rule 3), TPS-RBF topography clipping (Rule 4), horizontal/ellipsoidal data-support masking and 95th-percentile depth floor (Rule 5), hole-grouped validation plus exact borehole voxel conditioning (Rule 6), and MC-Dropout epistemic uncertainty plus Top-10 infill targeting (Rule 7).
4. **Integrated Downstream Engineering Suite:** Direct generation of horizontal/vertical sections, SG-weighted grade–tonnage curves, closed Marching-Cubes CAD meshes (`.obj`, `.stl`, `.ply`), interactive WebGL viewers, blind-hole benchmarks, and SHAP interpretability reports from a single compressed `.npz` block model.

### 2.4 Advantages of the Proposed System

- **Physical and Stratigraphic Fidelity:** Pure-cover leakage into basement is driven below `0.7%` across all runs (`0.31%` Mt Sears raw, `0.09%` Fimiston 7-class, `0.01%` Fimiston 8-class), with zero voxels predicted above topography.
- **Superior Minority-Class & Sparse-Deposit Generalization:** Outperforms classical baselines on Mt Sears Macro-F1 (`0.5267` vs. `0.4622` RF / `0.4252` IDW) and dramatically outperforms all classical baselines on Fimiston 4-fold blind-hole lithology (`74.95%` point / `88.05%` voxel accuracy vs. `41.04%` RF / `40.76%` IDW).
- **Actionable, Calibrated Uncertainty:** MC-Dropout normalized Shannon entropy correlates strictly monotonically with true blind-hole error rates in both Paterson (`11.11% -> 63.83%`) and Fimiston (`3.52% -> 27.23%`), enabling objective infill drillhole siting.
- **Full Reproducibility & Open-Source Portability:** Pure Python/PyTorch stack driven by human-readable YAML configurations and deterministic seeds, exporting vendor-neutral `.npz`, `.csv`, `.html`, and `.obj/.stl/.ply` artifacts without commercial GIS/mining license lock-in.

### 2.5 Comparative Analysis: Existing vs. Proposed Approaches

| Evaluation Criterion | Explicit CAD Wireframing | Classical Geostatistics (IDW / Kriging) | Tabular ML (RF / GBDT) | Unconstrained Deep Learning | Proposed Platform (`Geo-ResAttnCapsNet+ v3`) |
|---|---|---|---|---|---|
| **Automation & Reproducibility** | Low (manual) | High | High | High | **High** (YAML-driven CLI + seeded runs) |
| **Stratigraphic Superposition Enforcement** | Manual | Requires manual domaining | None | None | **Automated** (Stage 1 + Hierarchical Gate, Rule 1) |
| **Topography & Support Masking** | Manual clipping | External mask required | None | None | **Integrated** (TPS-RBF + 2D/3D support corridor, Rules 4–5) |
| **Anisotropic Spatial Attention** | N/A | Fixed distance/variogram weights | Axis-aligned splits | Grid-bound or isotropic | **Learned** (2-layer MHA over 32 aniso $k$-NN tokens, Rule 3) |
| **Minority Unit Preservation** | Interpreter-dependent | Smoothed out | Poor Macro-F1 | Often collapses | **Enhanced** (Focal-Margin loss + balanced sampling) |
| **Epistemic Uncertainty Maps** | None | Kriging variance (stationary) | Tree variance (uncalibrated) | Rarely integrated | **Calibrated** (MC-Dropout Shannon entropy + Top-10 infill) |
| **Hard-Data Borehole Honor** | Exact at picks | Exact at samples (Kriging) | Approximate | Approximate | **Conditioned** (Exact voxel locking on core & 2× grids, Rule 6) |
| **Downstream CAD & WebGL Export** | Native (commercial) | Third-party required | None | None | **Built-in** (`.obj/.stl/.ply`, Plotly WebGL HTML, Grade–Tonnage) |
| **Model Explainability** | Implicit | Analytical weights | Feature importance | Black-box | **Integrated** (Exact Coalition Shapley & Pure-Geology KernelSHAP) |

*Table 2.1: Technical comparison between existing 3D geological modeling approaches and the proposed system.*

---

## Chapter 3: Requirement Analysis

### 3.1 Functional Requirements

Table 3.1 specifies the verified functional requirements implemented in the repository.

| ID | Category | Functional Requirement Description | Implementing Module(s) |
|---|---|---|---|
| **FR-01** | Configuration | Load pipeline hyperparameters from YAML profiles with recursive deep-merge over built-in defaults and CLI flag overrides. | `src/config.py`, `configs/*.yaml` |
| **FR-02** | Paterson Ingestion | Load Paterson Excel workbooks (`Common_Only`), normalize `Rock type` / `ROCK_TYPE`, filter invalid intervals, warn on stratigraphic misalignment, and filter by `MT_SEARS`, `RUDALL_REGION`, or `FULL_PROVINCE`. | `src/data/loader.py`, `scripts/build_aligned_grouped_dataset.py` |
| **FR-03** | Fimiston Ingestion | Load Fimiston `MasterSheet` workbooks (both v1 and v2 modelling column schemas), map `19` raw lithologies into `7` or `8` host units, optionally isolate structural/vein units, and parse `Au`, `Alteration`, `Vein_type`, and `Shear_intensity`. | `src/data/fimiston_loader.py` |
| **FR-04** | Topography Modeling | Fit a continuous Thin-Plate-Spline RBF ground surface `RL(X, Y)` from borehole collars and compute `Depth_Below_Surf = max(0, Topo_RL - Z)` for composites and grid voxels. | `src/data/loader.py` (`TopographySurface`) |
| **FR-05** | 3D Desurveying | Convert drillhole intervals into regular composites via straight-hole projection (5.0 m, Paterson) or cumulative downhole integration supporting wedge/daughter hole kickoff (`GGGD053B` from `GGGD053`, 2.0 m, Fimiston). | `src/data/loader.py`, `src/data/fimiston_loader.py` |
| **FR-06** | Domain & Feature Encoding | Collapse rare classes (`< min_holes_per_class`) into `'Other'`, construct Cover/Basement compatibility masks (`>= 5%` threshold), normalize 4D coordinates, and build anisotropic 3D `cKDTree` $k$-NN tokens (`k = 32`). | `src/data/labels.py`, `src/data/features.py` |
| **FR-07** | Hierarchical Neural Classification | Train `GeoResAttnCapsNetPlus` for Stage 1 Cover/Basement and Stage 2A multi-class lithology using `FocalMarginHybridLoss`, and apply probabilistic hierarchical gating. | `src/models/capsnet.py`, `src/models/gating.py`, `src/training/trainer.py` |
| **FR-08** | Continuous Gold-Grade & Ore Modeling | Train `GeoGradeResAttnNet` to predict residual `log10(Au + 0.005)` and `P(Au >= cutoff)` with MC-Dropout epistemic grade uncertainty and Stage 3 hybrid IDW blending. | `src/models/grade_net.py`, `scripts/run_fimiston_pipeline.py` |
| **FR-09** | Dedicated High-Grade Delineation | Train `GeoHighGradeNet` with class-weighted Binary Focal Loss to classify `Au >= 2.0 ppm`, export closed 2.0 ppm meshes, and quantify exclusive lithology/alteration associations. | `src/models/highgrade_net.py`, `scripts/run_fimiston_2ppm_classifier.py` |
| **FR-10** | Cross-Validation & Blind Holdout | Execute hole-grouped CV (`GroupKFold`), 30 m segment-block CV (`StratifiedGroupKFold`), and strict blind-hole holdout benchmarking against 3D IDW, Random Forest, and HistGradientBoosting. | `src/training/cross_validation.py`, `src/training/validation_suite.py`, `scripts/run_*_validation_crosscheck.py` |
| **FR-11** | 3D Volume Reconstruction | Construct 3D voxel grids, apply topography and 2D/3D data-support masks, run MC-Dropout inference, smooth probabilities, remove small connected components, extract sub-voxel unconformity `Z(x,y)`, apply 2× cubic-spline upsampling, condition borehole voxels, and save compressed `.npz` volumes. | `src/postprocessing/volume.py`, `main.py`, `scripts/run_fimiston_pipeline.py` |
| **FR-12** | Visualization & Interactive 3D | Generate 4-panel 2D cross-section PNGs, 3D unconformity/fence PNGs, interactive Plotly Marching-Cubes and Fence HTML viewers, cutaway block studio renders, and ray-cast volumetric heatmaps. | `src/visualization/cross_sections.py`, `src/visualization/interactive_3d.py`, `scripts/render_3d_block_model.py`, `scripts/generate_fimiston_3d_heatmap.py` |
| **FR-13** | Resource & CAD Geometry Export | Compute horizontal/vertical slice volume, SG-weighted tonnage, grade–tonnage curves (`0.0–3.0 g/t`), closed Marching-Cubes `.obj`/`.stl`/`.ply` meshes, Divergence-Theorem volumes, and PCA strike/plunge axes. | `scripts/generate_*_sections_tonnage.py`, `scripts/export_3d_orebody_geometry.py` |
| **FR-14** | Compliance Auditing & Infill Targeting | Generate quantitative 7-rule geological compliance CSV reports and rank Top-10 local-maxima entropy infill drilling coordinates. | `src/visualization/compliance.py` |
| **FR-15** | Model Interpretability (XAI) | Compute Exact Coalition Shapley attributions on PyTorch models (grade, ore probability, MC-Dropout uncertainty) and pure-geology KernelSHAP with zero neighbor Au leakage. | `scripts/run_fimiston_shap_analysis.py` |
| **FR-16** | Checkpoint Reuse | Support `--from-checkpoints` and `--skip-cv` flags to regenerate 3D volumes and visualizations without re-training neural weights. | `main.py`, `scripts/run_fimiston_pipeline.py` |

*Table 3.1: Verified functional requirements and corresponding source modules.*

### 3.2 Non-Functional Requirements

| ID | Quality Attribute | Target / Verified System Behavior | Implementation Mechanism |
|---|---|---|---|
| **NFR-01** | Reproducibility | Deterministic weight initialization, fold splitting, and sampling for a given seed (`seed = 42`). | `seed_everything()` seeding NumPy & PyTorch; YAML config persistence. |
| **NFR-02** | Portability & Hardware Flexibility | Execute cleanly on CPU-only workstations as well as CUDA-enabled GPUs (`device: auto \| cpu \| cuda`). | PyTorch device abstraction; CPU-scaled configs (`fast_cpu_config.yaml`, `full_province_cpu_config.yaml`, `fimiston_config.yaml`). |
| **NFR-03** | Performance & Scalability | Support prospect grids (`48×48×32 = 73,728` voxels) up to regional/deposit grids (`80×64×72 = 368,640` core / `160×128×144 = 2.95M` upsampled voxels) in batched inference (`batch_size = 2048–8192`). | Batched PyTorch inference; Fimiston restricts inference to `valid_mask_3d` supported voxels (`98,296 / 368,640 = 26.7%`). |
| **NFR-04** | Memory Efficiency | Persistent 3D volumes remain compact on disk (`1.8 MB` to `11.5 MB` per `.npz`). | `np.savez_compressed`, `float32` probabilities/grades, `int16` discrete classes. |
| **NFR-05** | Modularity & Maintainability | Clean separation of concerns across `data/`, `models/`, `training/`, `postprocessing/`, `visualization/`, and `scripts/`. | Package-oriented `src/` hierarchy with reusable functions and explicit type annotations. |
| **NFR-06** | Geological Reliability | Enforce `0` above-ground voxels, `< 1%` cover-in-basement leakage, and `> 95%` prospect borehole honor after conditioning. | Automated 7-rule audit CSV (`v3_7rule_compliance_report.csv`). |
| **NFR-07** | Zero-Network Offline Execution | All training, inference, CAD export, and HTML visualization operate completely offline (no external API calls). | Local file I/O; Plotly `write_html()` embeds figure data cleanly; Chrome PDF export uses local CSS without CDNs. |
| **NFR-08** | Verification & Testability | Core transformations, neural forward passes, loss finiteness, and compliance helpers verifiable via automated tests. | `pytest` unit test suite (`12` tests in `tests/`). |

*Table 3.2: Non-functional requirements and verification mechanisms.*

### 3.3 Hardware Requirements

| Tier | CPU | System RAM | GPU (Optional) | Storage | Typical Workload |
|---|---|---|---|---|---|
| **Minimum (CPU Prototyping)** | 4-core x86_64 CPU | 8 GB RAM | None (CPU-only PyTorch) | 2 GB free SSD | `fast_cpu_config.yaml` (`48×48×32`), unit tests, checkpoint-based visualization |
| **Recommended (Full Production & Validation)** | 8+ core modern x86_64 CPU | 16–32 GB RAM | NVIDIA CUDA GPU (6+ GB VRAM) | 10 GB free SSD (for multi-run HTML viewers & meshes) | Full Paterson Province (`72,236` composites), Fimiston `80×64×72` + 2× upsampling, 4-fold blind-hole validation, SHAP |
| **Verified Test Host (This Report)** | Windows x64 Workstation | Verified sufficient for `160×128×144` volumes & `12/12` pytest | CPU-only (`torch 2.15.0+cpu`) | Local NTFS (`E:\`) | Confirmed `12/12` pytest in `70.14 s`; verified existing runs: Mt Sears blind validation `2.89 min`, Fimiston 4-fold validation `18.87 min`, Fimiston SHAP `0.91 min` |

*Table 3.3: Hardware requirements and verified execution environment.*

### 3.4 Software Requirements

- **Operating System:** Windows 10/11 (PowerShell 5.1+ for `.ps1` orchestration scripts) or Linux/macOS (for all Python CLI entrypoints).
- **Python Runtime:** Python `>= 3.10` (verified on Python `3.11.9`; original `env/pyvenv.cfg` created with Python `3.11.0`).
- **Core Python Packages:** Declared in `requirements.txt` (`numpy>=1.24`, `pandas>=2.0`, `scipy>=1.10`, `scikit-learn>=1.3`, `matplotlib>=3.7`, `seaborn>=0.12`, `openpyxl>=3.1`, `torch>=2.0`, `plotly>=5.15`, `scikit-image>=0.21`, `pyyaml>=6.0`) plus `pytest` (`9.2.0` installed) and optional `python-docx` (`1.2.0` installed) / Google Chrome or Microsoft Edge for report export.
- **Browser (for Interactive 3D Inspection):** Any modern WebGL-capable desktop browser (Chrome, Edge, Firefox) capable of rendering `6–63 MB` standalone Plotly HTML files.

### 3.5 Development Environment

Inspection of the workspace reveals the following verified development configuration:
- **Version Control:** Git repository with `.gitignore` and three recorded commits on the main history (`64ab0aa`, `751c21e`, `30a09fe`), plus active working-tree additions for Fimiston 2.0 ppm classification, SHAP analysis, 3D block studio rendering, volumetric heatmaps, and `work_fimiston_modelling/`.
- **Virtual Environment:** Local virtual environment at `env/` (`env\Lib\site-packages`), invoked via `work_fimiston_modelling/run_pipeline.ps1` using Python `3.11.9` with `PYTHONPATH` pointed at `env\Lib\site-packages`.
- **Exploratory Notebooks:** Three Jupyter notebooks in `ipynb/` (`data-main-analyss.ipynb`, `data_anaysis.ipynb`, `Paterson_3D_Geological_Modeling_GeoResAttnCapsNet_v3_RuleGuided.ipynb`) documenting exploratory data analysis and the v3 notebook prototype refactored into `src/`.

### 3.6 User Requirements

- **Exploration Geologists** require clear visual correlation between logged drillhole lithology and interpolated 3D sections, explicit delineation of the Cover–Basement unconformity, and ranked UTM coordinates for high-uncertainty infill drilling.
- **Resource & Mining Engineers** require auditable specific-gravity assumptions, reproducible grade–tonnage curves across standard gold cut-offs (`0.0` to `3.0 g/t`), and watertight triangulated 3D solids importable into CAD/mining packages.
- **Developers & Researchers** require modular, readable Python modules, centralized YAML configuration, fast checkpoint reloading (`--from-checkpoints`), automated unit tests, and honest diagnostic reporting of validation limitations.

### 3.7 System Constraints

1. **No Live Database or Web Server:** All inputs and outputs are local filesystem artifacts; concurrent multi-user writes to the same output directory are not supported.
2. **CPU Compute Budget on Large Grids:** Full Paterson Province (`72,236` composites) and Fimiston (`368,640` voxels with `10` MC-Dropout passes) require careful epoch/batch/pass scaling when running without CUDA acceleration.
3. **Drillhole Data Quality Dependencies:** Model fidelity is bounded by input collar accuracy, survey intervals (downhole `Dip`/`Azimuth`), and row alignment between `Rock type` and `SIMPLE_STRAT` (as demonstrated by the misaligned `Mastersheet_Paterson_geology_azimuth_filled_2.xlsx` file that necessitated `scripts/build_aligned_grouped_dataset.py`).
4. **Statistical Constraints of Sparse Deep Drilling:** In Fimiston, `94%` of composites originate from only `5` deep diamond holes (`4` independent deep hole groups when keeping parent `GGGD053` and wedge `GGGD053B` together), imposing fundamental geometric limits on blind-hole grade generalization and minor-unit cross-validation.

---

## Chapter 4: Technology Stack

### 4.1 Programming Languages

- **Python (`3.11.9` verified):** Primary implementation language for all core library modules (`src/`), CLI pipelines (`main.py`, `scripts/`), and automated unit tests (`tests/`). Chosen for its mature scientific computing, deep learning, geostatistics, and visualization ecosystem.
- **PowerShell (`5.1+`):** Used in `work_fimiston_modelling/run_pipeline.ps1` to orchestrate sequential multi-stage execution (core pipeline, sections/tonnage, CAD mesh export, cutaway rendering, and optional validation/2 ppm/SHAP stages) on Windows workstations.
- **YAML (`1.2` via PyYAML):** Declarative configuration language powering seven domain-specific modeling profiles in `configs/`.
- **HTML5 / CSS3 / WebGL (Generated Output):** Client-side interactive 3D visualization output generated programmatically via Plotly (`fig.write_html()`) and print-ready HTML/PDF documentation templates (`scripts/export_*_pdf.py`).

### 4.2 Deep Learning and Numerical Frameworks

- **PyTorch (`2.15.0+cpu` verified; `>= 2.0` required):** Implements all neural architectures (`GeoResAttnCapsNetPlus`, `DigitCapsLayer`, `RandomFourierEncoding`, `PreNormResMLP`, `GeoGradeResAttnNet`, `GeoHighGradeNet`), custom loss functions (`FocalMarginHybridLoss`, weighted Smooth-L1 + BCE, class-weighted Binary Focal Loss), `AdamW` optimization, `CosineAnnealingLR` scheduling, `WeightedRandomSampler`, gradient clipping, `.pt` checkpoint serialization, and stochastic MC-Dropout inference.
- **NumPy (`2.4.6` verified; `>= 1.24` required):** Underpins vectorized 3D coordinate math, anisotropic distance scaling, probability gating, entropy computation, voxel grid construction, and compressed `.npz` 3D block persistence.
- **SciPy (`1.17.1` verified; `>= 1.10` required):** Provides four mission-critical spatial and volumetric algorithms: `scipy.interpolate.RBFInterpolator` (Thin-Plate-Spline ground topography), `scipy.spatial.cKDTree` (fast anisotropic 3D $k$-NN and support-corridor queries), `scipy.ndimage` (`gaussian_filter`, connected-component `label`, `zoom` cubic-spline upsampling, `maximum_filter` for infill target local maxima), and `scipy.interpolate.RegularGridInterpolator` (sub-voxel unconformity and topography validation interpolation).

### 4.3 Geospatial, Statistical, and Machine Learning Libraries

- **pandas (`3.1.1` verified; `>= 2.0` required) & openpyxl (`3.1.5` verified; `>= 3.1` required):** Ingest multi-sheet `.xlsx` geological mastersheets, clean and standardize string/numeric columns, aggregate collars and voxel-mode borehole conditioning tables, and export audit, slice, and grade–tonnage `.csv` reports.
- **scikit-learn (`1.9.1` verified; `>= 1.3` required):** Supplies `LabelEncoder`, hole-grouped splitting (`GroupKFold`, `StratifiedGroupKFold`, `GroupShuffleSplit`), classical 3D validation baselines (`RandomForestClassifier`, `RandomForestRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`), and comprehensive classification/regression metrics (accuracy, balanced accuracy, macro/weighted F1, Cohen's Kappa, ROC-AUC, PR-AUC, Brier score, RMSE, MAE, $R^2$).
- **scikit-image (`0.26.0` verified; `>= 0.21` required):** Executes 3D isosurface extraction via `skimage.measure.marching_cubes` and triangulated surface area calculation via `mesh_surface_area` for both interactive stratigraphic shells and CAD-ready `.obj`/`.stl`/`.ply` orebody solids.

### 4.4 Visualization, Interactive 3D, and Document Export Stack

It is important to clarify architecturally that this project **does not include a traditional frontend web application** (such as React, Angular, or Vue) or an HTTP server. Instead, its user-facing visual layer consists of:

- **Plotly (`7.2.0` verified; `>= 5.15` required):** Generates self-contained interactive 3D WebGL HTML viewers (`go.Mesh3d`, `go.Surface`, `go.Scatter3d`, `go.Volume`) with layer-peeling legends, hover metadata, and interactive view-switching dropdown buttons (`updatemenus`).
- **Matplotlib (`3.11.2` verified; `>= 3.7` required) & Seaborn (`0.13.2` verified; `>= 0.12` required):** Produce 250–300 DPI publication-grade 2D cross-sections, uncertainty maps, 3D fence diagrams, cutaway block studio renders (`Poly3DCollection` with directional `LightSource` shading), grade–tonnage curves, blind-hole validation charts, and SHAP attribution plots.
- **Document Export Utilities:** `python-docx` (`1.2.0` installed in `env`) and local headless Google Chrome (`chrome.exe`, invoked by `scripts/export_study_notes_pdf.py` and `scripts/export_validation_report_pdf.py`) support offline generation of `.docx` and `.pdf` engineering reports.

### 4.5 Data Persistence and Configuration Formats

The system adopts a **file-based scientific persistence architecture** (detailed in Chapter 7) rather than an RDBMS or NoSQL server:
- **Excel (`.xlsx`) & CSV (`.csv`):** Input drillhole mastersheets and tabular output inventories.
- **YAML (`.yaml`):** Human-readable experiment and deployment configuration profiles (`pyyaml 6.0.4`).
- **Compressed NumPy Archive (`.npz`):** Multi-array 3D volumetric persistence (`voxel_model_3d_v3.npz`, `fimiston_2ppm_model_3d.npz`).
- **PyTorch State Dictionary (`.pt`):** Serialized neural network parameter checkpoints.
- **JSON (`.json`):** Structured validation and SHAP summary metadata.
- **Wavefront OBJ (`.obj`), Binary STL (`.stl`), ASCII PLY (`.ply`):** Interoperable 3D CAD triangulated mesh exports written directly via custom Python/struct serializers in `scripts/export_3d_orebody_geometry.py`.

### 4.6 Testing and Automation Tools

- **pytest (`9.2.0` verified):** Automated unit and module-integration test runner executing `tests/test_pipeline.py` and `tests/test_fimiston.py`.
- **Jupyter (`ipykernel 7.4.0`, `ipython 9.19.1`):** Supports exploratory data analysis notebooks stored in `ipynb/`.

### 4.7 Complete Dependency Matrix

| Technology / Package | Declared Minimum (`requirements.txt`) | Verified Installed (`env`) | Category | Specific Role in Project |
|---|---|---|---|---|
| Python | `>= 3.10` (implied by `X \| Y` union types) | `3.11.9` | Language | Core execution runtime for all modules & CLI scripts |
| PyTorch (`torch`) | `>= 2.0` | `2.15.0+cpu` | Deep Learning | Neural models, custom losses, AdamW, MC-Dropout, `.pt` I/O |
| NumPy | `>= 1.24` | `2.4.6` | Numerical | Vectorized 3D arrays, gating, entropy, `.npz` block storage |
| pandas | `>= 2.0` | `3.1.1` | Data Tabular | Borehole tables, aggregation, slice/tonnage & compliance CSVs |
| SciPy | `>= 1.10` | `1.17.1` | Scientific / Spatial | TPS-RBF topography, `cKDTree` $k$-NN, 3D Gaussian/CC/spline ops |
| scikit-learn | `>= 1.3` | `1.9.1` | ML & Metrics | `GroupKFold`, `StratifiedGroupKFold`, RF/HGB baselines, metrics |
| scikit-image | `>= 0.21` | `0.26.0` | 3D Geometry | Marching Cubes isosurfaces & triangulated mesh surface area |
| Plotly | `>= 5.15` | `7.2.0` | Interactive 3D | Self-contained WebGL HTML viewers (`Mesh3d`, `Surface`, `Volume`) |
| Matplotlib | `>= 3.7` | `3.11.2` | 2D/3D Plotting | Cross-sections, fence diagrams, studio renders, validation plots |
| Seaborn | `>= 0.12` | `0.13.2` | Statistical Viz | Plotting style support (declared dependency; notebooks/EDA) |
| openpyxl | `>= 3.1` | `3.1.5` | Excel I/O | Reading/writing `.xlsx` borehole workbooks |
| PyYAML | `>= 6.0` | `6.0.4` | Configuration | Parsing 7 YAML pipeline profiles in `configs/` |
| pytest | Not in `requirements.txt` | `9.2.0` | Testing | Automated execution of 12 unit tests (`tests/`) |
| python-docx | Not in `requirements.txt` | `1.2.0` | Doc Export | Programmatic DOCX technical report generation |
| Pillow (`PIL`) | Transitive | `13.0.0` | Imaging | Image handling for Matplotlib/DOCX figures |

*Table 4.1: Verified technology stack and dependency inventory.*

---

## Chapter 5: System Architecture and Design

### 5.1 Overall System Architecture

The system is architected as a **five-layer modular scientific batch pipeline** that cleanly decouples CLI orchestration, domain data ingestion, neural representation learning, volumetric geostatistical post-processing, and file-based persistence. Unlike client–server web applications, all computation executes locally in-process with deterministic inputs and immutable artifact outputs.

![Figure 5.1: Five-Layer System Architecture Diagram](technical_report_diagrams/fig1_system_architecture.png)
*Figure 5.1: Layered software architecture of the Paterson Province & Fimiston 3D Geological and Orebody Modeling Platform (high-resolution source in `technical_report_diagrams/fig1_system_architecture.png`).*

```mermaid
flowchart TD
    subgraph CLI["Layer 1: CLI Entrypoints & Orchestration"]
        M1["main.py (Paterson Pipeline)"]
        M2["scripts/run_fimiston_pipeline.py"]
        M3["work_fimiston_modelling/run_pipeline.ps1"]
        M4["Validation / 2ppm / SHAP / Export Scripts"]
        CFG["src/config.py + configs/*.yaml (7 Profiles)"]
    end

    subgraph DATA["Layer 2: Data Ingestion & Feature Engineering (src/data/)"]
        D1["loader.py (Paterson Clean, TPS-RBF Topo, 5m Desurvey)"]
        D2["fimiston_loader.py (Harmonize 7/8 Units, 2m Cumul. Desurvey, GGGD053B)"]
        D3["labels.py (Rare Collapse, Cover/Base Masks, Palettes)"]
        D4["features.py (4D CoordinateEncoder, Aniso cKDTree k-NN, GroupKFold)"]
    end

    subgraph MODEL["Layer 3: Neural Models & Training (src/models/, src/training/)"]
        N1["GeoResAttnCapsNetPlus (Stage 1 Strat & Stage 2A Lith)"]
        N2["apply_hierarchical_gate (Rule 1 Superposition)"]
        N3["GeoGradeResAttnNet (Stage 2B Log-Au + Ore Prob)"]
        N4["GeoHighGradeNet (Dedicated >=2.0 ppm Focal Classifier)"]
        T1["trainer.py / cross_validation.py / validation_suite.py"]
    end

    subgraph POST["Layer 4: 3D Post-Processing & Visualisation"]
        P1["volume.py (Grid, Masks, MC-Dropout, Smooth, CC, Upsample, Lock)"]
        V1["cross_sections.py & interactive_3d.py (PNG + Plotly HTML)"]
        V2["compliance.py (7-Rule Audit + Top-10 Infill Targets)"]
        V3["Sections/Tonnage, CAD Meshes (.obj/.stl/.ply), Studio & Heatmap"]
    end

    subgraph STORE["Layer 5: File-Based Persistence"]
        S1[("data/*.xlsx & hole_level_table.csv")]
        S2[("Checkpoints: *.pt")]
        S3[("3D Voxel Grids: voxel_model_3d_v3.npz")]
        S4[("CSV/JSON Audits, PNGs, HTML Viewers, CAD Meshes")]
    end

    CFG --> M1 & M2 & M4
    M3 --> M2 & M4
    S1 --> D1 & D2
    M1 --> D1
    M2 --> D2
    D1 & D2 --> D3 --> D4
    D4 --> T1
    T1 --> N1 & N3 & N4
    N1 --> N2
    N1 & N3 & N4 --> S2
    S2 --> P1
    N2 --> P1
    P1 --> S3
    S3 --> V1 & V2 & V3
    V1 & V2 & V3 --> S4
```
*Figure 5.2: Mermaid component dependency graph of the platform (`technical_report_diagrams/01_system_architecture.mmd`).*

### 5.2 Architectural Pattern

The codebase adheres to a **Staged Pipes-and-Filters + Shared Core Library** architectural pattern combined with **Three-Tier Hierarchical Configuration Injection**:

1. **Shared Core Library (`src/`):** Encapsulates domain-agnostic spatial math, neural architectures, training loops, volumetric post-processing, and standard visualizations so that both Paterson (`main.py`) and Fimiston (`scripts/run_fimiston_pipeline.py`) reuse the exact same mathematical foundations without code duplication.
2. **Staged Batch Pipeline (Stages 0–4):** Both primary pipelines execute five strictly ordered stages—Stage 0 (Data/Features), Stage 1 (Cross-Validation), Stage 2 (Model Training/Checkpoint Loading), Stage 3 (3D Inference & Post-Processing), and Stage 4 (Visualization & Compliance Auditing)—with clean file checkpoints (`.pt`, `.npz`) decoupling expensive neural training from downstream analytics.
3. **Three-Tier Configuration Merge (`src/config.py`):** Built-in `_DEFAULTS` are deep-merged with a domain YAML profile (`configs/*.yaml`) and optional CLI overrides (`--study-mode`, etc.), avoiding hardcoded constants scattered across scripts.
4. **Decoupled Post-Model Consumers:** Resource slicing (`generate_*_sections_tonnage.py`), CAD geometry export (`export_3d_orebody_geometry.py`), cutaway rendering (`render_3d_block_model.py`), volumetric heatmaps (`generate_fimiston_3d_heatmap.py`), and SHAP analysis (`run_fimiston_shap_analysis.py`) consume persisted `.npz` and `.pt` files independently, allowing rapid iteration without rerunning neural training.

### 5.3 Component-Level Architecture and Module Descriptions

| Package / Directory | Module File | Primary Responsibilities |
|---|---|---|
| Root | `main.py` | End-to-end CLI entrypoint for Paterson Province 3D modeling (`Stages 0–4`). |
| `src/` | `config.py` | `_DEFAULTS` dictionary, recursive `_deep_merge()`, and `load_config()`. |
| `src/data/` | `loader.py` | Paterson Excel cleaning, `_resolve_rock_column`, `validate_strat_alignment`, `build_grouped_rock_type`, `build_collar_table`, `TopographySurface` (TPS-RBF), 5 m `desurvey_and_composite`, `add_depth_features`. |
| `src/data/` | `fimiston_loader.py` | Fimiston `MasterSheet` standardization (v1 & v2 schemas), 7-class / 8-class host lithology harmonization, `FIMISTON_SG_MAP`, `FIMISTON_COLOR_MAP`, cumulative `_integrate_hole_trajectory` with wedge hole `GGGD053B` kickoff. |
| `src/data/` | `labels.py` | `encode_labels` (rare collapsing to `'Other'`), `build_domain_masks` (Cover/Basement compatibility), `make_colormap` (consistent geological hex palettes). |
| `src/data/` | `features.py` | `CoordinateEncoder` (4D spatial+depth normalization), `build_knn_context` (anisotropic 3D `cKDTree` token & IDW builder), `make_hole_grouped_folds`. |
| `src/models/` | `capsnet.py` | `squash`, `RandomFourierEncoding`, `PreNormResMLP`, `DigitCapsLayer`, `FocalMarginHybridLoss`, `GeoResAttnCapsNetPlus`. |
| `src/models/` | `gating.py` | `apply_hierarchical_gate` enforcing Rule 1 Cover/Basement stratigraphic superposition. |
| `src/models/` | `grade_net.py` | `au_to_log10` / `log10_to_au`, `build_grade_knn_context` (15 or 26 token dims), `GradeDataset`, `GeoGradeResAttnNet`, `train_grade_model`, `finetune_grade_on_all`, `predict_grade_volume`, `evaluate_grade_predictions`. |
| `src/models/` | `highgrade_net.py` | `ALTERATION_CLASSES`, `encode_alteration`, `build_highgrade_knn_context`, `GeoHighGradeNet`, `_focal_bce_loss`, `train_highgrade_classifier`, `predict_highgrade_mc`, `find_optimal_f1_threshold`, `evaluate_highgrade_predictions`. |
| `src/training/` | `trainer.py` | `GeoDataset`, `compute_class_weights`, `_make_train_loader` (optional `WeightedRandomSampler`), `train_model`, `finetune_on_all`, `evaluate`, `print_report`. |
| `src/training/` | `cross_validation.py` | `run_cross_validation` executing multi-fold hole-grouped Stage 1 + Stage 2 + gating OOF evaluation. |
| `src/training/` | `validation_suite.py` | `split_blind_holes`, `run_classical_baselines` (IDW, RF, HGB), `summarize_benchmarks`, `evaluate_blind_3d_volume`, `compute_uncertainty_calibration`, `audit_stratigraphic_columns`, `plot_blind_validation_figures`. |
| `src/postprocessing/` | `volume.py` | `build_3d_grid`, `compute_masks`, `predict_volume` (deterministic & MC-Dropout), `smooth_and_clean`, `apply_masks`, `compute_entropy`, `extract_unconformity_surface`, `upsample_volume`, `condition_boreholes`. |
| `src/visualization/` | `cross_sections.py` | `plot_cross_sections` generating 4-panel E–W, N–S, Plan, and Uncertainty/Infill PNG figures. |
| `src/visualization/` | `interactive_3d.py` | `build_interactive_3d_layers` (Marching Cubes HTML), `build_interactive_3d_fence` (Fence HTML), `plot_fence_and_unconformity` (Matplotlib 3D PNG). |
| `src/visualization/` | `compliance.py` | `count_isolated_voxels`, `compute_infill_targets` (Top-10 local maxima), `generate_compliance_report` (7-Rule CSV). |
| `scripts/` | 13 workflow scripts | Fimiston full pipeline, blind-hole cross-checks, 2.0 ppm classifier, SHAP analysis, sections/tonnage, CAD mesh export, cutaway block studio, volumetric heatmap, dataset alignment, and PDF exporters. |

*Table 5.1: Complete module-level architectural inventory.*

### 5.4 Use Case Analysis

```mermaid
flowchart LR
    GEO(("Exploration Geologist"))
    RES(("Resource / Mining Engineer"))
    ML(("Geoscience ML Researcher"))
    AUD(("Technical Reviewer / QA Auditor"))

    subgraph SYS["3D Geological & Orebody Modeling Platform"]
        UC1["Configure Study Area & Hyperparameters (YAML/CLI)"]
        UC2["Run Paterson 3D Stratigraphic & Lithology Modeling"]
        UC3["Run Fimiston 3D Lithology, Au Grade & Vein Modeling"]
        UC4["Delineate >=2.0 ppm High-Grade Orebody Domain"]
        UC5["Inspect 2D Sections & Interactive 3D WebGL Viewers"]
        UC6["Compute Horizontal/Vertical Grade-Tonnage Curves"]
        UC7["Export CAD-Ready 3D Orebody Wireframes (.obj/.stl/.ply)"]
        UC8["Rank Entropy-Driven Infill Drilling Targets"]
        UC9["Execute Blind-Hole Holdout & Classical Baselines"]
        UC10["Audit 7-Rule Geological Compliance & SHAP Drivers"]
        UC11["Verify Pipeline Integrity via Pytest Suite"]
    end

    GEO --> UC1 & UC2 & UC3 & UC5 & UC8
    RES --> UC3 & UC4 & UC5 & UC6 & UC7
    ML --> UC1 & UC2 & UC3 & UC4 & UC9 & UC10 & UC11
    AUD --> UC9 & UC10 & UC11
```
*Figure 5.3: System Use Case Diagram mapping stakeholders to verified repository capabilities (`technical_report_diagrams/02_use_case_diagram.mmd`).*

### 5.5 Data Flow Architecture

Figure 5.4 and Figure 5.5 illustrate the complete end-to-end transformation from tabular drillhole Excel intervals to conditioned 3D voxel blocks, CAD meshes, and compliance reports, marking where each of the seven Wellmann & Caumon (2018) rules is enforced.

![Figure 5.4: End-to-End 5-Stage Pipeline Workflow and 7 Geological Rule Enforcement](technical_report_diagrams/fig2_end_to_end_workflow.png)
*Figure 5.4: End-to-end five-stage computational workflow and explicit geological rule enforcement points (`technical_report_diagrams/fig2_end_to_end_workflow.png`).*

```mermaid
flowchart LR
    RAW[("Raw Borehole Excel Workbooks")] --> CLN["Clean & Validate Alignment"]
    CLN --> COL["Collar Aggregation (1 row/hole)"]
    COL --> TOPO["TPS-RBF TopographySurface"]
    CLN --> DES["3D Desurveying & Compositing (5m / 2m)"]
    TOPO --> DEP["Add Depth_Below_Surf"]
    DES --> DEP
    DEP --> ENC["Label Encoding & Cover/Base Masks"]
    ENC --> FEAT["4D CoordinateEncoder + Aniso cKDTree k-NN"]

    FEAT --> CV["Hole-Grouped / Segment-Block CV"]
    FEAT --> TRN["Train & Fine-Tune PyTorch Models"]
    TRN --> CKPT[("Saved .pt Checkpoints")]

    COL --> GRID["3D Voxel Grid + Topo & Support Masks"]
    TOPO --> GRID
    GRID --> INF["MC-Dropout Inference (Strat, Lith, Grade)"]
    CKPT --> INF
    INF --> GATE["Hierarchical Domain Gating (Rule 1)"]
    GATE --> SMOOTH["3D Gaussian Smooth + 6-Conn CC Filter + IDW Grade Blend"]
    SMOOTH --> UP["2x Cubic-Spline Upsampling + Borehole Conditioning"]
    UP --> NPZ[("voxel_model_3d_v3.npz")]

    NPZ --> SEC["2D Cross-Sections & Grade-Tonnage CSVs"]
    NPZ --> WEB["Interactive 3D Plotly WebGL HTMLs"]
    NPZ --> CAD["Marching-Cubes .obj / .stl / .ply Meshes"]
    NPZ --> AUD["7-Rule Compliance CSV & Top-10 Infill CSV"]
```
*Figure 5.5: System Data Flow Diagram (`technical_report_diagrams/03_data_flow_diagram.mmd`).*

### 5.6 Execution Lifecycle (Sequence Diagram)

Because the platform operates as a local CLI batch engine rather than an HTTP microservice, its request–response lifecycle corresponds to a structured CLI invocation lifecycle spanning configuration loading, data preprocessing, optional CV, model training/checkpoint loading, batched 3D inference, post-processing, and multi-format artifact writing.

```mermaid
sequenceDiagram
    actor User as Analyst / CLI
    participant Entry as main.py / run_fimiston_pipeline.py
    participant Cfg as src/config.py
    participant Data as src/data/*
    participant Train as src/training/* & src/models/*
    participant Post as src/postprocessing/volume.py
    participant Viz as src/visualization/* & Export Scripts
    participant Disk as File Storage (data/, outputs*/)

    User->>Entry: Invoke CLI (--config, --output-dir, flags)
    Entry->>Cfg: load_config(yaml_path, cli_overrides)
    Cfg-->>Entry: Merged config dict
    Entry->>Data: load_and_clean / load_fimiston_data()
    Data->>Disk: Read Excel workbook
    Disk-->>Data: Raw interval DataFrame
    Data-->>Entry: Cleaned intervals + collars + TPS Topography + composites
    Entry->>Data: encode_labels(), build_domain_masks(), CoordinateEncoder()

    opt Cross-Validation Enabled (not --skip-cv and not --from-checkpoints)
        Entry->>Train: run_cross_validation() [+ run_grade_cross_validation()]
        Train->>Data: build_knn_context(exclude_same_hole=True) per fold
        Train-->>Entry: OOF probabilities, metrics & classification report
        Entry->>Disk: Write CV CSVs & classification_report_v3.txt
    end

    alt --from-checkpoints
        Entry->>Disk: torch.load(strat/lith/au_grade_model_v3.pt)
    else Fresh Training
        Entry->>Train: train_model() + finetune_on_all() (Strat, Lith, Grade)
        Train-->>Entry: Trained PyTorch models
        Entry->>Disk: torch.save(*.pt checkpoints)
    end

    Entry->>Post: build_3d_grid(), compute_masks(), predict_volume(MC-Dropout)
    Post->>Train: Forward passes (Strat deterministic, Lith/Grade stochastic)
    Post->>Post: apply_hierarchical_gate(), smooth_and_clean(), upsample_volume(), condition_boreholes()
    Post-->>Entry: Conditioned core & 2x 3D volumes, entropy, unconf_z
    Entry->>Disk: np.savez_compressed(voxel_model_3d_v3.npz)

    Entry->>Viz: plot_cross_sections(), build_interactive_3d_*(), generate_compliance_report()
    Viz->>Disk: Write PNGs, HTML viewers, infill CSV, 7-rule compliance CSV
    Entry-->>User: Print timing summary & compliance table
```
*Figure 5.6: Execution Sequence Diagram covering Stages 0 through 4 (`technical_report_diagrams/04_sequence_diagram.mmd`).*

### 5.7 Data Persistence and Entity-Relationship Architecture

Although the repository does not deploy a relational database engine, its structured Excel workbooks, derived borehole tables, PyTorch checkpoints, compressed `.npz` voxel cubes, and downstream resource/CAD outputs form a tightly linked entity graph keyed by `Hole_ID`, `SampleID`, spatial `(X, Y, Z)` voxel indices, and configuration profiles.

![Figure 5.7: Data Storage Architecture and Artifact Entity-Relationship Diagram](technical_report_diagrams/fig4_data_persistence_erd.png)
*Figure 5.7: File-based scientific data persistence model and artifact entity relationships (`technical_report_diagrams/fig4_data_persistence_erd.png`).*

```mermaid
erDiagram
    BOREHOLE_COLLAR ||--o{ PATERSON_INTERVAL : "contains (Hole_ID)"
    BOREHOLE_COLLAR ||--o{ FIMISTON_INTERVAL : "contains (Hole_ID)"
    FIMISTON_INTERVAL ||--o{ FIMISTON_INTERVAL : "wedge kickoff (GGGD053->GGGD053B)"
    PATERSON_INTERVAL ||--|{ DESURVEYED_COMPOSITE : "5m composites"
    FIMISTON_INTERVAL ||--|{ DESURVEYED_COMPOSITE : "2m cumulative composites"
    PIPELINE_CONFIG ||--|| MODEL_CHECKPOINT : "hyperparameters"
    DESURVEYED_COMPOSITE }|--|| MODEL_CHECKPOINT : "trains & validates"
    MODEL_CHECKPOINT ||--|| VOXEL_MODEL_NPZ : "infers 3D block"
    DESURVEYED_COMPOSITE }|--|| VOXEL_MODEL_NPZ : "hard-data conditioning"
    VOXEL_MODEL_NPZ ||--o{ RESOURCE_SLICE_CSV : "slices & grade-tonnage"
    VOXEL_MODEL_NPZ ||--o{ CAD_MESH_FILE : "Marching Cubes export"
    VOXEL_MODEL_NPZ ||--o{ AUDIT_AND_VISUAL : "compliance, infill, HTML, PNG"
```
*Figure 5.8: Entity-Relationship diagram of file-based scientific data entities (`technical_report_diagrams/05_data_schema_er_diagram.mmd`).*

### 5.8 Interface and CLI / Programmatic API Architecture

No HTTP REST, GraphQL, gRPC, or WebSocket server endpoints exist in the repository. External interaction occurs exclusively through **Command-Line Interfaces (CLI)** (via Python `argparse` and PowerShell parameters) and **Python Module APIs**. Table 5.2 catalogs every verified executable CLI entrypoint and its flags.

| CLI Entrypoint | Key Arguments / Flags | Primary Inputs | Primary Outputs |
|---|---|---|---|
| `main.py` | `--config`, `--study-mode {MT_SEARS, RUDALL_REGION, FULL_PROVINCE}`, `--data-dir`, `--output-dir`, `--skip-cv`, `--from-checkpoints` | Paterson `.xlsx`, YAML config | `strat/lith_model_v3.pt`, `voxel_model_3d_v3.npz`, 2D/3D PNGs & HTMLs, CV/Compliance/Infill CSVs |
| `scripts/run_fimiston_pipeline.py` | `--config`, `--data-dir`, `--output-dir`, `--skip-cv`, `--from-checkpoints` | Fimiston `.xlsx`, YAML config | `strat/lith/au_grade_model_v3.pt`, `voxel_model_3d_v3.npz` (with Au/veins/2× grids), CV & Compliance CSVs, PNGs/HTMLs |
| `scripts/run_validation_crosscheck.py` | `--config`, `--output-dir`, `--test-size` (default `0.20`) | Paterson `.xlsx`, YAML config | `validation_summary.json`, baseline benchmark & calibration CSVs, 2 validation PNGs |
| `scripts/run_fimiston_validation_crosscheck.py` | `--config`, `--data-dir`, `--output-dir` | Fimiston `.xlsx`, YAML config | 4-fold stratified blind validation JSON, lithology & grade benchmark CSVs, calibration CSV, PNG |
| `scripts/run_fimiston_2ppm_classifier.py` | `--config`, `--npz`, `--output-dir` | Fimiston `.xlsx`, `voxel_model_3d_v3.npz` | `highgrade_2ppm_model_v3.pt`, `fimiston_2ppm_model_3d.npz`, `.obj/.stl/.ply`, exclusive association CSVs, HTML |
| `scripts/run_fimiston_shap_analysis.py` | `--config`, `--models-dir`, `--npz`, `--hg-ckpt`, `--output-dir` | Trained `.pt` models, `.npz`, Fimiston `.xlsx` | Exact Coalition Shapley CSVs, pure-geology KernelSHAP CSV, local explanations CSV, `shap_summary.json`, PNG |
| `scripts/generate_sections_and_tonnage.py` | `--npz`, `--config`, `--output-dir` | Paterson `voxel_model_3d_v3.npz` | H/EW/NS tonnage CSVs, rock-type tonnage summary CSV, 4 PNG grids |
| `scripts/generate_fimiston_sections_tonnage.py` | `--npz`, `--config`, `--output-dir` | Fimiston `voxel_model_3d_v3.npz`, `.xlsx` | H/EW/NS lithology+grade CSVs/PNGs, `grade_tonnage_curve.csv`, `gold_zone_tonnage_summary.csv`, 3D HTML |
| `scripts/export_3d_orebody_geometry.py` | `--npz`, `--config`, `--output-dir` | Fimiston `voxel_model_3d_v3.npz`, `.xlsx` | Closed `.obj/.stl/.ply` meshes (`0.3–2.0 g/t` & per host rock), `orebody_geometry_metrics.csv`, association CSVs, 3D HTML |
| `scripts/render_3d_block_model.py` | `--npz`, `--config`, `--output-dir` | Paterson or Fimiston `.npz` | `3d_model_studio_render.png`, `interactive_3d_block_studio.html` |
| `scripts/generate_fimiston_3d_heatmap.py` | `--npz`, `--config`, `--output-dir` | Fimiston `voxel_model_3d_v3.npz` | `interactive_3d_orebody_heatmap.html` (4 volumetric `go.Volume` & slice modes) |
| `scripts/build_aligned_grouped_dataset.py` | *(none — fixed paths)* | `Mastersheet_Paterson_geology_azimuth_filled.xlsx` | `Mastersheet_Paterson_geology_grouped_aligned.xlsx` (20 aligned `ROCK_TYPE` classes) |
| `work_fimiston_modelling/run_pipeline.ps1` | `-SkipCV`, `-FromCheckpoints`, `-IncludeValidation`, `-Include2ppm`, `-IncludeSHAP` | `fimiston_modelling_config.yaml` | Orchestrates full `work_fimiston_modelling/` suite end-to-end |

*Table 5.2: Complete CLI entrypoint and interface specification.*

---

## Chapter 6: Detailed Implementation

### 6.1 Repository Structure and Module Organization

The repository separates reusable library primitives (`src/`) from domain workflow orchestration (`main.py`, `scripts/`, `work_fimiston_modelling/`), declarative configuration (`configs/`), raw input datasets (`data/`), automated tests (`tests/`), and run-isolated output directories (`outputs/`, `outputs_grouped_mt_sears/`, `outputs_full_province/`, `outputs_validation/`, `outputs_fimiston/`, `outputs_fimiston_validation/`, `outputs_fimiston_2ppm/`, `outputs_fimiston_shap/`, `work_fimiston_modelling/outputs/`). This isolation guarantees that regional Paterson experiments and deposit-scale Fimiston orebody runs never overwrite one another's checkpoints or voxel blocks.

### 6.2 Configuration Management (`src/config.py` and `configs/`)

All modeling hyperparameters are centralized in `src/config.py` via a built-in `_DEFAULTS` dictionary and recursive `_deep_merge(base, override)`. When `load_config(config_path, overrides)` is called, it deep-copies `_DEFAULTS` (preventing cross-run mutation, verified by `test_load_config_defaults_and_override`), merges the parsed YAML file, and applies any CLI overrides.

Seven YAML configuration profiles exist in `configs/`:

| Config File | Target Domain | Grid Dims `(nx, ny, nz)` | Support Mask | Key Differentiators |
|---|---|---|---|---|
| `default_config.yaml` | `MT_SEARS` | `[80, 80, 50]` (`320,000`) | `850 m` XY | Canonical Paterson profile (`epochs_strat=35`, `epochs_geo=45`, `mc=16`) |
| `fast_cpu_config.yaml` | `MT_SEARS` | `[48, 48, 32]` (`73,728`) | `850 m` XY | Fast CPU prototyping (`epochs_strat=18`, `epochs_geo=24`, `mc=6`) |
| `grouped_mt_sears_config.yaml` | `MT_SEARS` | `[48, 48, 32]` (`73,728`) | `850 m` XY | Uses `Mastersheet_Paterson_geology_grouped_aligned.xlsx` (aligned 20-class `ROCK_TYPE`) |
| `full_province_cpu_config.yaml` | `FULL_PROVINCE` | `[60, 60, 36]` (`129,600`) | `6000 m` XY | Regional scale (`batch_size=1024`, `n_folds=3`, `mc=4`, 24-class palette) |
| `grouped_full_province_config.yaml` | `FULL_PROVINCE` | `[60, 60, 36]` (`129,600`) | `6000 m` XY | Regional scale using aligned 20-class grouped workbook |
| `fimiston_config.yaml` | `FIMISTON` | `[80, 64, 72]` (`368,640`) | `550 m` XY / `260 m` Z | 7-class lithology + `Au_mean_ppm` (`ore_cutoff=0.5`, `aniso_z=2.0`, `aniso_z_strat=6.0`) |
| `fimiston_modelling_config.yaml` | `FIMISTON` | `[80, 64, 72]` (`368,640`) | `550 m` XY / `260 m` Z | Uses `Fimiston_mastersheet_for_modelling.xlsx`; 8 host lithologies (structural/veins modeled separately); `ore_cutoff=2.0`, `balanced_sampler=true`, `rff_dim=48`, `rff_scale=0.60`, gentler `smooth_sigma=[0.60, 0.60, 0.45]` |

*Table 6.1: Verified YAML configuration profiles in `configs/`.*

### 6.3 Data Ingestion, Stratigraphic Alignment, and 3D Desurveying

#### 6.3.1 Paterson Ingestion & Alignment Guard (`src/data/loader.py`)
`load_and_clean()` reads the Excel sheet `Common_Only`, normalizes `ROCK_TYPE` / `rock_type` to `Rock type`, strips and lowercases `SIMPLE_STRAT`, defaults missing `Dip` to `-90.0°` and `Azimuth` to `0.0°`, drops invalid intervals (`To <= From` or missing coordinates), and executes `validate_strat_alignment(df)`. The alignment guard cross-tabulates `Rock type` against `SIMPLE_STRAT` and emits a `UserWarning` if surficial cover keywords (`quaternary`, `calcrete`, `silcrete`) appear in `> 25%` basement rows or basement keywords (`rudall`, `schist`, `gneiss`, `granite`) appear in `> 25%` cover rows—a safeguard added after discovering row misalignment in `Mastersheet_Paterson_geology_azimuth_filled_2.xlsx`.

`build_grouped_rock_type(df)` (invoked by `scripts/build_aligned_grouped_dataset.py`) deterministically maps `(ASSOCIATION, Rock type, LITH_DESC)` tuples into `20` stratigraphically aligned `ROCK_TYPE` classes saved to `Mastersheet_Paterson_geology_grouped_aligned.xlsx`.

#### 6.3.2 Topography Surface Fitting (`TopographySurface`)
To enforce Rule 4 (*No rock in air*), `TopographySurface` fits a `scipy.interpolate.RBFInterpolator` with `kernel="thin_plate_spline"` and `smoothing=1.0` over standardized collar `(Easting, Northing)` coordinates predicting collar `RL`. Predictions are clipped to `[RL_min - 5.0, RL_max + 5.0]` to prevent polynomial boundary blowouts outside the collar convex hull.

#### 6.3.3 Constant-Angle vs. Cumulative 3D Desurveying
- **Paterson (`desurvey_and_composite`, `step_m=5.0`):** Splits each interval `[From, To]` into `ceil((To - From) / step_m)` equal sub-segments and projects each midpoint `m` straight from the collar `(e0, n0, rl0)` using the interval's direction cosines `(cos(dip)*sin(az), cos(dip)*cos(az), sin(dip))`.
- **Fimiston (`desurvey_fimiston_and_composite`, `step_m=2.0`):** Because Fimiston deep diamond holes exhibit downhole-varying `Dip` and `Azimuth` surveys and include wedge/daughter hole `GGGD053B` branching from parent `GGGD053` at `748.1 m` measured depth, `_integrate_hole_trajectory()` sorts parent holes ahead of `"B"`-suffixed daughter holes and performs cumulative tangential integration down each hole:

```python
# src/data/fimiston_loader.py (lines 238-254)
if parent_traj is not None and len(parent_traj) > 0 and f0 > 0:
    # Interpolate parent hole coordinates at the wedge kickoff depth f0
    x = float(np.interp(f0, parent_traj["md"].values, parent_traj["X"].values))
    y = float(np.interp(f0, parent_traj["md"].values, parent_traj["Y"].values))
    z = float(np.interp(f0, parent_traj["md"].values, parent_traj["Z"].values))
    cur_md = f0
else:
    dip0, az0 = math.radians(float(g.loc[0, "Dip"])), math.radians(float(g.loc[0, "Azimuth"]))
    x = e0 + f0 * (math.cos(dip0) * math.sin(az0))
    y = n0 + f0 * (math.cos(dip0) * math.cos(az0))
    z = rl0 + f0 * math.sin(dip0)
    cur_md = f0
```

Additionally, `load_fimiston_data()` supports two domain harmonization modes: the canonical 7-class mapping (`FIMISTON_LITHOLOGY_MAP`) and the v2 modelling mode (`remove_shear_from_lithology=True`, `separate_felsic_volcano_sed=True`), which replaces structural/vein intervals (`Protomylonite`, `Mylonite`, `Fault breccia`, `Quartz vein`) with adjacent host lithology via per-hole `ffill().bfill()` and splits felsic/volcano-sedimentary/andesite into `8` host rock classes while modeling veins as a separate 3D attribute (`Vein_type` in `{0, 1, 2, 3}`).

### 6.4 Spatial Feature Engineering and Label Encoding (`src/data/labels.py`, `src/data/features.py`)

- **Rare-Class Consolidation (`encode_labels`):** Classes occurring in fewer than `min_holes_per_class` unique boreholes (`5` in Paterson, `1` in Fimiston) are consolidated into `'Other'` before `LabelEncoder` assignment (`y`). Stratigraphic domain labels are encoded as `y_strat = 0` (`cover`) and `y_strat = 1` (`basement`).
- **Domain Compatibility Masks (`build_domain_masks`):** Cross-tabulates `Target_Label` vs. `SIMPLE_STRAT`; a lithology class is permitted (`1.0`) in Cover or Basement if at least `threshold = 0.05` (`5%`) of its logged composites occur in that domain.
- **4D Coordinate Normalization (`CoordinateEncoder`):** Computes `xyz_n = (xyz - coord_mean) / max(std_x, std_y, 1.0)` (preserving true aspect ratio horizontally and vertically) and linearly scales depth below topography as `d_n = depth_surf / max(percentile(depth_surf, 95), 50.0)`—notably a linear 95th-percentile normalization rather than a logarithmic transform.
- **Anisotropic 3D $k$-NN Context Builder (`build_knn_context`):** Builds a `scipy.spatial.cKDTree` in vertically scaled space `[x_n, y_n, aniso_z * z_n]` (`aniso_z = 8.0` for flat-lying Paterson stratigraphy; `2.0`–`2.5` for steeply dipping Fimiston greenstone lodes; `6.0` for Fimiston Regolith/Basement). For each query point and its `k = 32` nearest reference points, it constructs token vectors:
  - Columns `0..2`: relative normalized vector `(dx, dy, dz)`
  - Column `3`: horizontal Euclidean distance `d_xy`
  - Column `4`: anisotropic 3D distance `d_aniso`
  - Column `5`: normalized inverse-distance weight `w_idw_norm = (1 / (d_aniso + 1e-3)^2) / sum`
  - Columns `6..6+C-1`: neighbor one-hot class vector (plus assay `log10(Au+0.005)`, ore/halo flags, and optional 5-class alteration, 4-class vein type, and normalized shear intensity in `build_grade_knn_context` and `build_highgrade_knn_context`).

### 6.5 Core Neural Architectures and Loss Functions (`src/models/`)

All three deep neural networks in the repository share an identical **Spatial Cross-Attention Backbone** (Random Fourier Encoding -> 2-layer 4-head Multi-Head Cross-Attention with `PreNormResMLP` feed-forward blocks -> IDW-weighted context pooling -> residual fusion) while specializing their output heads and objective functions for classification, continuous grade estimation, or rare-event high-grade delineation.

![Figure 6.1: Neural Network Architectures and Tensor Dimensions](technical_report_diagrams/fig3_neural_architectures.png)
*Figure 6.1: Detailed tensor-level comparison of `GeoResAttnCapsNetPlus`, `GeoGradeResAttnNet`, and `GeoHighGradeNet` (`technical_report_diagrams/fig3_neural_architectures.png`).*

```mermaid
flowchart TD
    C["4D Query Coords (B, 4)"] --> RFF["RandomFourierEncoding (4 + 2*rff_dim)"]
    RFF --> QP["Query Projection -> (B, 1, 128)"]
    T["Anisotropic k-NN Tokens (B, 32, D)"] --> TP["Token Projection MLP -> kv (B, 32, 128)"]

    QP --> CA1["Cross-Attention Layer 1 (4 Heads) + LN + PreNormResMLP"]
    TP --> CA1
    CA1 --> CA2["Cross-Attention Layer 2 (4 Heads) + LN + PreNormResMLP"]
    TP --> CA2

    TP --> POOL["IDW-Weighted Context Pooling: sum(kv * w_idw_norm)"]
    T --> POOL

    CA2 --> FUSE["Concat + Fusion MLP + PreNormResMLP -> (B, 128)"]
    POOL --> FUSE
    IDW["Optional Scalar IDW Prior (B, 1)"] -.-> FUSE

    FUSE --> H1["GeoResAttnCapsNetPlus: 16x8 Primary -> DigitCaps (3 Iters) -> (B, C, 16)"]
    H1 --> P1["Softmax(6.0 * ||v_j||) + Hierarchical Gate"]

    FUSE --> H2["GeoGradeResAttnNet: Residual log10(Au) + Ore Logit"]
    IDW -.-> H2

    FUSE --> H3["GeoHighGradeNet: Binary 2.0 ppm Logit (Focal BCE)"]
```
*Figure 6.2: Shared spatial cross-attention backbone and specialized output heads (`technical_report_diagrams/06_neural_architecture_workflow.mmd`).*

#### 6.5.1 Model Complexity (Verified Exact Parameter Counts)

| Model Class | Task & Configuration | Input `token_dim` | Output Shape | Verified Trainable Parameters |
|---|---|---:|---|---:|
| `GeoResAttnCapsNetPlus` | Stage 1 Stratigraphy (`C=2`, `rff_dim=64`) | `8` | `(B, 2, 16)` | `322,432` |
| `GeoResAttnCapsNetPlus` | Stage 2A Paterson Mt Sears (`C=8`, `rff_dim=64`) | `14` | `(B, 8, 16)` | `335,488` |
| `GeoResAttnCapsNetPlus` | Stage 2A Full Province (`C=24`, `rff_dim=64`) | `30` | `(B, 24, 16)` | `370,304` |
| `GeoResAttnCapsNetPlus` | Stage 2A Fimiston 7-class (`C=7`, `rff_dim=64`) | `13` | `(B, 7, 16)` | `333,312` |
| `GeoResAttnCapsNetPlus` | Stage 2A Fimiston 8-class (`C=8`, `rff_dim=48`) | `14` | `(B, 8, 16)` | `331,392` |
| `GeoGradeResAttnNet` | Stage 2B Fimiston 7-class (`rff_dim=64`) | `15` | `(B,), (B,)` | `303,106` |
| `GeoGradeResAttnNet` | Stage 2B Fimiston 8-class + Geo (`rff_dim=48`) | `26` | `(B,), (B,)` | `300,418` |
| `GeoHighGradeNet` | Dedicated `>= 2.0 ppm` Classifier (`C_lith=7`, `rff_dim=64`) | `21` | `(B,)` | `303,745` |

*Table 6.2: Exact parameter counts verified directly by instantiating each PyTorch model class.*

#### 6.5.2 Capsule Routing, Focal–Margin Loss & Hierarchical Gating (`capsnet.py`, `gating.py`)
`GeoResAttnCapsNetPlus` projects the `128`-D fused representation into `16` primary capsules of dimension `8`, applies the Sabour et al. (2017) vector squashing nonlinearity, and executes `routing_iters = 3` dynamic routing-by-agreement iterations inside `DigitCapsLayer` (`W` tensor shape `(1, 16, C, 16, 8)`). Class probabilities are obtained via temperature-scaled softmax over capsule Euclidean lengths (`softmax(6.0 * ||v_j||_2)`).

Training minimizes `FocalMarginHybridLoss` (`m_plus=0.9`, `m_minus=0.1`, `lam=0.5`, `gamma=1.5`, `alpha_ce=0.35`) weighted by inverse-power class weights `w_c ∝ N_c^(-power)`. At inference and CV time, `apply_hierarchical_gate()` enforces Rule 1:

```python
# src/models/gating.py (lines 37-42)
gate = (
    strat_probs[:, 0:1] * cover_mask[None, :]
    + strat_probs[:, 1:2] * basement_mask[None, :]
)
gated = lith_probs * np.maximum(gate, 1e-4)
return gated / np.maximum(gated.sum(axis=1, keepdims=True), 1e-12)
```

#### 6.5.3 Residual Gold Grade & Dedicated 2.0 ppm High-Grade Networks (`grade_net.py`, `highgrade_net.py`)
- **`GeoGradeResAttnNet`:** Concatenates `[q_attn, pooled_kv, idw_log]` (`257`-D) into the fusion block and predicts `pred_log_au = idw_log + grade_head(fused)` (learning a non-linear geological residual over the anisotropic IDW baseline) alongside an auxiliary `ore_logit` head. The composite objective combines sample-weighted Smooth-L1 loss (`beta=0.35`, sample weight `1.0 + 3.5 * is_ore + 1.5 * is_potential`) with `0.45 * BCEWithLogitsLoss(pos_weight=(1-r)/r)`. Checkpoint selection minimizes `val_rmse - 0.15 * val_auc`.
- **`GeoHighGradeNet`:** Specifically addresses the `1.92%` (`74 / 3,852` composites across `7` holes) prevalence of `Au >= 2.0 ppm` in Fimiston. Its k-NN tokens embed neighbor lithology (`7` dims), hydrothermal alteration (`5` dims: Pyrite, Carbonate, Chlorite, Actinolite, Unaltered), `log10(Au+0.005)`, `0.5 ppm` halo indicator, and `2.0 ppm` target indicator. It optimizes class-weighted Binary Focal Loss (`gamma = 2.0`, dampened positive weight `clip(sqrt((1-r)/r), 2.0, 15.0)`) and selects checkpoints by validation PR-AUC (`average_precision_score`).

### 6.6 Training, Cross-Validation, and Independent Validation Suite (`src/training/`)

- **Optimizer & Scheduling (`trainer.py`):** All models train with `AdamW` (`lr = 1.5e-3`, `weight_decay = 1e-4`), `CosineAnnealingLR`, and gradient norm clipping (`max_norm = 2.0`). `train_model` optionally enables a `WeightedRandomSampler` (`balanced_sampler: true` in `fimiston_modelling_config.yaml`, `sampler_power = 0.60`, `class_weight_power = 0.25`) and selects the best epoch by `(1 - f1_w) * accuracy + f1_w * macro_f1`. Production models then undergo `epochs_finetune = 8` low-LR (`0.2 * lr`) passes over `100%` of borehole composites (`finetune_on_all`).
- **Cross-Validation (`cross_validation.py` & `run_fimiston_pipeline.py`):** Paterson runs 5-fold (or 3-fold regional) hole-grouped CV (`GroupKFold`). Fimiston executes three complementary CV evaluations: Stage 1A (5-fold hole-grouped stratigraphy & lithology), Stage 1B (5-fold hole-grouped Au grade), and Stage 1C (5-fold `30 m` contiguous segment-block `StratifiedGroupKFold` across all 42 holes so minority basement units appear in both train and validation folds).
- **Strict Blind-Hole Validation (`validation_suite.py`, `run_validation_crosscheck.py`, `run_fimiston_validation_crosscheck.py`):** Holds out complete drillholes **before** fitting `TopographySurface`, `CoordinateEncoder`, `build_domain_masks`, or `cKDTree` indices, evaluates unconditioned 3D voxel grids against hidden blind holes, benchmarks against 3D Anisotropic IDW, Random Forest, and HistGradientBoosting on identical 4D + $k$-NN summary features, computes blind unconformity elevation residuals (`RegularGridInterpolator`), bins blind errors by Shannon entropy quartiles, and audits every vertical 3D voxel column for stratigraphic inversions.

### 6.7 3D Volume Post-Processing and 7-Rule Enforcement (`src/postprocessing/volume.py`)

Stage 3 converts neural inference into geologically valid 3D voxel blocks through an explicit sequence of operations:

1. **Grid & Mask Construction (`build_3d_grid`, `compute_masks` / `compute_fimiston_masks`):**
   - Paterson defines the core bounding box via collar `2nd–98th` quantiles horizontally and `RL_median - Max_Depth_p95` vertically, masking `Z > topo_2d` (Rule 4) and horizontal distance `> max_support_dist_m` (`850 m` / `6000 m`, Rule 5).
   - Fimiston spans all desurveyed composites with `120 m` XY / `30 m` bottom padding and applies a **3D ellipsoidal support corridor** (`max_support_xy = 550 m`, `max_support_z = 260 m`) around actual 3D composite paths so shallow `IAC` holes do not extrapolate to `1.8 km` depth while inclined deep holes stay supported.
2. **MC-Dropout Stochastic Inference (`predict_volume`, `predict_grade_volume`):** Keeps `LayerNorm` in evaluation mode while setting all `nn.Dropout` submodules to `train()` mode across `4–16` stochastic passes, yielding mean class probabilities, normalized Shannon entropy $H = -\sum_c p_c \ln(p_c) / \ln(C)$, mean gold grade, and epistemic log-grade standard deviation (`au_std_vol`).
3. **Anisotropic Smoothing & Connected-Component Cleanup (`smooth_and_clean`):** Applies per-class `scipy.ndimage.gaussian_filter` followed by connected-component labeling via `scipy.ndimage.label(clean_vol == c)` (using SciPy's default **6-connectivity** structuring element—a factual correction relative to README prose describing 26-connectivity). Islands smaller than `min_component_voxels` (`3`–`8`) are reassigned to the second-highest smoothed class probability.
4. **Fimiston Stage 3 Hybrid Grade Blending (`run_fimiston_pipeline.py#L630-L667`):** Because back-transforming neural `log10(Au + 0.005)` means introduces downward geometric-mean bias, Stage 3 calibrates `ore_prob` via prior-odds inversion (`ore_cal = p / (p + (1-p)*pos_w)`), computes an indicator-guided neural expectation, blends `0.45 * neural_exp_vol + 0.55 * idw_lin_vol` (16-NN anisotropic linear IDW with `15 m` distance floor), and applies NaN-aware normalized Gaussian smoothing (`grade_smooth_sigma`).
5. **Sub-Voxel Unconformity Extraction (`extract_unconformity_surface`):** Locates the highest below-topography index where `smooth_base_prob >= 0.5`, linearly interpolates the exact `0.5` crossing height between `gz[k_top]` and `gz[k_top + 1]`, and applies NaN-aware Gaussian lateral smoothing (`sigma = 0.8`).
6. **2× Cubic-Spline Upsampling & Borehole Conditioning (`upsample_volume`, `condition_boreholes` / `condition_voxels_lith_and_grade`):** Upsamples probabilities via `scipy.ndimage.zoom(order=3)` and masks/grades via `zoom(order=1)`. Paterson locks intersected upsampled voxels directly to logged composite labels; Fimiston aggregates multiple composites per voxel using **modal lithology** and **mean Au grade (ppm)** on both core and 2× grids, and additionally interpolates and borehole-conditions 3D `vein_occ_vol` and `vein_type_vol`.

### 6.8 Visualization, Resource Estimation, CAD Export, and SHAP Explainability

- **Standard Figures & WebGL Viewers (`src/visualization/`):** `plot_cross_sections` generates the 4-panel E–W, N–S, Plan, and Uncertainty/Infill PNG (`250 DPI`). `build_interactive_3d_layers` runs `skimage.measure.marching_cubes` on each class probability field (isolevel `0.40`, or `0.65 * max_p` for weaker classes) to create toggleable smooth 3D `go.Mesh3d` shells overlaid with the unconformity surface and borehole logs. `build_interactive_3d_fence` renders intersecting orthogonal 3D `go.Surface` planes.
- **Sections & Grade–Tonnage (`scripts/generate_*_sections_tonnage.py`):** Iterates every `X` (N–S), `Y` (E–W), and `Z` (Horizontal bench) slice of the core voxel block, multiplying valid voxel volume (`dx * dy * dz`) by lithology-specific densities (`DEFAULT_SG_MAP` `1.90–3.40 t/m³` in Paterson; `FIMISTON_SG_MAP` `1.95–2.95 t/m³` in Fimiston) to compute tonnage, mean Au grade, contained gold (`kg` and troy `oz` using `31.1034768 g/oz`), and cumulative grade–tonnage curves across cut-offs `[0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]` g/t.
- **3D CAD Wireframe Export & Studio Renders (`export_3d_orebody_geometry.py`, `render_3d_block_model.py`, `generate_fimiston_3d_heatmap.py`):** Extracts closed Marching-Cubes triangulated shells across `0.3`, `0.5`, `1.0`, `2.0 g/t` and per host rock; calculates exact closed mesh volumes via the 3D Divergence Theorem (mean-centered to prevent UTM floating-point cancellation) and principal orebody strike/plunge via coordinate PCA; writes standard `.obj`, binary `.stl`, and RGB-colored ASCII `.ply` files; builds a 4-view directional-lit cutaway studio render (`extract_exposed_voxel_quads`); and exports a 4-mode Plotly `go.Volume` ray-cast heatmap viewer.
- **Explainable AI (`run_fimiston_shap_analysis.py`):** Computes **Exact Coalition Shapley values** by exhaustively evaluating all $2^M$ feature-group coalitions directly on the deployed PyTorch checkpoints (achieving efficiency errors `<= 3.6e-7`), plus **Pure-Geology KernelSHAP** (`260` paired antithetic coalitions over `18+` non-assay geological and spatial variables) to isolate alteration, lithology, and structural controls without neighbor Au leakage.

### 6.9 Error Handling, Validation Guards, and Security Considerations

- **Input & Data Validation Guards:** Numeric coercions use `pd.to_numeric(..., errors="coerce")` with safe domain defaults (`Dip=-90`, `Azimuth=0`, `Au=0.005`); invalid intervals (`To <= From` or NaN collar coordinates) are filtered prior to desurveying; `validate_strat_alignment()` detects corrupted Excel column shifts; and optional visualization libraries (`plotly`, `skimage`) degrade gracefully via `try/except ImportError` flags (`HAS_PLOTLY`, `HAS_SKIMAGE`).
- **Numerical Stability Guards:** Capsule norms add `eps = 1e-8` inside square roots; probability normalizations and IDW sums clamp denominators with `np.maximum(..., 1e-12)`; log entropy clips probabilities to `[1e-8, 1.0]`; `log10_to_au` enforces non-negativity and optional `max_au_cap`; and `marching_cubes` calls are wrapped in `try/except` to skip empty/degenerate isosurfaces cleanly.
- **Authentication, Authorization & Security Posture:** Because the platform is an offline local batch computing suite with no network listeners, user accounts, or external API credentials, authentication and authorization are delegated to host OS filesystem permissions. Note that PyTorch checkpoint loading (`torch.load(ckpt, map_location=device)` in `main.py#L348` and `run_fimiston_pipeline.py#L476`) does not pass `weights_only=True`, meaning only trusted locally generated `.pt` files should be loaded.

---

## Chapter 7: Database and Data Persistence Design

### 7.1 Data Storage Overview

Inspection of the entire codebase confirms that **no relational database management system (RDBMS), NoSQL database, ORM layer, or SQL schema exists in this project**. In keeping with standard scientific computing and geostatistical workflows, the system employs a **structured file-based persistence architecture** organized around five storage tiers:

1. **Tabular Input Workbooks & Collar Tables (`data/*.xlsx`, `data/hole_level_table.csv`)** — Immutable raw exploration borehole records.
2. **Declarative Configuration Profiles (`configs/*.yaml`)** — Parameterized experiment schemas.
3. **Serialized Neural Network Checkpoints (`*.pt`)** — PyTorch model weight dictionaries.
4. **Compressed Multi-Array 3D Voxel Archives (`voxel_model_3d_v3.npz`, `fimiston_2ppm_model_3d.npz`)** — The central analytical "database" consumed by all visualization, slicing, tonnage, CAD, and SHAP modules.
5. **Structured Audit, Resource, CAD & Viewer Artifacts (`.csv`, `.json`, `.txt`, `.obj`, `.stl`, `.ply`, `.png`, `.html`)** — Human- and CAD-consumable outputs.

### 7.2 Source Input Dataset Schemas (Verified Against Files in `data/`)

#### 7.2.1 Paterson Province Workbooks (`Common_Only` Sheet)
Verified directly via pandas inspection on `Mastersheet_Paterson_geology_azimuth_filled.xlsx` (`14,042` rows, `4,246` unique holes, `17` columns) and `Mastersheet_Paterson_geology_grouped_aligned.xlsx` (`14,042` rows, `4,246` unique holes, `17` columns):

| Field Name | Verified Dtype | Key / Role | Constraints & Processing Rules |
|---|---|---|---|
| `Hole_ID` | `str` | Logical Foreign Key | Links intervals to collar records; grouping key for `GroupKFold` and blind holdout |
| `From`, `To` | `float64` | Interval Bounds (m) | Constraint: `To > From` required; rows failing are dropped |
| `Depth` | `float64` | Hole Total Depth (m) | Coerced to `max(Depth, To)` |
| `SIMPLE_STRAT` | `str` | Stage 1 Target | Normalized lowercase (`'cover'` -> `0`, `'basement'` -> `1`) |
| `Rock type` / `ROCK_TYPE` | `str` | Stage 2A Target | `37` raw units (filled) or `20` aligned grouped units (grouped_aligned); rare classes `< 5` holes -> `'Other'` |
| `ASSOCIATION` | `str` | Stratigraphic Group | Used by `build_grouped_rock_type()` to derive aligned `ROCK_TYPE` |
| `LITH_DESC`, `Geol`, `DH_DESC`, `WT_DEPTH` | `str` | Geological Metadata | `LITH_DESC` differentiates Rudall orthogneiss/metasediment & Lamil sub-units |
| `Dip`, `Azimuth` | `float64` / `int64` | Trajectory Angles (°) | Defaults: `Dip = -90.0`, `Azimuth = 0.0` if null |
| `Easting`, `Northing`, `RL` | `float64` | UTM Collar Coords (m) | Non-null constraint; defines 3D grid bounds and TPS-RBF topography |
| `Location` | `str` | Study Area Filter | Filters `MT_SEARS` (`"Idemetsu/Uranerz JV - Mt Sears"`, `248` holes) or `RUDALL_REGION` |

*Table 7.1: Verified schema of Paterson Province Excel mastersheets (`Common_Only`).*

Additionally, `data/hole_level_table.csv` (`4,246` rows × `8` columns: `Hole_ID`, `Easting`, `Northing`, `RL`, `Depth`, `Dip`, `Azimuth`, `Location`) stores collar-level metadata for exploratory analysis.

#### 7.2.2 Fimiston Gold Deposit Workbooks (`MasterSheet` Sheet)
Verified directly on both `Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx` (`3,651` rows, `42` unique holes, `25` columns) and `Fimiston_mastersheet_for_modelling.xlsx` (`3,651` rows, `42` unique holes, `24` columns):

| Field (v1 Original) | Field (v2 Modelling) | Verified Dtype | Standardized Column | Constraints & Usage |
|---|---|---|---|---|
| `Hole_ID` | `Hole_ID` | `str` | `Hole_ID` | `42` unique holes (`5` deep incl. `GGGD053`->`GGGD053B`, `37` shallow `IAC*`) |
| `SampleID` | `Sample ID` | `str` | `SampleID` | Unique interval assay identifier |
| `From`, `To`, `Mid_Depth_m` | `From`, `To`, `Mid_Depth_m` | `float64` | `From`, `To` | `To > From`; integrated cumulatively downhole at `<= 2.0 m` composites (`3,852` total) |
| `Interval_Length_m` | `Interval Length_m` | `float64` | `Interval_Length_m` | Clipped `>= 0`; used for length-weighted empirical assay tables |
| `Dip`, `Azimuth` | `Dip`, `Azimuth` | `float64` | `Dip`, `Azimuth` | Downhole-varying survey angles; defaults `-90.0` / `0.0` |
| `Lithology` | `Lithology` | `str` | `Raw_Lithology` -> `Rock type` | `19` raw units mapped to `7` (v1) or `8` host units (v2) |
| `Alteration` | `Alteration zone` | `str` | `Alteration` | `5` classes: Pyrite, Carbonate, Chlorite, Actinolite, Unaltered |
| `Shear_intensity`, `Alteration_intensity`, `Sulfide_intensity` | `Shear intensity`, `Alteration intensity`, `Sulfide intensity` | `int64` | `*_intensity` | Ordinal `0–3`; `Shear_intensity / 3.0` fed into v2 grade tokens |
| `Vein_Data` | `Vein data`, `Vein occurance`, `Vein type` | `str` / `int64` | `Vein_data`, `Vein_occurrence`, `Vein_type` | `Vein_type`: `0` No Vein, `1` Quartz, `2` Carbonate, `3` Quartz-Carbonate |
| `Au_mean_ppm` | `Au (ppm)` | `float64` | `Au_mean_ppm` | Clipped `>= 0.0`, nulls filled `0.005`; target for `GeoGradeResAttnNet` & `GeoHighGradeNet` |
| `Gold_Zone` | `Gold_Zone` | `str` | `Gold_Zone` | Categorical zone (`Barren`, `Potential`, `Prospect`) |
| `AMG_E`, `AMG_N`, `Local_RL` | `Easting (X)`, `Northing (Y)`, `Z collar` | `float64` | `Easting`, `Northing`, `RL` | Non-null collar coordinates (m); v1 also includes `Local_N`, `Lat`, `Long` |
| `Hole_Depth_m` | `Hole_Depth_m` | `float64` | `Hole_Depth_m` | Total borehole depth (m) |

*Table 7.2: Verified schema mapping across Fimiston v1 and v2 Excel workbooks.*

### 7.3 Derived In-Memory Data Entities

During Stage 0 execution, raw interval tables are transformed into two canonical pandas DataFrames:
1. **`collars_df` (`build_collar_table`):** 1-to-1 per `Hole_ID` (`Hole_ID` [PK], `Easting`, `Northing`, `RL`, `Max_Depth`), used to fit `TopographySurface` and define Paterson grid extents.
2. **`comp_df` (`desurvey_*_and_composite` + `add_depth_features` + `encode_labels`):** 1-to-many composites per `Hole_ID` containing world coordinates (`X`, `Y`, `Z`), `Depth_m`, `Topo_RL`, `Depth_Below_Surf`, `Target_Label`, `y`, `y_strat`, and (for Fimiston) `Au_mean_ppm`, `Gold_Zone`, `Alteration`, `Vein_occurrence`, `Vein_type`, `Vein_data`, and `*_intensity`.

### 7.4 Compressed 3D Voxel Block Persistence (`.npz` Schemas)

The `.npz` archives serve as the authoritative persisted 3D spatial database across all downstream modules. Table 7.3 documents every verified array key, shape, and dtype across the repository's `.npz` variants.

| Array Key | Paterson `outputs/` (`48×48×32`) | Fimiston `outputs_fimiston/` (`80×64×72`) | Fimiston `work_fimiston_modelling/` (`80×64×72`) | Semantic Meaning & Value Domain |
|---|---|---|---|---|
| `gx`, `gy`, `gz` | `(48,)`, `(48,)`, `(32,)` `f64` | `(80,)`, `(64,)`, `(72,)` `f64` | `(80,)`, `(64,)`, `(72,)` `f64` | Core 3D voxel center axes (Easting, Northing, Elevation m) |
| `masked_vol` | `(48,48,32)` `int16` | `(80,64,72)` `int16` | `(80,64,72)` `int16` | Discrete rock class index `0..C-1`; `-1` = air or outside support |
| `smooth_prob` | `(48,48,32,8)` `f32` | `(80,64,72,7)` `f32` | `(80,64,72,8)` `f32` | Gaussian-smoothed gated class probabilities |
| `entropy_vol` | `(48,48,32)` `f32` | `(80,64,72)` `f32` | `(80,64,72)` `f32` | Normalized MC-Dropout Shannon entropy `[0, 1]`; `NaN` masked |
| `topo_2d`, `unconf_z`, `dist_xy_2d` | `(48,48)` `f64` | `(80,64)` `f64` | `(80,64)` `f64` | 2D ground surface RL, unconformity elevation (`NaN` outside support), XY distance to nearest borehole |
| `valid_mask_3d` | *(implicit `masked_vol>=0`)* | `(80,64,72)` `bool` | `(80,64,72)` `bool` | Subsurface + 3D ellipsoidal support validity mask |
| `class_names` | `(8,)` `<U20` | `(7,)` `<U28` | `(8,)` `<U24` | Ordered lithology label lookup table matching `masked_vol` IDs |
| `au_grade_vol`, `au_std_vol`, `ore_prob_vol` | — | `(80,64,72)` `f32` | `(80,64,72)` `f32` | Continuous Au grade (ppm), MC-Dropout log-grade std, calibrated `P(Au >= cutoff)` (`NaN` outside mask) |
| `gold_zone_vol`, `gold_zone_names` | — | `(80,64,72)` `i16`, `(3,)` | `(80,64,72)` `i16`, `(3,)` | `0`=Barren, `1`=Potential, `2`=Prospect, `-1`=Masked |
| `vein_occ_vol`, `vein_type_vol`, `hi_vein_type`, `vein_type_names` | — | — | `(80,64,72)` `f32`/`i16`, `(160,128,144)` `i16`, `(4,)` | 3D IDW vein occurrence probability & borehole-conditioned 4-class vein type |
| `ore_cutoff_ppm`, `potential_cutoff_ppm` | — | — | `(1,)` `f32` | Stored cut-off thresholds (`2.0`, `1.0` ppm) |
| `hi_gx`, `hi_gy`, `hi_gz`, `hi_vol`, `hi_au_vol` | — *(computed on the fly)* | `(160,)`, `(128,)`, `(144,)`, `(160,128,144)` `i16`/`f32` | `(160,)`, `(128,)`, `(144,)`, `(160,128,144)` `i16`/`f32` | 2× upsampled conditioned lithology and Au grade volumes |

*Table 7.3: Verified schemas of compressed `.npz` 3D voxel model archives.*

Separately, `outputs_fimiston_2ppm/fimiston_2ppm_model_3d.npz` persists `gx`, `gy`, `gz`, `prob_2ppm_core` `(80,64,72) f32`, `hi_gx/gy/gz`, `hi_prob_2ppm` `(160,128,144) f32`, `hi_dom2` `(160,128,144) bool`, and `threshold` `(1,) f32`.

### 7.5 Serialized Model Checkpoints and Configuration Persistence

Model checkpoints are saved via `torch.save(model.state_dict(), path)` as binary `.pt` archives (`strat_model_v3.pt` ~`1.3 MB`, `lith_model_v3.pt` ~`1.3–1.5 MB`, `au_grade_model_v3.pt` ~`1.2 MB`, `highgrade_2ppm_model_v3.pt` ~`1.2 MB`). Because `state_dict` saves tensor weights without architecture metadata, loading via `--from-checkpoints` reconstructs the exact PyTorch class using dimensions derived from the YAML config and dataset class count.

### 7.6 Data Lifecycle and CRUD-Equivalent File Operations

| Operation | Repository Implementation | Target Artifacts |
|---|---|---|
| **Create (Write)** | `pd.DataFrame.to_csv`, `pd.ExcelWriter`, `torch.save`, `np.savez_compressed`, `fig.write_html`, `plt.savefig`, `write_obj/stl/ply` | All files under `outputs*/` and `work_fimiston_modelling/outputs/` |
| **Read (Query)** | `pd.read_excel`, `pd.read_csv`, `yaml.safe_load`, `torch.load`, `np.load(..., allow_pickle=True)`, `cKDTree.query`, `RegularGridInterpolator` | Input workbooks, YAML configs, saved checkpoints, `.npz` 3D blocks |
| **Update (Overwrite / Fine-Tune)** | Re-running a pipeline targeting the same `--output-dir` overwrites `.pt`, `.npz`, and `.csv` artifacts in place; `--from-checkpoints` updates `.npz` and visuals while preserving `.pt` weights | Output directory artifacts |
| **Delete** | No automated purge/delete routine exists; directory cleanup is manual | User-managed filesystem |

*Table 7.4: CRUD-equivalent data lifecycle operations in the file-based persistence layer.*

---

## Chapter 8: Testing and Validation

### 8.1 Testing and Validation Strategy

Quality assurance in this platform spans four complementary verification tiers:
1. **Automated Unit & Module Integration Testing (`pytest`):** Deterministic verification of configuration merging, desurveying, topography fitting, feature/mask construction, PyTorch forward/loss execution, post-processing, compliance auditing, and validation helpers.
2. **Hole-Grouped & Segment-Block Cross-Validation:** Out-of-fold evaluation of neural stratigraphy, lithology, and gold-grade models with zero drillhole overlap (`GroupKFold`) or contiguous `30 m` depth blocks (`StratifiedGroupKFold`).
3. **Strict Blind-Hole Holdout & Multi-Baseline Benchmarking:** Zero-leakage evaluation on completely hidden drillholes comparing `Geo-ResAttnCapsNet+ v3`, `GeoGradeResAttnNet`, and `GeoHighGradeNet` against 3D Anisotropic IDW, Random Forest, and HistGradientBoosting.
4. **Geological Realism & Uncertainty Calibration Auditing:** Quantitative verification of the 7 Wellmann & Caumon (2018) rules, vertical stratigraphic inversion rates, unconformity elevation residuals, and monotonic blind error vs. Shannon entropy calibration.

### 8.2 Unit and Integration Testing (Executed and Verified)

The repository contains **`12` automated unit tests** across `tests/test_pipeline.py` (`7` tests) and `tests/test_fimiston.py` (`5` tests). *(Note: `README.md` states "10 unit tests", which predates the two additional tests added to `tests/test_fimiston.py` for the v2 modelling workbook and 8-class host lithology/vein/geo-grade context.)*

During this technical audit, the complete test suite was executed directly on the verified environment (`Python 3.11.9`, `pytest 9.2.0`, `torch 2.15.0+cpu`):

```text
Command: pytest tests/ -v
Result:  12 passed in 70.14s (0:01:10) — Exit Code 0
```

| Test ID | Test File & Function | Scope / Input | Verified Assertions | Execution Status |
|---|---|---|---|---|
| **TC-01** | `tests/test_fimiston.py::test_fimiston_loader_and_cumulative_desurveying` | Real Fimiston v1 workbook (`3,651` rows, `42` holes) | Verifies `42` collars, `>3,651` 2 m composites, non-negative Au, `GGGD053B` kickoff distance `< 15.0 m` from `GGGD053` at `748.1 m`, `7` classes, Regolith strictly Cover | **PASSED** |
| **TC-02** | `tests/test_fimiston.py::test_grade_net_and_log_transforms` | Synthetic 24-pt dataset & `GeoGradeResAttnNet` | Verifies `log10_to_au(au_to_log10(au))` round-trip (`atol=1e-4`), token shape `(24, 6, 12)`, forward output shapes `(6,)` | **PASSED** |
| **TC-03** | `tests/test_fimiston.py::test_fimiston_config_exists` | `configs/fimiston_config.yaml` | Verifies `study_mode == "FIMISTON"` and `sheet_name == "MasterSheet"` | **PASSED** |
| **TC-04** | `tests/test_fimiston.py::test_fimiston_modelling_workbook_and_config` | Real Fimiston v2 modelling workbook (`3,651` rows) | Verifies `42` holes, clean 7-class mapping (no `'Other'`), `5` alteration zones, `Au >= 0`, `Interval_Length_m > 0` | **PASSED** |
| **TC-05** | `tests/test_fimiston.py::test_fimiston_host_lithologies_veins_and_geo_grade_context` | Fimiston v2 workbook with `remove_shear_from_lithology=True`, `separate_felsic_volcano_sed=True` | Verifies `8` host lithologies (no Shear/Vein), `Vein_type` in `{0,1,2,3}`, geo-grade token shape `(20, 6, 26)` | **PASSED** |
| **TC-06** | `tests/test_pipeline.py::test_load_config_defaults_and_override` | `configs/default_config.yaml` + override dict | Verifies YAML loading, nested override merging, and immutability of `_DEFAULTS` | **PASSED** |
| **TC-07** | `tests/test_pipeline.py::test_desurvey_topo_and_labels` | Synthetic 12-hole borehole DataFrame | Verifies `12` collars, `TopographySurface`, `Depth_Below_Surf >= 0`, `3` encoded classes, Cover/Basement masks, colormap | **PASSED** |
| **TC-08** | `tests/test_pipeline.py::test_features_and_exclude_same_hole` | Synthetic 12-hole composites | Verifies 4D `CoordinateEncoder`, `build_knn_context(exclude_same_hole=True)` token shapes, IDW sum `= 1.0`, disjoint `GroupKFold` hole IDs | **PASSED** |
| **TC-09** | `tests/test_pipeline.py::test_hierarchical_gating_and_capsnet` | Synthetic probabilities & `GeoResAttnCapsNetPlus` | Verifies gating suppresses forbidden domain (`> 0.98` permitted), capsule output `(4, 3, 16)`, `predict_probs` sums to `1.0`, finite `FocalMarginHybridLoss` | **PASSED** |
| **TC-10** | `tests/test_pipeline.py::test_postprocessing_and_compliance` | Synthetic `8×8×6` grid + `tmp_path` | Verifies `build_3d_grid`, `compute_masks`, `smooth_and_clean`, `extract_unconformity_surface`, `upsample_volume` `(16,16,12)`, `condition_boreholes` (`after > 90%`), infill targets, 7-row compliance CSV | **PASSED** |
| **TC-11** | `tests/test_pipeline.py::test_rock_type_column_and_alignment_warning` | Synthetic Excel (`ROCK_TYPE`) + misaligned Cover-in-Basement | Verifies `ROCK_TYPE` auto-renaming and `UserWarning("Stratigraphic misalignment detected")` | **PASSED** |
| **TC-12** | `tests/test_pipeline.py::test_validation_suite_helpers` | Synthetic 12-hole composites + `4×4×4` grid | Verifies disjoint `split_blind_holes`, `run_classical_baselines` (3 models), `summarize_benchmarks`, `audit_stratigraphic_columns` (`0` inversions) | **PASSED** |

*Table 8.1: Complete unit test suite inventory and live verified execution results (`pytest tests/ -v`).*

### 8.3 Cross-Validation Results (Verified Repository Artifacts)

Table 8.2 aggregates verified out-of-fold cross-validation metrics directly from persisted CSV files across all five configured project runs.

| Run / Output Directory | Dataset & Protocol | Stage 1 Strat Acc (%) | Lithology Acc (%) | Lithology Macro-F1 | Lithology Kappa (Mean) | Au Grade OOF `Log10 RMSE` / `R²` / `Ore AUC` |
|---|---|---:|---:|---:|---:|---|
| `outputs/` | Paterson Mt Sears (raw 8 cls, 5-fold hole CV, `4,018` comp.) | `90.79%` | `69.41%` | `0.3996` | `0.5064` | N/A (no Au assay) |
| `outputs_grouped_mt_sears/` | Paterson Mt Sears (grouped 6 cls, 5-fold hole CV, `4,018` comp.) | `90.74%` | `72.60%` | `0.5072` | `0.5628` | N/A |
| `outputs_full_province/` | Full Paterson Province (24 cls, 3-fold hole CV, `72,236` comp.) | `90.24%` | `69.91%` | `0.3451` | `0.5752` | N/A |
| `outputs_fimiston/` | Fimiston 7-class (5-fold hole CV, `3,852` comp., `cutoff=0.5`) | `96.89%` | `72.67%` (mean fold; `75%` OOF) | `0.3713` | `0.5746` | `0.6475` / `-0.0550` / `0.5054` |
| `work_fimiston_modelling/outputs/` | Fimiston 8-class host (5-fold hole CV, `cutoff=2.0`) | `96.89%` | `75.04%` (mean fold; `78%` OOF) | `0.4923` (fold avg; `0.33` OOF) | `0.6140` | `0.6633` / `-0.1072` / `0.4613` |
| `work_fimiston_modelling/outputs/` (Stage 1C) | Fimiston 8-class host (5-fold `30 m` segment-block `StratifiedGroupKFold`) | — | `89.77%` (`90%` OOF) | `0.7583` (`0.76` OOF) | `0.8418` | `0.5511` / `+0.2357` / `0.5908` |

*Table 8.2: Verified cross-validation metrics across all repository runs.*

### 8.4 Independent Blind-Hole Holdout and Multi-Baseline Benchmarks

To verify genuine spatial generalization without any data leakage (fitting `TopographySurface`, `CoordinateEncoder`, domain masks, and `cKDTree` strictly on training holes, and evaluating **unconditioned** 3D voxel grids), two dedicated validation suites were executed and persisted in `outputs_validation/` and `outputs_fimiston_validation/`, alongside the dedicated 2.0 ppm benchmark in `outputs_fimiston_2ppm/`.

![Figure 8.1: Verified Blind-Hole Holdout Benchmarks and Epistemic Uncertainty Calibration](technical_report_diagrams/fig5_validation_benchmarks_summary.png)
*Figure 8.1: Multi-baseline blind-hole holdout results for Paterson (Mt Sears) and Fimiston lithology/grade, plus monotonic MC-Dropout Shannon entropy calibration (`technical_report_diagrams/fig5_validation_benchmarks_summary.png`).*

#### 8.4.1 Paterson Province — Mt Sears 20% Strict Blind-Hole Benchmark (`outputs_validation/`)
- **Split:** `198` modeling holes (`3,130` composites) vs. `50` strictly blind holes (`888` composites; `754` inside unconditioned 3D support block).
- **Stage 1 Cover/Basement Blind Accuracy:** `90.99%`.
- **Unconformity Elevation Residuals (`46` contact wells):** `MAE = 4.84 m`, `Median = 3.84 m`, `RMSE = 7.01 m`, **`97.83%` (`45/46`) within `±15 m`**. Blind collar topography `MAE = 1.83 m`.

| Model (`outputs_validation/baseline_benchmark_results.csv`) | Accuracy (%) | Balanced Acc (%) | Macro-F1 | Weighted-F1 | Cohen Kappa |
|---|---:|---:|---:|---:|---:|
| 3D Anisotropic IDW | `68.81` | `48.84` | `0.4252` | `0.6999` | `0.4819` |
| Random Forest (`4D + kNN`) | **`76.46`** | `53.82` | `0.4622` | **`0.7474`** | **`0.5845`** |
| HistGradientBoosting (`4D + kNN`) | `75.00` | **`55.30`** | `0.4566` | `0.7465` | `0.5821` |
| `Geo-ResAttnCapsNet+ v3` (Ungated) | `63.74` | `52.96` | `0.4877` | `0.6569` | `0.4561` |
| `Geo-ResAttnCapsNet+ v3` (Hierarchical) | `65.54` | `53.13` | `0.5055` | `0.6778` | `0.4704` |
| **Reconstructed 3D Voxel Grid (Unconditioned)** | `70.95` | `54.30` | **`0.5267`** | `0.7167` | `0.5297` |

*Table 8.3: Mt Sears 20% blind-hole holdout benchmark (`outputs_validation/baseline_benchmark_results.csv`).*

#### 8.4.2 Fimiston 4-Fold Stratified Blind-Hole Benchmark (`outputs_fimiston_validation/`)
- **Protocol:** `4` folds keeping parent/daughter holes (`GGGD053` + `GGGD053B`) together and holding out exactly `1` deep diamond hole group + `~25%` of `IAC` holes per fold (`42` holes, `3,852` composites; `862` composites falling inside unconditioned 3D fold support corridors).
- **Stage 1 Stratigraphy OOF Accuracy:** `98.13%`; Blind collar topography `MAE = 0.32 m`; Stratigraphic column inversion rate = `0.23%`.

| Lithology Model (`lithology_baseline_benchmark.csv`) | Accuracy (%) | Balanced Acc (%) | Macro-F1 | Weighted-F1 | Cohen Kappa |
|---|---:|---:|---:|---:|---:|
| 3D Anisotropic IDW | `40.76` | `27.44` | `0.2661` | `0.4458` | `0.2498` |
| Random Forest (`4D + kNN`) | `41.04` | `25.53` | `0.2716` | `0.4596` | `0.2390` |
| HistGradientBoosting (`4D + kNN`) | `32.40` | `26.04` | `0.2595` | `0.3961` | `0.1479` |
| `Geo-ResAttnCapsNet+ v3` (Ungated / Hierarchical) | `74.95` | `35.74` | **`0.3442`** | `0.7041` | `0.5829` |
| **Reconstructed 3D Voxel Grid (Unconditioned)** | **`88.05`** | **`40.02`** | `0.2647` | **`0.8737`** | **`0.7544`** |

*Table 8.4: Fimiston 4-fold stratified blind-hole lithology benchmark (`outputs_fimiston_validation/lithology_baseline_benchmark.csv`).*

| Gold Grade Model (`grade_baseline_benchmark.csv`) | `Log10 RMSE` | `Log10 MAE` | `Log10 R²` | `ppm MAE` | `ppm RMSE` | Spearman $r$ | Ore ROC-AUC | Pred Mean ppm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3D Anisotropic IDW (Linear, 16-NN) | `0.9565` | `0.8061` | `-1.3026` | `0.3650` | `1.6548` | `0.1045` | `0.4284` | `0.2327` |
| 3D Anisotropic IDW (Log10, 32-NN) | `0.7059` | `0.5629` | `-0.2540` | `0.2314` | `1.5882` | `0.1689` | `0.4284` | `0.0712` |
| Random Forest (`4D + Grade kNN`) | `1.0192` | `0.8973` | `-1.6141` | `0.3272` | `1.5897` | `-0.0728` | **`0.4719`** | `0.1947` |
| HistGradientBoosting (`4D + Grade kNN`) | `1.0713` | `0.9292` | `-1.8885` | `0.3643` | `1.5970` | `-0.1363` | `0.4424` | `0.2381` |
| **`GeoGradeResAttnNet` (Raw Neural)** | **`0.6708`** | **`0.4946`** | **`-0.1323`** | **`0.2164`** | **`1.5880`** | **`0.1867`** | `0.4703` | `0.0482` |
| Stage 3 Hybrid Blend (`45% Neural + 55% IDW`) | `0.9746` | `0.8387` | `-1.3902` | `0.3566` | `1.6150` | `0.1153` | `0.4703` | `0.2283` |
| Reconstructed 3D Grade Grid (Unconditioned) | `0.8832` | `0.6977` | `-0.5075` | `0.4230` | `2.7374` | `-0.0136` | `0.4187` | `0.1112` |

*Table 8.5: Fimiston 4-fold stratified blind-hole gold grade benchmark (`true_mean_au_ppm = 0.2146`). Notice that while `GeoGradeResAttnNet` achieves the lowest `Log10 RMSE` (`0.6708`) and highest Spearman rank correlation (`+0.1867`) among all tested methods, all models exhibit negative `Log10 R²` across widely separated deep blind holes.*

#### 8.4.3 Dedicated 2.0 ppm High-Grade Classifier Benchmark (`outputs_fimiston_2ppm/`)
Evaluated across `3,852` composites (`74` positive `>= 2.0 ppm`, `1.92%` base rate, `7` positive holes):
- **`GeoHighGradeNet` (MC-Dropout, `Eval_Th = 0.20`):** Achieved the highest `ROC-AUC` (`0.5404`) and `PR-AUC` (`0.0255`), `63.51%` recall, and `1.62×` Top-10% lift (`16.22%` capture), outperforming 2.0 ppm IDW (`ROC-AUC 0.4559`), Random Forest (`0.4235`, `F1 = 0.0`), and HistGradientBoosting (`0.4780`, `F1 = 0.0`). The `0.5 ppm`-trained `GeoGradeResAttnNet` proxy achieved `ROC-AUC = 0.5306`, higher `F1 = 0.0739`, and `2.02×` Top-10% lift (`20.27%` capture). On the unconditioned 3D blind voxel grid (`n = 867`), rare `>= 2.0 ppm` shoots were too localized for inter-hole blind detection (`ROC-AUC 0.3689`, `F1 = 0.0`), underscoring the extreme spatial sparsity of `5` deep drillholes.

### 8.5 Epistemic Uncertainty Calibration and Stratigraphic Realism

| Entropy Quartile | Mt Sears Mean Entropy | Mt Sears Blind Error (%) | Fimiston Mean Entropy | Fimiston Blind Error (%) |
|---|---:|---:|---:|---:|
| **Q1 (Most Confident)** | `0.3048` | **`11.11%`** (`88.89%` acc) | `0.1031` | **`3.52%`** (`96.48%` acc) |
| **Q2** | `0.4376` | **`16.49%`** (`83.51%` acc) | `0.1223` | **`8.70%`** (`91.30%` acc) |
| **Q3** | `0.5638` | **`24.87%`** (`75.13%` acc) | `0.3013` | **`8.84%`** (`91.16%` acc) |
| **Q4 (Most Uncertain)** | `0.7658` | **`63.83%`** (`36.17%` acc) | `0.4814` | **`27.23%`** (`72.77%` acc) |

*Table 8.6: Verified monotonic uncertainty calibration on blind holes across both geological provinces.*

Stratigraphic column audits confirm **`99.27%`** valid Cover-over-Basement columns in Mt Sears (`42 / 5,790` minor boundary inversions = `0.73%`; predicted cover thickness median `6.7 m`, mean `11.1 m`, P95 `30.3 m`) and **`99.77%`** valid columns in Fimiston (`0.23%` mean inversion rate).

### 8.6 Unverified Test Gaps

To remain rigorously transparent, the following areas currently lack automated test coverage and were verified only via code inspection and persisted output artifacts rather than automated `pytest` assertions:
- End-to-end CLI smoke tests for `main.py`, `run_fimiston_pipeline.py`, `run_fimiston_2ppm_classifier.py`, and `run_fimiston_shap_analysis.py`.
- Unit tests for `src/models/highgrade_net.py`, `src/visualization/interactive_3d.py`, `scripts/export_3d_orebody_geometry.py` (OBJ/STL/PLY binary serialization and Divergence-Theorem mesh volume), and `scripts/render_3d_block_model.py`.
- GPU (`cuda`) execution paths (only `cpu` PyTorch `2.15.0+cpu` is installed and verified on the test host).

---

## Chapter 9: Results and Discussion

### 9.1 Summary of Implemented Features and System Outputs

All five modeling profiles (`outputs/`, `outputs_grouped_mt_sears/`, `outputs_full_province/`, `outputs_fimiston/`, `work_fimiston_modelling/outputs/`) and three verification/XAI suites (`outputs_validation/`, `outputs_fimiston_validation/`, `outputs_fimiston_2ppm/`, `outputs_fimiston_shap/`) have been executed and verified via persisted repository artifacts totaling multiple compressed 3D voxel blocks, trained PyTorch checkpoints, publication-quality PNGs, interactive WebGL HTML viewers (`6.6 MB` to `63.5 MB`), CAD wireframes, and quantitative CSV/JSON audit logs.

### 9.2 Paterson Province 3D Modeling Results

1. **Mt Sears Prospect (`outputs/` & `outputs_grouped_mt_sears/`):** Across `248` boreholes (`4,018` 5 m composites) on the `48×48×32` core grid (`73,728` voxels), TPS-RBF topography cleanly clips `14,379` air voxels (`0` rock-in-air violations) and the `850 m` support mask clips `21,951` undrilled corner voxels, leaving `37,398` supported subsurface voxels (`5.79 × 10⁹ m³`, `15,352.8 Mt` dominated by `Schist` at `58.7%` and `Sandstone` at `36.1%`). Harmonizing the raw lithology column into the aligned grouped `ROCK_TYPE` schema improved 5-fold hole-grouped CV accuracy from `69.41%` to **`72.60%`** and Macro-F1 from `0.3996` to **`0.5072`**, while borehole conditioning raised hard-data honor from `79.7%` to **`97.1%`**.
2. **Full Paterson Province (`outputs_full_province/`):** Scaling to `72,236` composites across `24` lithology classes (`60×60×36` grid, `6,000 m` support mask) yielded `90.24%` Stage 1 Cover/Basement accuracy (`0.67%` cover-in-basement leakage), `69.91%` 3-fold hole-grouped CV lithology accuracy (`Kappa = 0.5752`), and `20,990` supported regional voxels.

![Figure 9.1: Paterson Mt Sears Validated Cross-Sections and Uncertainty/Infill Targets](../outputs/paterson/mt_sears/01_v3_validated_cross_sections_and_uncertainty.png)
*Figure 9.1: Actual execution output from `outputs/01_v3_validated_cross_sections_and_uncertainty.png` showing E–W, N–S, and Plan slices overlaid with borehole logs, Cover–Basement unconformity contour, and Top-10 entropy-ranked infill targets.*

![Figure 9.2: Mt Sears Blind-Hole 3D Cross-Check and Unconformity Elevation Scatter](../outputs/paterson/validation/01_blind_hole_3d_validation_slices.png)
*Figure 9.2: Actual blind-hole validation evidence from `outputs_validation/01_blind_hole_3d_validation_slices.png` overlaying solely the 50 hidden blind boreholes onto the unconditioned 80%-hole 3D volume alongside the unconformity residual scatter (`MAE = 4.84 m`, `RMSE = 7.01 m`).*

### 9.3 Fimiston Gold Deposit 3D Lithology, Grade–Tonnage, and CAD Geometry Results

Both Fimiston workflows model `42` boreholes (`3,852` 2.0 m composites) on an `80×64×72` core voxel block (`368,640` total voxels, `31,223.5 m³` per voxel; `98,296` data-supported subsurface voxels = `3.069 × 10⁹ m³`) with `2×` upsampling (`160×128×144`).

| Metric / Cut-off | `outputs_fimiston/` (7-Class, `0.5 ppm` Config) | `work_fimiston_modelling/outputs/` (8-Class Host + Veins, `2.0 ppm` Config) |
|---|---|---|
| **Stage 1 Cover/Basement CV Acc & Leakage** | `96.89%` / `0.09%` leakage | `96.89%` / `0.01%` leakage |
| **Borehole Honor Rate (Upsampled)** | `86.8% -> 96.1%` | `89.0% -> 96.8%` |
| **Isolated Outliers Reduced** | `1,409 -> 56` (`< 8` voxels) | `308 -> 18` (`< 3` voxels) |
| **Total Modeled (`>= 0.0 g/t Au`)** | `8,909.68 Mt @ 0.1636 g/t` (`46,875.6 koz`) | `8,892.44 Mt @ 0.0938 g/t` (`26,807.8 koz`) |
| **Mineralized Halo (`>= 0.5 g/t Au`)** | `473.06 Mt @ 0.7313 g/t` (`11,122.6 koz`) | `313.16 Mt @ 0.8497 g/t` (`8,555.4 koz`) |
| **Potential Zone (`>= 1.0 g/t Au`)** | `39.82 Mt @ 1.5581 g/t` (`1,994.9 koz`) | `40.09 Mt @ 1.7566 g/t` (`2,263.9 koz`) |
| **High-Grade Prospect (`>= 2.0 g/t Au`)** | `10.45 Mt @ 2.3049 g/t` (`774.4 koz`) | `16.55 Mt @ 2.4684 g/t` (`1,313.6 koz`) |
| **Host Rock Metal Concentration (`>= 2.0 g/t`)** | `Basalt` & `Dolerite` dominate (`97%` total metal) | `Dolerite` (`11.61 Mt @ 2.49 g/t`, `930.6 koz`), `Basalt` (`3.44 Mt @ 2.39 g/t`, `264.7 koz`), `Porphyry` (`1.51 Mt @ 2.44 g/t`, `118.3 koz`) |

*Table 9.1: Verified comparison of Fimiston v1 (`outputs_fimiston/`) and v2 modelling (`work_fimiston_modelling/outputs/`) resource outputs.*

*Note on Resource Classification:* All tonnage and contained-ounce figures represent unconstrained mathematical block-model integrations over the `550 m × 260 m` interpolation corridor around `5` deep diamond holes and `37` shallow `IAC` holes; they are **not** JORC / NI 43-101 compliant Mineral Resource estimates.

![Figure 9.3: Fimiston Grade–Tonnage Curves and SHAP Feature Attributions](technical_report_diagrams/fig6_grade_tonnage_and_shap.png)
*Figure 9.3: Verified Fimiston grade–tonnage curves comparing v1 and v2 configurations alongside Exact Coalition Shapley and Pure-Geology KernelSHAP attributions (`technical_report_diagrams/fig6_grade_tonnage_and_shap.png`).*

![Figure 9.4: Fimiston 3D Studio Cutaway Block and Sculpted Orebody Render](../outputs/fimiston_v1/model/orebody_geometry/3d_model_studio_render.png)
*Figure 9.4: Actual 4-view shaded 3D studio render from `outputs_fimiston/orebody_geometry/3d_model_studio_render.png` illustrating the cutaway geological block, 3D gold-grade distribution, Marching-Cubes orebody shoots (`0.3–2.0 g/t`), and full solid.*

On the exported closed 3D CAD wireframes (`outputs_fimiston/orebody_geometry/orebody_geometry_metrics.csv`), the `0.5 g/t` orebody solid comprises `39,224` vertices and `77,976` triangles with a Divergence-Theorem closed mesh volume of `118.42 × 10⁶ m³`, surface area `7.49 × 10⁶ m²`, and principal PCA orientation `056.1°` azimuth plunging `57.4°`.

### 9.4 Dedicated 2.0 ppm Classifier and SHAP Interpretability Findings

- **2.0 ppm Classified Orebody (`outputs_fimiston_2ppm/summary_2ppm.json`):** `GeoHighGradeNet` achieved `100.0%` borehole recall for all `74` `>= 2.0 ppm` composites on both core and 2× grids, delineating `919` upsampled high-grade voxels (`2.77 × 10⁶ m³` closed mesh volume, `10.19 Mt`, PCA azimuth `336.8°`, plunge `21.0°`) exported to `.obj`/`.stl`/`.ply` and interactive HTML.
- **SHAP Model Interpretability (`outputs_fimiston_shap/`):**
  - *Exact Coalition Shapley* (verified efficiency error `<= 3.6e-7`) reveals that both neural grade models rely predominantly on **Neighbor Au Grade & Halo** (`58.59%` attribution share in `GeoGradeResAttnNet`; `78.28%` in `GeoHighGradeNet`), followed by 3D spatial coordinates (`X`, `Z`, `Y`, `Depth`: `32.48%` combined in `GeoGradeResAttnNet`) and neighbor lithology/alteration (`3.75%–6.58%`).
  - *Pure-Geology KernelSHAP* (excluding all neighbor Au assay features) isolates **Pyrite-zone hydrothermal alteration** as the single strongest non-assay predictor (`16.37%` share, strong positive correlation `r = +0.941`), followed by Carbonate zone (`12.93%`), Unaltered rock (`12.34%`, `r = -0.385`), and Elevation/Depth (`9.81%` / `9.77%`). As explicitly recorded in `shap_summary.json`, SHAP explains predictive model behavior and does not independently prove causal hydrothermal genesis.

![Figure 9.5: Fimiston SHAP Interpretability Analysis](../outputs/fimiston_v1/shap/01_fimiston_shap_analysis.png)
*Figure 9.5: Actual SHAP interpretability report figure from `outputs_fimiston_shap/01_fimiston_shap_analysis.png`.*

### 9.5 Performance and Computational Observations

Verified wall-clock timings recorded across repository runs (CPU-only execution) include:
- **Unit Test Suite (`pytest tests/ -v`, `12` tests):** `70.14 s` (`1.17 min`).
- **Mt Sears Blind-Hole Cross-Check (`outputs_validation/validation_summary.json`):** `2.89 min` (includes training Stage 1 + Stage 2 neural networks, 3 classical baselines, 3D volume reconstruction, and plotting).
- **Fimiston 4-Fold Stratified Blind-Hole Cross-Check (`outputs_fimiston_validation/validation_summary.json`):** `18.87 min` (4 full folds × neural lithology + neural grade + 6 classical baselines + 4 full 3D voxel grid reconstructions).
- **Fimiston SHAP Analysis (`outputs_fimiston_shap/shap_summary.json`):** `0.91 min` (`70` exact coalition queries × `12` background medoids + `240` pure-geology KernelSHAP explanations).
- **Artifact Storage Footprint:** Compressed `.npz` models remain compact (`1.83 MB` grouped Mt Sears, `8.37–8.51 MB` Fimiston, `11.48 MB` Full Paterson Province), whereas self-contained interactive Plotly HTML viewers scale up to `16–63 MB` when embedding high-resolution Marching-Cubes triangulations and multi-view sliders.

### 9.6 Evaluation Against Project Objectives

| Objective | Outcome | Verified Evidence |
|---|---|---|
| Multi-deposit data ingestion & cumulative desurveying | **Achieved** | Paterson (`4,246` holes) & Fimiston (`42` holes incl. `GGGD053B` `< 15 m` kickoff error) verified in tests & runs |
| Hierarchical Cover/Basement & lithology modeling | **Achieved** | `90.74%–98.13%` Cover/Basement accuracy; `< 0.7%` pure-cover leakage; `4.84 m` blind unconformity MAE |
| 3D continuous gold grade & 2.0 ppm high-grade delineation | **Partially Achieved** | Full end-to-end grade/2 ppm pipelines, CAD meshes & tonnage curves implemented, but blind-hole continuous grade `Log10 R²` remains negative (`-0.1323`) due to sparse deep drilling (`5` holes) |
| 7-Rule geological compliance & uncertainty calibration | **Achieved (Rules 1–6, 7a)** | Zero air voxels, monotonic blind error vs. entropy in both provinces, Top-10 infill CSVs; Rule 7b (explicit faults) scoped to Phase 2 |
| Resource reporting, CAD export, XAI & testing | **Achieved** | `.obj/.stl/.ply` meshes, grade–tonnage curves, exact/kernel SHAP, and `12/12` passing unit tests |

*Table 9.2: Objective-by-objective technical evaluation.*

---

## Chapter 10: Limitations and Future Enhancements

### 10.1 Confirmed Technical and Methodological Limitations

Rigorous inspection of the actual source code and audit logs (`SCIENTIFIC_AUDIT_AND_OPEN_QUESTIONS.md`) confirms twelve concrete technical limitations that developers and technical reviewers must account for:

1. **Same-Hole $k$-NN Silent Fallback Leakage (Critical):** In `src/data/features.py#L95,L114-L116`, `src/models/grade_net.py#L80,L100-L101`, and `src/models/highgrade_net.py#L91,L111-L112`, `exclude_same_hole=True` queries only `k_fetch = min(M, 4*k) = 128` neighbors. Along closely spaced `2.0 m` composites in isolated deep Fimiston holes, all `128` nearest neighbors belong to the query hole itself, triggering the `else` fallback that silently copies same-hole neighbors (`43.7%` of Fimiston composites at `aniso_z=2.0`, `21.8%` at `aniso_z=6.0`). This encourages downhole self-copying during training and degrades blind-hole generalization.
2. **Pre-CV Global Preprocessing Leakage in Main Pipelines (High):** Both `main.py` and `scripts/run_fimiston_pipeline.py` fit `TopographySurface`, `encode_labels`, `build_domain_masks`, and `CoordinateEncoder` on `100%` of boreholes before invoking cross-validation (whereas `run_validation_crosscheck.py` and `run_fimiston_validation_crosscheck.py` properly isolate all preprocessing inside each training split).
3. **Stage 1 Anisotropy Mismatch Between CV and Production in Fimiston (High):** `run_fimiston_pipeline.py` runs Stage 1 Stratigraphy CV inside `run_cross_validation()` at `aniso_z = 2.0` (`2.5` in v2), while final Stage 1 training and 3D inference use `aniso_z_strat = 6.0`.
4. **Weak Blind-Hole Gold Grade Generalization & Unvalidated Post-Hoc Blend (High):** Across Fimiston's `4` deep hole groups, raw `GeoGradeResAttnNet` exhibits downward geometric-mean back-transform bias (`0.048` vs. `0.215 ppm`) and `Log10 R² = -0.1323`. Stage 3 applies a heuristic `0.45 Neural + 0.55 Linear IDW` blend that restores global mean grade (`0.228 ppm`) but worsens blind-hole `Log10 RMSE` (`0.9746` vs. `0.6708`). Furthermore, `2×` trilinear grade upsampling attenuates peak grades, causing core `>= 0.5 g/t` tonnage (`11,123 koz`) to diverge by `21.3%` from upsampled mesh tonnage (`8,757 koz`).
5. **Minority-Class Collapse Under Non-Stratified `GroupKFold` (High):** Standard `GroupKFold` places rare 1–5-hole Fimiston units (`Felsic`, `Sediments`, `Shear / Vein Zone`) entirely inside single validation folds, producing `0.00` OOF F1 in hole-grouped CV (partially mitigated in Stage 1C via 30 m `StratifiedGroupKFold`).
6. **Mask Alignment Bug Creating `11` `NaN` Uncertainty Voxels (Medium):** In `run_fimiston_pipeline.py#L679`, expanding `valid_mask_3d` after borehole conditioning fixes `masked_au_vol` (`98,296` finite voxels) but leaves `au_std_vol`, `ore_prob_vol`, and `entropy_vol` as `NaN` in `11` shallow collar-adjacent voxels (`98,285` finite), causing compliance counts to sum `11` above `368,640`.
7. **Unnormalized Boundary Smoothing & Unsynced `clean_vol` vs. `hi_vol` (Medium):** `smooth_and_clean()` applies `gaussian_filter` across unmasked uniform-prior padding outside the support boundary and patches `< min_component` islands in `clean_vol` without updating `smooth_prob` before `2×` cubic-spline upsampling (`hi_prob`), which can also overshoot `[0, 1]`.
8. **Single-Fold Model Selection + Unvalidated Full-Data Fine-Tuning (Medium):** Production checkpoints validate only on split `0` and then run `8` full-data fine-tuning epochs without validation stopping.
9. **Variable-Length Composite Support Effect (Medium):** Compositing subdivides long intervals (`> step_m`) without merging short narrow intervals (`0.1–0.5 m`), giving short high-grade vein intercepts equal neural training weight to full `2.0 m` intervals.
10. **Decoupled Lithology and Grade Inference (Medium):** `GeoGradeResAttnNet` conditions on neighbor composite lithologies rather than Stage 2A's predicted host domain at the query voxel, and lithology uncertainty is not propagated into grade/tonnage confidence intervals.
11. **Tangential Desurveying & `"B"` Wedge Heuristic (Low–Medium):** `_integrate_hole_trajectory` uses straight tangential steps rather than industry-standard Minimum Curvature spherical arc integration, hardcodes `"B"` suffix matching for daughter holes (`GGGD053B`), and passes duplicate collar XY coordinates (`GGGD053` & `GGGD053B`) into `RBFInterpolator`.
12. **Explicit 3D Fault Planes Scoped Out (Architectural Scope):** Fault-plane displacement discontinuities (Rule 7b) are unimplemented and documented as Phase 2 work.

### 10.2 Known Documentation-vs-Code Discrepancies Identified

Independent source inspection also uncovered three minor documentation inaccuracies in `README.md` that this report corrects:
- **Connected-Component Connectivity:** `src/postprocessing/volume.py#L185` uses `scipy.ndimage.label` default **6-connectivity**, not 26-connectivity.
- **Depth Encoding:** `src/data/features.py#L45` applies **linear 95th-percentile normalization** (`depth_surf / depth_scale`), not `log1p(depth)`.
- **Unit Test Count:** The repository contains **`12` unit tests** (`7` in `test_pipeline.py` + `5` in `test_fimiston.py`), not `10`.

### 10.3 Scalability Considerations

- **Voxel Grid Scaling:** Memory and inference time scale linearly $O(N_{\text{valid}} \cdot k \cdot T_{\text{MC}})$ with supported voxels, neighbors, and MC-Dropout passes. Restricting inference to `valid_mask_3d` (already implemented in `run_fimiston_pipeline.py`, skipping `73.3%` of grid cells) should be backported to `main.py` for large regional grids.
- **Interactive HTML Payload Size:** Embedding `160×128×144` Marching-Cubes meshes directly in Plotly HTML yields `23–63 MB` browser files; decimation (quadric edge collapse) or external binary `.glb`/glTF streaming is needed for larger regional models.
- **CPU vs. GPU Acceleration:** Installing CUDA-enabled PyTorch wheels (`torch` with CUDA) would accelerate 5-fold CV and 16-pass MC-Dropout inference by an estimated order of magnitude without code changes (`device: "auto"`).

### 10.4 Roadmap for Future Enhancements

1. **Per-Hole Complement `cKDTree` Construction:** Eliminate same-hole fallback leakage by querying strictly against `ref_holes != query_hole` trees during training.
2. **Deep Ensemble of K-Fold Models:** Retain all $K$ cross-validation models and average their predictions alongside MC-Dropout to eliminate single-fold sensitivity and improve epistemic calibration.
3. **Domain-Constrained Grade Estimation & Kriging Benchmark:** Condition `GeoGradeResAttnNet` on Stage 2A host-rock probabilities, apply exact log-normal bias correction (e.g., Sichel/Duan smearing or direct linear/quantile regression), and benchmark against 3D Ordinary and Indicator Kriging.
4. **True Fixed-Length Compositing & Minimum Curvature Desurveying:** Implement length-weighted downhole compositing across sub-intervals and upgrade trajectory integration to Minimum Curvature with explicit `Parent_Hole_ID` metadata.
5. **Normalized Convolution & Post-Conditioning Uncertainty Sync:** Apply NaN-aware normalized Gaussian smoothing to `prob_vol`, clamp/renormalize `hi_prob`, and zero out epistemic uncertainty (`entropy = 0`, `au_std = 0`) at exact borehole-conditioned voxels.
6. **Phase 2 Structural Fault Modeling & Expanded CI Testing:** Integrate explicit fault-surface signed-distance features into the 4D query vector and expand `pytest` coverage to `highgrade_net.py`, CAD mesh exporters, and CLI smoke tests.

---

## Chapter 11: Conclusion

### 11.1 Project Summary

This report has presented a rigorous, source-verified engineering evaluation of the **Paterson Province & Fimiston 3D Geological and Orebody Modeling Platform (`v3.0.0`)**. Starting from raw tabular drillhole Excel mastersheets, the repository delivers an end-to-end Python/PyTorch pipeline combining Thin-Plate-Spline topography modeling, constant-angle and cumulative 3D borehole desurveying (including branching wedge holes), 4D depth-aware anisotropic spatial cross-attention neural networks (`GeoResAttnCapsNetPlus`, `GeoGradeResAttnNet`, `GeoHighGradeNet`), hierarchical Cover/Basement gating, MC-Dropout epistemic uncertainty quantification, 3D volumetric post-processing, resource grade–tonnage sectioning, closed CAD wireframe export (`.obj`/`.stl`/`.ply`), interactive Plotly WebGL viewers, blind-hole multi-baseline benchmarking, and exact/kernel SHAP interpretability.

### 11.2 Technical Contributions

1. **Domain-Constrained Spatial Deep Learning:** Bridges the gap between black-box neural networks and structural geology by pairing Random Fourier Features, multi-head spatial cross-attention, and dynamic capsule routing with explicit mathematical enforcement of Wellmann & Caumon's (2018) geological rules.
2. **Unified Multi-Scale Deposit Architecture:** Demonstrates code reuse across both a regional Proterozoic basin (`4,246` holes, `24` lithologies) and a structurally complex Archean orogenic gold deposit (`42` holes, continuous Au grade, `>= 2.0 ppm` high-grade shoots, alteration zoning, and vein systems).
3. **Evidence-Driven Validation and Transparency:** Couples automated 7-rule compliance reports with strict zero-leakage blind-hole holdouts, classical baseline benchmarks, monotonic uncertainty calibration curves, and exact Shapley feature attributions.

### 11.3 Achievement of Objectives

The system successfully achieves its core architectural, stratigraphic, lithological, visualization, CAD export, and auditing objectives—evidenced by `12/12` passing automated unit tests, `4.84 m` blind-hole unconformity MAE (`97.83%` within `±15 m`), superior blind-hole lithological Macro-F1 (`0.5267` Mt Sears; `74.95%–88.05%` Fimiston accuracy vs. `32%–41%` for classical baselines), and strictly monotonic MC-Dropout error calibration. Simultaneously, the platform's own rigorous validation suite exposes genuine scientific boundaries in continuous gold-grade extrapolation across ultra-sparse deep holes and identifies concrete engineering fixes (same-hole $k$-NN complement trees, fold-isolated preprocessing, and normalized probability smoothing) to guide the next release cycle.

### 11.4 Overall Conclusion

As an academic research platform, technical demonstration system, and maintainable open-source geoscientific software codebase, the repository represents a cohesive, well-structured, and transparently audited implementation of rule-guided 3D neural geological and orebody modeling. By grounding every engineering decision in physical subsurface constraints and reproducible quantitative benchmarks, it establishes a strong technical foundation for both further geoscience ML research and operational exploration targeting.

---

## References

[1] J. F. Wellmann and G. Caumon, "3-D Structural Geological Models: Concepts, Methods, and Uncertainties," *Advances in Geophysics*, vol. 59, pp. 1–121, 2018. doi: 10.1016/bs.agph.2018.09.001.

[2] X. He et al., "Geo-ResAttnCapsNet+: Attention-Enhanced Capsule Networks for 3D Geological Classification," *Measurement*, 2025. *(Referenced in `src/__init__.py`, `src/models/capsnet.py`, and `README.md`.)*

[3] S. Sabour, N. Frosst, and G. E. Hinton, "Dynamic Routing Between Capsules," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 3856–3866.

[4] A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 5998–6008.

[5] A. Rahimi and B. Recht, "Random Features for Large-Scale Kernel Machines," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 20, 2007, pp. 1177–1184.

[6] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal Loss for Dense Object Detection," in *Proc. IEEE International Conference on Computer Vision (ICCV)*, 2017, pp. 2980–2988.

[7] Y. Gal and Z. Ghahramani, "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning," in *Proc. International Conference on Machine Learning (ICML)*, 2016, pp. 1050–1059.

[8] W. E. Lorensen and H. E. Cline, "Marching Cubes: A High Resolution 3D Surface Construction Algorithm," *ACM SIGGRAPH Computer Graphics*, vol. 21, no. 4, pp. 163–169, Jul. 1987.

[9] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 4765–4774.

[10] A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *Advances in Neural Information Processing Systems*, vol. 32, 2019. Documentation: https://pytorch.org/docs/stable/

[11] C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020. Documentation: https://numpy.org/doc/

[12] P. Virtanen et al., "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020. Documentation: https://docs.scipy.org/doc/scipy/

[13] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011. Documentation: https://scikit-learn.org/stable/

[14] S. van der Walt et al., "scikit-image: image processing in Python," *PeerJ*, vol. 2, p. e453, 2014. Documentation: https://scikit-image.org/docs/stable/

[15] W. McKinney, "Data Structures for Statistical Computing in Python," in *Proc. 9th Python in Science Conference*, 2010, pp. 56–61. Documentation: https://pandas.pydata.org/docs/

[16] Plotly Technologies Inc., *Collaborative Data Science — Plotly Python Graphing Library*. Documentation: https://plotly.com/python/

[17] J. D. Hunter, "Matplotlib: A 2D Graphics Environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007. Documentation: https://matplotlib.org/stable/

[18] H. Krekel et al., *pytest: Helps you write better programs*. Documentation: https://docs.pytest.org/
