# Comprehensive Study Notes: 3-D Structural Geological Models (Wellmann & Caumon, 2018)

**Source Document:** `3d-modelling.pdf` — *3-D Structural Geological Models: Concepts, Methods, and Uncertainties*  
**Authors:** Florian Wellmann (RWTH Aachen University) & Guillaume Caumon (Université de Lorraine, GeoRessources)  
**Publication:** Preprint submitted to *Advances in Geophysics*, September 2018 (96 pages)  
**Purpose of These Notes:** Deep technical synthesis of the foundational theory in `3d-modelling.pdf`, explicitly mapped to our Paterson Province 3D geological modeling codebase (`Geo-ResAttnCapsNet+ v3`) to guide thesis defense and design the next generation of system upgrades.

---

## Executive Summary

Subsurface Earth modeling is inherently **underdetermined**: direct observations (outcrops, drillholes) sample a tiny fraction of 3D space, while geophysical measurements provide indirect, non-unique responses. Wellmann & Caumon (2018) formalize how structural geological models bridge raw data, geophysical inversion, and geological reasoning ("geologic realism"). Their central thesis rests on two pillars:

1. **Mathematical & Topological Consistency:** Geological boundaries (stratigraphic horizons, unconformities, faults, intrusions) cannot be interpolated independently like generic point clouds—they obey chronological and topological rules (Steno's superposition, cross-cutting, truncation) formalized via basis functions, indicator domains, and implicit scalar fields.
2. **Uncertainty Quantification (UQ) Is Mandatory, Not Optional:** Because every modeling step—from conceptual interpretation down to borehole positioning—introduces uncertainty, a single deterministic 3D model hides risk. Modern geomodeling treats a model as an ensemble $\theta = f(\mathbf{x}; \Phi, m, \alpha, \kappa, \beta, \Omega)$ and communicates spatial uncertainty using probability fields, variance, and Shannon cell entropy.

---

## 1. Introduction, Geologic Realism & Two Viewpoints (Section 1, pp. 4–19)

### 1.1 Geologic Realism & Model Complexity (Sec. 1.1)
- **Geologic Realism:** We cannot simulate billions of years of coupled thermo-hydro-mechanical Earth evolution to honor drillholes. Instead, structural geomodels abstract geological history into **3D discrete interfaces** (horizons, unconformities, faults, intrusions) representing sharp boundaries in rock properties.
- **Hierarchy of Scales:** Structural geomodels act as the **framework** (macro-scale boundaries) inside which finer-scale property models (e.g., geostatistical grade/porosity simulation) operate.
- **Three Tiers of Structural Complexity (Fig. 2):**
  1. **Tier A — Sub-horizontal / Conformal Layers:** Single-valued elevation $z = f(x, y)$ per unit; layers do not cross. Solvable by 2D maps, splines, or 2.5-D extrusion.
  2. **Tier B — Faults & Fault Networks:** Discontinuous offsets across slip surfaces; reverse/thrust faults create **interface doubling** (two $z$-values at the same $(x,y)$), breaking standard 2D map interpolation.
  3. **Tier C — Poly-Deformed & Complex Interactions:** Multiple sedimentary cycles with angular **unconformities**, overturned folds, intrusions, and domes. Demands full 3D explicit boundary representations or 3D implicit scalar fields.

### 1.2 Data-Driven vs. Geomodel-Driven Viewpoints (Sec. 1.2, Fig. 3)
| Dimension | Data-Driven Viewpoint (Geophysics / Pure ML) | Geomodel-Driven Viewpoint (Structural Geology) |
|---|---|---|
| **Primary Inputs** | Indirect physical measurements (gravity, magnetics, seismic, wireline) or raw point labels | Direct geological observations (outcrops, drillcore) + conceptual history |
| **Core Mechanism** | Processing, smoothness-regularized inversion, or unconstrained ML classification | Conceptual model $\rightarrow$ mathematical interpolator $\rightarrow$ geometric boundary model |
| **Strengths** | Quantitative, reproducible, honors physical data | Preserves sharp geological contacts, stratigraphy, and prior knowledge |
| **Weaknesses** | Ill-posed non-uniqueness; smooth fields smear sharp contacts and violate stratigraphy | Hermeneutic subjectivity (Frodeman, 1995); risk of over-interpreting sparse data |
| **Synthesis** | **Shared / Common Earth Model** & **Joint Inversion:** Use geological models as structural priors/parameterizations for inversion and ML, and update geomodels with quantitative data. |

### 1.3 Typical Input Data & Its Biases (Sec. 1.3, Fig. 4)
- **Surface Data & Maps:** Outcrop lithology, strikes/dips, remote sensing / LiDAR; high resolution at surface, zero penetration at depth.
- **Borehole Data:** Core logs and wireline logs offer high vertical resolution at 1D lines, **but suffer severe spatial sampling bias** (drilling clusters around mineral targets, leaving barren flanks unsampled) and cannot directly show geometry between holes.
- **Geophysical Surveys & Flow Data:** Reflection seismic (2D/3D) images structural interfaces directly; potential-field data (gravity/magnetics) provide regional 2D/3D coverage with depth ambiguity; flow/pressure data constrain connectivity.
- **Mathematical Abstraction of Inputs:** Almost all inputs reduce to:
  1. **Interface points** (exact contact locations),
  2. **Interval data** (presence/absence of unit inside a depth interval—typical of drillhole logs), and
  3. **Trend / Orientation data** (dip, azimuth, fold axis, thickness, fault throw).

---

## 2. Classification & Origin of Uncertainties (Section 2, pp. 20–27)

### 2.1 Where Uncertainty Enters Model Construction (Sec. 2.1, Fig. 5)
1. **Conceptual Model:** Lack of geological knowledge, personal experience, and cognitive biases (anchoring, availability bias — Tversky & Kahneman, 1974; Bond et al., 2007/2012).
2. **Mathematical Model Structure:** Number of horizons, number of faults, fault network topology, and chronological order.
3. **Model & Interpolation Parameters:** Variogram range/nugget, RBF kernel/smoothing weights, anisotropy ratios.
4. **Input Data & Measurements:** GPS collar error, downhole survey deviation, wireline/logging ambiguity, seismic time-to-depth velocity errors.

### 2.2 Taxonomies of Uncertainty (Sec. 2.1 & 5.1.3)
- **Geological Process Taxonomy (Mann, 1993; Wellmann et al., 2010b):**
  - **Type 1:** Observation error, bias, and measurement imprecision (position/depth of contacts).
  - **Type 2:** Natural spatial variability and interpolation/extrapolation error away from observations.
  - **Type 3:** Ignorance, incomplete structural knowledge, and conceptual simplification.
- **UQ Taxonomy (Kiureghian & Ditlevsen, 2009):**
  - **Epistemic (systematic):** Reducible in principle with more drillholes, geophysics, or better physics.
  - **Aleatory (stochastic):** Irreducible natural heterogeneity below model resolution.
- **Directional Data Rule (Sec. 2.2.2):** Planar orientations (dip/azimuth) live on a sphere and must be modeled with spherical distributions (**Fisher-Bingham / von Mises-Fisher**), never naive independent Gaussians.
- **Polanyi's Knowledge Hierarchy (Sec. 2.2.3):** *Explicit* (tables/databases) $\rightarrow$ *Implicit* (expert rules that can be formalized) $\rightarrow$ *Tacit* (expert intuition, addressed via structured elicitation).

---

## 3. Geological Modeling Methods (Section 3, pp. 28–46)

### 3.1 Unified Mathematical Formalism (Sec. 3.1.1, Eqs. 1–8)
All 3D geomodels can be written via basis functions $\phi_k(\mathbf{x})$:

- **Global Field (Eq. 1):** $m(\mathbf{x}) = \sum_{k=1}^{K} m_k \phi_k(\mathbf{x})$ — e.g., regular Cartesian voxels (`Fig. 6a`), which cause **stair-stepping** unless aligned or refined.
- **Domain Decomposition / "Cookie-Cutter" (Eqs. 2–3):** Subdivide space into $J$ regions $\{R_1, \dots, R_J\}$ with binary indicator functions $\mathbf{1}_j(\mathbf{x})$:
  $$m(\mathbf{x}) = \sum_{j=1}^{J} \mathbf{1}_j(\mathbf{x}) \left[\sum_{k=1}^{K} m_k \phi_k(\mathbf{x})\right]$$
- **Hard vs. Soft Truncation at Unconformities (Fig. 7, Eqs. 4–6):**
  - *Hard truncation:* Remesh horizon $H$ so it terminates on erosion surface $E$.
  - *Soft truncation:* Multiply horizon representation by the half-space indicator $\mathbf{1}_{E^-}(\mathbf{x})$ below unconformity $E$. *(Note: Our Stage 1 Cover/Basement domain gate is a probabilistic soft-truncation operator.)*
- **Stratigraphic Coordinates / "Russian Dolls" (Eqs. 7–8, Fig. 6d):** Replace Euclidean $\mathbf{x}$ with intermediate depositional coordinates $\mathbf{u}(\mathbf{x}) = [u(\mathbf{x}), v(\mathbf{x}), t(\mathbf{x})]$ where $t(\mathbf{x})$ represents relative geological time, aligning anisotropy along folded bedding.

### 3.2 Stratigraphy, Tectonics & Modeling Workflows (Sec. 3.1.2–3.1.4)
- **Stratigraphic Column (Fig. 8):** Captures vertical stacking and boundary types: *proportional/conformable*, *eroded* (unconformable top), *baselap* (unconformable base), or *eroded + baselap*.
- **Tectonic & Epigenic Structures (Sec. 3.1.3):**
  - *Intrusions* cross-cut and truncate older host rock.
  - *Folds* exhibit higher curvature along the shortening axis and should be roughly developable.
  - *Faults* are zero-thickness slip surfaces with tip lines, branch lines (X, $\lambda$, Y contacts), and discontinuous displacement across blocks.
  - *Epigenic overprinting* (alteration, mineralization, weathering/calcrete/silcrete) overprints host structures and is often modeled using distance-to-surface or distance-to-fracture latent fields.
- **Modeling Order (Sec. 3.1.4):** Conceptually build oldest-to-youngest (*"an older event cannot modify a younger one"*), though commercial packages (SKUA-Gocad, Petrel, Geomodeller) often model major **discontinuities (faults, unconformities, intrusions) first** and strata second within each bounded block.

### 3.3 Numerical Representations & Interpolation (Sec. 3.2, Fig. 9)
1. **2.5-D / Map & Pillar Methods (Sec. 3.2.1):**
   - Interpolate $z(x,y) = \sum c_i \chi_i(x,y) + \sum d_l p_l(x,y)$ via **RBF**, **Universal Kriging** (variogram covariance), **IDW**, or **Natural Neighbors** (Voronoi).
   - *Pillar models* interpolate along fault-tangent vectors, but fail for intersecting faults of varied dips, overturned folds, or intrusions.
2. **Full 3-D Explicit Methods (Sec. 3.2.2):**
   - Triangulated Irregular Networks (TINs) smoothed via **Discrete Smooth Interpolation (DSI)**, or parametric **NURBS / T-Splines**.
   - *Major drawback:* Independently interpolated surfaces cross or leave watertight gaps, requiring tedious manual CAD trimming/stitching.
3. **Full 3-D Implicit Methods (Sec. 3.2.3):**
   - Represent geological boundaries as **iso-surfaces (level sets)** $s(\mathbf{x}) = c$ of a 3D scalar field (signed distance or relative geological time $t(\mathbf{x})$).
   - **Meshless solvers:** 3D RBF (Carr et al., 2001) and **Dual Co-Kriging** (Lajaunie et al., 1997; Calcagno et al., 2008; De la Varga et al., 2018) with dense $(I+L)^2$ systems.
   - **Mesh-based solvers:** 3D tetrahedral meshes minimizing roughness energy + data constraints (Moyen et al., 2004; Caumon et al., 2013a).
   - **Critical Implicit Modeling Rules:**
     - Setting $s(\mathbf{x}_i) = 0$ alone yields the trivial solution $s \equiv 0$; **gradient/orientation data** or off-surface +/- inequality constraints are mandatory.
     - Isotropic kernels $\chi(\|\mathbf{x} - \mathbf{x}_i\|)$ produce unrealistic **"blobby" geometries** away from data; **locally variable anisotropy** (Martin & Boisvert, 2017) is needed in folded terranes.
     - Unconformities split the domain into separate conformable scalar fields combined by Boolean truncation; faults are handled via conformal meshes or discontinuous drift terms.

### 3.4 Validating & Updating Geomodels (Sec. 3.2.4)
Validation checks include: (1) interface point residuals, (2) held-out well **cross-validation** (when data density supports it), (3) layer thickness maps & volumetric checks, (4) geometric restoration / unfoldability, and (5) forward prediction against independent observations (geophysics, hydrogeology).

---

## 4. Methods for Uncertainty Analysis (Section 4, pp. 47–67)

Writing the full model concisely (Eq. 15):
$$\theta = f(\mathbf{x}; \Phi, m, \alpha, \kappa, \beta, \Omega)$$
Uncertainty analysis replaces a single deterministic model (Fig. 10a) with an ensemble of plausible realizations (Fig. 10b), evaluates them on a discretized grid (Fig. 10c), and filters/reduces uncertainty using geological likelihoods (Fig. 10d) or geophysical data (Fig. 10e).

### 4.1 Five Mechanisms of Uncertainty Propagation (Sec. 4.1, Figs. 11–12)
1. **Sampling Input Data $\kappa$ (Sec. 4.1.1):** Perturb contact depths along wells (wireline/logging ambiguity) and sample orientations via spherical Fisher-Bingham distributions; requires spatial correlation to avoid unrealistic layer-thickness jitter.
2. **Surface-Based Perturbation (Sec. 4.1.2):** Sequential Gaussian Simulation (SGS) or probability-field ($p$-field) perturbation along surface normals (Bayesian Kriging — Abrahamsen, 1993).
3. **Space Warping (Sec. 4.1.3):** Deform all model surfaces simultaneously via divergence-free 3D elastic displacement fields; limited to mild perturbations.
4. **Implicit Scalar Field Perturbation (Sec. 4.1.4):** Add spatially correlated zero-at-data random noise $\epsilon(\mathbf{x})$ to $s(\mathbf{x})$ (scaled by $1/\|\nabla s(\mathbf{x})\|$). *Warning:* Can accidentally create **closed iso-surfaces ("bubbles")** that violate stratigraphic continuity unless constrained!
5. **Topological & Conceptual Uncertainty (Sec. 4.1.5):** Marked point processes and graph sampling for uncertain fault networks, fault-observation associations, and alternative stratigraphic columns.

### 4.2 Quantifying & Communicating Spatial Uncertainty (Sec. 4.2, Eqs. 16–20, Figs. 13–14)
Given an ensemble of $n$ model realizations with indicator $\mathbf{1}_C(\mathbf{x}, i)$ for unit $C$:
- **Class Probability Field (Eq. 17):** $P_C(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n \mathbf{1}_C(\mathbf{x}, i)$
- **Class Variance:** $\sigma_C^2(\mathbf{x}) = P_C(\mathbf{x})(1 - P_C(\mathbf{x}))$
- **Shannon Cell Entropy (Eq. 18, Wellmann & Regenauer-Lieb, 2012):**
  $$H(\mathbf{x}) = -\sum_{C} P_C(\mathbf{x}) \log_2 P_C(\mathbf{x}), \qquad H_{\max} = \log_2 k$$
- **Stratigraphic Variability (Eq. 20, Lindsay et al., 2012):** $V(\mathbf{x}) = 1 - P_{\hat{C}}(\mathbf{x})$ where $\hat{C}$ is the modal class, paired with stratigraphic possibility $L(\mathbf{x})$.
- **Visualization Best Practices (Sec. 4.2.3):** Combine extrinsic cues (infill targets, contours) with intrinsic cues (transparency, interactive layer peeling, ghost halos) tailored to decision-makers.

### 4.3 Uncertainty Reduction & Joint Geophysical Inversion (Sec. 4.3)
- **Model Comparison & Geological Likelihoods (Sec. 4.3.1):** Compare realizations via topological adjacency graphs (Thiele et al., 2016), geodiversity metrics (curvature, thickness, neighborhood juxtaposition — Lindsay et al., 2013a), Jaccard similarity, normalized city-block distance (Schweizer et al., 2017), and Bayesian geological likelihoods (de la Varga & Wellmann, 2016).
- **Joint Inversion (Sec. 4.3.2):** Use probabilistic geomodel outputs $P_C(\mathbf{x})$ + petrophysical rock-physics models (density, susceptibility, velocity) as priors in gravity, magnetic, and seismic inversions (Giraud et al., 2017; Wellmann et al., 2017).

---

## 5. Gap Analysis: `3d-modelling.pdf` vs. Current System (`Geo-ResAttnCapsNet+ v3`)

| Concept from Wellmann & Caumon (2018) | Current Implementation (`src/`) | Gap / Opportunity for Improvement |
|---|---|---|
| **Domain Decomposition & Soft Truncation** (Eqs. 3 & 6, Fig. 7) | **Implemented:** Stage 1 Cover/Basement model + Stage 2 hierarchical gate (`gating.py`) | Add multi-tier hierarchy (e.g., Cainozoic / Permian / Proterozoic / Rudall basement) & explicit unconformity truncation in implicit space |
| **Stratigraphic Coordinates $t(\mathbf{x})$** (Eqs. 7–8, Fig. 6d) | **Partial:** `Depth_Below_Surf` captures shallow cover flattening, not basement dip/folds | Learn a continuous relative geological time / signed-distance field $s(\mathbf{x})$ + use `Dip`/`Azimuth` structural trends |
| **Anisotropic Spatial Support** (Sec. 3.2.3, Martin & Boisvert 2017) | **Fixed Global Constant:** `ANISO_Z_SCALE = 8.0` everywhere | Assumes flat horizontal layers everywhere—distorts steeply dipping or folded Proterozoic basement (`Schist`, `Gneiss`, `BIF`) |
| **Explicit + Implicit Surface Consistency** (Sec. 3.2.3) | **Voxel Probabilities + Independent Marching Cubes:** `marching_cubes` per class at `level=0.40` | Independent iso-surfaces can leave small transition gaps or omit ultra-thin units; better to extract watertight boundaries from a shared scalar/logit partition |
| **Hard-Data Conditioning** (Sec. 3.2.2 & 3.2.4) | **Post-Upsample Voxel Lock:** `condition_boreholes` overwrites single voxels after smoothing | Causes single-voxel "pinholes" in slices and still hits ~95.9%–97.1% honor rate when 2 composites share 1 voxel |
| **Uncertainty Propagation** (Sec. 4.1 & 4.2, Eq. 15) | **MC-Dropout Only** (`dropout=0.15`) + Shannon Entropy | Captures weight uncertainty only—misses input data uncertainty $\kappa$ (interval contact error) and conceptual/model ensemble spread |
| **Model Validation & Likelihood Checks** (Sec. 3.2.4 & 4.3.1) | **Strong CV + 7-Rule Audit:** `GroupKFold` by `Hole_ID`, `exclude_same_hole=True` | Missing **stratigraphic-adjacency violation audit**, **layer-thickness plausibility maps**, and **multi-baseline comparison table** (IDW, RF, GBDT, Ungated CapsNet) |
| **Multi-Source Data Integration** (Sec. 1.3 & 4.3.2) | **Coordinates + Class Labels Only** | Rich columns already in your Excel (`LITH_DESC`, `DH_DESC`, `ASSOCIATION`, `WT_DEPTH`) and public GSWA gravity/magnetics are unused |

---

## 6. Roadmap: How to Make the Current System Much Better

Here is a prioritized upgrade plan grounded directly in Wellmann & Caumon (2018) and your Paterson dataset for discussion:

### Priority 1 — Scientific Rigor & Accuracy Upgrades (High Impact, Uses Existing Data)
1. **Baseline Benchmark Suite on Identical `GroupKFold` Splits:**
   - Currently we report `Geo-ResAttnCapsNet+ v3` alone (`72.60%` acc / `0.5072` Macro-F1 on grouped Mt Sears).
   - Add automated benchmarking against **3D IDW**, **Random Forest**, **HistGradientBoosting**, and **Ungated Geo-ResAttnCapsNet+** on the exact same `GroupKFold` splits so your thesis proves quantitatively *how much* each component (4D depth, cross-attention, capsule routing, hierarchical gating) contributes.
2. **Locally Adaptive Structural Anisotropy (Sec. 3.2.3):**
   - Replace fixed `ANISO_Z_SCALE = 8.0` with **domain-dependent anisotropy**: strong horizontal layering (`aniso_z = 8.0–12.0`) in flat Cainozoic/Permian cover, and gentler or strike/dip-aligned anisotropy (`aniso_z = 2.0–4.0`, or learned local gradient tensor) in deformed Rudall/Throssell basement.
3. **Exact Residual Conditioning Before Upsampling (Fixes Pinholes):**
   - Instead of overwriting single voxels in `hi_vol` at the very end, apply **RBF / Gaussian-kernel residual conditioning on the probability logits** around actual borehole composites (`0` residual at borehole, decaying smoothly over ~1–2 voxels). This gives near-100% borehole honor with smooth geological halos instead of blocky pinholes.
4. **Stratigraphic Adjacency & Geological Likelihood Audit (Sec. 4.3.1):**
   - Compute a 3D **vertical transition matrix** across every `(x, y)` column to flag impossible inversions (e.g., `Quaternary` underneath `Rudall Complex`) and compute **unit thickness maps** and **Stratigraphic Variability $V(\mathbf{x})$** alongside Shannon entropy.

### Priority 2 — Richer Feature & Uncertainty Upgrades
5. **Leverage `LITH_DESC` / `WT_DEPTH` & Multi-Seed + Input-Perturbation UQ (Sec. 4.1.1):**
   - Combine MC-Dropout with **deep ensemble (3–5 seeds)** and **Monte Carlo contact-depth perturbation** ($\pm 1\text{–}2\text{ m}$ Gaussian noise on `From`/`To` boundaries) for calibrated epistemic + Type 1 uncertainty.
   - Use `WT_DEPTH` (water table depth) and `LITH_DESC` weathering tags (e.g., `"saprolite"`, `"laterite"`, `"calcrete"`) to model weathering/regolith overprinting (epigenic processes in Sec. 3.1.3).
6. **Watertight Multi-Label Implicit Surface Extraction:**
   - Extract Marching Cubes meshes from **softmax margin / signed log-odds** ($s_c(\mathbf{x}) = p_c(\mathbf{x}) - \max_{k \neq c} p_k(\mathbf{x})$ at `level = 0.0`) rather than raw probability `0.40`, guaranteeing **zero gaps and zero overlaps** between adjacent rock domains.

### Priority 3 — Phase 2 Multi-Physics & Regional Scaling
7. **Regional Prospect-Cluster Modeling + GPU Execution:**
   - Instead of one coarse grid over `211 × 283 km`, automatically cluster the `4,246` holes into high-density prospect blocks (Mt Sears, Rudall, Telfer/Lamil, Throssell, Nifty) or use adaptive multi-resolution grids.
8. **Joint Geophysical Integration (Sec. 4.3.2):**
   - Pair voxel probability volumes `smooth_prob` with density / magnetic susceptibility priors from GSWA regional aeromagnetic & gravity grids to resolve undrilled basement faults and deep intrusive bodies.
