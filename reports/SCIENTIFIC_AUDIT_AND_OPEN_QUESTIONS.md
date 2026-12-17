# Scientific Audit and Open Research Questions: `ore-body-mdoelling`

Standalone evidence-based audit of the codebase in `e:\vikram-sodhi-project\ore-body-mdoelling`, distinguishing **Confirmed** findings (directly verified in source code or read-only checks on Fimiston `MasterSheet` / `outputs_fimiston/voxel_model_3d_v3.npz`) from **Suspected / Needs Experiment** items. No source code was edited and no training was run during this audit.

---

## 1. Confirmed & Suspected Code / Scientific Findings

### Audit Item 1 — Same-Hole $k$-NN Silent Fallback Leakage
- **Issue**: `exclude_same_hole=True` silently falls back to same-hole neighbors whenever none of the first $4k = 128$ nearest neighbors belong to a different drillhole.
- **Evidence**: [src/data/features.py#L95,L114-L116](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py#L95); [src/models/grade_net.py#L71,L90-L92](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py#L71). Verified via read-only execution on Fimiston's `3,852` composites: fallback triggers **`1,683` times (`43.7%`) at `aniso_z=2.0`** (`under_32=431`) and **`841` times (`21.8%`) at `aniso_z=6.0`** (`under_32=541`).
- **Severity**: **Critical**
- **Status**: **Confirmed**
- **Explanation**: `cKDTree.query` retrieves only `k_fetch = min(M, k*4) = 128` closest points. Along closely spaced `2.0 m` composites in isolated deep diamond holes (`GGGD053`, `GGGD053B`), all 128 Euclidean/anisotropic neighbors sit along the query hole itself ($\pm 128\text{ m}$ up/down the hole), making `len(vi) == 0` and executing `sel_idxs[i] = idxs_all[i][:k]`.
- **Impact**: During training, the model sees the target's immediate own-hole neighbors (`1 m–2 m` away) with huge IDW weights, learning trivial self-copying along drillholes while degrading dramatically when evaluating genuinely blind held-out holes (contributing directly to negative CV $R^2=-0.055$ on `GeoGradeResAttnNet`).
- **Verification**: Compare neighbor hole IDs vs query hole IDs after `build_knn_context(..., exclude_same_hole=True)`, and re-run CV with a strict per-hole complement tree (`ref_holes != query_holes[i]`).
- **Recommendation**: For every unique hole $h$, build or filter candidates against `ref_holes != h` so `k_fetch` can never exhaust on same-hole points before finding cross-hole neighbors.

---

### Audit Item 2 — Pre-CV Preprocessing & Global Normalization Leakage
- **Issue**: Topography interpolation, label consolidation, Cover/Basement masks, and 4-D coordinate scaling are computed on 100% of boreholes prior to cross-validation.
- **Evidence**: [scripts/run_fimiston_pipeline.py#L292-L317](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L292-L317) (`TopographySurface`, `encode_labels`, `build_domain_masks`, `CoordinateEncoder` called in Stage 0 before `run_cross_validation` at `L334` and `run_grade_cross_validation` at `L352`); identical pattern in [main.py#L246-L298](file:///e:/vikram-sodhi-project/ore-body-mdoelling/main.py#L246-L298).
- **Severity**: **High**
- **Status**: **Confirmed**
- **Explanation**: Validation holes influence TPS `Topo_RL`, `coord_mean`, `horiz_std`, `depth_scale`, `'Other'` membership, and `cover_mask`/`basement_mask`. Contrast [scripts/run_validation_crosscheck.py#L105-L125](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_validation_crosscheck.py#L105-L125), which isolates all four steps strictly inside the 80% training split.
- **Impact**: Optimistically biases CV metrics (especially Cover/Basement `Depth_Below_Surf` boundary precision and `Topo_RL` accuracy at shallow `IAC` collars).
- **Verification**: Wrap Stage 0's `TopographySurface`, `build_domain_masks`, and `CoordinateEncoder` inside the CV fold loop and measure delta vs current `v3_hierarchical_cv_results.csv`.
- **Recommendation**: Fit all spatial encoders, topography interpolators, and domain masks strictly inside each fold's `tr_idx`.

---

### Audit Item 3 — Stage 1 Anisotropy Mismatch Between CV (`2.0`) and Final Training/Inference (`6.0`)
- **Issue**: Stage 1 Cover/Basement cross-validation runs at `aniso_z_scale = 2.0`, while final Stage 1 training and 3-D volume inference run at `aniso_z_scale_strat = 6.0`.
- **Evidence**: [scripts/run_fimiston_pipeline.py#L333,L421,L499](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L333) vs [src/training/cross_validation.py#L49,L72](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/cross_validation.py#L49) and [configs/fimiston_config.yaml#L19-L20](file:///e:/vikram-sodhi-project/ore-body-mdoelling/configs/fimiston_config.yaml#L19-L20).
- **Severity**: **High**
- **Status**: **Confirmed**
- **Explanation**: `run_fimiston_pipeline.py:333` overrides `cv_cfg` with `aniso_z_scale = 2.0` before calling `run_cross_validation`, which uses that single scalar for both Stage 1 (`L72`) and Stage 2 (`L90`). Final `strat_model` (`L421`) and Stage 3 (`L499`), however, pass `aniso_z_strat = 6.0`.
- **Impact**: Reported `96.89%` Stratigraphy CV accuracy and `v3_hierarchical_cv_results.csv` do not test the actual `aniso_z = 6.0` feature geometry used for `unconf_z` and hierarchical gating in Stage 3.
- **Verification**: Add `aniso_z_scale_strat` support in `run_cross_validation` and compare Stage 1 CV accuracy & downstream Fold 4/5 lithology accuracy.
- **Recommendation**: Pass distinct `aniso_z_strat` (`6.0`) and `aniso_z` (`2.0`) into `run_cross_validation`.

---

### Audit Item 4 — Post-Hoc Blended Stage 3 Grade Unvalidated in CV & Core vs. $2\times$ Grade-Tonnage Divergence
- **Issue**: Stage 1B CV evaluates only raw `GeoGradeResAttnNet` (which achieves negative $R^2=-0.055$, `AUC=0.505`, `pred_mean=0.0466` vs `0.2146 ppm`), whereas Stage 3 deploys an un-cross-validated heuristic blend (`0.45 * neural_exp + 0.55 * idw_lin`) + Gaussian smoothing + exact borehole snap; meanwhile, resource metrics differ across core (`11,123 koz @ >=0.5 g/t`) vs $2\times$ upsampled mesh reports (`8,757 koz`).
- **Evidence**: [outputs_fimiston/au_grade_cv_metrics.csv](file:///e:/vikram-sodhi-project/ore-body-mdoelling/outputs_fimiston/au_grade_cv_metrics.csv); [scripts/run_fimiston_pipeline.py#L547-L579,L617](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L547-L579); [outputs_fimiston/sections_tonnage/grade_tonnage_curve.csv](file:///e:/vikram-sodhi-project/ore-body-mdoelling/outputs_fimiston/sections_tonnage/grade_tonnage_curve.csv) vs [outputs_fimiston/orebody_geometry/orebody_geometry_metrics.csv](file:///e:/vikram-sodhi-project/ore-body-mdoelling/outputs_fimiston/orebody_geometry/orebody_geometry_metrics.csv).
- **Severity**: **High**
- **Status**: **Confirmed**
- **Explanation**: Raw $\log_{10}$ mean predictions suffer severe downward geometric-mean bias when back-transformed via $10^{\hat{\ell}} - 0.005$ (`0.0466` vs `0.2146 ppm`). To recover global grade calibration, Stage 3 replaces raw neural predictions with `0.45 * [(1-p)*au + p*max(au, ore_mean*p)] + 0.55 * idw_lin`, which is never cross-validated against pure IDW or Kriging on blind holes. Additionally, `hi_au_vol` applies trilinear `zoom(order=1)` smoothing to `masked_au_vol`, attenuating high-grade voxels (`>=0.5 g/t`: `473.1 Mt @ 0.731 g/t` on core vs `395.2 Mt @ 0.689 g/t` on `hi_au`).
- **Impact**: Scientific validity of the final grade-tonnage curve rests primarily on unbenchmarked post-hoc IDW/heuristic blending rather than a validated neural estimator, and downstream users comparing section CSVs to mesh CSVs see a `21.3%` drop in contained `>=0.5 g/t` ounces.
- **Verification**: Run a strict 80/20 blind-hole benchmark on Fimiston deep holes comparing: (a) raw `GeoGradeResAttnNet`, (b) Stage 3 `0.45/0.55` blend, (c) pure linear IDW, and (d) 3-D Ordinary Kriging.
- **Recommendation**: Benchmark the actual blended estimator in CV/blind-hole holdout and standardize tonnage reporting solely on core regularized voxels (preserving metal conservation under upsampling).

---

### Audit Item 5 — Conditioning Order Creates 11 `NaN` Uncertainty Voxels Inside `valid_mask_3d`
- **Issue**: `valid_mask_3d` gains 11 borehole-conditioned voxels *after* `entropy_vol`, `au_std_vol`, and `ore_prob_vol` have already been NaN-masked, creating array mask misalignment and double-counted compliance statistics.
- **Evidence**: [scripts/run_fimiston_pipeline.py#L581-L592,L712-L730](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L581-L592); verified in NPZ via `task-556`: `valid_mask_3d True: 98296`, `masked_vol >= 0: 98296`, `au_grade_vol finite: 98296`, **`au_std_vol / ore_prob_vol / entropy_vol finite: 98285`**; and `v3_7rule_compliance_report.csv` sums `5,120 + 265,235 + 98,296 = 368,651` (`+11` over `368,640`).
- **Severity**: **Medium**
- **Status**: **Confirmed**
- **Explanation**: Borehole composites near shallow collars (`IAC*`) rounded to nearest grid centers fall into 11 voxels originally outside `below_topo`. `L591` sets `valid_mask_3d = valid_mask_3d | (masked_vol >= 0)`, fixing `masked_au_vol`, while leaving `au_std_vol`, `ore_prob_vol`, and `entropy_vol` untouched as `NaN`.
- **Impact**: Code inspecting `(valid_mask_3d)` on uncertainty or ore probability can hit unexpected `NaN`s without `nanmean`/`nan_to_num`; air-mask compliance counts overlap with conditioned voxels.
- **Verification**: Reproduced directly by counting finite elements in `outputs_fimiston/voxel_model_3d_v3.npz`.
- **Recommendation**: Recompute/fill `au_std_vol=0.0`, `entropy_vol=0.0`, and `ore_prob_vol=(masked_au_vol >= ore_cutoff)` for newly conditioned voxels, and compute `air_masked` strictly disjoint from `valid_mask_3d`.

---

### Audit Item 6 — Minority-Class Collapse in Non-Stratified `GroupKFold` CV (`F1 = 0.00`)
- **Issue**: Non-stratified `GroupKFold` fails to balance 1–5-hole minor rock units across folds, leading to `0.00` F1 in OOF CV for three of the Deposit's 7 classes (`Felsic / Volcano-sedimentary`, `Sediments`, `Shear / Vein Zone`).
- **Evidence**: [src/data/features.py#L172](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/features.py#L172); [outputs_fimiston/classification_report_v3.txt](file:///e:/vikram-sodhi-project/ore-body-mdoelling/outputs_fimiston/classification_report_v3.txt); [outputs_fimiston/v3_hierarchical_cv_results.csv](file:///e:/vikram-sodhi-project/ore-body-mdoelling/outputs_fimiston/v3_hierarchical_cv_results.csv) (Fold 4 accuracy collapses to `37.93%`, Kappa `0.2486`).
- **Severity**: **High**
- **Status**: **Confirmed**
- **Explanation**: Fimiston's `Felsic` (`2` holes), `Porphyry` (`3` holes), `Sediments` (`4` holes), and `Shear / Vein Zone` (`5` holes) are spatially localized in a tiny subset of the 5 deep holes (`BAGD001`, `CSGD016`, `CSGD017`, `GGGD053`, `GGGD053B`), while `37` holes are tiny `IAC` regolith/saprolite holes. Unstratified `GroupKFold` puts entire deep formations in one fold without training examples, and gentle $1/\sqrt{N_c}$ weights (`trainer.py:58`) cannot overcome absent/rare classes.
- **Impact**: While borehole conditioning puts `Shear / Vein Zone` back along intersected paths (`364` core voxels), the unconditioned neural generalization to `Shear / Vein Zone` and `Porphyry` between holes is not predictive in cross-validation (`F1 = 0.00` and `0.07`).
- **Verification**: Print per-fold training/validation class counts and test `StratifiedGroupKFold` + class-oversampling / stronger class exponent $1/N_c^\alpha$.
- **Recommendation**: Switch to `StratifiedGroupKFold` where supported and separate deep diamond hole evaluation from shallow `IAC` collar clustering.

---

### Audit Item 7 — Single-Fold Model Selection Followed by Unvalidated 100%-Data Fine-Tuning
- **Issue**: Stage 2 final production weights stop early using only `fold_splits[0]` and then undergo `epochs_finetune = 8` updates on 100% of boreholes with no validation stopping check.
- **Evidence**: [scripts/run_fimiston_pipeline.py#L415-L465](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L415-L465); [main.py#L357-L394](file:///e:/vikram-sodhi-project/ore-body-mdoelling/main.py#L357-L394); [src/training/trainer.py#L183-L219](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/trainer.py#L183-L219).
- **Severity**: **Medium**
- **Status**: **Confirmed**
- **Explanation**: Stage 2 discards models trained in CV Folds 2–5, trains one fresh model validated on Fold 0, then runs 8 full-data passes at `lr = 3e-4` without tracking generalization or checking whether same-hole fallback dominates updates.
- **Impact**: Final model quality depends on arbitrary Fold 0 difficulty (`Lith_Acc` varies `37.9%–87.2%` across folds) and risks memorizing same-hole contexts during unconstrained fine-tuning.
- **Verification**: Ensemble the 5 CV fold models (with MC-Dropout) on a held-out blind split and compare calibration/accuracy against the single fine-tuned checkpoint.
- **Recommendation**: Save all $K$ CV fold models and use **deep ensemble + MC-Dropout averaging** in Stage 3 instead of single-split + unvalidated fine-tuning.

---

### Audit Item 8 — Desurveying Treatment of Non-Zero `From[0]` Without Parent Trajectory
- **Issue**: Deep holes `CSGD016` (`From[0]=71.9 m`), `CSGD017` (`116.7 m`), and `GGGD053` (`69.0 m`) are displaced from `(AMG_E, AMG_N, Local_RL)` by `f0 * u0` before integrating `[From[0], To[0]]`.
- **Evidence**: [src/data/fimiston_loader.py#L156-L173](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py#L156-L173) + raw `MasterSheet` inspection (`task-657`).
- **Severity**: **Medium**
- **Status**: **Needs Experiment / Domain Verification**
- **Explanation**: When `parent_traj is None` and `f0 > 0`, `_integrate_hole_trajectory` projects `(e0, n0, rl0) + f0 * u0` assuming `(AMG_E, AMG_N, Local_RL)` is the surface collar (`MD = 0`) and `[0, f0]` is unlogged casing along constant `u0`. If `AMG_E/N/Local_RL` in Excel were exported as collar (consistent with `RL = -58.97, -56.97` matching nearby surface `IAC` `-51.9` to `-64.99 m`!), this is consistent; however, curvature over `[0, f0]` is unrecorded (`tangent` using `From[0]`). Also assumes Euclidean straight steps (`Euler/Tangential`) rather than **Minimum Curvature**.
- **Impact**: Any systematic shift (`~69–117 m`) in starting coordinates would misalign `CSGD016/017/GGGD053` against `IAC` collars and target lodes.
- **Verification**: Cross-check `CSGD016/017/GGGD053` collar coordinates against original mine collar table and test difference between Euler tangential integration vs Minimum Curvature spherical arc integration across all `3,651` rows.
- **Recommendation**: Confirm survey kickoff metadata in `MasterSheet` and optionally upgrade `_integrate_hole_trajectory` to standard Minimum Curvature if survey angles step >`3°/30 m`.

---

### Audit Item 9 — Brittle Daughter-Hole `"B"` Heuristic & Duplicate TPS Collar Points
- **Issue**: Wedge/daughter hole detection hardcodes string suffix `"B"`, and `build_collar_table` feeds duplicate `(Easting, Northing, RL)` coordinates (`GGGD053` & `GGGD053B`) into `TopographySurface`.
- **Evidence**: [src/data/fimiston_loader.py#L255,L264](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py#L255); [src/data/loader.py#L196-L233](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py#L196-L233).
- **Severity**: **Low**
- **Status**: **Confirmed**
- **Explanation**: Any future second wedge (`GGGD053C`, `...W1`) fails the `h.endswith("B") and h[:-1] in grouped` predicate and would silently jump from surface instead of the parent hole. Additionally, `RBFInterpolator` receives two identical XY collar points (`GGGD053`, `GGGD053B`), relying on `smoothing=1.0` to remain nonsingular.
- **Impact**: Latent bug on dataset expansion; negligible impact today because `smoothing=1.0 > 0` regularizes the TPS kernel matrix.
- **Verification**: Test adding a hypothetical `GGGD053C` row in a unit test and inspect `collars_df` duplicates.
- **Recommendation**: Add explicit `Parent_Hole_ID` resolution and deduplicate `(Easting, Northing)` collars before `RBFInterpolator`.

---

### Audit Item 10 — Non-Normalized Boundary Smoothing in `smooth_prob` & Unsynced `clean_vol` vs. `hi_vol`
- **Issue**: Unlike `smooth_au_vol` (which uses normalized convolution over `valid_mask_3d`), `smooth_and_clean` applies `gaussian_filter` over unmasked `prob_vol` filled with uniform `1/7` prior outside the support corridor, and later reassigns `<8`-voxel islands in `clean_vol` without updating `smooth_prob` prior to $2\times$ upsampling (`hi_vol`).
- **Evidence**: [src/postprocessing/volume.py#L178-L196](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/postprocessing/volume.py#L178-L196); [scripts/run_fimiston_pipeline.py#L524,L542,L610-L616](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L524).
- **Severity**: **Medium**
- **Status**: **Confirmed**
- **Explanation**: Two subtle effects occur: (1) Edge voxels along the 3-D support envelope bleed toward uniform `1/7` probabilities; (2) `clean_vol` patches `1,353` isolated outlier voxels (`1,409 -> 56`), yet `hi_prob` / `hi_vol` upsamples from `smooth_prob`, *before* island removal, re-introducing boundary/island differences relative to `masked_vol` (`zoom(order=3)` also produces spline overshoot outside `[0,1]`).
- **Impact**: Discrepancies between core `masked_vol` statistics (`sections_tonnage`) and upsampled `hi_vol` solids (`orebody_geometry`).
- **Verification**: Compare `np.isin` / class volumes between `masked_vol` and downsampled `hi_vol`, and check `hi_prob.min() < 0` / `hi_prob.max() > 1`.
- **Recommendation**: Mask `prob_vol` using NaN-aware normalized Gaussian smoothing (`valid_mask_3d`) and clamp/re-normalize `hi_prob` after `zoom`.

---

### Audit Item 11 — Equal Training Weight for Variable-Length Composited Intervals
- **Issue**: Compositing splits long intervals ($>2\text{ m}$) but never merges short intervals ($<2\text{ m}$), leaving `0.1–0.5 m` high-grade vein intercepts with identical 1-sample gradient weight as full `2.0 m` intervals.
- **Evidence**: [src/data/fimiston_loader.py#L201-L203](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/fimiston_loader.py#L201-L203); [src/models/grade_net.py#L136-L152,L292](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py#L136-L152).
- **Severity**: **Medium**
- **Status**: **Confirmed**
- **Explanation**: Compare `compute_drillhole_lithology_gold_table` (`export_3d_orebody_geometry.py:211`), which weights raw intervals by `Interval_Length_m`, against neural datasets (`GeoDataset`, `GradeDataset`), which treat every composite midpoint uniformly regardless of actual sub-interval length.
- **Impact**: Short narrow quartz-vein/pyrite assays skew neural and IDW training relative to true downhole support length (`support effect`).
- **Verification**: Inspect distribution of `seg_len / n_steps` across all `3,852` Fimiston composites.
- **Recommendation**: Either implement true fixed-length downhole assay compositing (merging across lithology boundaries inside 2.0 m bins) or pass `sample_len / step_m` weights into `train_model` / `train_grade_model`.

---

### Audit Item 12 — Independent Discrepancy Between Neural Grade (`Stage 2B`) and Lithology (`Stage 2A`)
- **Issue**: During 3-D voxel inference, `GeoGradeResAttnNet` receives the *true* logged lithologies of the 32 nearest borehole samples (`ref_y_lith`) rather than Stage 2A's predicted host lithology (`clean_vol` / `smooth_prob`) at the target voxel.
- **Evidence**: [scripts/run_fimiston_pipeline.py#L501-L503](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py#L501-L503) (`build_grade_knn_context` takes `y_all` of composites, never `clean_vol` or `prob_vol`); [src/models/grade_net.py#L104](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/grade_net.py#L104).
- **Severity**: **Medium**
- **Status**: **Confirmed (Architectural Design Trade-off)**
- **Explanation**: Grade prediction at a voxel cannot directly enforce structural shifts across predicted `Dolerite`–`Basalt` or `Regolith`–`Basement` boundaries unless reflected in its 32 nearest neighbor composites. Furthermore, `Strat_Acc` uncertainty (Stage 1 runs `deterministic=True`) and Lithology entropy are never propagated into `au_std_vol` or tonnage $\pm\sigma$ bounds.
- **Impact**: Predicted Au grade shells (`0.5 g/t`) do not structurally honor inferred Stage 2A geological contacts (such as `Unconformity` or `Dolerite` intrusive margins) when drillholes are sparse.
- **Verification**: Ablate adding predicted voxel `[P(Regolith), P(Dolerite), ..., P(Shear)]` or `P(Basement)` as query features in `GeoGradeResAttnNet`.
- **Recommendation**: Condition grade estimation (domain-constrained grade estimation / domaining) on predicted Stage 2A host domains or test `Domain-Separated Grade IDW/Neural` within `Regolith` vs `Basement`!

---

### Audit Item 13 — TPS Topography Polynomial Extrapolation Under Clustered Collars
- **Issue**: `TopographySurface` fits a global linear-augmented Thin-Plate Spline across tightly clustered `37` NW shallow collars + `5` sparse deep collars.
- **Evidence**: [src/data/loader.py#L221-L238](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/data/loader.py#L221-L238).
- **Severity**: **Low**
- **Status**: **Confirmed (Partially Mitigated by Clamping)**
- **Explanation**: Global TPS fits can tilt steeply toward undrilled padded grid corners (`±120 m`). Clamping to `[RL.min()-5, RL.max()+5]` (`[-69.99, -46.90] m`) bounds overshoot in Fimiston's low-relief mine datum (`13 m` RL variation), though steep artificial plateaus can still form along clipped boundaries.
- **Impact**: Minor; affects at most peripheral `air_voxels_masked` (`5,120` voxels) and `Depth_Below_Surf` scaling on edge corners.
- **Verification**: Inspect `topo_2d.min()`, `topo_2d.max()`, and gradient magnitude near grid edges.
- **Recommendation**: Log number of clipped TPS predictions and validate against actual site DEM if available.

---

### Audit Item 14 — Config Drift, Unused Keys & Hardcoded Hyperparameters
- **Issue**: Several YAML/doc-advertised settings have zero runtime effect or differ from code literals.
- **Evidence**: `study_mode: "FIMISTON"` unused in [scripts/run_fimiston_pipeline.py](file:///e:/vikram-sodhi-project/ore-body-mdoelling/scripts/run_fimiston_pipeline.py); `core_quantile_*`/`depth_quantile_floor` inherited unused; `fallback_palette` in `default_config.yaml:74` unused; `CosineAnnealingLR` uses `eta_min=0` (`trainer.py:133`, `grade_net.py:283`) despite docs/study notes stating `1e-5`; `batch_size=256` (val) and `batch_size=2048` (inference) hardcoded; `FIMISTON_SG_MAP` hardcoded in Python.
- **Severity**: **Low**
- **Status**: **Confirmed**
- **Explanation**: Evolved rapidly between Paterson (`main.py`) and Fimiston (`run_fimiston_pipeline.py`) without consolidating shared grid/inference helpers.
- **Impact**: Misleads researchers reading config/docs into assuming non-zero LR floors, YAML color palettes, or quantile bounds are active.
- **Verification**: Verified directly in source line reads.
- **Recommendation**: Move SG maps and inference batch sizes into YAML configs and remove unused keys from `fimiston_config.yaml`.

---

### Audit Item 15 — Missing Input Guards (`routing_iters <= 0`, `epochs <= 0`) & Unseeded RFF Buffer Control
- **Issue**: Edge configs (`routing_iters=0`, `epochs=0`) trigger `UnboundLocalError` / `TypeError`; `RandomFourierEncoding` relies purely on global `torch.manual_seed` call order for reproducibility.
- **Evidence**: [src/models/capsnet.py#L48,L101-L110](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/models/capsnet.py#L48); [src/training/trainer.py#L136,L168](file:///e:/vikram-sodhi-project/ore-body-mdoelling/src/training/trainer.py#L136).
- **Severity**: **Low**
- **Status**: **Confirmed**
- **Explanation**: `DigitCapsLayer` assigns `v_j` only inside `for it in range(self.routing_iters)`. `train_model` loads `best_state` unconditionally after loop (`L168`). Additionally, if checkpoint loading instantiates `GeoResAttnCapsNetPlus`, the random `B` buffer in `RandomFourierEncoding` is overwritten by `load_state_dict`, which is safe *only* when checkpoints include `B` (they do, via `register_buffer`), whereas changing stage count before training alters `B` sampling order under global RNG.
- **Impact**: Low runtime risk under default configs; fragile under custom unit tests or ablation scripts.
- **Verification**: Confirmed statically in `capsnet.py:101-110` and `trainer.py:168`.
- **Recommendation**: Add explicit `if self.routing_iters < 1: raise ValueError(...)` and `if best_state is not None:` guards, and optionally give `RandomFourierEncoding` its own local `torch.Generator`.

---

## 2. Open Research Questions & Recommended Experiments

Grounded in the exact implementation points above, future research phases should investigate:

1. **Pure Cross-Hole vs. Same-Hole Fallback Ablation (`src/data/features.py:95-116`, `src/models/grade_net.py:71-92`)**:
   - How much did the `1,683` same-hole fallback rows distort `GeoGradeResAttnNet` and `Lithology` training gradients? Does enforcing strict cross-hole `cKDTree` exclusion improve blind diamond-hole `log10_r2` and `Macro-F1`?
2. **CapsNet Routing & Attention Ablation (`src/models/capsnet.py:69-279`)**:
   - How much accuracy / Macro-F1 / calibration gain comes from (a) `RandomFourierEncoding`, (b) 2-layer `MultiheadAttention`, and (c) `DigitCapsLayer` + `FocalMarginHybridLoss` versus a standard `PreNormResMLP + IDW` classifier on **Fimiston** (note `validation_suite.py` only tested full `GeoResAttnCapsNetPlus` vs `RF/HGB/IDW` on Paterson)?
3. **Domain-Constrained (Domained) Gold Grade Estimation (`scripts/run_fimiston_pipeline.py:442-564`)**:
   - Should `Au_mean_ppm` inside weathered `Regolith` (supergene dispersion) be modeled with an isotropic/sub-horizontal domain separately from steeply plunging Archean lodes (`Basalt`, `Dolerite`, `Shear / Vein Zone`)?
4. **3-D Blind-Hole Resource Reconciliation (`scripts/run_fimiston_pipeline.py` + `src/training/validation_suite.py`)**:
   - When holding out an entire deep diamond hole (`BAGD001` or `CSGD017`) strictly blind (no pre-CV scaling, no same-hole fallback, no conditioning), how does the Stage 3 `0.45 * Neural + 0.55 * Linear IDW` estimator compare against **Ordinary Kriging**, **Indicator Kriging**, and **Pure Anisotropic IDW** in RMSE, metal bias, and ROC-AUC?
5. **Deep Ensemble + MC-Dropout Calibration (`src/postprocessing/volume.py:113-156`)**:
   - Does averaging the 5 cross-validation fold models (with MC-Dropout active on **all** three stages, including Stage 1 unconformity!) resolve Fold 4 variance (`37.93%`) and eliminate the unvalidated 8-epoch all-data fine-tune step?
6. **Integration of Unmodeled Alteration & Structural Logs (`MasterSheet`, `scripts/export_3d_orebody_geometry.py:568-600`)**:
   - Given `Pyrite zone` exhibits `68.87%` drillhole ore hit rate (`1.6267 g/t` mean vs `0.0969 g/t` in `Unaltered`), could joint multi-task prediction of `Alteration` (`0` nulls in raw sheet!) serve as a physically grounded auxiliary target that guides `GeoGradeResAttnNet` toward mineralized shear corridors?
