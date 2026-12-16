# Working Folder: `Fimiston_mastersheet_for_modelling.xlsx`

This workspace is isolated from `outputs_fimiston/` and configured specifically for:
- **Source Workbook:** `../data/Fimiston_mastersheet_for_modelling.xlsx` (sheet `MasterSheet`)
- **Config File:** `../configs/fimiston_modelling_config.yaml`
- **Dataset Summary:** `3,651` intervals across `42` unique drillholes (`BAGD001`, `CSGD016`, `CSGD017`, `GGGD053`, daughter/wedge hole `GGGD053B`, and `37` `IAC*` holes), `19` raw lithologies mapped to `7` stratigraphic/structural units, `5` alteration zones (`Unaltered`, `Carbonate zone`, `Chlorite zone`, `Pyrite zone`, `Actinolite zone`), plus `Texture`, `Sulfide mineralogy`, `Vein data`, `Vein occurance`, and `Vein type`.

## Folder Layout

```text
work_fimiston_modelling/
├── README.md               # This guide and command reference
├── run_pipeline.ps1        # PowerShell runner targeting this working folder
├── outputs/                # Trained checkpoints, voxel_model_3d_v3.npz, CV & 7-rule audit
│   ├── sections_tonnage/   # Horizontal/vertical sections & grade-tonnage curves
│   └── orebody_geometry/   # 3D meshes (.obj/.stl/.ply), 3D block studio renders & HTML viewers
├── validation/             # Blind-hole cross-check benchmarks
├── highgrade_2ppm/         # Dedicated >= 2.0 ppm high-grade classifier outputs
└── shap/                   # Exact Shapley & KernelSHAP feature attribution outputs
```

## Quick Commands (Run from Repository Root)

```powershell
# 1. Run full 3D lithology + Au grade pipeline into work_fimiston_modelling/outputs
python scripts/run_fimiston_pipeline.py --config configs/fimiston_modelling_config.yaml --output-dir work_fimiston_modelling/outputs

# 2. Generate horizontal/vertical sections & grade-tonnage tables
python scripts/generate_fimiston_sections_tonnage.py --npz work_fimiston_modelling/outputs/voxel_model_3d_v3.npz --config configs/fimiston_modelling_config.yaml --output-dir work_fimiston_modelling/outputs/sections_tonnage

# 3. Export 3D orebody meshes (.obj/.stl/.ply) & interactive 3D geometry viewer
python scripts/export_3d_orebody_geometry.py --npz work_fimiston_modelling/outputs/voxel_model_3d_v3.npz --config configs/fimiston_modelling_config.yaml --output-dir work_fimiston_modelling/outputs/orebody_geometry

# 4. Generate 3D studio cutaway block render + interactive 3D HTML
python scripts/render_3d_block_model.py --npz work_fimiston_modelling/outputs/voxel_model_3d_v3.npz --config configs/fimiston_modelling_config.yaml --output-dir work_fimiston_modelling/outputs/orebody_geometry

# 5. Optional: Blind-hole validation, 2.0 ppm high-grade classifier & SHAP analysis
python scripts/run_fimiston_validation_crosscheck.py --config configs/fimiston_modelling_config.yaml --output-dir work_fimiston_modelling/validation
python scripts/run_fimiston_2ppm_classifier.py --config configs/fimiston_modelling_config.yaml --npz work_fimiston_modelling/outputs/voxel_model_3d_v3.npz --output-dir work_fimiston_modelling/highgrade_2ppm
python scripts/run_fimiston_shap_analysis.py --config configs/fimiston_modelling_config.yaml --output-dir work_fimiston_modelling/shap
```

Or run stages 1–4 in sequence with:
```powershell
.\work_fimiston_modelling\run_pipeline.ps1
```
