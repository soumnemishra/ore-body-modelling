# End-to-end runner for Fimiston_mastersheet_for_modelling.xlsx -> work_fimiston_modelling/
param(
    [switch]$SkipCV,
    [switch]$FromCheckpoints,
    [switch]$IncludeValidation,
    [switch]$Include2ppm,
    [switch]$IncludeSHAP
)

$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root

$Py = "C:\Users\soume\AppData\Local\Python\pythoncore-3.11-64\python.exe"
if (-not (Test-Path $Py)) {
    $Py = "python"
}
$env:PYTHONPATH = "$Root\env\Lib\site-packages"

$Cfg = "configs/fimiston_modelling_config.yaml"
$Out = "work_fimiston_modelling/outputs"

$PipelineArgs = @("scripts/run_fimiston_pipeline.py", "--config", $Cfg, "--output-dir", $Out)
if ($SkipCV) { $PipelineArgs += "--skip-cv" }
if ($FromCheckpoints) { $PipelineArgs += "--from-checkpoints" }

Write-Host "[1/4] Running 3D Lithology + Au Grade Pipeline..." -ForegroundColor Cyan
& $Py @PipelineArgs
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

Write-Host "[2/4] Generating Sections & Grade-Tonnage Curves..." -ForegroundColor Cyan
& $Py scripts/generate_fimiston_sections_tonnage.py --npz "$Out/voxel_model_3d_v3.npz" --config $Cfg --output-dir "$Out/sections_tonnage"
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

Write-Host "[3/4] Exporting 3D Orebody Meshes & Associations..." -ForegroundColor Cyan
& $Py scripts/export_3d_orebody_geometry.py --npz "$Out/voxel_model_3d_v3.npz" --config $Cfg --output-dir "$Out/orebody_geometry"
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

Write-Host "[4/4] Rendering 3D Cutaway Block & Orebody Studio Visuals..." -ForegroundColor Cyan
& $Py scripts/render_3d_block_model.py --npz "$Out/voxel_model_3d_v3.npz" --config $Cfg --output-dir "$Out/orebody_geometry"
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

if ($IncludeValidation) {
    Write-Host "[Bonus] Running Blind-Hole Validation Cross-Check..." -ForegroundColor Yellow
    & $Py scripts/run_fimiston_validation_crosscheck.py --config $Cfg --output-dir "work_fimiston_modelling/validation"
}

if ($Include2ppm) {
    Write-Host "[Bonus] Running Dedicated 2.0 ppm Classifier..." -ForegroundColor Yellow
    & $Py scripts/run_fimiston_2ppm_classifier.py --config $Cfg --npz "$Out/voxel_model_3d_v3.npz" --output-dir "work_fimiston_modelling/highgrade_2ppm"
}

if ($IncludeSHAP) {
    Write-Host "[Bonus] Running SHAP & Uncertainty Quantification..." -ForegroundColor Yellow
    & $Py scripts/run_fimiston_shap_analysis.py --config $Cfg --models-dir $Out --npz "$Out/voxel_model_3d_v3.npz" --output-dir "work_fimiston_modelling/shap"
}

Pop-Location
Write-Host "All outputs saved inside work_fimiston_modelling/." -ForegroundColor Green
