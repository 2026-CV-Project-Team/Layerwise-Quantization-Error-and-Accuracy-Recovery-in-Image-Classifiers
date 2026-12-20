$ErrorActionPreference = 'Stop'
$root = 'results/vit_cls_sensitivity'
$progress = Join-Path $root 'PROGRESS.md'
$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$venvRoot = Get-ChildItem 'C:\Users\1369g\OneDrive\Documents\ChatGPT' -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName '.venv-layerwise\Scripts\python.exe') } |
    Select-Object -First 1 -ExpandProperty FullName
$py = Join-Path $venvRoot '.venv-layerwise\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$model = 'vit_small_patch16_224.augreg_in21k_ft_in1k'
$pilot = Join-Path $root 'pilot_a1_augreg_small_zero_rank500'
$out = Join-Path $root 'a1_augreg_small_zero_rank500'
if (-not (Test-Path (Join-Path $pilot 'run.json'))) {
    & $py -m src.verify_vit_cls_location_maps --model $model --mode zero --n 16 --group 8 `
        --out $pilot *> (Join-Path $logs 'pilot_a1_augreg_small_zero_rank500.log')
    if ($LASTEXITCODE -ne 0) { throw 'AugReg-Small pilot failed' }
    $meta = Get-Content (Join-Path $pilot 'run.json') -Raw | ConvertFrom-Json
    Add-Content $progress "- 축소 범위 1: AugReg-Small A1 16장 시험 $([math]::Round($meta.elapsed_seconds_this_process,1))초. 500장 전수 예상 $([math]::Round($meta.elapsed_seconds_this_process*31.25/60,1))분."
}
if (-not (Test-Path (Join-Path $out 'calibration_cls_magnitude.csv'))) {
    New-Item -ItemType Directory -Path $out -Force | Out-Null
    foreach ($file in @('calibration_cls_magnitude.csv','calibration_cls_norm.csv')) {
        Copy-Item -LiteralPath (Join-Path $pilot $file) -Destination (Join-Path $out $file)
    }
}
if (-not (Test-Path (Join-Path $out 'run.json'))) {
    & $py -m src.verify_vit_cls_location_maps --model $model --mode zero --n 500 --group 8 `
        --out $out *> (Join-Path $logs 'a1_augreg_small_zero_rank500.log')
    if ($LASTEXITCODE -ne 0) { throw 'AugReg-Small full sweep failed' }
}
$count = (Import-Csv (Join-Path $out 'summary.csv') | Measure-Object).Count
if ($count -ne 4608) { throw "Expected 4608 locations, got $count" }
& $py -m src.summarize_vit_cls_location_maps --zero $out --label zero `
    *> (Join-Path $logs 'a1_augreg_small_zero_summary.log')
if ($LASTEXITCODE -ne 0) { throw 'AugReg-Small map summary failed' }
$meta = Get-Content (Join-Path $out 'run.json') -Raw | ConvertFrom-Json
Add-Content $progress "- 축소 범위 1 완료: AugReg-Small A1 4,608위치·500장, $([math]::Round($meta.elapsed_seconds_this_process,1))초. 상위20/채널202 블록6~11은 `'$out`'에서 요약."
