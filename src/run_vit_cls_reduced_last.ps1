$ErrorActionPreference = 'Stop'
$root = 'results/vit_cls_sensitivity'
$progress = Join-Path $root 'PROGRESS.md'
$logs = Join-Path $root 'logs'
$venvRoot = Get-ChildItem 'C:\Users\1369g\OneDrive\Documents\ChatGPT' -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName '.venv-layerwise\Scripts\python.exe') } |
    Select-Object -First 1 -ExpandProperty FullName
$py = Join-Path $venvRoot '.venv-layerwise\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
while (-not (Test-Path (Join-Path $root 'reduced_b1_deit_tiny_summary/run.json'))) {
    Start-Sleep -Seconds 20
}
$source = 'results/augreg_c41_cross_dataset/cifar10/eval'
$cifar = Join-Path $root 'reduced_cifar10_channel41'
New-Item -ItemType Directory -Path $cifar -Force | Out-Null
foreach ($file in @('summary.csv','ranges.csv','run.json','per_image_predictions.csv')) {
    if (-not (Test-Path (Join-Path $cifar $file))) {
        Copy-Item -LiteralPath (Join-Path $source $file) -Destination (Join-Path $cifar $file)
    }
}
$cifarMeta = Get-Content (Join-Path $cifar 'run.json') -Raw | ConvertFrom-Json
if ($cifarMeta.test_images -ne 10000 -or $cifarMeta.channel -ne 41 -or $cifarMeta.blocks.Count -ne 6) {
    throw 'Existing CIFAR result does not match reduced task'
}
Add-Content $progress "- 축소 범위 4 완료(기존 검증 결과 재사용): CIFAR-10 채널41 블록6~11 0/공유 A4/전용 A4, 공식 test 10,000장. $cifar/summary.csv"

$selection = Join-Path $root 'reduced_deit_small_sample'
$pilot = Join-Path $root 'pilot_reduced_deit_small_zero_rank500'
$out = Join-Path $root 'reduced_deit_small_zero_rank500'
if (-not (Test-Path (Join-Path $selection 'positions.csv'))) {
    & $py -m src.prepare_vit_cls_reduced_deit_small --out $selection `
        *> (Join-Path $logs 'reduced_deit_small_select.log')
    if ($LASTEXITCODE -ne 0) { throw 'DeiT-Small random selection failed' }
}
if (-not (Test-Path (Join-Path $pilot 'run.json'))) {
    & $py -m src.verify_vit_cls_location_maps --model 'deit_small_patch16_224' --mode zero `
        --split rank --n 16 --selected-csv (Join-Path $selection 'positions.csv') --out $pilot `
        *> (Join-Path $logs 'pilot_reduced_deit_small_zero.log')
    if ($LASTEXITCODE -ne 0) { throw 'DeiT-Small sample pilot failed' }
    $pilotMeta = Get-Content (Join-Path $pilot 'run.json') -Raw | ConvertFrom-Json
    Add-Content $progress "- 축소 범위 5 선택 실행: DeiT-Small 12블록×무작위 100채널, 16장 시험 $([math]::Round($pilotMeta.elapsed_seconds_this_process,1))초."
}
New-Item -ItemType Directory -Path $out -Force | Out-Null
foreach ($file in @('calibration_cls_magnitude.csv','calibration_cls_norm.csv')) {
    if (-not (Test-Path (Join-Path $out $file))) {
        Copy-Item -LiteralPath (Join-Path $pilot $file) -Destination (Join-Path $out $file)
    }
}
if (-not (Test-Path (Join-Path $out 'run.json'))) {
    & $py -m src.verify_vit_cls_location_maps --model 'deit_small_patch16_224' --mode zero `
        --split rank --n 500 --selected-csv (Join-Path $selection 'positions.csv') --out $out `
        *> (Join-Path $logs 'reduced_deit_small_zero_rank500.log')
    if ($LASTEXITCODE -ne 0) { throw 'DeiT-Small sample run failed' }
}
& $py -m src.prepare_vit_cls_reduced_deit_small --out $selection `
    --summary (Join-Path $out 'summary.csv') *> (Join-Path $logs 'reduced_deit_small_summary.log')
if ($LASTEXITCODE -ne 0) { throw 'DeiT-Small sample summary failed' }
Add-Content $progress "- 축소 범위 5 완료: DeiT-Small 무작위 1,200위치·rank 500장; 전수 지도 아님. $selection/report.json"
