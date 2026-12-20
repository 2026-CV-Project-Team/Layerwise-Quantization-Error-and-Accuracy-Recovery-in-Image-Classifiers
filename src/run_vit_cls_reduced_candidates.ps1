$ErrorActionPreference = 'Stop'
$root = 'results/vit_cls_sensitivity'
$progress = Join-Path $root 'PROGRESS.md'
$logs = Join-Path $root 'logs'
$venvRoot = Get-ChildItem 'C:\Users\1369g\OneDrive\Documents\ChatGPT' -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName '.venv-layerwise\Scripts\python.exe') } |
    Select-Object -First 1 -ExpandProperty FullName
$py = Join-Path $venvRoot '.venv-layerwise\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
while (-not (Test-Path (Join-Path $root 'a1_augreg_small_zero_rank500/run.json'))) {
    Start-Sleep -Seconds 20
}
$models = @(
    @('augreg_tiny','vit_tiny_patch16_224.augreg_in21k_ft_in1k'),
    @('augreg_small','vit_small_patch16_224.augreg_in21k_ft_in1k')
)
foreach ($m in $models) {
    $short, $model = $m
    $rank = Join-Path $root "a1_${short}_zero_rank500"
    $selection = Join-Path $root "reduced_candidates_${short}"
    $audit = Join-Path $root "reduced_${short}_audit2000"
    $test = Join-Path $root "reduced_${short}_test10k"
    if (-not (Test-Path (Join-Path $selection 'audit_positions.csv'))) {
        & $py -m src.prepare_vit_cls_reduced_candidates --rank (Join-Path $rank 'summary.csv') `
            --out $selection *> (Join-Path $logs "reduced_${short}_select.log")
        if ($LASTEXITCODE -ne 0) { throw "$short candidate selection failed" }
    }
    foreach ($target in @($audit, $test)) {
        New-Item -ItemType Directory -Path $target -Force | Out-Null
        foreach ($file in @('calibration_cls_magnitude.csv','calibration_cls_norm.csv')) {
            if (-not (Test-Path (Join-Path $target $file))) {
                Copy-Item -LiteralPath (Join-Path $rank $file) -Destination (Join-Path $target $file)
            }
        }
    }
    if (-not (Test-Path (Join-Path $audit 'run.json'))) {
        & $py -m src.verify_vit_cls_location_maps --model $model --mode zero --split audit_fresh `
            --n 2000 --selected-csv (Join-Path $selection 'audit_positions.csv') --out $audit `
            *> (Join-Path $logs "reduced_${short}_audit2000.log")
        if ($LASTEXITCODE -ne 0) { throw "$short audit failed" }
    }
    & $py -m src.prepare_vit_cls_reduced_candidates --rank (Join-Path $rank 'summary.csv') `
        --audit (Join-Path $audit 'summary.csv') --out $selection `
        *> (Join-Path $logs "reduced_${short}_audit_select.log")
    if ($LASTEXITCODE -ne 0) { throw "$short audit-to-test selection failed" }
    if (-not (Test-Path (Join-Path $test 'run.json'))) {
        & $py -m src.verify_vit_cls_location_maps --model $model --mode zero --split test `
            --n 10000 --selected-csv (Join-Path $selection 'test_positions.csv') --out $test `
            *> (Join-Path $logs "reduced_${short}_test10k.log")
        if ($LASTEXITCODE -ne 0) { throw "$short test failed" }
    }
    & $py -m src.prepare_vit_cls_reduced_candidates --rank (Join-Path $rank 'summary.csv') `
        --audit (Join-Path $audit 'summary.csv') --test (Join-Path $test 'summary.csv') `
        --out $selection *> (Join-Path $logs "reduced_${short}_report.log")
    if ($LASTEXITCODE -ne 0) { throw "$short reduced report failed" }
    Add-Content $progress "- 축소 범위 2 $short 완료: rank 상위20 audit_fresh 2,000장, audit 상위5 test 10,000장. $selection/report.json"
}
