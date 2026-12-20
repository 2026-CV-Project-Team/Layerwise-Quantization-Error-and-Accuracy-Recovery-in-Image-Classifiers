$ErrorActionPreference = 'Stop'
$root = 'results/vit_cls_sensitivity'
$progress = Join-Path $root 'PROGRESS.md'
$logs = Join-Path $root 'logs'
$venvRoot = Get-ChildItem 'C:\Users\1369g\OneDrive\Documents\ChatGPT' -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName '.venv-layerwise\Scripts\python.exe') } |
    Select-Object -First 1 -ExpandProperty FullName
$py = Join-Path $venvRoot '.venv-layerwise\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
while (-not ((Test-Path (Join-Path $root 'reduced_candidates_augreg_tiny/report.json')) -and
              (Test-Path (Join-Path $root 'reduced_candidates_augreg_small/report.json')) -and
              (Test-Path (Join-Path $root 'reduced_augreg_tiny_test10k/run.json')) -and
              (Test-Path (Join-Path $root 'reduced_augreg_small_test10k/run.json')))) {
    Start-Sleep -Seconds 20
}
$model = 'deit_tiny_patch16_224'
$ranges = 'results/deit_tiny_all_cls_channels_by_block/calibration_ranges.csv'
$rank = Join-Path $root 'a1_deit_tiny_zero_rank500/summary.csv'
$pilot = Join-Path $root 'pilot_reduced_b1_deit_tiny'
$out = Join-Path $root 'reduced_b1_deit_tiny_test10k'
if (-not (Test-Path (Join-Path $pilot 'run.json'))) {
    & $py -m src.verify_vit_cls_joint_policies --model $model --ranges $ranges --rank $rank `
        --split rank --n 16 --random-seeds 3 --reduced-deit --out $pilot `
        *> (Join-Path $logs 'pilot_reduced_b1_deit_tiny.log')
    if ($LASTEXITCODE -ne 0) { throw 'Reduced DeiT B1 pilot failed' }
    $meta = Get-Content (Join-Path $pilot 'run.json') -Raw | ConvertFrom-Json
    Add-Content $progress "- 축소 범위 3: DeiT-Tiny B1 16장·16정책 시험 $([math]::Round($meta.elapsed_seconds,1))초."
}
if (-not (Test-Path (Join-Path $out 'run.json'))) {
    & $py -m src.verify_vit_cls_joint_policies --model $model --ranges $ranges --rank $rank `
        --split test --n 10000 --random-seeds 3 --reduced-deit --out $out `
        *> (Join-Path $logs 'reduced_b1_deit_tiny_test10k.log')
    if ($LASTEXITCODE -ne 0) { throw 'Reduced DeiT B1 test failed' }
}
& $py -m src.summarize_vit_cls_reduced_b1 --summary (Join-Path $out 'summary.csv') `
    --zero-rank $rank --shared-rank 'results/deit_tiny_all_cls_channels_by_block/rank_summary.csv' `
    --out (Join-Path $root 'reduced_b1_deit_tiny_summary') `
    *> (Join-Path $logs 'reduced_b1_deit_tiny_summary.log')
if ($LASTEXITCODE -ne 0) { throw 'Reduced DeiT B1 summary failed' }
Add-Content $progress "- 축소 범위 3 완료: DeiT-Tiny 공유 A4 k=1,8,64,256; 무작위 각 3회, test 10,000장. $root/reduced_b1_deit_tiny_summary/topk_random_summary.csv"
