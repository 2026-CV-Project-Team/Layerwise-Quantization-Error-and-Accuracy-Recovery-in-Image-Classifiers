param([string]$PythonExe)
$ErrorActionPreference = 'Stop'
$root = 'results/vit_cls_sensitivity'
$progress = Join-Path $root 'PROGRESS.md'
$logs = Join-Path $root 'logs'
if (-not $PythonExe) {
    $venvRoot = Get-ChildItem 'C:\Users\1369g\OneDrive\Documents\ChatGPT' -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName '.venv-layerwise\Scripts\python.exe') } |
        Select-Object -First 1 -ExpandProperty FullName
    $PythonExe = Join-Path $venvRoot '.venv-layerwise\Scripts\python.exe'
}
$env:HF_HUB_OFFLINE = '1'
while (-not ((Test-Path (Join-Path $root 'maps_augreg_tiny/spearman.csv')) -and
              (Test-Path (Join-Path $root 'maps_deit_tiny/spearman.csv')))) {
    Start-Sleep -Seconds 30
}
$models = @(
    @('augreg_tiny','vit_tiny_patch16_224.augreg_in21k_ft_in1k','results/augreg_all_cls_channels_by_block/calibration_ranges.csv'),
    @('deit_tiny','deit_tiny_patch16_224','results/deit_tiny_all_cls_channels_by_block/calibration_ranges.csv')
)
foreach ($m in $models) {
    $short, $model, $ranges = $m
    $rank = Join-Path $root "a1_${short}_zero_rank500/summary.csv"
    $pilot = Join-Path $root "pilot_b1_${short}"
    $out = Join-Path $root "b1_${short}_test10k"
    if (-not (Test-Path (Join-Path $pilot 'run.json'))) {
        & $PythonExe -m src.verify_vit_cls_joint_policies --model $model --ranges $ranges `
            --rank $rank --n 16 --split rank --out $pilot *> (Join-Path $logs "pilot_b1_${short}.log")
        if ($LASTEXITCODE -ne 0) { throw "B1 $short pilot failed" }
        $meta = Get-Content (Join-Path $pilot 'run.json') -Raw | ConvertFrom-Json
        Add-Content $progress "- B1 $short 16장 시험 $([math]::Round($meta.elapsed_seconds,1))초; test10k 추정 $([math]::Round($meta.elapsed_seconds * 625 / 3600,1))시간."
    }
    if (-not (Test-Path (Join-Path $out 'run.json'))) {
        & $PythonExe -m src.verify_vit_cls_joint_policies --model $model --ranges $ranges `
            --rank $rank --n 10000 --split test --out $out *> (Join-Path $logs "b1_${short}_test10k.log")
        if ($LASTEXITCODE -ne 0) { throw "B1 $short full failed" }
        $meta = Get-Content (Join-Path $out 'run.json') -Raw | ConvertFrom-Json
        Add-Content $progress "- B1 $short test10k 완료: 12블록 공유/전용 A4, 상위 k·무작위 5회 0/공유 A4; $([math]::Round($meta.elapsed_seconds,1))초. $out"
    }
    $shared = if ($short -eq 'augreg_tiny') {
        'results/augreg_all_cls_channels_by_block/rank_summary.csv'
    } else {
        'results/deit_tiny_all_cls_channels_by_block/rank_summary.csv'
    }
    & $PythonExe -m src.summarize_vit_cls_b1 --joint (Join-Path $out 'summary.csv') `
        --zero $rank --shared $shared --out (Join-Path $root "b1_${short}_summary") `
        *> (Join-Path $logs "b1_${short}_summary.log")
    if ($LASTEXITCODE -ne 0) { throw "B1 $short summary failed" }
    Add-Content $progress "- B1 $short 누적·무작위·가산 예측 곡선: $root/b1_${short}_summary/joint_curves.png"
}
