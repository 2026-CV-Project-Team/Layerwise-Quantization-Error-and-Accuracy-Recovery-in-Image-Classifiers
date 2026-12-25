param(
    [string]$PythonExe
)

$ErrorActionPreference = 'Stop'
$root = 'results/vit_cls_sensitivity'
$progress = Join-Path $root 'PROGRESS.md'
$logDir = Join-Path $root 'logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
if (-not $PythonExe) {
    $venvRoot = Get-ChildItem 'C:\Users\1369g\OneDrive\Documents\ChatGPT' -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName '.venv-layerwise\Scripts\python.exe') } |
        Select-Object -First 1 -ExpandProperty FullName
    $PythonExe = Join-Path $venvRoot '.venv-layerwise\Scripts\python.exe'
}
$env:HF_HUB_OFFLINE = '1'

function Invoke-Map {
    param([string]$Name, [string]$Model, [string]$Mode, [string]$Ranges,
          [string]$CalibrationSource, [int]$NoiseSeed = 0)
    $out = Join-Path $root $Name
    New-Item -ItemType Directory -Path $out -Force | Out-Null
    foreach ($file in @('calibration_cls_magnitude.csv', 'calibration_cls_norm.csv')) {
        $target = Join-Path $out $file
        if (-not (Test-Path $target)) {
            Copy-Item -LiteralPath (Join-Path (Join-Path $root $CalibrationSource) $file) -Destination $target
        }
    }
    $complete = Join-Path $out 'run.json'
    if (Test-Path $complete) {
        $rowCount = (Import-Csv (Join-Path $out 'summary.csv') | Measure-Object).Count
        if ($rowCount -eq 2304) { return }
        throw "$Name has an incomplete run.json"
    }
    $pilot = Join-Path $root "pilot_$Name"
    if (-not (Test-Path (Join-Path $pilot 'run.json'))) {
        New-Item -ItemType Directory -Path $pilot -Force | Out-Null
        foreach ($file in @('calibration_cls_magnitude.csv', 'calibration_cls_norm.csv')) {
            Copy-Item -LiteralPath (Join-Path $out $file) -Destination (Join-Path $pilot $file) -Force
        }
        $pilotArgs = @('-m','src.verify_vit_cls_location_maps','--model',$Model,'--mode',$Mode,
                       '--ranges',$Ranges,'--n','16','--group','16','--out',$pilot)
        if ($Mode -eq 'noise') { $pilotArgs += @('--noise-seed',"$NoiseSeed") }
        & $PythonExe @pilotArgs *> (Join-Path $logDir "pilot_$Name.log")
        if ($LASTEXITCODE -ne 0) { throw "Pilot $Name failed" }
        $pilotMeta = Get-Content (Join-Path $pilot 'run.json') -Raw | ConvertFrom-Json
        Add-Content $progress "- $Name 16장 시험 $([math]::Round($pilotMeta.elapsed_seconds_this_process,1))초; 500장 전수 약 $([math]::Round($pilotMeta.elapsed_seconds_this_process * 31.25 / 60,1))분 추정."
    }
    $arguments = @('-m','src.verify_vit_cls_location_maps','--model',$Model,'--mode',$Mode,
                   '--ranges',$Ranges,'--n','500','--out',$out)
    if ($Mode -eq 'noise') { $arguments += @('--noise-seed',"$NoiseSeed") }
    $log = Join-Path $logDir "$Name.log"
    & $PythonExe @arguments *> $log
    if ($LASTEXITCODE -ne 0) { throw "$Name failed; see $log" }
    $meta = Get-Content (Join-Path $out 'run.json') -Raw | ConvertFrom-Json
    $rowCount = (Import-Csv (Join-Path $out 'summary.csv') | Measure-Object).Count
    if ($rowCount -ne 2304) { throw "$Name has $rowCount rows" }
    Add-Content $progress "- $Name 완료: 2,304위치·500장, $([math]::Round($meta.elapsed_seconds_this_process,1))초. 결과 $out; 로그 $log."
}

Invoke-Map -Name 'a3_deit_tiny_separate4_rank500' -Model 'deit_tiny_patch16_224' `
    -Mode 'separate4' -Ranges 'results/deit_tiny_all_cls_channels_by_block/calibration_ranges.csv' `
    -CalibrationSource 'a1_deit_tiny_zero_rank500'

$cases = @(
    @('augreg_tiny','vit_tiny_patch16_224.augreg_in21k_ft_in1k',
      'results/augreg_all_cls_channels_by_block/calibration_ranges.csv','a1_augreg_tiny_zero_rank500'),
    @('deit_tiny','deit_tiny_patch16_224',
      'results/deit_tiny_all_cls_channels_by_block/calibration_ranges.csv','a1_deit_tiny_zero_rank500')
)
foreach ($case in $cases) {
    foreach ($seed in @(0,1)) {
        Invoke-Map -Name "a2_$($case[0])_noise_s${seed}_rank500" -Model $case[1] `
            -Mode 'noise' -Ranges $case[2] -CalibrationSource $case[3] -NoiseSeed $seed
    }
}

foreach ($case in $cases) {
    $short = $case[0]
    $shared = if ($short -eq 'augreg_tiny') {
        'results/augreg_all_cls_channels_by_block/rank_summary.csv'
    } else {
        'results/deit_tiny_all_cls_channels_by_block/rank_summary.csv'
    }
    $argsList = @('-m','src.summarize_vit_cls_four_maps',
        '--shared',$shared,
        '--zero',"$root/a1_${short}_zero_rank500/summary.csv",
        '--separate',"$root/a3_${short}_separate4_rank500/summary.csv",
        '--noise0',"$root/a2_${short}_noise_s0_rank500/summary.csv",
        '--noise1',"$root/a2_${short}_noise_s1_rank500/summary.csv",
        '--out',"$root/maps_${short}")
    $log = Join-Path $logDir "maps_${short}.log"
    & $PythonExe @argsList *> $log
    if ($LASTEXITCODE -ne 0) { throw "Correlation map failed for $short; see $log" }
    Add-Content $progress "- 지도 상관행렬 $short 완료: $root/maps_${short}/spearman.csv 및 four_map_correlation.png."
}
