$ErrorActionPreference = "Stop"
$py = "python"
$script = "<EXP_ROOT>\src\aleph_train_eval.py"
$logs = "<EXP_ROOT>\artifacts\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

# Wait cleanly until GPU has <= 300 MiB used AND host RAM has >= 6000 MiB free before resuming
Write-Host "[QUEUE] Checking GPU idle and host RAM headroom..."
while ($true) {
    $used = [double](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()
    $ram = [double](& $py -c "import psutil; print(round(psutil.virtual_memory().available/1024**2, 1))")
    if ($used -le 300 -and $ram -ge 6000) { break }
    Write-Host "[QUEUE] Waiting: gpu_used=$used MiB (<=300), ram_avail=$ram MiB (>=6000)"
    Start-Sleep -Seconds 60
}

# Remove partial/early-stopped receipt so resume runs remaining items cleanly
$aRec = "<EXP_ROOT>\artifacts\evals\receipt_aleph_a1b__A_uniform.json"
$aDone = $false
if (Test-Path $aRec) {
    $rj = Get-Content $aRec | ConvertFrom-Json
    if (-not $rj.stopped_early -and $rj.n_total_records -ge 113) { $aDone = $true }
}
if (-not $aDone) {
    & $py $script eval --label aleph_a1b__A_uniform --adapter "<EXP_ROOT>\artifacts\adapters\aleph_a1b__A_uniform\adapter.safetensors" *> "$logs\eval_aleph_a1b__A_uniform.log"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

foreach ($sel in @("C_qubo_sa", "R_rco")) {
    if (-not (Test-Path "<EXP_ROOT>\artifacts\adapters\aleph_a1b__$sel\adapter.safetensors")) {
        & $py $script train --selector $sel --epochs 2 --lr 0.0003 --grad-accum 8 --max-seq-len 1792 *> "$logs\train_aleph_a1b__$sel.log"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if (-not (Test-Path "<EXP_ROOT>\artifacts\evals\receipt_aleph_a1b__$sel.json")) {
        & $py $script eval --label "aleph_a1b__$sel" --adapter "<EXP_ROOT>\artifacts\adapters\aleph_a1b__$sel\adapter.safetensors" *> "$logs\eval_aleph_a1b__$sel.log"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

& $py "<EXP_ROOT>\src\analyze_aleph.py"
