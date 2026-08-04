<#
Closed-loop screen of the Phase 3 checkpoints.

Runs baseline non-overlapping h=8 execution, the same protocol every prior
generation used, so these numbers sit directly beside the historical ones. The
Phase 1 temporal-ensemble config is applied to the winner afterwards rather
than mixed in here -- it changed release height significantly (2.35 -> 3.83 m,
p=0.003), so using it during selection would confound checkpoint quality with
inference mode.

Each checkpoint gets the same seeded scene sequence (seed 211, alternating
left/right), making this a paired comparison across checkpoints.
#>
[CmdletBinding()]
param(
    [int[]]$Steps = @(5000, 10000, 15000, 17000, 20000),
    [int]$NumEpisodes = 20,
    [int]$ExecutionHorizon = 8,
    [int]$Port = 8000,
    [int]$Seed = 211,
    [string]$IsaacLab = $env:ISAACLAB_BAT
)

$ErrorActionPreference = "Stop"
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
if ([string]::IsNullOrWhiteSpace($IsaacLab)) {
    $IsaacLab = "isaaclab.bat"
}
if (-not (Test-Path -LiteralPath $IsaacLab) -and $null -eq (Get-Command $IsaacLab -ErrorAction SilentlyContinue)) {
    throw "Isaac Lab launcher was not found: $IsaacLab. Set ISAACLAB_BAT or pass -IsaacLab."
}
$Estimator = "models\mathscavator9000\student_vla_pi05\artifacts\bed_xy_estimator_v5_calibrated.pt"
$ServerScript = Join-Path $PSScriptRoot "serve_phase3_checkpoint_wsl.sh"
$EvalDir = Join-Path $ProjectRoot "models\mathscavator9000\student_vla_pi05\eval\phase3"
$LogDir = Join-Path $ProjectRoot "models\mathscavator9000\student_vla_pi05\logs\phase3_eval"
New-Item -ItemType Directory -Force $EvalDir | Out-Null
New-Item -ItemType Directory -Force $LogDir | Out-Null

function Wait-ForPort {
    param([int]$Port, [int]$TimeoutSeconds = 900)
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        $probe = Test-NetConnection -ComputerName 127.0.0.1 -Port $Port `
            -InformationLevel Quiet -WarningAction SilentlyContinue
        if ($probe) { return $true }
        Start-Sleep -Seconds 5
    }
    return $false
}

function Stop-Server {
    wsl.exe -d Ubuntu -- pkill -f serve_policy.py 2>$null | Out-Null
    Start-Sleep -Seconds 8
}

function Convert-ToWslPath {
    param([Parameter(Mandatory = $true)][string]$WindowsPath)

    $Converted = & wsl.exe -d Ubuntu --exec wslpath -a ([System.IO.Path]::GetFullPath($WindowsPath))
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($Converted)) {
        throw "Could not convert Windows path for WSL: $WindowsPath"
    }
    return $Converted.Trim()
}

$ServerScriptWsl = Convert-ToWslPath $ServerScript

$results = @()
foreach ($step in $Steps) {
    Write-Host "=== checkpoint $step ===" -ForegroundColor Cyan
    Stop-Server

    $serverLog = Join-Path $LogDir "serve_$step.log"
    $serve = Start-Process -FilePath "wsl.exe" `
        -ArgumentList @(
            "-d", "Ubuntu", "--", "bash",
            $ServerScriptWsl,
            "$step", "$Port"
        ) `
        -WindowStyle Hidden -RedirectStandardOutput $serverLog `
        -RedirectStandardError "$serverLog.err" -PassThru

    if (-not (Wait-ForPort -Port $Port)) {
        Write-Warning "checkpoint $step : server never bound port $Port; skipping"
        Stop-Server
        continue
    }
    Write-Host "  server up" -ForegroundColor DarkGray

    $output = Join-Path $EvalDir ("phase3_ckpt{0}_h{1}_n{2}.json" -f $step, $ExecutionHorizon, $NumEpisodes)
    if (Test-Path $output) { Remove-Item $output -Force }
    $evalOut = Join-Path $LogDir "eval_$step.log"

    $eval = Start-Process -FilePath $IsaacLab `
        -ArgumentList @(
            "-p", "models\mathscavator9000\student_vla_pi05\eval.py",
            "--viz", "none",
            "--device", "cuda:0",
            "--host", "127.0.0.1",
            "--port", "$Port",
            "--checkpoint_label", "$step",
            "--num_episodes", "$NumEpisodes",
            "--execution_horizon", "$ExecutionHorizon",
            "--success_mass_kg", "700",
            "--max_spillage_ratio", "0.2",
            "--bed_xy_estimator", $Estimator,
            "--seed", "$Seed",
            "--output", $output
        ) `
        -WorkingDirectory $ProjectRoot -WindowStyle Hidden `
        -RedirectStandardOutput $evalOut -RedirectStandardError "$evalOut.err" `
        -Wait -PassThru

    Stop-Server

    if ([int]$eval.ExitCode -ne 0) {
        Write-Warning "checkpoint $step : eval exited $($eval.ExitCode); see $evalOut"
        continue
    }
    if (-not (Test-Path $output)) {
        Write-Warning "checkpoint $step : no output written"
        continue
    }
    $r = Get-Content $output -Raw | ConvertFrom-Json
    $results += [pscustomobject]@{
        checkpoint  = $step
        cycle       = $r.cycle_success_rate
        success     = $r.success_rate
        ret         = $r.return_completion_rate
        spill       = [math]::Round($r.mean_spillage_ratio, 3)
        delivered   = [math]::Round($r.mean_final_delivered_mass_kg, 0)
        clearance   = [math]::Round($r.mean_clearance, 2)
        dump_z      = [math]::Round($r.mean_dump_z, 2)
        collisions  = $r.mean_collision_steps
        left_cycle  = $r.by_truck_side.left.cycle_success_rate
        right_cycle = $r.by_truck_side.right.cycle_success_rate
    }
    $results | Format-Table -AutoSize | Out-String | Write-Host
}

$summary = Join-Path $EvalDir ("phase3_screen_h{0}_n{1}.json" -f $ExecutionHorizon, $NumEpisodes)
[pscustomobject]@{
    execution_horizon = $ExecutionHorizon
    num_episodes      = $NumEpisodes
    seed              = $Seed
    mode              = "baseline non-overlapping (comparable to gen1-gen4)"
    success_contract  = "delivered>=700kg, carry-start spill<20%, return complete, zero collisions"
    results           = $results
} | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 $summary
Write-Host "wrote $summary" -ForegroundColor Green
$results | Format-Table -AutoSize | Out-String | Write-Host
