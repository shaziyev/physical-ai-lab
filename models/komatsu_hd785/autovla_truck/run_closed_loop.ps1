param(
    [string]$IsaacLab = $env:ISAACLAB_BAT,
    [string]$Ffmpeg = "ffmpeg.exe",
    [switch]$Visible
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath((Split-Path -Parent $MyInvocation.MyCommand.Path))
$Workspace = [System.IO.Path]::GetFullPath((Join-Path $Root "..\..\.."))
if ([string]::IsNullOrWhiteSpace($IsaacLab)) {
    $IsaacLab = "isaaclab.bat"
}
$Ipc = Join-Path $Root "closed_loop_ipc"
$Output = Join-Path $Root "results\closed_loop_vla_corner_arrival"

foreach ($Required in @(
    (Join-Path $Root "run_autovla_closed_loop.py"),
    (Join-Path $Root "closed_loop_scene.json"),
    (Join-Path $Root "start_vla_server.ps1")
)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required path is missing: $Required"
    }
}
if (-not (Test-Path -LiteralPath $IsaacLab) -and $null -eq (Get-Command $IsaacLab -ErrorAction SilentlyContinue)) {
    throw "Isaac Lab launcher was not found: $IsaacLab. Set ISAACLAB_BAT or pass -IsaacLab."
}
if ($null -eq (Get-Command $Ffmpeg -ErrorAction SilentlyContinue)) {
    throw "FFmpeg was not found: $Ffmpeg"
}

New-Item -ItemType Directory -Force -Path $Ipc, $Output | Out-Null
$ResolvedOutput = [System.IO.Path]::GetFullPath($Output)
if (-not $ResolvedOutput.StartsWith($Root + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Output directory must remain inside the scene folder: $ResolvedOutput"
}
foreach ($FolderName in @("frames", "inputs", "decisions")) {
    $Folder = Join-Path $Output $FolderName
    if (Test-Path -LiteralPath $Folder) {
        Remove-Item -LiteralPath $Folder -Recurse -Force
    }
}
foreach ($FileName in @(
    "episode.json",
    "autovla_closed_loop_loading_approach.mp4",
    "autovla_visual_route_failure_diagnostic.mp4",
    "autovla_phased_mission_attempt.mp4",
    "autovla_supervised_closed_loop.mp4"
)) {
    $File = Join-Path $Output $FileName
    if (Test-Path -LiteralPath $File) {
        Remove-Item -LiteralPath $File -Force
    }
}

Push-Location $Workspace
try {
    & (Join-Path $Root "start_vla_server.ps1")
    $Ready = Join-Path $Ipc "ready"
    if (-not (Test-Path -LiteralPath $Ready)) {
        throw "Persistent AutoVLA server did not create $Ready"
    }
    Write-Host "[closed-loop-vla] Connecting Isaac Lab to the persistent AutoVLA server..."

    $Arguments = @(
        "-p", (Join-Path $Root "run_autovla_closed_loop.py"),
        "--device", "cuda:0",
        "--scene", (Join-Path $Root "closed_loop_scene.json"),
        "--ipc_dir", $Ipc,
        "--output_dir", $Output
    )
    if ($Visible) {
        $Arguments += @("--viz", "kit", "--kit_args=--/app/vulkan=true")
    }
    else {
        $Arguments += "--headless"
    }

    & $IsaacLab @Arguments
    $IsaacExitCode = $LASTEXITCODE

    $EpisodePath = Join-Path $Output "episode.json"
    if (-not (Test-Path -LiteralPath $EpisodePath)) {
        throw "Closed-loop run exited with code $IsaacExitCode and did not produce $EpisodePath"
    }
    $Episode = Get-Content -LiteralPath $EpisodePath -Raw | ConvertFrom-Json

    $VideoName = "autovla_supervised_closed_loop.mp4"
    $Video = Join-Path $Output $VideoName
    & $Ffmpeg -y -framerate 10 `
        -i (Join-Path $Output "frames\frame_%05d.jpg") `
        -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart `
        $Video
    if ($LASTEXITCODE -ne 0) {
        throw "FFmpeg failed with exit code $LASTEXITCODE"
    }
    if ($Episode.status -ne "pass" -or $IsaacExitCode -ne 0) {
        Write-Host "[closed-loop-vla] FAIL - diagnostic video preserved"
        Write-Host "  Reason: $($Episode.termination_reason)"
        Write-Host "  Decisions: $($Episode.control_metrics.vla_decisions)"
        Write-Host "  Position error: $([math]::Round([double]$Episode.goal.position_error_m, 3)) m"
        Write-Host "  Video: $Video"
        throw "VLA did not complete the marked route; see the diagnostic video and $EpisodePath"
    }
    Write-Host "[closed-loop-vla] PASS"
    Write-Host "  Decisions: $($Episode.control_metrics.vla_decisions)"
    Write-Host "  VLA control: $([math]::Round(100.0 * [double]$Episode.control_metrics.vla_control_fraction, 1))%"
    Write-Host "  Position error: $([math]::Round([double]$Episode.goal.position_error_m, 3)) m"
    Write-Host "  Video: $Video"
}
finally {
    Pop-Location
}
