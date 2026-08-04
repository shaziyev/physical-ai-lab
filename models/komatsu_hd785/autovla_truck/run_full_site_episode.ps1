param(
    [string]$IsaacLab = $env:ISAACLAB_BAT,
    [string]$Ffmpeg = "ffmpeg.exe",
    [int]$Checkpoint = 17000,
    [int]$Port = 8000,
    [ValidateSet(10, 60)]
    [int]$VisualFps = 10,
    [int]$Width = 1280,
    [int]$Height = 720,
    [switch]$Visible
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath((Split-Path -Parent $MyInvocation.MyCommand.Path))
$Workspace = [System.IO.Path]::GetFullPath((Join-Path $Root "..\..\.."))
if ([string]::IsNullOrWhiteSpace($IsaacLab)) {
    $IsaacLab = "isaaclab.bat"
}
$Runner = Join-Path $Root "run_three_cycle_excavator_vla.py"
$Scene = Join-Path $Root "closed_loop_scene.json"
$TruckIpc = Join-Path $Root "closed_loop_ipc"
$ServerScript = Join-Path $Workspace "models\mathscavator9000\student_vla_pi05\serve_phase3_checkpoint_wsl.sh"
$Estimator = Join-Path $Workspace "models\mathscavator9000\student_vla_pi05\artifacts\bed_xy_estimator_v5_calibrated.pt"
$OutputName = if ($VisualFps -eq 60) {
    "full_site_continuous_60hz"
}
else {
    "full_site_continuous"
}
$Output = Join-Path $Root "results\$OutputName"
$VideoName = if ($VisualFps -eq 60) {
    "autovla_continuous_arrive_load_reverse_dump_60fps.mp4"
}
else {
    "autovla_continuous_arrive_load_reverse_dump.mp4"
}
$Video = Join-Path $Output $VideoName
$ServerLog = Join-Path $Output "excavator_policy_server.log"
$ServerErrorLog = Join-Path $Output "excavator_policy_server.err.log"
$Server = $null
$Prompt = "Perform one excavation cycle and load the haul truck, then immediately perform the same dig, swing, dump, and return cycle two more times."

foreach ($Required in @(
    $Runner,
    $Scene,
    $ServerScript,
    $Estimator,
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

New-Item -ItemType Directory -Force -Path $Output | Out-Null
$ResolvedOutput = [System.IO.Path]::GetFullPath($Output)
if (-not $ResolvedOutput.StartsWith($Root + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Output directory must remain inside the scene folder: $ResolvedOutput"
}
foreach ($FolderName in @("frames", "truck_inputs", "truck_decisions")) {
    $Folder = Join-Path $Output $FolderName
    if (Test-Path -LiteralPath $Folder) {
        Remove-Item -LiteralPath $Folder -Recurse -Force
    }
}
foreach ($FileName in @(
    "episode.json",
    $VideoName,
    "excavator_policy_server.log",
    "excavator_policy_server.err.log"
)) {
    $File = Join-Path $Output $FileName
    if (Test-Path -LiteralPath $File) {
        Remove-Item -LiteralPath $File -Force
    }
}

function Test-PolicyPort {
    try {
        $Client = New-Object System.Net.Sockets.TcpClient
        $Async = $Client.BeginConnect("127.0.0.1", $Port, $null, $null)
        $Connected = $Async.AsyncWaitHandle.WaitOne(1000, $false) -and $Client.Connected
        $Client.Close()
        return $Connected
    }
    catch {
        return $false
    }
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

Push-Location $Workspace
try {
    & (Join-Path $Root "start_vla_server.ps1")
    if (-not (Test-Path -LiteralPath (Join-Path $TruckIpc "ready"))) {
        throw "Persistent truck AutoVLA server is not ready"
    }

    wsl.exe -d Ubuntu -- pkill -f serve_policy.py 2>$null | Out-Null
    Start-Sleep -Seconds 3
    Write-Host "[full-site] Loading excavator pi0.5 checkpoint $Checkpoint..."
    $Server = Start-Process -FilePath "wsl.exe" `
        -ArgumentList @(
            "-d", "Ubuntu", "--", "bash",
            $ServerScriptWsl,
            "$Checkpoint", "$Port"
        ) `
        -RedirectStandardOutput $ServerLog `
        -RedirectStandardError $ServerErrorLog `
        -WindowStyle Hidden -PassThru

    $Deadline = [DateTime]::UtcNow.AddMinutes(15)
    while (-not (Test-PolicyPort)) {
        $Server.Refresh()
        if ($Server.HasExited) {
            throw "Excavator policy server exited during startup; see $ServerLog"
        }
        if ([DateTime]::UtcNow -gt $Deadline) {
            throw "Timed out loading excavator checkpoint $Checkpoint"
        }
        Start-Sleep -Seconds 2
    }

    $Arguments = @(
        "-p", $Runner,
        "--device", "cuda:0",
        "--host", "127.0.0.1",
        "--port", "$Port",
        "--checkpoint_label", "$Checkpoint",
        "--prompt", $Prompt,
        "--cycles", "3",
        "--cycle_horizon_s", "25",
        "--execution_horizon", "8",
        "--success_mass_per_cycle_kg", "100",
        "--full_site_total_mass_kg", "1500",
        "--transition_duration_s", "5",
        "--transition_settle_s", "0.6",
        "--transition_max_action", "0.70",
        "--bed_xy_estimator", $Estimator,
        "--output_dir", $Output,
        "--video_name", $VideoName,
        "--visual_fps", "$VisualFps",
        "--width", "$Width",
        "--height", "$Height",
        "--full_site_episode",
        "--truck_ipc_dir", $TruckIpc,
        "--scene", $Scene
    )
    if ($Visible) {
        $Arguments += @("--viz", "kit", "--kit_args=--/app/vulkan=true")
    }
    else {
        $Arguments += @("--viz", "none")
    }

    & $IsaacLab @Arguments
    $IsaacExitCode = $LASTEXITCODE

    $Frames = Get-ChildItem -LiteralPath (Join-Path $Output "frames") -Filter "frame_*.jpg" -ErrorAction SilentlyContinue
    if ($Frames.Count -gt 0) {
        & $Ffmpeg -y -framerate $VisualFps `
            -i (Join-Path $Output "frames\frame_%05d.jpg") `
            -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart `
            $Video
        if ($LASTEXITCODE -ne 0) {
            throw "FFmpeg failed with exit code $LASTEXITCODE"
        }
    }

    $EpisodePath = Join-Path $Output "episode.json"
    if (-not (Test-Path -LiteralPath $EpisodePath)) {
        throw "Full-site runner exited with code $IsaacExitCode without an episode manifest"
    }
    $Episode = Get-Content -LiteralPath $EpisodePath -Raw | ConvertFrom-Json
    if ($IsaacExitCode -ne 0 -or $Episode.status -ne "pass") {
        throw "Full-site episode failed; diagnostic frames/video are preserved in $Output"
    }
    Write-Host "[full-site] PASS"
    Write-Host "  Frames: $($Episode.recorded_frames)"
    Write-Host "  Loaded mass: $([math]::Round([double]$Episode.loading.new_mass_kg, 1)) kg"
    Write-Host "  Cargo: $($Episode.dump.cargo_before) -> $($Episode.dump.cargo_after) grains"
    Write-Host "  Video: $Video"
    Write-Host "  Episode: $EpisodePath"
}
finally {
    wsl.exe -d Ubuntu -- pkill -f serve_policy.py 2>$null | Out-Null
    if ($null -ne $Server -and -not $Server.HasExited) {
        if (-not $Server.WaitForExit(10000)) {
            Stop-Process -Id $Server.Id -Force
        }
    }
    Pop-Location
}
