param(
    [string]$IsaacLab = $env:ISAACLAB_BAT,
    [string]$Ffmpeg = "ffmpeg.exe",
    [int]$Checkpoint = 17000,
    [int]$Port = 8000,
    [ValidateSet(20, 21, 22, 25)]
    [int]$CycleHorizon = 25,
    [switch]$Visible
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath((Split-Path -Parent $MyInvocation.MyCommand.Path))
$Workspace = [System.IO.Path]::GetFullPath((Join-Path $Root "..\..\.."))
if ([string]::IsNullOrWhiteSpace($IsaacLab)) {
    $IsaacLab = "isaaclab.bat"
}
$Runner = Join-Path $Root "run_three_cycle_excavator_vla.py"
$ServerScript = Join-Path $Workspace "models\mathscavator9000\student_vla_pi05\serve_phase3_checkpoint_wsl.sh"
$Estimator = Join-Path $Workspace "models\mathscavator9000\student_vla_pi05\artifacts\bed_xy_estimator_v5_calibrated.pt"
$HorizonTag = "h$CycleHorizon"
$Output = Join-Path $Root "results\seamless_three_cycle_excavator_$HorizonTag"
$VideoName = "excavator_vla_three_cycles_$HorizonTag.mp4"
$ServerLog = Join-Path $Output "policy_server.log"
$ServerErrorLog = Join-Path $Output "policy_server.err.log"
$Server = $null
$Prompt = "Perform one excavation cycle and load the haul truck, then immediately perform the same dig, swing, dump, and return cycle two more times."

foreach ($Required in @($Runner, $ServerScript, $Estimator)) {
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
foreach ($FolderName in @("frames")) {
    $Folder = Join-Path $Output $FolderName
    if (Test-Path -LiteralPath $Folder) {
        Remove-Item -LiteralPath $Folder -Recurse -Force
    }
}
foreach ($FileName in @("episode.json", $VideoName, "policy_server.log", "policy_server.err.log")) {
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
    wsl.exe -d Ubuntu -- pkill -f serve_policy.py 2>$null | Out-Null
    Start-Sleep -Seconds 4
    Write-Host "[three-cycle-vla] Loading pi0.5 checkpoint $Checkpoint..."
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
            throw "pi0.5 policy server exited during startup. See $ServerLog and $ServerErrorLog"
        }
        if ([DateTime]::UtcNow -gt $Deadline) {
            throw "Timed out while loading pi0.5 checkpoint $Checkpoint"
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
        "--cycle_horizon_s", "$CycleHorizon",
        "--execution_horizon", "8",
        "--success_mass_per_cycle_kg", "500",
        "--transition_duration_s", "5",
        "--transition_settle_s", "0.6",
        "--transition_max_action", "0.70",
        "--bed_xy_estimator", $Estimator,
        "--output_dir", $Output,
        "--video_name", $VideoName
    )
    if ($Visible) {
        $Arguments += @("--viz", "kit", "--kit_args=--/app/vulkan=true")
    }
    else {
        $Arguments += @("--viz", "none")
    }
    & $IsaacLab @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Three-cycle Isaac Lab VLA run failed with exit code $LASTEXITCODE"
    }

    $EpisodePath = Join-Path $Output "episode.json"
    if (-not (Test-Path -LiteralPath $EpisodePath)) {
        throw "Runner did not produce $EpisodePath"
    }
    $Episode = Get-Content -LiteralPath $EpisodePath -Raw | ConvertFrom-Json
    if ($Episode.status -ne "pass") {
        throw "Episode status is $($Episode.status); see $EpisodePath"
    }

    $Video = Join-Path $Output $VideoName
    & $Ffmpeg -y -framerate 10 `
        -i (Join-Path $Output "frames\frame_%05d.jpg") `
        -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart `
        $Video
    if ($LASTEXITCODE -ne 0) {
        throw "FFmpeg failed with exit code $LASTEXITCODE"
    }
    Write-Host "[three-cycle-vla] PASS"
    Write-Host "  Completed cycles: 3/3"
    Write-Host "  New truck-bed mass: $([math]::Round([double]$Episode.total_new_mass_kg, 1)) kg"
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
