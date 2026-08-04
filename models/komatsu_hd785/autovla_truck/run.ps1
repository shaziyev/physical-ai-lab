param(
    [string]$IsaacLab = $env:ISAACLAB_BAT,
    [string]$AutoVlaRoot = $env:AUTOVLA_ROOT,
    [string]$Ffmpeg = "ffmpeg.exe",
    [switch]$Visible
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath((Split-Path -Parent $MyInvocation.MyCommand.Path))
$Workspace = [System.IO.Path]::GetFullPath((Join-Path $Root "..\..\.."))
if ([string]::IsNullOrWhiteSpace($IsaacLab)) {
    $IsaacLab = "isaaclab.bat"
}
if ([string]::IsNullOrWhiteSpace($AutoVlaRoot)) {
    $AutoVlaRoot = Join-Path (Split-Path -Parent $Workspace) "autovla_experiment"
}
$Experiment = [System.IO.Path]::GetFullPath($AutoVlaRoot)
$Ipc = Join-Path $Root "episode_ipc"
$Output = Join-Path $Root "results\final"
$Server = $null

if (-not (Test-Path -LiteralPath $IsaacLab) -and $null -eq (Get-Command $IsaacLab -ErrorAction SilentlyContinue)) {
    throw "Isaac Lab launcher was not found: $IsaacLab. Set ISAACLAB_BAT or pass -IsaacLab."
}
foreach ($Required in @(
    (Join-Path $Root "run_autovla_scene.py"),
    (Join-Path $Root "scene.json"),
    (Join-Path $Experiment "episode_model_server.py"),
    (Join-Path $Experiment "models\checkpoint\AutoVLA_PDMS_89.ckpt")
)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required path is missing: $Required"
    }
}
if ($null -eq (Get-Command $Ffmpeg -ErrorAction SilentlyContinue)) {
    throw "FFmpeg was not found: $Ffmpeg"
}
if ($null -eq (Get-Command "wsl.exe" -ErrorAction SilentlyContinue)) {
    throw "WSL was not found; it is required to run the external AutoVLA server."
}

function Convert-ToWslPath {
    param([Parameter(Mandatory = $true)][string]$WindowsPath)

    $Converted = & wsl.exe --exec wslpath -a ([System.IO.Path]::GetFullPath($WindowsPath))
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($Converted)) {
        throw "Could not convert Windows path for WSL: $WindowsPath"
    }
    return $Converted.Trim()
}

New-Item -ItemType Directory -Force -Path $Ipc, $Output | Out-Null
$ResolvedIpc = [System.IO.Path]::GetFullPath($Ipc)
if (-not $ResolvedIpc.StartsWith($Root + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to clean IPC files outside the scene folder: $ResolvedIpc"
}
Get-ChildItem -LiteralPath $ResolvedIpc -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^(ready|stop|request_.*\.json|response_.*\.json)$' } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }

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
foreach ($FileName in @("episode.json", "prompt_search.json", "autovla_truck_left_loading.mp4", "model_server.log", "model_server.err.log")) {
    $File = Join-Path $Output $FileName
    if (Test-Path -LiteralPath $File) {
        Remove-Item -LiteralPath $File -Force
    }
}

$Stdout = Join-Path $Output "model_server.log"
$Stderr = Join-Path $Output "model_server.err.log"
$ExperimentWsl = Convert-ToWslPath $Experiment
$IpcWsl = Convert-ToWslPath $Ipc

Push-Location $Workspace
try {
    Write-Host "[autovla-truck] Loading AutoVLA_PDMS_89.ckpt in WSL..."
    $Server = Start-Process -FilePath "wsl.exe" `
        -ArgumentList @(
            "--cd", $ExperimentWsl, "--",
            ".venv/bin/python", "episode_model_server.py",
            "--ipc-dir", $IpcWsl
        ) `
        -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr `
        -WindowStyle Hidden -PassThru

    $Ready = Join-Path $Ipc "ready"
    $Deadline = [DateTime]::UtcNow.AddMinutes(8)
    while (-not (Test-Path -LiteralPath $Ready)) {
        $Server.Refresh()
        if ($Server.HasExited) {
            throw "AutoVLA model server exited during startup. See $Stdout and $Stderr"
        }
        if ([DateTime]::UtcNow -gt $Deadline) {
            throw "Timed out while loading AutoVLA. See $Stdout and $Stderr"
        }
        Start-Sleep -Milliseconds 500
    }

    $Arguments = @(
        "-p", (Join-Path $Root "run_autovla_scene.py"),
        "--device", "cuda:0",
        "--scene", (Join-Path $Root "scene.json"),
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
    if ($LASTEXITCODE -ne 0) {
        throw "Isaac Lab AutoVLA scene failed with exit code $LASTEXITCODE"
    }

    $EpisodePath = Join-Path $Output "episode.json"
    if (-not (Test-Path -LiteralPath $EpisodePath)) {
        throw "Scene did not produce $EpisodePath"
    }
    $Episode = Get-Content -LiteralPath $EpisodePath -Raw | ConvertFrom-Json
    if ($Episode.status -ne "pass") {
        throw "Episode status is $($Episode.status); see $EpisodePath"
    }

    $Video = Join-Path $Output "autovla_truck_left_loading.mp4"
    & $Ffmpeg -y -framerate 10 `
        -i (Join-Path $Output "frames\frame_%05d.jpg") `
        -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart `
        $Video
    if ($LASTEXITCODE -ne 0) {
        throw "FFmpeg failed with exit code $LASTEXITCODE"
    }
    if (-not (Test-Path -LiteralPath $Video) -or (Get-Item -LiteralPath $Video).Length -eq 0) {
        throw "Video was not created: $Video"
    }
    Write-Host "[autovla-truck] PASS"
    Write-Host "  Prompt: $($Episode.selected_prompt)"
    Write-Host "  Position error: $($Episode.goal.position_error_m) m"
    Write-Host "  Yaw error: $($Episode.goal.yaw_error_deg) deg"
    Write-Host "  Video: $Video"
}
finally {
    Set-Content -LiteralPath (Join-Path $Ipc "stop") -Value "stop"
    if ($null -ne $Server -and -not $Server.HasExited) {
        if (-not $Server.WaitForExit(15000)) {
            Stop-Process -Id $Server.Id -Force
        }
    }
    Pop-Location
}
