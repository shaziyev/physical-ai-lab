param(
    [string]$IsaacLab = $env:ISAACLAB_BAT,
    [string]$Ffmpeg = "ffmpeg.exe",
    [int]$Checkpoint = 17000,
    [int]$Port = 8000,
    [int]$Width = 1920,
    [int]$Height = 1080,
    [switch]$Visible
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath(
    (Split-Path -Parent $MyInvocation.MyCommand.Path)
)
$Launcher = Join-Path $Root "run_full_site_episode.ps1"

& $Launcher `
    -IsaacLab $IsaacLab `
    -Ffmpeg $Ffmpeg `
    -Checkpoint $Checkpoint `
    -Port $Port `
    -VisualFps 60 `
    -Width $Width `
    -Height $Height `
    -Visible:$Visible
exit $LASTEXITCODE
