[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateRange(1, 10000)]
    [int]$Episodes = 60,

    [ValidateRange(0, 65535)]
    [int]$Port = 8765,

    [string]$Device = "cuda:0",

    [string]$IsaacLab = "isaaclab.bat",

    [ValidateRange(0.0, 1.0)]
    [double]$RampElevationRangeM = 0.25,

    [switch]$TestStones,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArguments
)

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$Recorder = Join-Path $ProjectRoot "data_pipeline\mathscavator9000\teleop\teleop_collect.py"

if (Test-Path -LiteralPath $IsaacLab -PathType Leaf) {
    $IsaacLabLauncher = (Resolve-Path -LiteralPath $IsaacLab).Path
}
else {
    $IsaacLabCommand = Get-Command $IsaacLab -ErrorAction SilentlyContinue
    if ($null -eq $IsaacLabCommand) {
        throw "Isaac Lab launcher was not found as a file or command: $IsaacLab"
    }
    $IsaacLabLauncher = $IsaacLabCommand.Source
}

$LaunchArgs = @(
    "-p", $Recorder,
    "--viz", "none",
    "--device", $Device,
    "--browser",
    "--browser_port", "$Port",
    "--randomize_scene",
    "--ramp_elevation_range_m", "$RampElevationRangeM",
    "--collection_episodes", "$Episodes"
)

if ($TestStones) {
    $LaunchArgs += "--test_stones"
}
if ($ExtraArguments) {
    $LaunchArgs += $ExtraArguments
}

& $IsaacLabLauncher @LaunchArgs
exit $LASTEXITCODE
