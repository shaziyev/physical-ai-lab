param(
    [int]$StartupTimeoutMinutes = 8,
    [string]$AutoVlaRoot = $env:AUTOVLA_ROOT
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath((Split-Path -Parent $MyInvocation.MyCommand.Path))
$RepositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $Root "..\..\.."))
if ([string]::IsNullOrWhiteSpace($AutoVlaRoot)) {
    $AutoVlaRoot = Join-Path (Split-Path -Parent $RepositoryRoot) "autovla_experiment"
}
$Experiment = [System.IO.Path]::GetFullPath($AutoVlaRoot)
$Ipc = Join-Path $Root "closed_loop_ipc"
$LogDirectory = Join-Path $Root "results\vla_server"
$PidFile = Join-Path $Ipc "server.pid"
$ReadyFile = Join-Path $Ipc "ready"
$StopFile = Join-Path $Ipc "stop"
$Stdout = Join-Path $LogDirectory "model_server.log"
$Stderr = Join-Path $LogDirectory "model_server.err.log"

foreach ($Required in @(
    (Join-Path $Experiment "episode_model_server.py"),
    (Join-Path $Experiment "models\checkpoint\AutoVLA_PDMS_89.ckpt")
)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required VLA server path is missing: $Required"
    }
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

$ExperimentWsl = Convert-ToWslPath $Experiment
$IpcWsl = Convert-ToWslPath $Ipc
New-Item -ItemType Directory -Force -Path $Ipc, $LogDirectory | Out-Null

function Get-PersistentVlaProcess {
    if (-not (Test-Path -LiteralPath $PidFile)) {
        return $null
    }
    $ServerProcessId = 0
    $PidText = (Get-Content -LiteralPath $PidFile -Raw).Trim()
    if (-not [int]::TryParse($PidText, [ref]$ServerProcessId)) {
        return $null
    }
    $Candidate = Get-CimInstance Win32_Process -Filter "ProcessId = $ServerProcessId" -ErrorAction SilentlyContinue
    if (
        $null -eq $Candidate -or
        $Candidate.CommandLine -notlike "*episode_model_server.py*"
    ) {
        return $null
    }
    return Get-Process -Id $ServerProcessId -ErrorAction SilentlyContinue
}

$Server = Get-PersistentVlaProcess
if ($null -ne $Server) {
    $Deadline = [DateTime]::UtcNow.AddMinutes($StartupTimeoutMinutes)
    while (-not (Test-Path -LiteralPath $ReadyFile)) {
        $Server.Refresh()
        if ($Server.HasExited) {
            throw "The persistent VLA server exited before becoming ready. See $Stdout and $Stderr"
        }
        if ([DateTime]::UtcNow -gt $Deadline) {
            throw "Timed out waiting for the persistent VLA server. See $Stdout and $Stderr"
        }
        Start-Sleep -Milliseconds 500
    }
    Write-Host "[vla-server] Reusing loaded AutoVLA server (PID $($Server.Id))."
    return
}

$ResolvedIpc = [System.IO.Path]::GetFullPath($Ipc)
if (-not $ResolvedIpc.StartsWith($Root + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to clean server IPC outside the scene folder: $ResolvedIpc"
}
Get-ChildItem -LiteralPath $ResolvedIpc -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^(ready|stop|server\.pid|request_.*\.json|response_.*\.json)$' } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }
foreach ($Log in @($Stdout, $Stderr)) {
    if (Test-Path -LiteralPath $Log) {
        Remove-Item -LiteralPath $Log -Force
    }
}

Write-Host "[vla-server] Loading AutoVLA_PDMS_89.ckpt once..."
$Server = Start-Process -FilePath "wsl.exe" `
    -ArgumentList @(
        "--cd", $ExperimentWsl, "--",
        ".venv/bin/python", "episode_model_server.py",
        "--ipc-dir", $IpcWsl
    ) `
    -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr `
    -WindowStyle Hidden -PassThru
Set-Content -LiteralPath $PidFile -Value $Server.Id

$Deadline = [DateTime]::UtcNow.AddMinutes($StartupTimeoutMinutes)
while (-not (Test-Path -LiteralPath $ReadyFile)) {
    $Server.Refresh()
    if ($Server.HasExited) {
        throw "Persistent VLA server exited during startup. See $Stdout and $Stderr"
    }
    if ([DateTime]::UtcNow -gt $Deadline) {
        throw "Timed out loading AutoVLA. See $Stdout and $Stderr"
    }
    Start-Sleep -Milliseconds 500
}
Write-Host "[vla-server] READY (PID $($Server.Id)); subsequent Isaac Lab runs will reuse it."
