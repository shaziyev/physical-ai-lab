$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath((Split-Path -Parent $MyInvocation.MyCommand.Path))
$Ipc = Join-Path $Root "closed_loop_ipc"
$PidFile = Join-Path $Ipc "server.pid"
$ReadyFile = Join-Path $Ipc "ready"
$StopFile = Join-Path $Ipc "stop"

if (-not (Test-Path -LiteralPath $PidFile)) {
    Write-Host "[vla-server] No managed persistent server is recorded."
    return
}
$ServerProcessId = 0
$PidText = (Get-Content -LiteralPath $PidFile -Raw).Trim()
if (-not [int]::TryParse($PidText, [ref]$ServerProcessId)) {
    throw "Invalid VLA server PID file: $PidFile"
}
$Server = Get-Process -Id $ServerProcessId -ErrorAction SilentlyContinue
if ($null -ne $Server) {
    Set-Content -LiteralPath $StopFile -Value "stop"
    if (-not $Server.WaitForExit(20000)) {
        $Candidate = Get-CimInstance Win32_Process -Filter "ProcessId = $ServerProcessId" -ErrorAction SilentlyContinue
        if (
            $null -ne $Candidate -and
            $Candidate.CommandLine -like "*episode_model_server.py*"
        ) {
            Stop-Process -Id $ServerProcessId -Force
        }
    }
}
foreach ($ControlFile in @($PidFile, $ReadyFile, $StopFile)) {
    if (Test-Path -LiteralPath $ControlFile) {
        Remove-Item -LiteralPath $ControlFile -Force
    }
}
Write-Host "[vla-server] Persistent AutoVLA server stopped."
