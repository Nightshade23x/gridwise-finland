# Optional Windows Task Scheduler entry point (register task separately).
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location $project
$python = Join-Path $project '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "GridWise Python environment is missing: $python" }
$logDir = Join-Path $project 'data\live\shadow_ops_task_logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$log = Join-Path $logDir "run-$stamp.txt"
& $python -m gridwise.shadow_ops run *> $log
$opsExit = $LASTEXITCODE
# Even after an operations failure, preserve a fresh passive diagnostic.
& $python -m gridwise.shadow_health report *>> $log
$healthExit = $LASTEXITCODE
if ($opsExit -ne 0) {
    Write-Error "Shadow operations failed (exit $opsExit). Health inspection attempted; see $log"
    exit $opsExit
}
if ($healthExit -ne 0) {
    Write-Error "Shadow health inspection failed (exit $healthExit). See $log"
    exit $healthExit
}
Write-Output "Shadow operations and health inspection completed. See $log"
