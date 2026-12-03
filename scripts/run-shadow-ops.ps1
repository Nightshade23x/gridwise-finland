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
$exit = $LASTEXITCODE
if ($exit -ne 0) {
    Write-Error "Shadow operations failed (exit $exit). See $log"
    exit $exit
}
Write-Output "Shadow operations completed. See $log"
