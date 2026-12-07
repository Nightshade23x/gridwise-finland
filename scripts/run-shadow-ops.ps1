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
# Preserve a separate, read-only paired evidence diagnostic after Phase 28 verification.
& $python -m gridwise.evidence_quality report *>> $log
$evidenceExit = $LASTEXITCODE
# Rebuild the saved Phase 32 longitudinal presentation from Phase 31 outputs.
& $python -m gridwise.evidence_timeline report *>> $log
$timelineExit = $LASTEXITCODE
if ($opsExit -ne 0) {
    Write-Error "Shadow operations failed (exit $opsExit). Health inspection attempted; see $log"
    exit $opsExit
}
if ($healthExit -ne 0) {
    Write-Error "Shadow health inspection failed (exit $healthExit). See $log"
    exit $healthExit
}
if ($evidenceExit -ne 0) {
    Write-Error "Prospective evidence diagnostic failed (exit $evidenceExit). See $log"
    exit $evidenceExit
}
if ($timelineExit -ne 0) {
    Write-Error "Prospective longitudinal timeline diagnostic failed (exit $timelineExit). See $log"
    exit $timelineExit
}
Write-Output "Shadow operations, health, evidence and longitudinal timeline completed. See $log"
