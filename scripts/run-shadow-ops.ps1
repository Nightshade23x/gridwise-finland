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
# Phase37: retry only an audited pre-issuance missing-anchor failure (task start, +10 min, +20 min).
# All other failures stop immediately; no backfilling or model changes.
& $python -m gridwise.shadow_retry run --attempts 3 --delay-minutes 10 *> $log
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
# Recompute matched 15-minute residual diagnostics only after archived evidence evaluation.
& $python -m gridwise.forecast_errors report *>> $log
$errorsExit = $LASTEXITCODE
# Phase 35: read-only per-issue correction failure explanations from immutable archives.
& $python -m gridwise.correction_failure report *>> $log
$failureExit = $LASTEXITCODE
# Phase36: score sealed cautious candidate sidecars on identical completed target windows.
& $python -m gridwise.guarded_candidate report *>> $log
$candidateExit = $LASTEXITCODE
# Phase 38: presentation-only longitudinal cautious candidate evaluation.
& $python -m gridwise.cautious_timeline report *>> $log
$cautiousTimelineExit = $LASTEXITCODE
# Phase 39: fixed-threshold warnings derived from saved contemporaneous Phase 38 reports.
& $python -m gridwise.forecast_alerts report *>> $log
$alertsExit = $LASTEXITCODE
if ($opsExit -ne 0) {
    Write-Error "Shadow operations/retry failed (exit $opsExit). Health inspection attempted; see $log"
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
if ($errorsExit -ne 0) {
    Write-Error "Prospective forecast-error diagnostics failed (exit $errorsExit). See $log"
    exit $errorsExit
}
if ($failureExit -ne 0) {
    Write-Error "Prospective correction-failure analysis failed (exit $failureExit). See $log"
    exit $failureExit
}
if ($candidateExit -ne 0) {
    Write-Error "Prospective cautious candidate evaluation failed (exit $candidateExit). See $log"
    exit $candidateExit
}
if ($cautiousTimelineExit -ne 0) {
    Write-Error "Prospective cautious timeline failed (exit $cautiousTimelineExit). See $log"
    exit $cautiousTimelineExit
}
if ($alertsExit -ne 0) {
    Write-Error "Prospective forecast alert report failed (exit $alertsExit). See $log"
    exit $alertsExit
}

# Phase 40: audit the blend's baseline level-vs-shape errors and historical lag components.
# This is read-only except the replaceable diagnostics and never changes frozen models.
& $python -m gridwise.baseline_attribution report *>> $log
$baselineAttributionExit = $LASTEXITCODE
if ($baselineAttributionExit -ne 0) {
    Write-Error "Prospective baseline attribution failed (exit $baselineAttributionExit). See $log"
    exit $baselineAttributionExit
}
Write-Output "Shadow operations, health and research diagnostics through Phase 40 completed. See $log"
