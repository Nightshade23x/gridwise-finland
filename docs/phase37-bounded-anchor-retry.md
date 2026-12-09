# Phase 37 — Bounded, audited retries for delayed Fingrid anchor readings

## Why this change

On 2026-12-08 the `GridWiseShadowResearch` scheduled task ended with exit code 1. Its Phase 29 audit identified the exact cause: `ValueError: Insufficient available anchor observations`. The refresh command had finished, but too few of the *actually available* recent observations supported the six-hour residual anchor. This is a safe failure: the runner did not issue a forecast. **Do not loosen the anchor minimum, fill missing values, or pretend a retrospective forecast was issued.**

Phase 37 adds a narrow retry wrapper to the *existing* 18:00 Windows task. It does not change the frozen Phase 27 model, Phase 36 cautious policy, original forecast snapshots, backup formats, evaluation methods, or any production endpoints.

## Scheduled behavior

The existing `scripts/run-shadow-ops.ps1` now executes:

```powershell
& $python -m gridwise.shadow_retry run --attempts 3 --delay-minutes 10 *> $log
```

A successful run finishes immediately. On the exact audited pre-issuance insufficient-anchor exception, the script can retry **at most twice**, ten minutes apart: a normally started task checks about **18:00, 18:10 and 18:20 Helsinki local time**. Each attempt is a **new Phase 29 run** that refreshes Fingrid, rechecks all original/model/sidecar fingerprints, validates all local backups and issuance constraints, and (if eligible and enough true readings are present) creates the original Phase 27 forecast and its companion Phase 36 sidecar.

An attempt can retry **only if all of these are true**:

- The exception is exactly `ValueError: Insufficient available anchor observations`.
- Exactly one *new* Phase 29 JSON audit confirms `status=failed`, `refresh=ok`, `issue=not_attempted`, and neither an original nor cautious archive path was written.
- The original Phase 22/27 snapshots, Phase 36 sidecars, and frozen model are unchanged during the failed attempt.
- The original Phase 29 nonoverlap and one-per-Finland-day gate continues to permit an issuance.
- The retry remains on the same Finland calendar day and the bounded attempt budget remains.

No retry is permitted for an API/network failure, archive or backup corruption, wrong model hash, lock conflict, missing 48h/7d baselines, general stale/invalid input, a post-issuance error, a changed eligibility gate, a missing audit, or a previous attempt that changed evidence. Those errors fail the task with a **nonzero** result. The ordinary original fail-closed checks still apply to every attempt.

**Important:** this will not fix an extended Fingrid outage. If the required source remains unavailable at the final attempt, the scheduled task fails and the exception is logged. It will not fabricate a missed day's forecast. The laptop must stay powered on, awake, connected and signed into the Windows account for the configured interactive task to run and retry. Sleep/shutdown can interrupt the sequence; `StartWhenAvailable` does not reproduce issuance-time information retroactively.

## Read-only inspection

From the project directory in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_retry status
Get-ScheduledTaskInfo -TaskName 'GridWiseShadowResearch' |
    Select-Object LastRunTime, NextRunTime, LastTaskResult
```

`status` is read-only and shows the latest recorded retry run, if any. It is safe to run before 18:00. Do **not** use `run` simply to check status: a live run can issue new immutable predictions.

For debugging, inspect the latest `data/live/shadow_retry_runs/*.json` (one append-only summary per execution), `data/live/shadow_ops_runs/*.json` (one original Phase 29 audit per actual attempt), and `data/live/shadow_ops_task_logs/*.txt` (the PowerShell scheduled task log). `status=ok` with a skipped issuance is possible and expected for a repeated or overlapping run. `status=failed` has a terminal reason and last error.

The existing PowerShell entry point **continues** its Phase 30–36 passive diagnostics after the retry wrapper returns. If the wrapper fails after its retry budget, the PowerShell script returns a nonzero exit code so Task Scheduler shows failure rather than a false green status. These local audit files are covered by `data/live/*` in `.gitignore` and must not be committed.

## Installation and verification

Install the Phase 37 patch (one new runner, one scheduled-task script update, corresponding tests and this document). Run:

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.shadow_retry status
Get-ScheduledTask -TaskName 'GridWiseShadowResearch' | Select-Object TaskName, State
```

The updated script is at the **same path** already referenced by Windows Task Scheduler, so no task re-registration or schedule change is needed. The existing trigger remains 18:00, not 18:30. No Docker rebuild is needed.

If you do manually test `Start-ScheduledTask`, recognize that it is a **real production-research issuance** and could save a new immutable forecast. Prefer waiting for the normal scheduled run and reviewing its logs. A manual `gridwise.shadow_ops verify` is also safe regarding new issuances but does refresh measurements.

## Evidence limitations

Every completed forecast must still have been created before its target readings were available. Failure windows are recorded as missing; there is no historical backfill and no false equality between 15-minute observations and independent daily trials. New Phase 36 results remain exploratory because the cautious rule was selected after inspecting earlier failures. Export sealed evidence off-device with Phase 33 when appropriate.
