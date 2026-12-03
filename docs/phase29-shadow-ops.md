# Phase 29 — Safe local shadow operations

One opt-in local runner for Phase 22/27 retrospective **verification** and prospective **frozen learned-model issuance**. It does **not** retrain the frozen ridge, change operational predictions, export data to the public Render demo, or add cloud automation.

## Run from the GridWise project root (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_ops status
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
.\.venv\Scripts\python.exe -m gridwise.shadow_ops run
```

- `status` is read-only and network-free; shows next candidate quarter-hour, overlap gate, frozen-model SHA, and evidence counts.
- `verify` downloads published measurements, recalculates both shadow verifiers and Phase 28 overview, and backs up evidence, **without issuing**.
- `run` does the same, then issues **at most one** new immutable learned-model 96-target forecast when eligible. A repeated same-day call is skipped, as is any issuance whose 24-hour target window overlaps another learned issue. **No Phase 22 correction forecast is automatically issued**; it remains a separate previous experiment.

The `run`/`verify` refresh uses the same local Python environment and `.env` `FINGRID_API_KEY` as the existing `python -m gridwise.refresh`. Refresh failure prevents issuance. No network calls are made during `status`. The process uses an exclusive lock `data/live/shadow_ops.lock` to prevent two runner instances; a stale lock is **never** silently deleted after a crash. Inspect running processes and file contents before manual recovery.

The runner backs up the frozen model and all Phase 22/27 immutable snapshot JSON files by **create-exclusive** copy to `data/live/shadow_ops_backups/`, then validates SHA-256 on subsequent runs. Mismatching backups block the entire run. `data/live/shadow_ops_manifest.json` lists source/backup paths and hashes. Each run produces a new, append-only `data/live/shadow_ops_runs/*.json` audit recording refresh success, skip/issue reason and any error. All are excluded from Git by the existing `data/live/*` rule. The backup is on the **same computer**: copy `data/live/shadow_ops_backups/` to a separate drive periodically. Never store `.env` in that backup or Git.

A failure **after** issuance cannot erase the immutable issued forecast. The next run will see it and skip overlapping issuance. If the network fails or the current source is too stale for issuance, the runner fails rather than inventing measurements.

**Research validity:** only Phase 27 is newly issued by this runner. The existing Phase 22 and 27 cohorts still must not be pooled: they were issued at different times. Phase 28 aggregates only complete, nonoverlapping forecasts in each cohort. Incomplete/partial forecasts stay visible but are excluded from aggregate MAE.

## Optional Windows Task Scheduler (do not enable before testing once manually)

Run `status` first; then `verify` to validate the Fingrid connection, and `run` once only when you are ready for a new forecast. For a daily scheduled check, the PowerShell entry point is `scripts/run-shadow-ops.ps1` and writes local console output to `data/live/shadow_ops_task_logs/`. The computer must be awake and connected; missed runs cannot produce retroactive prospective forecasts.

From **Windows PowerShell**, to register an opt-in task running at 18:30 *Windows local time* (only suitable if the Windows timezone is set to Helsinki), run:

```powershell
$script = (Resolve-Path .\scripts\run-shadow-ops.ps1).Path
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -ExecutionPolicy Bypass -File "' + $script + '"')
$trigger = New-ScheduledTaskTrigger -Daily -At '18:30'
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'GridWiseShadowResearch' -Action $action -Trigger $trigger -Settings $settings -Description 'Refresh and issue a nonoverlapping learned residual research shadow forecast'
```

To inspect: `Get-ScheduledTask -TaskName GridWiseShadowResearch`; to remove: `Unregister-ScheduledTask -TaskName GridWiseShadowResearch -Confirm:$false`. Do not enable more than one scheduler/task runner. Run this only on a trusted local computer with your API key stored securely in `.env`, not in scheduled task parameters. The suggested daily time is not a forecast-scoring requirement; it gives approximately one 24h issuance per day if the machine remains on. Scripts will skip unsafe overlaps.

## Safe Git commit

Only the new source, tests, documentation and optional PowerShell script belong in Git. **Do not** stage `data/live/` or generated reports, archives, backups or logs. No `.gitignore` change is required because the existing `data/live/*` exclusion already covers them.
