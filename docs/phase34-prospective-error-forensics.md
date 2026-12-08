# Phase 34 — Prospective forecast-error forensics

**Goal:** inspect *where* the frozen prospective forecasts succeed or fail, not yet develop, fit, select or deploy a different model. The program independently reconstructs signed per-target errors from the content-addressed, immutable Phase 22 and 27 forecast snapshots and the locally refreshed Fingrid measurements. It cross-checks its MAE/RMSE/bias with the previously saved Phase 28 overview at the **full-day and four six-hour horizons**. On a disagreement, **nothing is published**.

## Windows installation

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
Expand-Archive "$env:USERPROFILE\Downloads\gridwise-phase34-prospective-error-forensics.zip" -DestinationPath . -Force
.\.venv\Scripts\python.exe -m pytest -q
```

Expected in an otherwise matching repo: **339 passing tests**. No additional Python dependencies, service deployments or changes to `.env` are needed.

## Generate your real diagnostic

Phase 28 must already have been regenerated against the same `data/live/consumption_recent.csv` file. Phase 29's `verify` mode refreshes and verifies existing forecasts and **never issues a new prediction**.

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
.\.venv\Scripts\python.exe -m gridwise.forecast_errors status
.\.venv\Scripts\python.exe -m gridwise.forecast_errors report
```

`status` is read-only. `report` is also read-only **with respect to evidence and forecasting state**, writing only replaceable outputs:

- `data/live/forecast_error_diagnostic.json` — separate Phase 22 and 27 cohort summaries, daily mean MAE/bias, worst five targets, MAE above 1,000 MW counts, 0–6/6–12/12–18/18–24 h performance, and 00–06/06–12/12–18/18–24 Finland local clock bands. Includes matched candidate-vs-reference daily MAE changes for each horizon and clock band.
- `data/model_outputs/forecast_error_rows.csv` — one row per **completed and nonoverlapping** 15-minute forecast target, **per method**, containing observed consumption, predicted consumption, signed residual (`predicted - actual`), absolute residual, issue/forecast identity, UTC/Finland time, lead-time horizon and local clock band.

Both destinations are already ignored by Git. Never commit generated CSV/JSON, frozen model files, original archives, secrets or backups.

For an initial review, share the JSON report and optionally a few CSV rows; it is unnecessary to upload the entire CSV if it is large. The report is current only if the saved Phase 28 overview was generated no more than 36 hours previously. An older valid overview is reported as `stale_overview`; a changed measurement file or archived prediction causes a hard failure and requires a **new Phase 29 `verify`**, not a model refit.

## Guardrails and interpretation

- **No new forecast creation, retraining or algorithm promotion.** The frozen learned-model SHA-256 must match every learned archive. Phase 22/27 issue identities, content-addressed filenames and archive inventories must match Phase 28.
- **Exactly 96/96** measured 15-minute periods and precomputed, independent-issue annotations are required for an issuance to enter the error breakdown. Pending, partial, source-incomplete and overlapping issues are **excluded**, not counted as errors.
- Results are **descriptive** and should not be used to select a new candidate on two or three forecast days. We calculate headline MAE as **mean of daily issue MAEs**. The intraday metrics are not independent statistical trials or valid confidence intervals.
- `signed_error_mw > 0` indicates demand **overprediction**. Negative indicates underprediction. Negative candidate-minus-reference MAE indicates improvement. Worst targets are individual error events, not independent samples.
- `Europe/Helsinki` clock conversion uses local DST transitions. Local time bands can have 23 or 25 samples when daylight saving shifts and may span two calendar dates. Each day's band MAE is computed first, then averaged equally across completed issuance days that contain the band.
- Current observed values may reflect publication-time revisions. This experiment **cannot prove** the state of Fingrid's data when the forecast was originally issued. Comparing Phases 22/27 as if they were synchronous paired experiments is invalid.
- A valid evidence export from Phase 33 preserves the original **forecast/model** files; the Phase 34 dynamic error CSV and JSON are disposable reconstructions and are **not** included in Phase 33 portable evidence exports.

## Existing daily scheduler

The patch adds a Phase 34 `report` call to `scripts/run-shadow-ops.ps1` **after** Phases 29–32. The existing Windows Task Scheduler task `GridWiseShadowResearch` remains configured for **18:00 local Helsinki time**; no new task is created or re-registered. Phase 34 failure sets a nonzero task exit code rather than pretending the diagnostic succeeded. The task only runs automatically while the Windows account is signed in and the laptop is awake (with the interactive logon settings used in earlier phases).

Verify the next scheduled execution with:

```powershell
Get-ScheduledTaskInfo -TaskName 'GridWiseShadowResearch' |
    Select-Object LastRunTime, NextRunTime, LastTaskResult

Get-ChildItem .\data\live\shadow_ops_task_logs\*.txt |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1 |
    ForEach-Object { Get-Content $_.FullName -Tail 35 }
```

You do **not** need to rebuild Docker: this phase has no API or dashboard modifications. The public Render historical demo and operational demand forecasts remain unchanged.
