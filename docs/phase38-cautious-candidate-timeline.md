# Phase 38 — longitudinal cautious-model evidence dashboard

Research-only. This phase extends the local read-only dashboard to show the *prospective* Phase 36 cautious candidate (`phase36-cautious-v1`) against the frozen learned correction and its uncorrected 24-hour baseline **on exactly the same completed, nonoverlapping issuances**. It does not create forecasts, retrain, backfill, change the frozen model, or alter the Phase 29/37 retry and issuance rules.

## Provenance and inclusion rules

1. Phase 29/37 creates an immutable Phase 27 original plus a Phase 36 cautious sidecar at issuance; both are verified by the existing archive and backup system. Phase 28 evaluates the original and the Phase 36 evaluator validates/recomputes cautious MAE on matched actual observations.
2. Phase 38 reads the *saved* `data/live/shadow_overview.json` (Phase 28) and `data/live/guarded_candidate_evaluation.json` (Phase 36), with matching source SHA-256 digests and the same measured-data SHA-256. It reconciles policy, issuance identity, target coverage, baseline/learned scores, candidate score deltas, trial start and aggregated counts before writing the dashboard report.
3. Three within-trial comparisons are reported: cautious versus uncorrected, cautious versus frozen learned, and frozen learned versus uncorrected. The third comparison is **restricted to dates where a Phase 36 sidecar exists and its full 96-target forecast is complete**; it is not the previous Phase 27 cohort-wide average.
4. Older Phase 27 originals (before the first cautious sidecar) are excluded. Pending/partial/overlapping originals and missing sidecars **after** trial start appear in history but never in accuracy or win/loss statistics; a missing sidecar is never reconstructed from future observations.
5. Each completed, nonoverlapping 24-hour forecast is **one** observation. The cumulative average is an equally weighted mean of day-level candidate-minus-reference MAE deltas (negative means improvement). At 30 completed days, exploratory intervals may be studied separately; Phase 38 does **not** create confidence intervals or authorize deployment.

This report reconciles *saved* Phase 28 and 36 evaluations; it does not independently reopen and verify archive bytes. Run the existing Phase 29 `verify` workflow to validate the underlying immutable archives first. Local measurements may be retrospectively revised by Fingrid. The fixed cautious policy was chosen after viewing earlier results, so conclusions remain exploratory.

## Installation and tests

Extract the Phase 38 ZIP **into the existing project root** (do not create a nested project):

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
Expand-Archive "$env:USERPROFILE\Downloads\gridwise-phase38-cautious-timeline.zip" -DestinationPath . -Force
.\.venv\Scripts\python.exe -m pytest -q
```

## Generate reports

Run this sequence to refresh and validate existing evidence **without issuing a new forecast**:

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
.\.venv\Scripts\python.exe -m gridwise.guarded_candidate report
.\.venv\Scripts\python.exe -m gridwise.cautious_timeline status
.\.venv\Scripts\python.exe -m gridwise.cautious_timeline report
```

Output: `data/live/cautious_timeline.json` (replaceable, Git-ignored diagnostic report). `status` reads without writing; `report` writes only that report. Missing or altered upstream report/data makes the command fail closed.

The local dashboard/API now includes **Phase 38 · Cautious prospective experiment**, with daily MAE delta bars, running MAE change, win/loss counts, trial completeness and a history of missing or pending sidecars. API: `http://127.0.0.1:8000/api/cautious-timeline`. The API reads saved reports and SHA-256-checks its sources; it never runs workers and returns no local results in public demo mode.

For Docker-based local development (dashboard changes require rebuilding):

```powershell
docker compose up --build -d
```

The already installed Windows Task Scheduler task (`GridWiseShadowResearch`, currently **22:00 Finland local time**) uses the updated `scripts/run-shadow-ops.ps1` automatically. **Do not create a second task.** After the Phase 37 runner, the script regenerates Phase 28, 36 and other reports, then runs Phase 38. If Phase 38 fails, the task surfaces a nonzero result and includes the reason in the local task log; upstream archives remain unchanged. The fixed 10-minute, three-attempt Phase 37 retry settings are not changed.

### Results interpretation

- A single completed cautious forecast is insufficient to identify a winning model; there is no deployment recommendation.
- If no Phase 36 sidecar has completed, dashboard metrics remain blank and pending items are still visible.
- If a Phase 36 sidecar is missing after trial start, the view explicitly reports the missing snapshot and never backfills it.
- Always compare candidate methods only on **the same sealed issue date**. Never combine earlier Phase 22 and 27 experiments into this Phase 36 evaluation.
- A stale-source or 503 error means regenerate upstream Phase 28 and 36 reports *after safe verification*, then regenerate Phase 38. Do not repair or overwrite original forecast archives.
