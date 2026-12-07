# Phase 32 — Longitudinal prospective evidence dashboard

Phase 32 visualizes **paired, completed, nonoverlapping 24-hour forecast issuances** as daily deltas and running means. It is a read-only presentation of **Phase 31** outputs and is **not another forecast, trained correction, or deployment recommendation**.

## Windows installation and commands

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
Expand-Archive "$env:USERPROFILE\Downloads\gridwise-phase32-longitudinal-dashboard.zip" -DestinationPath . -Force
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.evidence_timeline status
.\.venv\Scripts\python.exe -m gridwise.evidence_timeline report
docker compose up --build -d
```

Open `http://127.0.0.1:8000` and find **Phase 32 — Prospective Evidence Timeline**. The report is saved to `data/live/prospective_timeline.json`, available via the read-only local endpoint `/api/prospective-timeline`. `status` does not write anything; `report` atomically replaces **only** this report. Neither command reaches Fingrid, issues forecasts, performs evaluation, trains, or modifies the frozen model or archived snapshots.

Run Phase 31's report first if the inputs are absent:

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
.\.venv\Scripts\python.exe -m gridwise.evidence_quality report
.\.venv\Scripts\python.exe -m gridwise.evidence_timeline report
```

The existing `GridWiseShadowResearch` Windows scheduled task points at `scripts/run-shadow-ops.ps1`, which Phase 32 extends: after Phase 29, Phase 30 and Phase 31, the script regenerates the Phase 32 report and preserves results in the same local log. If Phase 32 fails, the task exits nonzero. No additional scheduled task is required. This only works if the workstation is on and the task's Windows user session meets its logon settings.

## Interpretation

Two cohorts remain strictly distinct. Phase 22: corrected versus uncorrected; Phase 27: six-hour versus uncorrected, learned versus uncorrected, learned versus six-hour. An issue contains 96 15-minute measured targets and is **one** observation in daily-level comparisons, not 96 independent trials. Each paired daily delta is `candidate MAE - reference MAE` (MW), so a **negative** value means the candidate improved the forecast. Daily bars below zero are beneficial; positive bars are harmful. The running mean is computed chronologically across **all** earlier completed, independent issues, even when the graph displays only the latest 45. Win/loss/tie counts and the last eight issuance records are displayed; pending, incomplete and overlapping issues appear in the history but have no numerical contribution.

Before any statistical assessment, Phase 31 requires **30 complete, independent issues** for an exploratory seven-issuance block-bootstrap interval. Thirty is **not** a deployment threshold; repeated monitoring, distribution shift, previously chosen algorithms, and revised actuals still constrain inference. An absence of data or a stale report should **never** be interpreted as improved accuracy.

## Integrity, freshness and scope

The Phase 32 builder reads `data/live/prospective_evidence.json` and `data/model_outputs/prospective_evidence_daily.csv` without modifying them. It checks unique forecast/comparison pairs, consistent issuance metadata, exclusion reasons, complete 96-target coverage, finite paired errors, matching deltas, cohort counts, win/loss statistics and reported Phase 31 means. The report records SHA-256 fingerprints of both Phase 31 inputs and the referenced demand file. If either Phase 31 input or the measured demand changes, the HTTP endpoint refuses the stale artifact and instructs the operator to rerun verification and reporting. Source evidence older than 36 hours is flagged as stale (and is not silently described as current).

The API reads the saved Phase 32 JSON and does no ML or live calculations. All issued archives are immutable and remain managed by Phases 27–30. Do **not** commit `data/live/*` or generated evidence CSV files; they are already covered by the project's `.gitignore`. The dashboard is local research only; nothing is deployed to the public Render demo. Actual on-disk hashes support local integrity checks but are not independent third-party time certification. Make off-device evidence backups separately.
