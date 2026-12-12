# Phase 39 — Prospective forecast reliability signals

Research-only, **read-only** monitoring of the existing prospective Phase 36/38 cautious experiment. No forecasting-model selection, training, model refitting, forecast issuance, archive modification, external notification or public Render deployment occurs.

## Why

The Phase 38 longitudinal dashboard makes daily MAE changes visible, but a reader must manually inspect each day to notice unusually high errors, persistent signed bias or harmful forecast corrections. Phase 39 computes deterministic threshold signals from **the already-saved Phase 28 and Phase 38 reports**, and renders a local monitoring panel.

No new forecast is required to exercise the Phase 39 analysis. Pending/partial issues are excluded until 96/96 targets are eligible and matched.

## Fixed thresholds (exploratory heuristics, not calibrated risk boundaries)

| Signal | Trigger | Evidence / limitation |
| --- | --- | --- |
| `high_mae` | A completed, independent 24-hour issue has **MAE >= 1,000 MW** for baseline, frozen learned or cautious. | Paired scores on 96 measured targets, not 96 independent trials. |
| `large_signed_bias` | Absolute bias **>= 600 MW** for the *original* uncorrected or learned method. | Taken from verified Phase 28; **not available for cautious**, so never estimated. |
| `harmful_correction` | Cautious or frozen learned daily MAE **>= 150 MW worse** than the same-day uncorrected baseline. | Same issue date, same measured targets. |
| `repeated_underperformance` | A candidate worsens MAE on the **last three completed independent issues**. | Pending issues are skipped; this is not a claim about three consecutive calendar days. |
| `missing_sidecar` | Phase 38 records an original forecast after trial start with no sealed Phase 36 sidecar. | Integrity signal. **Never backfill or fabricate** missing predictions. |

A single 1,000 MW error or a 150 MW harm warning is a signal for inspection, not proof of persistent underperformance. Alerts are not a deployment gate, safety certification or statistical significance test. Thresholds were chosen after earlier evidence became available; avoid treating them as prospectively pre-registered hypothesis tests.

## Local workflow

Run in the project root using the existing Windows venv:

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
.\.venv\Scripts\python.exe -m gridwise.guarded_candidate report
.\.venv\Scripts\python.exe -m gridwise.cautious_timeline report
.\.venv\Scripts\python.exe -m gridwise.forecast_alerts status
.\.venv\Scripts\python.exe -m gridwise.forecast_alerts report
```

`status` is a read-only calculation. `report` atomically replaces **only** `data/live/forecast_alerts.json`; it does not change original immutable archives or the frozen model. The report includes detailed issue rows, alerts, their thresholds, evidence SHA-256 fingerprints, and explicit stale-evidence status. Each `critical` signal represents a missing sidecar, not an instruction to automatically repair it.

Phase 39 is run **after** Phase 38 in the existing `scripts/run-shadow-ops.ps1` daily 22:00 local Windows Task Scheduler workflow. **Do not register another task.** No retries are added by Phase 39; Phase 37 still controls prospective issuance retries.

Rebuild Docker after installing the patch:

```powershell
docker compose up --build -d
```

The local dashboard section is named *Phase 39 — Forecast Reliability Signals*. Its read-only endpoint is `/api/forecast-alerts`. The endpoint refuses to serve an invalid report or one whose Phase 28/36/38 saved upstream files or saved measurement CSV changed. `GRIDWISE_DEMO_MODE=1` never exposes the local research data.

The alert panel is **not a real-time push/email notification system**: it displays the latest saved local report when opened or reloaded, and the task log includes Phase 39's summary. If you see `stale_evidence` or `report_stale`, regenerate the upstream reports rather than treating old alerts as current.

## Protection and failure modes

- Phase 38 must have been computed from the exact Phase 28 and Phase 36 artifacts; Phase 39 checks their SHA-256 bytes on disk against the saved source references. It also checks the actual-consumption source fingerprint.
- Completed included rows must match original uncorrected/learned MAE and signed bias in Phase 28. No hindsight reconstruction or reissue is permitted.
- Reports with inconsistent record counts, inaccurate cumulative differences, corrupted scores, duplicate issue IDs, non-finite numbers, tampered alert values, non-chronological issue times or policy changes are rejected.
- Partial, pending, missing and overlapping forecasts never trigger accuracy alerts; missing prospective sidecars can trigger **integrity** alerts.
- Fixed-threshold alerts do not justify adjusting or deploying the frozen Phase 27 model or the Phase 36 cautious candidate.
- A measurement source may contain retrospective Fingrid revisions. The report is descriptive, not a reconstruction of publication-time truth.

## Validate

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.forecast_alerts report
```

Review `data/live/forecast_alerts.json`, the local dashboard, and task execution logs before committing.
