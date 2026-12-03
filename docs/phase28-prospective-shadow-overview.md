# Phase 28 — Prospective shadow overview

## Purpose

Show the **two already-existing, independently issued research experiments** in one local dashboard without creating a misleading joint leaderboard. This is a reporting layer, not a new forecaster.

- **Phase 22 level-shift shadow:** archived `uncorrected` vs `corrected` forecasts.
- **Phase 27 frozen learned shadow:** archived `uncorrected`, `six_hour` and `learned` forecasts.

The two experiments use different issuance dates and may not share the same target timestamps. **Never compare their aggregate scores as if they were a paired head-to-head trial.** No new model, calibration, issuance or Fingrid download occurs during overview generation.

## Run locally

From the GridWise project root, after Phase 22 and 27 are installed:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.refresh
.\.venv\Scripts\python.exe -m gridwise.shadow_overview
```

Open the existing dashboard at `http://127.0.0.1:8000` and locate **Phase 28 — Prospective Shadow Overview**. Because this phase changes the dashboard and API, rebuild the local container once:

```powershell
docker compose up --build -d
```

If port 8000 is already in use by another process, stop that process rather than running a second server. Alternatively, when using a local virtual environment with `[app]` dependencies installed:

```powershell
.\.venv\Scripts\python.exe -m uvicorn gridwise.api:app --host 127.0.0.1 --port 8000
```

The background web server never downloads, forecasts or recomputes scores. The button **Reload overview** only reloads `/api/shadow-overview` from disk. To score later published measurements, run `refresh` and `shadow_overview` again on the host. Existing Phase 22 and 27 `verify` commands remain available independently.

### Files and provenance

Reads and validates archived immutable JSON snapshots under:

- `data/live/level_shift_shadow_archive/*.json`
- `data/live/learned_shadow_archive/*.json`

Scores them against already-downloaded `data/live/consumption_recent.csv`. The only file it writes is `data/live/shadow_overview.json` (a replaceable diagnostic report; excluded from Git). It includes source CSV SHA-256 and modified-time watermark, archived content fingerprints, and the generation timestamp. If the measured CSV changes afterward, the API reports the saved overview as potentially stale until rebuilt. **Neither archive nor frozen model is modified.**

### Scoring rules

1. Each forecast has exactly 96 quarter-hour targets. Methods within one issuance are scored on the same eligible, actually observed rows; missing readings are never counted as zero.
2. A target becomes eligible only after its full 15-minute period and the configured 60-minute publication buffer have elapsed. `pending`, `partial` and `incomplete_source_data` issues remain visible but have **no influence on the headline mean**.
3. Within each experiment, reserve complete 24-hour target windows in **chronological issuance order before examining performance**. If a later issuance overlaps an already reserved window, mark it as excluded from the cohort mean. It remains inspectable.
4. A cohort MAE is the **equal-weighted mean of 96-target daily MAEs** across its *complete, nonoverlapping* issuances. No interval from overlapping windows is counted twice.
5. The two cohorts are displayed side by side for inspection, not pooled, ranked or given a cross-cohort win percentage. Every issuance also displays its own MAE, RMSE, signed bias, matched count, and four six-hour horizons. Scores on partial issues are clearly preliminary.
6. A zero-completion cohort displays **no numerical aggregate**. The first Phase 27 issuance may therefore appear as pending or partial until all eligible measurements have been refreshed.

Note: exclusion of overlapping issuance windows does not guarantee independent errors in a strict statistical sense. It removes shared target periods, but common weather/seasonal patterns can still correlate errors. A few complete daily forecasts are insufficient to establish reliability or production readiness.

## API and deployment

`GET /api/shadow-overview` serves **only the saved, validated report** and includes `stale_measurements`; no worker or ML library is imported in the HTTP request. Missing reports return a `not_run` explanation. Corrupt reports return HTTP 503 rather than silently displaying incomplete or fabricated scores.

The public Render demo is **unchanged in scope**: it remains a historical snapshot. Its verification panels are hidden and `/api/shadow-overview` returns `not_available_in_public_demo`. Do not export forward archives or live measurements into `demo_bundle`.

## Caveats

- Phase 25 frozen model weights were fit to retrospectively reconstructed labels, so the *training evidence* is not strictly point-in-time verifiable. New Phase 27 issued predictions **are prospective**.
- Some historical source measurements may have been revised after their original publication; the local measurement CSV is the source actually scored.
- **One issuance is not sufficient** to establish that learned correction is better, and cross-cohort averages cannot supply the missing paired trial.
- Keep a separate backup of immutable shadow archives and the frozen model (they are intentionally Git-ignored), especially before reinstalling, pruning data, or switching computers.
