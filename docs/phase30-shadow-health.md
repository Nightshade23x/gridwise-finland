# Phase 30 — Passive prospective shadow health

Phase 30 adds **operational monitoring**, not a new forecasting model or an accuracy claim. It reads existing Phase 22/27 immutable forecasts, frozen Phase 25 coefficients, Phase 29 backups/audit logs, Fingrid measurement files and Phase 28's saved nonpooled evaluation. It never downloads data, retrains a model or writes to immutable archives.

## Windows PowerShell (from the GridWise project root)

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.shadow_health status
.\.venv\Scripts\python.exe -m gridwise.shadow_health report
```

`status` is **strictly read-only** (no new files). `report` calculates the same checks and atomically replaces **only** `data/live/shadow_health.json`, which is already ignored by Git. It does not update the existing Phase 28 accuracy report. `--strict` makes the CLI exit with code 2 for warnings or critical findings, useful in *user-configured* monitoring; the normal commands exit successfully even if the outcome is `attention` or `blocked`. No scheduler is registered by the patch.

The local dashboard adds **Phase 30 — Shadow Operations Health**, backed by `GET /api/shadow-health`. The API reads and validates the saved JSON only; it does not import worker/ML modules or trigger a refresh. The public Render demo does not expose local health data. To see the new panel locally, rebuild Docker with `docker compose up --build -d`, then open `http://127.0.0.1:8000` and click **Reload saved health report** after running the report command. If the saved file is older than 36 hours, the API labels it as stale; clicking Reload never recalculates it.

The optional existing Windows script `scripts/run-shadow-ops.ps1` now runs `shadow_health report` **after** its Phase 29 cycle, including on failures, so an already-enabled Task Scheduler task can update health when it actually runs. This patch does not schedule any new task. Check the existing task with `Get-ScheduledTask -TaskName GridWiseShadowResearch -ErrorAction SilentlyContinue` only if you previously opted into scheduling. A sleeping computer or missed scheduled run cannot be retroactively turned into a prospective forecast.

## Indicators and interpretation

| Check | What it validates | Warning / critical conditions |
| --- | --- | --- |
| Provenance | Frozen model and immutable archive identity | Missing, invalid, or mismatched hashes: **critical** |
| Backups | Original-versus-local-copy bytes plus manifest | Missing/unbacked source: **warning**; mismatch, orphan or bad inventory: **critical** |
| Measurements | Locally stored latest quarter-hour, last refresh outcome, recent source gaps | More than 4h old / previous refresh failed / source gaps: **warning**; more than 8h or malformed: **critical** |
| Runs | Recorded Phase 29 audit status and recency | Failed latest run, no run, or last run over 36h ago: **warning**; malformed log: **critical** |
| Locks | `data/live/shadow_ops.lock` and `refresh.lock` | Present: **warning**; older than 2h: **critical**; never auto-delete |
| Issuance | Phase 29 nonoverlap and same-local-day decision | Eligible but last issuance over 30h ago (or none): **warning**; *not* proof of failed scheduling |
| Evaluation | Saved Phase 28 cohort score report and measurement source fingerprint | Older than 36h or source changed: **warning**; malformed report: **critical** |

Overall status is `healthy` if no warnings, `attention` if at least one warning, and `blocked` if at least one critical finding. These are **monitoring states**, not permission to issue a forecast: Phase 29 independently makes that fail-closed decision. The monitoring thresholds are explicit operating heuristics, not tuned forecast-performance parameters.

The summary reports the last Phase 29 run, latest measured-demand timestamp, frozen-model SHA, and independently completed forecast counts **from the saved Phase 28 overview only**. A pending or partial forecast is never represented as a complete sample. If that overview is stale, its counts are also labeled stale: recalculate with `python -m gridwise.shadow_overview` after refresh. Phase 22 and 27 error scores remain separate; this module does not pool cohorts, calculate a cross-cohort leaderboard, or authorize deployment.

## Safety and evidence preservation

- Save `data/live/shadow_health.json` and the PowerShell terminal output for review. The file is local-only, ignored by Git.
- Backups are **on the same computer**; they are not disaster recovery. Make periodic copies to an independent drive.
- The monitor never silently repairs suspicious archives/backups or removes lock files. Investigate critical warnings before issuing another forecast.
- Do not commit any files under `data/live/` or `.env`. Commit only the Phase 30 source, tests, documentation, dashboard and optional PowerShell script.
