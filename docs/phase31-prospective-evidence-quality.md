# Phase 31 — Prospective evidence quality (read-only)

**Purpose.** As Windows Task Scheduler now runs Phase 29/30 daily, Phase 31 reports how much **independent, paired prospective evidence** exists. It tests *evaluation integrity*, not a new forecasting model. No operational forecast, frozen coefficients, snapshots, Fingrid API, or public demo changes.

## Run (Windows PowerShell)

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.evidence_quality status
.\.venv\Scripts\python.exe -m gridwise.evidence_quality report
```

Phase 28's `data/live/shadow_overview.json` must already be present. To refresh measurements and verification evidence safely, run `python -m gridwise.shadow_ops verify` first. The Phase 31 command does **not** make API calls or issue a forecast. It rejects a measurement-file fingerprint mismatch and clearly marks any saved overview older than 36 hours as `stale_overview`. `status` performs no filesystem writes. `report` atomically replaces only:

- `data/live/prospective_evidence.json` (research summary with provenance); and
- `data/model_outputs/prospective_evidence_daily.csv` (auditable issuance-level paired comparisons).

These output paths match the project's existing `.gitignore` rules. Do not commit generated evidence reports, measurements, model files or immutable forecast snapshots.

The already-installed Task Scheduler job (`GridWiseShadowResearch`) refers to `scripts/run-shadow-ops.ps1`. The Phase 31 patch extends that script: after the existing shadow operations run and Phase 30 health inspection, it calls `gridwise.evidence_quality report` into the same local task log. If it fails, Task Scheduler sees a nonzero result and the log retains details. **No new task needs to be registered**, although the modified script must be installed before the next task invocation. The task only runs when the machine/user session are available under the chosen Windows login configuration.

## The unit of analysis is a completed forecast, not an interval

One forecast is a locked set of **96 consecutive 15-minute targets**. Phase 31 uses Phase 28's independent selection: sort archived issuances **chronologically by issue time**, reserve each selected forecast's 24-hour target window **before looking at results**, exclude later overlaps, and include only forecasts with all 96 published targets. It recalculates and validates the overlap flags rather than trusting them blindly. Pending, partial, missing-data and overlapping issuances remain in the audit CSV, but have no paired delta and contribute no score.

The two cohorts have **different issuance dates and methods** and must not be ranked against one another:

| Cohort | Prespecified within-cohort paired comparisons |
|---|---|
| Phase 22: level shift | `corrected` versus `uncorrected` |
| Phase 27: learned residual | `six_hour` versus `uncorrected`; `learned` versus `uncorrected`; `learned` versus `six_hour` |

Every comparison uses daily MAEs from the **same 96 target observations**. Daily delta is defined as `candidate MAE - reference MAE`, measured in MW. A **negative** delta is an improvement. Reported values include the daily-delta mean/median, win/loss/tie counts, relative improvement, largest gain and loss, last seven daily mean deltas (only when seven days exist), and separate mean delta for each six-hour horizon. All are descriptive.

## Cautious exploratory intervals — NOT a deploy decision

For fewer than **30 independent completed forecast issuances** in a cohort, uncertainty intervals are deliberately absent (`null`) and the assessment is `insufficient_evidence`. The sample count is visible together with the gap to 30. This threshold is an arbitrary **minimum reporting rule**, not a statistically established sample-size calculation or a deployment criterion.

With 30 or more independent completed issuances, a deterministic 2,000-replicate **circular seven-issuance block bootstrap** estimates an exploratory 95% interval for the mean daily *paired* MAE difference. Consecutive issuance order is respected within resampled blocks. This method has limitations with calendar gaps, drift/nonstationarity, forecast-model selection, non-independent weather regimes, optional stopping, multiple comparisons, and retrospectively revised consumption readings. A negative interval is labeled `exploratory_favorable`, not `statistically validated` or `ready to deploy`. `deployment_authorized` is always `false`.

The scheduler reruns this report regularly; repeated checks on accumulating data **do not** create new independent trials or justify conventional fixed-horizon significance claims. Keep the Phase 25 frozen model unchanged while collecting forward evidence. Review large harmful corrections and temporal stability even if a future average is favorable.

## Evidence provenance and fail-closed behavior

The JSON records the **byte-for-byte SHA-256** of the saved Phase 28 overview and its referenced measurement fingerprint. If the local measurements changed after Phase 28 was calculated, Phase 31 fails rather than reporting mismatched evidence. Phase 28 already validates archived snapshot hashes when building its overview; Phase 31 consumes that saved result and **does not independently rehash the raw forecast archives**. Phase 29/30 remain responsible for archive and local backup integrity. All local copies remain on the same device unless separately backed up elsewhere.

Phase 31 never issues, modifies, or retrains models or forecasts, and it does not deploy to Render. The historical benchmark and the prospective shadow cohorts must never be conflated.
