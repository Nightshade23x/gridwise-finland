# Phase 27 — Frozen learned residual shadow (research only)

**Question:** Does Phase 25's learned residual correction outperform an uncorrected 48-hour/7-day historical baseline on *new, independently issued* 24-hour forecasts?

This phase adds no production deployment, no LightGBM retraining, and no new public Render feature. It does not replace, modify or backdate earlier Phase 22 shadow forecasts. Its CLI runs locally; a dashboard panel may be added later after observing real results.

## Run (Windows PowerShell)

From the GridWise repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.learned_shadow freeze
.\.venv\Scripts\python.exe -m gridwise.refresh
.\.venv\Scripts\python.exe -m gridwise.learned_shadow issue
.\.venv\Scripts\python.exe -m gridwise.learned_shadow verify
```

If the `freeze` command cannot find previous model artifacts, run `python -m gridwise.trend_shift` and `python -m gridwise.residual_regression` first, then retry. **Do not rerun or overwrite an already frozen model.** `freeze` requires the existing `trend_shift_daily.csv`, `residual_regression_daily.csv` and `residual_regression_diagnostic.json`; it checks the Phase 25 report's Phase 23b SHA-256 source fingerprint before fitting.

### Frozen model details

The model is a deterministic Phase 25 L2-regularized linear regression (fixed penalty 12, the same eight issue-time features, the same input scaling). It trains **once** at a fixed October 1, 2026, 13:30 UTC hypothetical cutoff using no issue later than September 29, 2026, 13:30 UTC (26-hour embargo). The 120-day lookback yields 119 complete June 3–September 29 training issues on the present historical artifacts. Its labels are post-hoc optimal 24-hour decaying offsets from *completed historical simulations*, not any November/December prospective outcome.

The coefficients, training dates and source CSV/report hashes are written **create-only** to `data/live/learned_shadow_frozen_model.json`. The model is not silently refitted at issuance or verification. Its training period has already been studied, and historical source publication-time revisions cannot be independently proven. This is a fixed **retrospectively trained** model entering prospective testing, not a fully live-updating equivalent of the rolling Phase 25 backtest. The fixed model may become stale as seasonality changes.

### Issuance

`issue` uses a fixed, already frozen model and newly refreshed Fingrid demand, retaining only observations at least 75 minutes old relative to the 15-minute interval-start timestamp (15 minutes for period completion and 60 minutes for publication buffer). It refuses stale source data or missing lag/anchor inputs. It generates 96 future quarter-hour points for three candidate curves on the **same timestamps**: an uncorrected 50/50 blend of t−48h and t−7d, the original decaying six-hour median correction (a reference), and the learned decaying correction. The learned offset is clamped to ±1,500 MW. No future measured demand enters the feature calculation or trained coefficients.

A separate, content-addressed, create-only JSON file is saved in `data/live/learned_shadow_archive/`. This archive includes the exact model hash, issuance time, observation watermark, anchor metadata and all 96 three-way predicted values. Stored filenames are verified against their content hashes. No issued snapshot can be overwritten by the CLI. Local archives are not independent certified timestamps; preserve them as evidence before outcomes arrive.

### Verification

`verify` only reads the snapshots and **previously refreshed** `data/live/consumption_recent.csv`; it never contacts Fingrid, issues predictions or trains models. To score later:

```powershell
.\.venv\Scripts\python.exe -m gridwise.refresh
.\.venv\Scripts\python.exe -m gridwise.learned_shadow verify
```

A target is eligible when its 15-minute period has ended and another 60-minute buffer has elapsed. It computes paired MAE, RMSE, signed bias, matched/eligible/total counts and four 6-hour horizon blocks, saving `data/live/learned_shadow_verification.json`. Status is `pending`, `partial`, `complete` or `incomplete_source_data`. Missing targets are not interpolated or scored as zero. Each 24-hour issuance is the unit of analysis; closely overlapping issues must not be counted as independent evidence.

The target performance test is whether the **learned MAE is lower than the uncorrected and six-hour baselines on multiple independent, nonoverlapping completed prospective issues**, with attention to the worst individual errors and weekend effects. Historical April–September headline gains are exploratory and must not be presented as forward-live results. No promotion to operations is automatic, regardless of the initial prospective scores.

## Artifacts and version control

- `data/live/learned_shadow_frozen_model.json`: frozen coefficients and provenance (keep a separate backup for reproducibility).
- `data/live/learned_shadow_archive/*.json`: immutable issued predictions.
- `data/live/learned_shadow_verification.json`: regenerable accuracy report.

All are ignored by existing `data/live/*` Git rules. **Do not add them, credentials, local measurement datasets, or terminal logs to Git.** Only commit the new code, tests and this document after reviewing local results. No Docker rebuild is needed for Phase 27.
