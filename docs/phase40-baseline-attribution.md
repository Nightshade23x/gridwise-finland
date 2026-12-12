# Phase 40 — Prospective baseline error attribution

**Research-only, no model change.** The motivation is the Phase 39 large signed-bias alerts on December 9–10. Phase 40 separates two questions: (1) how much of the archived baseline's mean squared error comes from a signed **level/bias shift**, rather than centered residual variation, and (2) whether the reference demand 48 hours earlier or 7 days earlier differs substantially from the observed target demand. It does **not** claim a cause or change a forecasting strategy.

## What the actual issued baseline means

The Phase 22 and 27 `uncorrected` values are the archived **50/50 blend of the same target quarter-hour's 48-hour and 7-day historical demand**. They are **not** yesterday's (`t-24h`) baseline and are not prospective lightGBM predictions.

- The original archived baseline and target actuals are used to recompute each issue's MAE, RMSE and signed bias and check the Phase 28 report. These are actual *prospectively issued* baseline results.
- The 48-hour and 7-day component readings are reconstructed from **the current locally saved measured-demand CSV**, not from issue-time archived components. Even if their mean matches the archived baseline, the report **cannot independently certify their original publication versions**, and they were not separately issued as forecasts. This is purely retrospective diagnostic evidence.
- Each 96-target issue is the analysis unit. Only **complete, nonoverlapping** 24-hour issues count in the headline analysis. Pending, partial, missing-data and overlapping issues appear in the report/CSV but contribute no scores. Phase 22 and Phase 27 remain separate cohorts.

## Metrics and their limits

For one completed day, let `e_t = archived_uncorrected_prediction_t - measured_demand_t`. A positive bias means overprediction. We report:

- `baseline_mae_mw`, `baseline_rmse_mw`, and `baseline_bias_mw` (reconciled to Phase 28).
- `shape_rmse_mw = sqrt(mean((e_t - mean(e))^2))` and `level_rmse_squared_fraction = mean(e)^2 / mean(e^2)`, with zero assigned for a perfectly accurate day. **Identity: RMSE² = bias² + centered-shape-RMSE². This does not decompose MAE.** A descriptive fraction >= 0.5 is called “bias-dominated”; it is not a causal explanation.
- `mean_ramp_absolute_error_mw`: average error in successive 15-minute **changes**, from the second target onward. It describes daily shape/ramp disagreement, not a separately issued forecast.
- Time-of-day (Europe/Helsinki, DST-aware) and forecast-horizon 6-hour MAE bands, with equal weighting across days where a band is available.
- Reconstructed lag-48-hour MAE/bias, lag-7-day MAE/bias, the mean absolute difference between reference curves, and the per-day lower-MAE reference. These diagnostics are published **only if all 96 lag pairs exist and their arithmetic mean matches the archived 50/50 prediction within 0.003 MW on every target**. Otherwise the daily row is labeled `missing_reference` or `mismatch`, the maximum difference is recorded where available, and separate lag MAEs are withheld. The archived baseline accuracy remains available.

No retrospective “winner” is automatically substituted into an issued or future forecast. Future policy changes would require a separately sealed, genuinely prospective experiment.

## Run with your Windows PowerShell project

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
.\.venv\Scripts\python.exe -m gridwise.baseline_attribution status
.\.venv\Scripts\python.exe -m gridwise.baseline_attribution report
```

The `status` command calculates but writes nothing. The `report` command atomically writes **only** these Git-ignored replaceable diagnostics:

- `data/live/baseline_attribution.json` — grouped descriptive results with individual days, source SHA-256s, missing/mismatch annotations, horizons and local time bands.
- `data/model_outputs/baseline_attribution_daily.csv` — one row per archived issue; incomplete/excluded issues carry no accuracy metrics.

Phase 40 uses already saved local measurements; there are **no network calls** from Phase 40 itself. The saved Phase 28 report must match the measured-demand file and archived forecast inventory. If stale, run the **verification-only** command above, not issuance. The original snapshots, frozen model, candidate sidecars and scheduler rules are never modified.

The existing `scripts/run-shadow-ops.ps1` runs Phase 40 after Phase 39 in the already registered `GridWiseShadowResearch` Windows task, currently 22:00 local time. No scheduler re-registration or Docker rebuild is needed, because this phase adds no API/dashboard route. It does not update the public demo.

## Responsible interpretation

These are exploratory summaries from a very small forward sample. Local measured-demand files may incorporate later Fingrid revisions. A large bias fraction describes signed offset in residuals but does **not** prove weather, calendar changes, model structure or any other causal mechanism. Comparing hindsight lag-48-hour and lag-7-day MAEs is **not** a fair head-to-head prospective evaluation of alternative issuance methods. Do not select, refit or deploy a model based on this phase alone.
