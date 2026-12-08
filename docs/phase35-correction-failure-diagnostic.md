# Phase 35 — Prospective correction-failure diagnostics

**Purpose:** explain the observed forecast failures with **original, immutable, pre-issued information and later actuals**. Phase 35 does **not** fit, optimize, automatically choose, issue or deploy a new forecast. It is an exploratory follow-up to Phase 34's per-target errors.

## Windows installation

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
Expand-Archive "$env:USERPROFILE\Downloads\gridwise-phase35-correction-failures.zip" -DestinationPath . -Force
.\.venv\Scripts\python.exe -m pytest -q
```

Expected with the same prior phases: **355 passing tests** (16 new Phase 35 tests). No Docker rebuild, new packages, job registration or cloud resources required.

## Analyze the actual saved forecasts

Run Phase 29 in **verify mode** first to refresh measurements and the Phase 28 overview without issuing any new forecasts:

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
.\.venv\Scripts\python.exe -m gridwise.correction_failure status
.\.venv\Scripts\python.exe -m gridwise.correction_failure report
```

`status` is read-only. `report` is read-only with respect to original evidence and produces only two **disposable** files:

- `data/live/correction_failure_diagnostic.json`: cohort summaries, complete-issuance counts, harmful/helpful correction days, pre-issued anchor reversal/offset observations, and aggregate level-vs-shape diagnostics.
- `data/model_outputs/correction_failure_daily.csv`: **one row per completed independent forecast × correction candidate**, showing the actual archived initial offset, daily paired MAEs, bias and shape changes, first/last 6-hour MAE differences, and **post-hoc-only** optimal offset.

Both files are covered by `.gitignore`. Do not add them, original archives, measurements, frozen model or secrets to Git.

### Definitions (do not mix them)

- `delta_mae_mw = corrected MAE − uncorrected MAE`; negative means the correction helped. Completed 96-quarter-hour issues, *not individual quarters*, are the unit of analysis.
- `reference_bias_mw` and `candidate_bias_mw` are the signed mean of `predicted − observed`; positive means overprediction.
- `*_shape_rmse_mw`: standard deviation of signed target errors **within one forecast day**. It is the root-mean-squared *demeaned error*, not a claim that the system knows the true physical demand shape.
- `*_level_rms_fraction`: `mean(error)² / mean(error²)`. Exactly `RMSE² = bias² + shape_RMSE²` (up to rounding), but **MAE cannot be decomposed this way**.
- `anchor_recent_sign_reversal` means the *archived* most-recent-four residual median and archived six-hour median had opposite signs at forecast issuance. `anchor_recent_magnitude_contracting` means the recent residual magnitude was smaller than the six-hour median. These are descriptive signals, **not validated predictors of harm**.
- The **Phase 22** archives do not contain a recent-four anchor summary. Those fields are explicitly `null`, *not reconstructed from later measurements*. The **Phase 27** snapshots contain both anchor summaries, with a recorded cutoff of at least 75 minutes before issuance.
- `hindsight_optimal_offset_mw`: among all signed offsets from −1500 to +1500 MW, the **best 24-hour MAE after observing all future targets**, restricted to the same exponential decay, forecast floor, and original uncorrected curve. A piecewise-linear search checks the weighted-median candidate and all relevant zero-floor breakpoints. This is an explanatory **infeasible oracle**, not an issue-time feature or a deployment candidate. `offset_sign_agrees_with_oracle` and `offset_abs_ratio_to_oracle` compare archived guesses with this post-hoc number, **not** a live-learnable target.
- `first_6h_delta_mae_mw` and `last_6h_delta_mae_mw` help distinguish early versus late correction failures. Do not select different horizon strategies using these two research days.

### Integrity and interpretation

Before publishing the new diagnostic, Phase 35 reloads and validates archived content-addressed snapshots, frozen-model SHA-256, current measurement SHA-256 and the Phase 28 archive inventory. It independently recomputes all 15-minute signed errors, verifying full-day and horizon scores agree with Phase 28. It rejects malformed, changed or stale evidence without modifying original archives. **Stale-but-otherwise-valid overviews are explicitly reported as `stale_overview`; refresh before interpreting.**

Only completed nonoverlapping 96/96 forecast windows appear in the CSV; pending/partial/overlap issues are counted but excluded. Cohorts (Phase 22 versus Phase 27) have different dates and **must not be pooled**. Current Fingrid measurements can have retrospective revisions. The 15-minute rows are correlated, and a handful of daily issues is insufficient for causal attribution, selecting new rules, confidence intervals or deployment decisions.

## Daily scheduler

The patch extends `scripts/run-shadow-ops.ps1` to call `python -m gridwise.correction_failure report` after Phase 34 and fail the task if the diagnostic fails. Your existing Task Scheduler entry **`GridWiseShadowResearch` at 18:00 Helsinki local time** reads the script from disk and does not need to be re-registered. It still requires your laptop to be awake, signed in and connected to the Internet. This change does not modify forecast eligibility, scheduled issuance, model coefficients, archived forecasts, local Docker API, or the public historical Render demo.

After installation, run the diagnostic and share `correction_failure_diagnostic.json` and the small daily CSV to review actual failure signatures. Commit only these four source artifacts:

```powershell
git add src/gridwise/correction_failure.py tests/test_phase35_correction_failure.py `
    docs/phase35-correction-failure-diagnostic.md scripts/run-shadow-ops.ps1
```
