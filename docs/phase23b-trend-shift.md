# Phase 23b — Residual-trend correction diagnostic

This is a **research diagnostic only**. It does not promote a forecasting model, issue predictions, call Fingrid, modify saved forecasts, or update the public Render demo.

## Question

The November 28, 2026 shadow forecast applied a **+764.8 MW** correction, but subsequently recorded **876.992 MW** corrected MAE versus **426.305 MW** uncorrected MAE (96/96 targets). The 19 residual observations known at issuance were declining sharply, with the earliest four median at **+1,117.875 MW** and the last four at **+356.95 MW**. Can using the recent residual trend help suppress overaggressive corrections?

## Predeclared candidates

All forecasts start with the same conservative 50/50 blend of demand 48 hours and seven days earlier. Both old and new corrections decay exponentially with a 24-hour time constant.

- `uncorrected`: unchanged historical blend
- `six_hour_median`: previous six-hour median residual correction, clipped to ±1,500 MW
- `recent_four`: last four available quarter-hour residuals' median, clipped to ±1,500 MW
- `trend_gated`: retain the six-hour median's sign but limit its magnitude to the last-four median's magnitude; if the two signs differ, use zero correction

The gate can **reduce** an existing correction but never amplify or reverse it. This is an exploratory hypothesis, **not a confirmed improvement**. A positive correction decays but never changes sign because of decay alone.

## Historical evaluation rules

- One simulated 24-hour issuance per day at **13:30 UTC**, with 96 quarter-hour targets
- Only source measurements at or before **issue minus 75 minutes** are available for correction
- Six-hour anchor window; at least 16 valid observations required
- At least 80 measured/valid target predictions required for a daily issue to be compared
- Exactly the **same target timestamps** scored for all four methods
- Comparison periods: January–March 2026, April–June 2026 and July–September 2026
- Show average per-issuance MAE and bias, proportion of days helped or harmed, and breakdowns by month, local weekday and trend category

**Important:** These 2026 periods have been inspected in other GridWise experiments, so none qualifies as untouched prospective evidence. The new candidates are compared without choosing a winner based on these results. A future deployment decision requires additional point-in-time shadow forecasts.

## Point-in-time reconstruction of November 28

The diagnostic also reads the original November 28, 2026 shadow snapshot (if present) and reconstructs the 19 residuals, bounded by **the original saved source watermark** (`source_latest_observation_utc`, 12:15 UTC), even if the data store now contains later observations. The reconstruction is rejected if the anchor count, median offset or original corrected curve no longer matches the immutable snapshot.

It then scores a counterfactual gated correction against actual demand, clearly labelled **post-hoc**. This outcome can explain the failure; do not use it to tune or select the new method. The December 1 forecast and all other snapshots remain untouched.

## Run

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.trend_shift
```

The command generates:

- `data/live/trend_shift_diagnostic.json`
- `data/model_outputs/trend_shift_daily.csv`
- `data/model_outputs/trend_shift_monthly.png`

All are ignored by Git. If the November 28 snapshot is absent, the command still runs the historical study but skips that particular post-hoc review. Use `--skip-snapshot` to deliberately omit it.

To open the chart:

```powershell
Invoke-Item .\data\model_outputs\trend_shift_monthly.png
```

Do not rerun `gridwise.level_shift_shadow issue` for this diagnostic: that would create an entirely new issuance rather than analyzing existing evidence.

## Interpretation

- If `trend_gated` improves MAE broadly across months and weekdays, it is worth testing in a **new shadow-only** prospective evaluation.
- If improvement is concentrated in a few periods, examine seasonal and weekend regime changes before changing any model.
- If it degrades or helps only on the November 28 post-hoc issue, reject it as evidence for promotion.
- Never use an individually corrected forecast's apparent performance to retroactively alter an existing archived forecast.
