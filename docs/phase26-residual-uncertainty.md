# Phase 26 — Uncertainty-Aware Residual Correction (Research Only)

Phase 25 learned a continuous 24-hour correction but showed substantial occasional misdirection. This experiment evaluates whether reducing that correction when **past, independently issued simulated forecasts** had uncertain signed offsets improves MAE. It neither changes the production forecaster nor creates or edits shadow/official archives.

## Run

From the project root (after Phase 23b and Phase 25 have generated their daily CSVs):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.residual_uncertainty
Invoke-Item .\data\model_outputs\residual_uncertainty_monthly.png
```

Inputs: `data/model_outputs/trend_shift_daily.csv`, `data/model_outputs/residual_regression_daily.csv`, `data/live/residual_regression_diagnostic.json`, and `data/processed/consumption_2024_2026.csv`. The command checks the Phase 25 report's source-data SHA-256 values; it also recomputes the original per-day Phase 25 MAEs from actual quarter-hour targets. If the source data no longer match, regenerate Phase 23b, then Phase 25, before running Phase 26. The source demand file is never edited.

Outputs: `data/live/residual_uncertainty_diagnostic.json`, `data/model_outputs/residual_uncertainty_daily.csv`, and `data/model_outputs/residual_uncertainty_monthly.png`. Generated files should remain local/untracked, like other `data/live` and `data/model_outputs` experiments.

## Predetermined research policy

At each 13:30 UTC simulated issuance, start with the **frozen Phase 25 learned offset**. Look back at most 60 days among previously simulated issuance outcomes, excluding anything issued fewer than 26 hours earlier. For each completed issuance, compute the absolute difference between the learned predicted offset and its *post-hoc* MAE-minimizing offset (a label that is **not available** until that historical forecast is fully measured).

With at least 20 eligible completed issuances, estimate an uncertainty scale `q80` as the 80th percentile of those **past** absolute offset errors. Shrink the proposed offset using a fixed formula:

```text
weight = abs(learned_offset) / (abs(learned_offset) + q80)
guarded_offset = learned_offset * weight
```

If fewer than 20 completed error samples exist, retain the original learned offset (not the baseline). The formula, 60-day window, 20-day minimum and 80th percentile are declared before reading any Phase 26 outcome. **No thresholds are optimized on the already studied evaluation months or on the November 28 incident.** The error quantile is a descriptive historical measure; it is **not a statistically validated 80% prediction interval**.

Compare 7 strategies on identical measured future targets: uncorrected 48-hour/7-day blend, six-hour correction, trend-gated correction, Phase 24 conditional, Phase 25 learned residual, fixed 50% shrink, and Phase 26 uncertainty shrink. The fixed-half comparator checks whether a complexity increase adds value beyond simple attenuation. Score all strategies using daily 24-hour issuance MAE; avoid pretending the 96 quarter-hours are independent forecasts.

## Validation and limitations

1. Phase 25 trained its offset using past completed simulations. Phase 26 reads **frozen** Phase 25 predictions and applies its uncertainty estimate exclusively from prior completed Phase 25 *prequential* errors. Each prediction is made before looking at its own future label.
2. The 26-hour embargo excludes the immediately prior daily issuance. Scripts enforce a 60-minute-plus publication safety buffer in earlier phases; the 26-hour holdout here is conservative for whole-24-hour labels.
3. All April–September 2026 periods have been explored in previous phases and are **not independent holdouts**. Fingrid historical CSVs may contain revisions that were not yet public at original issuance; this cannot be proven away from a retrospective file.
4. Check whether the uncertainty method improves against Phase 25, the no-correction baseline, and the fixed-half adjustment **in each month**, not only in aggregate. The report includes post-hoc coverage of the q80 band, the share of corrections retained, days helped/harmed, and worst guard failures.
5. A disappointing or unstable result is meaningful. Do **not** promote any of these methods to the operational forecaster solely because of historical replay. A future step should freeze a candidate and collect new independent shadow forecasts.
