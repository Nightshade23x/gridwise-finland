# Phase 25 — Learned residual correction (research only)

**Question:** Could a small model predict the *magnitude and sign* of the next 24-hour level correction more reliably than the fixed six-hour median, trend gate, or Phase 24's discrete selector?

## Run

From the repository root with the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.residual_regression
Invoke-Item .\data\model_outputs\residual_regression_monthly.png
```

Inputs:

- `data/processed/consumption_2024_2026.csv` — actual 15-minute measurements used to reconstruct 24-hour prediction targets.
- `data/model_outputs/trend_shift_daily.csv` — Phase 23b issue-time features and daily baseline losses. Run `python -m gridwise.trend_shift` first if missing.

Outputs:

- `data/live/residual_regression_diagnostic.json` — period, monthly, weekday, and five worst-day comparisons with hashes of both inputs.
- `data/model_outputs/residual_regression_daily.csv` — one auditable decision per forecast day, its training cutoff, learned offset, actual post-hoc optimum, baseline/other MAEs and biases.
- `data/model_outputs/residual_regression_monthly.png` — chart across all five strategies.

The command neither downloads data nor issues forecasts. It does not write trained model parameters or modify the Docker dashboard, operational LightGBM forecast, immutable shadow archive, or public demo.

## Methodology

One simulated 13:30 UTC issue per day, with 96 future quarter-hour predictions based on the **same 48-hour/7-day historical baseline** as Phase 23b. Jan–Mar 2026 serves as training warmup; Apr–Jun and Jul–Sep are chronological retrospective evaluation periods. All these dates have already been inspected in previous GridWise work, so they **must not be called an untouched holdout**.

The continuous target for each *completed historical day* is its optimal capped exponentially decaying signed offset under MAE:

`minimize_a mean(|baseline(t) + a*exp(-lead_hours/24) - actual(t)|)` with `-1500 <= a <= +1500 MW`.

This is the weighted median of `(actual - baseline) / exp(-lead_hours/24)` using the exponential decay factors as weights. It uses realized future actual demand as a **training label only for completed past issuances**, not as a feature or current-day input.

At each new evaluation issue, fit a deterministic NumPy ridge regression (penalty 12, intercept unpenalized, scaled features) on at most 120 days of **previous completed** outcomes. Exclude forecast issues less than 26 hours old; require at least 45 training days, otherwise output the uncorrected baseline. The latest training timestamp is recorded in every audit row.

Features available at issuance: 6-hour residual median, last-four residual median, early-to-recent change, Finnish local weekend flag, Finnish weekday sine/cosine, and calendar day-of-year sine/cosine. The predictor sees no current or future actual demand, target loss, or post-hoc optimal offset. Clamp the predicted signed offset to +/-1500 MW before applying the 24-hour exponential decay.

Compare to all four existing methods on identical measured target timestamps:

1. Uncorrected 50/50 historical demand baseline.
2. Always-applied six-hour median correction.
3. Always-applied trend-gated correction.
4. Past-only Phase 24 conditional method selector.
5. New learned, continuously valued correction.

The experiment checks that reconstructed uncorrected, six-hour and trend-gated daily MAEs match Phase 23b within 0.05 MW. If source values have been revised or a daily CSV is stale, it **fails instead of silently comparing incompatible rows**. Each day's 96 targets are correlated: report per-issuance MAE and counts, not 17,568 statistically independent trials.

## Decision rule

No candidate is promoted by this experiment, regardless of the numerical result. The ridge coefficient and features are predeclared rather than retuned to the known November 28 failure. Only independent, prospective forecasts with verified subsequent observations could support promotion, and the operational forecasting model is outside this experiment's scope.

## Limitations

- This is a development replay using historical demand files. Their values may have been revised after original publication; the code can enforce timestamp cutoffs but cannot prove original point-in-time source revisions.
- Today's backtest computes all historical labels offline and explicitly masks out current/uncompleted labels at each fit. `test_phase25_residual_regression.py` checks embargo, provenance and outcome-feature isolation.
- A single scalar offset with fixed decay cannot represent the detailed within-day residual shape; even a well-fit daily target may not improve quarter-hour MAE on genuinely new dates.
- Seasonal effects and Finnish holidays may shift between retrospective months and live operation. Treat the learned model as **research**, not production.
