# Phase 24 — Conditional level-shift correction (historical research)

**Status: research-only historical diagnostic; not deployed.** This phase uses the **Phase 23b daily CSV** as its sole input. It does not issue new forecasts, read credentials, retrain models, alter immutable shadow issuances, update operational `gridwise.forward`, or update the Render demo.

## Question

Can a conservative policy choose, **before the next 24-hour forecasts are scored**, whether to use:

- `uncorrected`: the frozen blend of 48-hour and 7-day demand lags;
- `six_hour_median`: the original capped, exponentially decaying six-hour level correction;
- `trend_gated`: the Phase 23b reduced correction when the latest residuals weaken?

The outcome of November 28 showed that a large recent discrepancy can be misleading, but its realized error is **not used to fit or select this policy**. Other 2026 periods have already been inspected in GridWise development. Therefore, even this chronological evaluation is **not an untouched holdout** and is not proof of live forecast performance.

## Design

The policy begins evaluation on **April 1, 2026** and processes one simulated issuance at **13:30 UTC** per day through September 30. January–March is warmup history, not evaluated. On each day, the selector:

1. Builds a history of at most the previous 120 days of forecasts **whose full 24-hour target window could already be measured**. A fixed **26-hour results embargo** excludes yesterday's issuance; it covers the last target's 15-minute completion, an assumed 75-minute publication buffer, and a little slack.
2. Uses only issue-time inputs from Phase 23b: the six-hour median residual, latest-four median residual, change from early to latest residual, and Finnish weekend flag. It does **not** use the current day's targets, MAE, or signed bias.
3. Locates up to 30 historically similar completed issuances using fixed, scaled feature distances. A minimum of 45 prior issuances and 18 sufficiently close examples is needed to try a correction.
4. Rejects small corrections (six-hour median absolute magnitude below 150 MW). For larger corrections, estimates their expected MAE advantage relative to the uncorrected baseline using the matched past issues. Requires a distance-weighted win rate of at least 55%, and an expected advantage exceeding 40 MW **after penalizing historical downside**. Otherwise uses `uncorrected`.
5. Records its choice and reasoning **before** looking up the selected method's realized MAE for that day. Continues chronologically so later decisions can use earlier *completed* issuances only.

These are **fixed experimental heuristic rules**, not optimized or fitted against the historical outcomes of the current issuance. Because earlier development examined these months (and motivated the input features), the experiment remains exploratory, even with the time embargo. It is also a **model-free baseline selection experiment** and does not select among LightGBM models.

## Initial result on the supplied Phase 23b CSV

| Period | Days | No correction MAE | Always six-hour MAE | Always gated MAE | Conditional MAE |
|---|---:|---:|---:|---:|---:|
| Apr–Jun 2026 | 91 | 480.4 MW | **370.2 MW** | 371.2 MW | 375.6 MW |
| Jul–Sep 2026 | 92 | 308.4 MW | 289.9 MW | **281.3 MW** | 291.4 MW |

The conditional policy improved upon always using the uncorrected baseline in both development periods. **It did not beat the best fixed correction in either period.** It selected `uncorrected` on 39/91 April–June days and 70/92 July–September days. This is **not** sufficient evidence to promote the policy or to assert that it prevents correction failures; selection itself is an open research problem.

## Run (Windows PowerShell)

From the GridWise project root, after Phase 23b has generated `data/model_outputs/trend_shift_daily.csv`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m gridwise.conditional_shift
Invoke-Item .\data\model_outputs\conditional_shift_monthly.png
```

If the Phase 23b daily CSV is missing, generate it first:

```powershell
.\.venv\Scripts\python.exe -m gridwise.trend_shift
```

The command saves three **ignored** research outputs:

- `data/live/conditional_shift_diagnostic.json`: sample counts, monthly and period MAEs, candidate definitions, cutoff rules, file SHA-256 provenance, and selected-method counts
- `data/model_outputs/conditional_shift_decisions.csv`: **one decision per issuance**, reason, latest eligible training issuance, analog count, estimated advantage, and subsequently realized daily MAEs
- `data/model_outputs/conditional_shift_monthly.png`: month-by-month four-method MAE chart

No Docker rebuild is required for this phase; there is no new dashboard panel or API endpoint.

## Important interpretation

Historical labels in Phase 23b were reconstructed from saved consumption data and are not independent, immutable point-in-time data snapshots. The 26-hour rule protects the experiment from using *later outcomes* in a decision, but it cannot prove all historical source values were originally available without revisions. Differences in issuer timing, weather, weekdays, seasonality, and holiday regimes may break the policy on future dates. A credible promotion decision needs fresh, independently issued, archived shadow forecasts with later paired validation.
