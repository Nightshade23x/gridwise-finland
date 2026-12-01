"""Phase 24: chronological, research-only conditional correction selection.

The selector uses *only past, completed daily forecast errors* and issue-time
anchor metadata from Phase 23b. It is evaluated prequentially: the decision for
each new day is made before reading that day's target losses. No issued forecast,
model, dashboard or archive is modified.

All dates used by this experiment have been examined during GridWise development;
these are NOT a fresh holdout or prospective shadow results.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .refresh import ROOT, atomic_json
from .trend_shift import DAILY_CSV, PERIODS

REPORT = Path("data/live/conditional_shift_diagnostic.json")
AUDIT_CSV = Path("data/model_outputs/conditional_shift_decisions.csv")
CHART = Path("data/model_outputs/conditional_shift_monthly.png")

# Methods are fixed, with the uncorrected reference as the safety fallback.
CANDIDATES = ("six_hour_median", "trend_gated")
REFERENCE = "uncorrected"

# Conservative, PREDECLARED policy parameters, not tuned against any day in
# Apr-Sep 2026 or the observed November 28, 2026 forward failure.
PUBLISHED_DELAY_HOURS = 26.0  # 24h horizon + completed quarter-hour + 75m + margin
MAX_TRAINING_AGE_DAYS = 120
MIN_TRAINING_DAYS = 45
NEIGHBORS = 30
MAX_ANALOG_DISTANCE = 3.0
MIN_ANALOGS = 18
MIN_MEDIAN_OFFSET_MW = 150.0
MIN_EXPECTED_ADVANTAGE_MW = 40.0
MIN_WIN_RATE = 0.55
DOWNSIDE_PENALTY = 0.25

NUMERIC_COLS = (
    "median_6h_mw", "recent_four_median_mw", "early_to_recent_change_mw",
    "mae_uncorrected", "mae_six_hour_median", "mae_trend_gated",
    "matched_targets",
)
ISSUE_FEATURES = ("median_6h_mw", "recent_four_median_mw",
                  "early_to_recent_change_mw", "weekend")
EVAL_START = pd.Timestamp("2026-04-01T00:00:00Z")
EVAL_END = pd.Timestamp("2026-10-01T00:00:00Z")


def read_daily(path: Path) -> pd.DataFrame:
    """Read a Phase 23b artifact and enforce all metadata/metric constraints."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase 23b daily results: {path}; run python -m gridwise.trend_shift")
    daily = pd.read_csv(path)
    missing = {"issue_utc", "weekend", *NUMERIC_COLS} - set(daily.columns)
    if missing:
        raise ValueError(f"Phase 23b daily results missing columns: {sorted(missing)}")
    if daily.empty:
        raise ValueError("Phase 23b daily results are empty")
    stamp = pd.to_datetime(daily["issue_utc"], utc=True, errors="raise")
    if stamp.isna().any() or stamp.duplicated().any() or not stamp.is_monotonic_increasing:
        raise ValueError("Issuance timestamps must be unique, sorted and non-null")
    if not (stamp.dt.hour.eq(13) & stamp.dt.minute.eq(30)).all():
        raise ValueError("Expected Phase 23b's fixed 13:30 UTC simulated issue time")
    if not (stamp.diff().dropna() >= pd.Timedelta(days=1)).all():
        raise ValueError("At most one independent simulated issuance per day")
    for name in NUMERIC_COLS:
        col = pd.to_numeric(daily[name], errors="coerce")
        if col.isna().any() or not np.isfinite(col.to_numpy(dtype=float)).all():
            raise ValueError(f"Missing, invalid or infinite values in {name}")
        daily[name] = col
    if (daily[[f"mae_{name}" for name in (REFERENCE, *CANDIDATES)]] < 0).any().any():
        raise ValueError("MAE cannot be negative")
    if not daily["matched_targets"].between(80, 96).all():
        raise ValueError("Each issuance needs 80–96 matched targets")
    if (daily["median_6h_mw"].abs() > 1500.001).any():
        raise ValueError("Six-hour median exceeds the Phase 23b cap")
    # Avoid misleading truthiness of nonempty strings such as 'False'.
    values = daily["weekend"].astype(str).str.strip().str.lower()
    if not values.isin(["true", "false"]).all():
        raise ValueError("Expected true/false weekend flags")
    daily["weekend"] = values.eq("true")
    if not (daily["weekend"].to_numpy() ==
            (stamp.dt.tz_convert("Europe/Helsinki").dt.dayofweek >= 5).to_numpy()).all():
        raise ValueError("Weekend feature does not match Finnish local day")
    daily["issue_time"] = stamp
    return daily


def _distances(past: pd.DataFrame, current: pd.Series) -> np.ndarray:
    """Fixed issue-time-only similarity metric; never uses any MAE columns."""
    if past.empty:
        return np.empty(0)
    p = past
    return np.sqrt(
        ((p["median_6h_mw"].to_numpy() - float(current["median_6h_mw"])) / 700) ** 2
        + ((p["recent_four_median_mw"].to_numpy() - float(current["recent_four_median_mw"])) / 700) ** 2
        + ((p["early_to_recent_change_mw"].to_numpy() - float(current["early_to_recent_change_mw"])) / 400) ** 2
        + (p["weekend"].to_numpy(dtype=bool) != bool(current["weekend"])) * 0.8 ** 2
    )


def pick_method(current: pd.Series, history: pd.DataFrame) -> dict:
    """Return the method chosen using *past, completed* issues only.

    A 26-hour embargo excludes the immediately preceding daily issuance because
    its final measurements cannot yet meet the source-availability buffer.
    """
    issue = pd.Timestamp(current["issue_time"])
    if issue.tzinfo is None:
        raise ValueError("Issue time must carry a timezone")
    if not set(ISSUE_FEATURES).issubset(current.index):
        raise ValueError("Missing issue-time features")
    if not {"issue_time", *ISSUE_FEATURES, *[f"mae_{m}" for m in (REFERENCE, *CANDIDATES)]}.issubset(history.columns):
        raise ValueError("Missing completed historical issuance fields")
    h = history.loc[
        (history["issue_time"] <= issue - pd.Timedelta(hours=PUBLISHED_DELAY_HOURS))
        & (history["issue_time"] >= issue - pd.Timedelta(days=MAX_TRAINING_AGE_DAYS))
    ].copy()
    last = h["issue_time"].max().isoformat() if not h.empty else None
    result = {"selected_method": REFERENCE, "reason": "insufficient_history",
              "history_count": int(len(h)), "neighbor_count": 0,
              "latest_completed_issue_utc": last,
              "estimated_gain_mw": None, "estimated_win_rate": None}
    if len(h) < MIN_TRAINING_DAYS:
        return result
    if abs(float(current["median_6h_mw"])) < MIN_MEDIAN_OFFSET_MW:
        result["reason"] = "small_issuance_shift"
        return result
    distances = _distances(h, current)
    close = np.flatnonzero(distances <= MAX_ANALOG_DISTANCE)
    if len(close) < MIN_ANALOGS:
        result["reason"] = "insufficient_close_analogs"
        return result
    rank = close[np.argsort(distances[close], kind="stable")[:NEIGHBORS]]
    neighbors = h.iloc[rank]
    weights = 1 / (0.5 + distances[rank])
    weights = weights / weights.sum()
    result["neighbor_count"] = len(neighbors)
    base = neighbors["mae_uncorrected"].to_numpy(dtype=float)
    best = None
    for candidate in CANDIDATES:
        loss = neighbors[f"mae_{candidate}"].to_numpy(dtype=float)
        improvement = base - loss
        expected = float(np.dot(weights, improvement))
        # A correction can have a good average yet cause a damaging bad day.
        # Penalise its mean positive excess loss on historical analogues.
        downside = float(np.dot(weights, np.maximum(0, -improvement)))
        risk_adjusted = expected - DOWNSIDE_PENALTY * downside
        wins = float(np.dot(weights, (improvement > 0).astype(float)))
        if wins >= MIN_WIN_RATE and risk_adjusted >= MIN_EXPECTED_ADVANTAGE_MW:
            if best is None or risk_adjusted > best[0]:
                best = (risk_adjusted, candidate, wins)
    if best is not None:
        result.update(selected_method=best[1], reason="historical_analog_support",
                      estimated_gain_mw=round(float(best[0]), 3),
                      estimated_win_rate=round(float(best[2]), 4))
    else:
        result["reason"] = "risk_guard_keeps_baseline"
    return result


def _summary(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"issuances": 0}
    base = frame["mae_uncorrected"].to_numpy(dtype=float)
    chosen = frame["selected_mae_mw"].to_numpy(dtype=float)
    result = {"issuances": len(frame), "matched_targets": int(frame["matched_targets"].sum()),
              "mean_daily_mae_mw": {m: round(float(frame[f"mae_{m}"].mean()), 3)
                                      for m in (REFERENCE, *CANDIDATES)},
              "conditional_mae_mw": round(float(chosen.mean()), 3),
              "conditional_vs_baseline_percent": round(float((base.mean() - chosen.mean()) / base.mean() * 100), 2)
                  if base.mean() else None,
              "conditional_vs_six_hour_percent": round(float(
                  (frame["mae_six_hour_median"].mean() - chosen.mean()) /
                  frame["mae_six_hour_median"].mean() * 100), 2),
              "days_better_than_baseline": int((chosen < base).sum()),
              "days_worse_than_baseline": int((chosen > base).sum()),
              "days_equal_baseline": int((chosen == base).sum()),
              "selections": {m: int((frame["selected_method"] == m).sum())
                             for m in (REFERENCE, *CANDIDATES)}}
    return result


def evaluate(daily: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Chronological prequential evaluation on Apr-Sep, warmup Jan-Mar only."""
    if not {"issue_time", *ISSUE_FEATURES, *[f"mae_{m}" for m in (REFERENCE, *CANDIDATES)]}.issubset(daily.columns):
        raise ValueError("Invalid daily diagnostic schema")
    if daily["issue_time"].duplicated().any() or not daily["issue_time"].is_monotonic_increasing:
        raise ValueError("Issuances must be unique and in chronological order")
    audits = []
    for i in range(len(daily)):
        current = daily.iloc[i]
        if not (EVAL_START <= current["issue_time"] < EVAL_END):
            continue
        # Only pass preceding rows; embargo and 120d window enforced in pick_method.
        decision = pick_method(current, daily.iloc[:i])
        selected = decision["selected_method"]
        audit = {"issue_utc": current["issue_time"].isoformat(),
                 "month": current["issue_time"].strftime("%Y-%m"),
                 "weekend": bool(current["weekend"]),
                 "median_6h_mw": float(current["median_6h_mw"]),
                 "recent_four_median_mw": float(current["recent_four_median_mw"]),
                 "early_to_recent_change_mw": float(current["early_to_recent_change_mw"]),
                 "matched_targets": int(current["matched_targets"]),
                 **decision, "selected_mae_mw": float(current[f"mae_{selected}"])}
        # Realized errors are ONLY added after the selection was made.
        for m in (REFERENCE, *CANDIDATES):
            audit[f"mae_{m}"] = float(current[f"mae_{m}"])
        audit["realized_improvement_mw"] = round(
            audit["mae_uncorrected"] - audit["selected_mae_mw"], 3)
        audits.append(audit)
    if not audits:
        raise ValueError("No Phase 24 later-period issuances found")
    result = pd.DataFrame(audits)
    periods = {}
    for name, start, stop in PERIODS[1:]:
        subset = result.loc[(result["issue_utc"] >= start) & (result["issue_utc"] < stop)]
        periods[name] = _summary(subset)
    monthly = {name: _summary(piece) for name, piece in result.groupby("month", sort=True)}
    report = {"schema_version": 1, "kind": "conditional_shift_selection_diagnostic",
              "status": "evaluated", "evaluated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
              "warmup": "2026-01-01 to 2026-03-31; policy not evaluated on warmup days",
              "evaluation_periods": periods, "by_month": monthly,
              "coverage": {"evaluated_issuances": len(result),
                           "common_targets": int(result["matched_targets"].sum())},
              "policy_parameters": {"methods": [REFERENCE, *CANDIDATES],
                                    "published_delay_hours": PUBLISHED_DELAY_HOURS,
                                    "lookback_days": MAX_TRAINING_AGE_DAYS,
                                    "minimum_history_days": MIN_TRAINING_DAYS,
                                    "neighbors": NEIGHBORS,
                                    "max_distance": MAX_ANALOG_DISTANCE,
                                    "minimum_analogs": MIN_ANALOGS,
                                    "minimum_shift_mw": MIN_MEDIAN_OFFSET_MW,
                                    "minimum_risk_adjusted_gain_mw": MIN_EXPECTED_ADVANTAGE_MW,
                                    "minimum_win_rate": MIN_WIN_RATE,
                                    "downside_penalty": DOWNSIDE_PENALTY,
                                    "features_available_at_issue": list(ISSUE_FEATURES)},
              "notes": [
                  "Exploratory historical replay only; previous development has examined every listed period.",
                  "Decisions use issue-time residual metadata and earlier COMPLETED forecast errors only.",
                  "Outcomes from the immediately preceding daily issuance are embargoed for 26 hours.",
                  "No model fitting on the target issuance; current outcomes are read only after choosing.",
                  "The daily CSV is a historical reconstruction and does not prove source revision availability at issuance.",
                  "A conditional decision is not a new issued forecast or verified live performance.",
                  "No operational forecast, immutable shadow archive, Render demo or model parameters changed.",
              ]}
    return report, result


def save_chart(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    months = list(report["by_month"])
    x = np.arange(len(months))
    series = ((REFERENCE, "No correction"), ("six_hour_median", "Six-hour correction"),
              ("trend_gated", "Trend-gated"), ("conditional", "Conditional selector"))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    width = .2
    for i, (key, label) in enumerate(series):
        values = [(report["by_month"][m]["conditional_mae_mw"] if key == "conditional"
                   else report["by_month"][m]["mean_daily_mae_mw"][key]) for m in months]
        ax.bar(x + (i - 1.5) * width, values, width, label=label)
    ax.set_xticks(x, [m[5:] for m in months])
    ax.set_xlabel("2026 month")
    ax.set_ylabel("Mean daily MAE (MW)")
    ax.set_title("Phase 24: past-only conditional policy — exploratory historical replay")
    ax.legend(ncol=2)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Research-only, past-data conditional correction selection")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    path = root / DAILY_CSV
    data = read_daily(path)
    report, audit = evaluate(data)
    report["source_daily_csv_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(root / REPORT, report)
    out = root / AUDIT_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out, index=False)
    save_chart(report, root / CHART)
    print(f"Chronological Phase 24 evaluation: {report['coverage']['evaluated_issuances']} daily issues")
    for name, item in report["evaluation_periods"].items():
        print(f"  {name} ({item['issuances']}): uncorrected {item['mean_daily_mae_mw']['uncorrected']:.1f} MW; "
              f"always-six-hour {item['mean_daily_mae_mw']['six_hour_median']:.1f} MW; "
              f"always-trend {item['mean_daily_mae_mw']['trend_gated']:.1f} MW; "
              f"conditional {item['conditional_mae_mw']:.1f} MW")
        print(f"    selected {item['selections']} | improvement vs baseline: "
              f"{item['conditional_vs_baseline_percent']:+.2f}%")
    print(f"Saved: {root / REPORT}; {root / AUDIT_CSV}; {root / CHART}")
    print("Research-only historical diagnostic. No issued or operational forecast changed.")


if __name__ == "__main__":
    main()
