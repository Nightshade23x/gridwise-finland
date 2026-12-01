"""Phase 25: prequential learning of a signed 24h demand correction.

RESEARCH ONLY. The fitted ridge model learns an issuance-level, continuously
valued exponential-decay offset. Labels use measured future demand for *past,
completed* simulations only. Every evaluation origin is predicted with past
information; no issued archive, model artifact, or production forecast changes.

All January-September 2026 data were previously explored: not a fresh holdout.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .conditional_shift import (PUBLISHED_DELAY_HOURS, MAX_TRAINING_AGE_DAYS,
                                MIN_TRAINING_DAYS, pick_method, read_daily)
from .forward import feature_table
from .level_shift import _valid, prepared_history
from .refresh import ROOT, atomic_json
from .trend_shift import (DAILY_CSV, DECAY_HOURS, REFERENCE,
                          forecast_curves)

REPORT = Path("data/live/residual_regression_diagnostic.json")
AUDIT_CSV = Path("data/model_outputs/residual_regression_daily.csv")
CHART = Path("data/model_outputs/residual_regression_monthly.png")

EVALUATION_START = pd.Timestamp("2026-04-01T00:00:00Z")
EVALUATION_END = pd.Timestamp("2026-10-01T00:00:00Z")
OFFSET_CAP_MW = 1500.0
RIDGE_PENALTY = 12.0  # fixed before inspecting Phase 25 results
METHODS = ("uncorrected", "six_hour_median", "trend_gated", "conditional", "learned")
ISSUE_FEATURES = (
    "median_6h_scaled", "recent_four_scaled", "trend_scaled", "weekend",
    "weekday_sin", "weekday_cos", "year_sin", "year_cos",
)


def issue_features(rows: pd.DataFrame) -> np.ndarray:
    """Fixed-scale predictors known at issuance; deliberately no outcome fields."""
    required = {"issue_time", "median_6h_mw", "recent_four_median_mw",
                "early_to_recent_change_mw", "weekend"}
    if not required.issubset(rows.columns):
        raise ValueError(f"Missing issuance-only features: {sorted(required - set(rows.columns))}")
    if rows.empty:
        return np.empty((0, len(ISSUE_FEATURES)), dtype=float)
    time = pd.DatetimeIndex(pd.to_datetime(rows["issue_time"], utc=True))
    local = time.tz_convert("Europe/Helsinki")
    dow = local.dayofweek.to_numpy(dtype=float)
    doy = local.dayofyear.to_numpy(dtype=float)
    features = np.column_stack([
        rows["median_6h_mw"].to_numpy(dtype=float) / 1000.0,
        rows["recent_four_median_mw"].to_numpy(dtype=float) / 1000.0,
        rows["early_to_recent_change_mw"].to_numpy(dtype=float) / 1000.0,
        rows["weekend"].to_numpy(dtype=float),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
    ])
    if not np.isfinite(features).all():
        raise ValueError("Issuance feature matrix has invalid values")
    return features


def optimal_past_offset(reference, actual, lead_hours) -> float:
    """Best capped exp-decay offset under historical MAE, for a COMPLETED day.

    The MAE minimizer is the weighted median of (actual-reference)/decay,
    with positive decay factors as weights. Never use this label for the
    current/future issuance's prediction.
    """
    reference = np.asarray(reference, dtype=float)
    actual = np.asarray(actual, dtype=float)
    lead = np.asarray(lead_hours, dtype=float)
    if (reference.ndim != 1 or len(reference) == 0 or reference.shape != actual.shape or
            reference.shape != lead.shape or not np.isfinite(reference).all() or
            not np.isfinite(actual).all() or not np.isfinite(lead).all() or
            (reference < 0).any() or (actual < 0).any() or (lead <= 0).any() or
            (lead > 24).any()):
        raise ValueError("Optimal historical offset requires finite matching forecast rows")
    weights = np.exp(-lead / DECAY_HOURS)
    residual_ratio = (actual - reference) / weights
    order = np.argsort(residual_ratio, kind="stable")
    selection = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2, side="left")
    return float(np.clip(residual_ratio[order[min(selection, len(order) - 1)]],
                         -OFFSET_CAP_MW, OFFSET_CAP_MW))


def fit_ridge(past: pd.DataFrame, offsets: np.ndarray) -> np.ndarray:
    """L2-regularized linear model, intercept unpenalized, no fitted scaling."""
    if len(past) < MIN_TRAINING_DAYS or len(past) != len(offsets):
        raise ValueError("Ridge training requires enough complete past issuances")
    x = issue_features(past)
    labels = np.asarray(offsets, dtype=float) / 1000.0
    if not np.isfinite(labels).all() or (np.abs(labels) > OFFSET_CAP_MW / 1000 + 1e-8).any():
        raise ValueError("Training offsets must be finite and capped")
    design = np.column_stack([np.ones(len(x)), x])
    penalty = np.diag([0.0] + [RIDGE_PENALTY] * x.shape[1])
    return np.linalg.solve(design.T @ design + penalty, design.T @ labels)


def predict_offset(current: pd.DataFrame, completed: pd.DataFrame,
                   completed_labels: np.ndarray) -> tuple[float, dict]:
    """Fit only on completed history handed to us, excluding unfinished rows."""
    if len(current) != 1 or len(completed) != len(completed_labels):
        raise ValueError("Supply one current issuance and matching past labels")
    issue = pd.Timestamp(current["issue_time"].iloc[0])
    if issue.tzinfo is None:
        raise ValueError("Issuance time must include timezone")
    if len(completed):
        dates = pd.to_datetime(completed["issue_time"], utc=True)
        if (dates > issue - pd.Timedelta(hours=PUBLISHED_DELAY_HOURS)).any() or (
                dates < issue - pd.Timedelta(days=MAX_TRAINING_AGE_DAYS)).any():
            raise ValueError("Training includes unavailable or overage forecast outcomes")
    provenance = {"training_days": int(len(completed)),
                  "latest_completed_issue_utc": (pd.Timestamp(completed["issue_time"].max()).isoformat()
                                                 if len(completed) else None),
                  "model": "fixed_scale_ridge" if len(completed) >= MIN_TRAINING_DAYS
                  else "baseline_fallback"}
    if len(completed) < MIN_TRAINING_DAYS:
        return 0.0, provenance
    weights = fit_ridge(completed, completed_labels)
    x = np.r_[1.0, issue_features(current)[0]]
    value = float(np.clip((x @ weights) * 1000, -OFFSET_CAP_MW, OFFSET_CAP_MW))
    if not np.isfinite(value):
        raise ValueError("Non-finite learned offset")
    return value, provenance


def reconstruct_windows(daily: pd.DataFrame, demand: pd.DataFrame) -> dict:
    """Recreate 96 target predictions; verify same-input Phase 23b MAEs.

    The future observations here are stored as labels/evaluation targets. They
    NEVER enter issuance predictors or the model used for that day's prediction.
    """
    required = {"issue_time", "matched_targets", "median_6h_mw",
                "recent_four_median_mw", "gated_offset_mw", "mae_uncorrected",
                "mae_six_hour_median", "mae_trend_gated"}
    if not required.issubset(daily.columns):
        raise ValueError("Missing Phase 23b columns needed for matching the original evaluation")
    features = feature_table(demand).set_index("timestamp_utc", drop=False)
    stamps = features["timestamp_utc"]
    out = {}
    for item in daily.itertuples(index=False):
        issue = pd.Timestamp(item.issue_time)
        targets = features.loc[(stamps > issue) & (stamps <= issue + pd.Timedelta(hours=24))].copy()
        targets = targets.loc[_valid(targets, ["demand_mw", REFERENCE])]
        if len(targets) != int(item.matched_targets):
            raise ValueError(f"Historical targets mismatch Phase 23b on {issue.date()}; regenerate Phase 23b")
        truth = targets["demand_mw"].to_numpy(dtype=float)
        baseline = targets[REFERENCE].to_numpy(dtype=float)
        lead = ((targets["timestamp_utc"] - issue).dt.total_seconds() / 3600).to_numpy(dtype=float)
        decay = np.exp(-lead / DECAY_HOURS)
        expected = {
            "uncorrected": baseline,
            "six_hour_median": np.maximum(0, baseline + float(item.median_6h_mw) * decay),
            "trend_gated": np.maximum(0, baseline + float(item.gated_offset_mw) * decay),
        }
        for name, predicted in expected.items():
            value = np.abs(predicted - truth).mean()
            previous = float(getattr(item, f"mae_{name}"))
            if abs(value - previous) > 0.05:
                raise ValueError(f"Historical {name} MAE differs from Phase 23b on {issue.date()}; "
                                 "inspect source revisions and regenerate Phase 23b")
        out[issue] = {"actual": truth, "baseline": baseline, "decay": decay,
                      "curves": expected,
                      "optimal_offset_posthoc_mw": optimal_past_offset(baseline, truth, lead)}
    return out


def _summarize(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {"issuances": 0, "matched_targets": 0}
    scores = {m: round(float(rows[f"mae_{m}"].mean()), 3) for m in METHODS}
    base = rows["mae_uncorrected"].to_numpy(dtype=float)
    learned = rows["mae_learned"].to_numpy(dtype=float)
    return {
        "issuances": int(len(rows)),
        "matched_targets": int(rows["matched_targets"].sum()),
        "mean_daily_mae_mw": scores,
        "learned_vs_uncorrected_percent": round(float(100 * (base.mean() - learned.mean()) / base.mean()), 2)
            if base.mean() else None,
        "learned_vs_six_hour_percent": round(float(100 * (scores["six_hour_median"] - scores["learned"]) /
                                                     scores["six_hour_median"]), 2)
            if scores["six_hour_median"] else None,
        "learned_days_better_than_baseline": int((learned < base - 1e-9).sum()),
        "learned_days_worse_than_baseline": int((learned > base + 1e-9).sum()),
        "learned_days_tied_baseline": int((np.abs(learned - base) <= 1e-9).sum()),
        "mean_signed_learned_offset_mw": round(float(rows["learned_offset_mw"].mean()), 3),
    }


def evaluate(daily: pd.DataFrame, demand: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Warm up Jan-Mar; score Apr-Sep with a fresh ridge fit at each origin."""
    if daily.empty or "issue_time" not in daily or not daily["issue_time"].is_monotonic_increasing:
        raise ValueError("Daily issuances must be present and chronological")
    reconstructed = reconstruct_windows(daily, demand)
    labels = np.asarray([reconstructed[t]["optimal_offset_posthoc_mw"] for t in daily["issue_time"]])
    audits = []
    for index, current in daily.iterrows():
        issue = pd.Timestamp(current["issue_time"])
        if issue < EVALUATION_START or issue >= EVALUATION_END:
            continue
        eligible = (daily["issue_time"] <= issue - pd.Timedelta(hours=PUBLISHED_DELAY_HOURS)) & (
            daily["issue_time"] >= issue - pd.Timedelta(days=MAX_TRAINING_AGE_DAYS))
        past = daily.loc[eligible]
        # The all-day label array is NEVER fitted wholesale. The single-index
        # eligibility mask is applied to BOTH input features and target labels.
        learned_offset, provenance = predict_offset(daily.loc[[index]], past, labels[eligible.to_numpy()])
        frame = reconstructed[issue]
        learned = np.maximum(0, frame["baseline"] + learned_offset * frame["decay"])
        # Phase 24 selection may use only the same completed past rows.
        decision = pick_method(current, past)
        chosen = frame["curves"][decision["selected_method"]]
        methods = {**frame["curves"], "conditional": chosen, "learned": learned}
        errors = {f"mae_{m}": float(np.abs(curve - frame["actual"]).mean()) for m, curve in methods.items()}
        biases = {f"bias_{m}": float(np.mean(curve - frame["actual"])) for m, curve in methods.items()}
        audits.append({"issue_utc": issue.isoformat(), "month": issue.strftime("%Y-%m"),
                       "weekday": issue.tz_convert("Europe/Helsinki").day_name(),
                       "matched_targets": int(len(frame["actual"])),
                       "training_days": provenance["training_days"],
                       "latest_completed_issue_utc": provenance["latest_completed_issue_utc"],
                       "regression_status": provenance["model"],
                       "learned_offset_mw": round(learned_offset, 3),
                       "optimal_offset_posthoc_mw": round(frame["optimal_offset_posthoc_mw"], 3),
                       "conditional_selected": decision["selected_method"],
                       **{key: round(value, 3) for key, value in {**errors, **biases}.items()},
                       "learned_minus_baseline_mae_mw": round(errors["mae_learned"] - errors["mae_uncorrected"], 3)})
    output = pd.DataFrame(audits)
    if output.empty:
        raise ValueError("No eligible April-September issues for the learned regression experiment")
    period_ranges = (("later_development", "2026-04-01", "2026-07-01"),
                     ("previously_seen_stress", "2026-07-01", "2026-10-01"))
    periods = {name: _summarize(output.loc[(output["issue_utc"] >= start) &
                                          (output["issue_utc"] < end)])
               for name, start, end in period_ranges}
    months = {name: _summarize(group) for name, group in output.groupby("month", sort=True)}
    weekdays = {name: _summarize(group) for name, group in output.groupby("weekday", sort=True)}
    failures = output.nlargest(5, "learned_minus_baseline_mae_mw")
    report = {"schema_version": 1, "kind": "learned_residual_correction_diagnostic",
              "status": "evaluated", "evaluated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
              "warmup": "2026-01-01 to 2026-03-31 (training only; not scored)",
              "model": {"type": "L2-regularized linear regression (NumPy)",
                        "target": "post-hoc MAE-minimizing capped exponential-decay offset from a completed historical issuance",
                        "issue_time_features": list(ISSUE_FEATURES),
                        "regularization": RIDGE_PENALTY, "offset_cap_mw": OFFSET_CAP_MW,
                        "decay_hours": DECAY_HOURS,
                        "publication_embargo_hours": PUBLISHED_DELAY_HOURS,
                        "rolling_training_days": MAX_TRAINING_AGE_DAYS,
                        "minimum_completed_days": MIN_TRAINING_DAYS},
              "evaluation_periods": periods, "by_month": months, "by_weekday": weekdays,
              "coverage": {"evaluated_issuances": int(len(output)),
                           "common_targets": int(output["matched_targets"].sum()),
                           "reconstructed_historical_issuances": int(len(reconstructed))},
              "worst_five_relative_to_uncorrected": [
                  {"issue_utc": x.issue_utc, "extra_mae_mw": float(x.learned_minus_baseline_mae_mw),
                   "learned_offset_mw": float(x.learned_offset_mw)}
                  for x in failures.itertuples(index=False)],
              "notes": [
                  "Exploratory retrospective replay: every historical period has previously been studied.",
                  "The regression is refitted at each issuance using only outcomes from at least 26 hours earlier.",
                  "The future-target MAE-optimal offset is calculated only as a training label after that issuance completed.",
                  "Fixed features and ridge penalty are declared in code, not optimized using Apr-Sep results.",
                  "All methods are scored on the same actual quarter-hours; each daily issuance is one unit.",
                  "The historical CSV does not prove original publication-time revisions or visibility.",
                  "No ML package or model artifact is installed; this experiment never changes issued forecasts.",
              ]}
    return report, output


def save_chart(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(report["by_month"])
    values = np.arange(len(labels))
    comparison = (("uncorrected", "Baseline"), ("six_hour_median", "Six-hour"),
                  ("trend_gated", "Trend-gated"), ("conditional", "Phase 24"),
                  ("learned", "Learned residual"))
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    for i, (method, title) in enumerate(comparison):
        heights = [report["by_month"][month]["mean_daily_mae_mw"][method] for month in labels]
        ax.bar(values + (i - 2) * 0.16, heights, width=0.16, label=title)
    ax.set_xticks(values, [m[5:] for m in labels])
    ax.set_ylabel("Mean per-issuance MAE (MW)")
    ax.set_xlabel("2026 month")
    ax.set_title("Phase 25: learned residual correction — historical replay, not a holdout")
    ax.legend(ncol=3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 25 research-only learned residual correction")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    daily_path = root / DAILY_CSV
    history_path = root / "data/processed/consumption_2024_2026.csv"
    daily = read_daily(daily_path)
    report, audit = evaluate(daily, prepared_history(root))
    report["source_daily_csv_sha256"] = hashlib.sha256(daily_path.read_bytes()).hexdigest()
    report["source_demand_csv_sha256"] = hashlib.sha256(history_path.read_bytes()).hexdigest()
    atomic_json(root / REPORT, report)
    audit_path = root / AUDIT_CSV
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_path, index=False)
    save_chart(report, root / CHART)
    print(f"Phase 25: {len(audit)} chronological daily issues, {audit['matched_targets'].sum()} shared targets")
    for name, row in report["evaluation_periods"].items():
        metrics = row["mean_daily_mae_mw"]
        print(f"  {name}: " + ", ".join(f"{key}={metrics[key]:.1f}" for key in METHODS) + " MW")
        print(f"    learned vs baseline {row['learned_vs_uncorrected_percent']:+.2f}%, "
              f"vs six-hour {row['learned_vs_six_hour_percent']:+.2f}%")
    print(f"Saved: {root / REPORT}; {root / AUDIT_CSV}; {root / CHART}")
    print("Exploratory retrospective replay only. No training artifact, issuance or production change.")


if __name__ == "__main__":
    main()
