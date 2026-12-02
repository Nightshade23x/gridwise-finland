"""Phase 26: research-only, past-only uncertainty adjustment of Phase 25 offsets.

Uses *prequential* Phase 25 daily forecasts and their subsequently completed
MAE-optimal offsets to estimate historical offset prediction errors. For each
new retrospective issue, only older issues at least 26h in the past can affect
the uncertainty estimate. The current issue's actual targets and optimal offset
are used for evaluation ONLY, after the decision is frozen.

Not a confidence interval with a coverage guarantee; historical demand records
may have been revised after their simulated issuance dates. No deployed change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .conditional_shift import PUBLISHED_DELAY_HOURS, read_daily
from .level_shift import prepared_history
from .refresh import ROOT, atomic_json
from .residual_regression import (AUDIT_CSV as LEARNED_DAILY, REPORT as LEARNED_REPORT,
                                  reconstruct_windows)
from .trend_shift import DAILY_CSV, DECAY_HOURS

REPORT = Path("data/live/residual_uncertainty_diagnostic.json")
AUDIT_CSV = Path("data/model_outputs/residual_uncertainty_daily.csv")
CHART = Path("data/model_outputs/residual_uncertainty_monthly.png")
DEMAND_CSV = Path("data/processed/consumption_2024_2026.csv")
ERROR_LOOKBACK_DAYS = 60
MIN_COMPLETED_ERRORS = 20
ERROR_QUANTILE = 0.80
# Fixed units; avoid constructing pandas Timedelta objects in warning-sensitive paths.
NS_PER_SECOND = 1_000_000_000
NS_PER_DAY = 24 * 60 * 60 * NS_PER_SECOND
DECISION_METHODS = ("uncorrected", "six_hour_median", "trend_gated", "conditional",
                    "learned", "half_learned", "uncertainty_guard")
PERIODS = (("later_development", "2026-04-01", "2026-07-01"),
           ("previously_seen_stress", "2026-07-01", "2026-10-01"))


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_learned_audit(path: Path) -> pd.DataFrame:
    """Strictly validate the Phase 25 prequential audit, including outcome columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase 25 audit: {path}; run python -m gridwise.residual_regression")
    audit = pd.read_csv(path)
    needed = {"issue_utc", "learned_offset_mw", "optimal_offset_posthoc_mw",
              "matched_targets", *[f"mae_{m}" for m in
                                   ("uncorrected", "six_hour_median", "trend_gated",
                                    "conditional", "learned")]}
    if missing := needed - set(audit.columns):
        raise ValueError(f"Phase 25 audit columns missing: {sorted(missing)}")
    if audit.empty:
        raise ValueError("Phase 25 audit has no issues")
    stamp = pd.to_datetime(audit["issue_utc"], utc=True, errors="raise")
    if (stamp.isna().any() or stamp.duplicated().any() or
            not stamp.is_monotonic_increasing or
            not (stamp.dt.hour.eq(13) & stamp.dt.minute.eq(30)).all() or
            (np.diff(stamp.astype("int64").to_numpy()) < NS_PER_DAY).any()):
        raise ValueError("Phase 25 issue times must be sorted, unique daily 13:30 UTC timestamps")
    audit["issue_time"] = stamp
    for col in needed - {"issue_utc"}:
        audit[col] = pd.to_numeric(audit[col], errors="coerce")
        if not np.isfinite(audit[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid Phase 25 values in {col}")
    if ((audit["matched_targets"] < 80) | (audit["matched_targets"] > 96)).any():
        raise ValueError("Phase 25 target coverage is invalid")
    if audit[[f"mae_{m}" for m in ("uncorrected", "six_hour_median",
                                            "trend_gated", "conditional", "learned")]].lt(0).any().any():
        raise ValueError("MAEs must be nonnegative")
    if (audit[["learned_offset_mw", "optimal_offset_posthoc_mw"]].abs() > 1500.001).any().any():
        raise ValueError("Phase 25 offsets exceed the configured cap")
    return audit


def uncertainty_decision(issue_time, learned_offset_mw: float,
                         completed: pd.DataFrame) -> dict:
    """Calibrate solely from older, already-completed *prequential* issues.

    This is a fixed, untuned soft-shrink proposal. The 80th percentile of
    absolute (past model offset - completed post-hoc optimal offset) is a
    descriptive uncertainty scale, NOT a calibrated predictive interval.
    """
    issue = pd.Timestamp(issue_time)
    if issue.tzinfo is None:
        raise ValueError("Issue time needs timezone")
    learned = float(learned_offset_mw)
    if not np.isfinite(learned) or abs(learned) > 1500.001:
        raise ValueError("Invalid learned offset")
    required = {"issue_time", "learned_offset_mw", "optimal_offset_posthoc_mw"}
    if not required.issubset(completed.columns):
        raise ValueError("Missing historical uncertainty-calibration fields")
    dates = pd.to_datetime(completed["issue_time"], utc=True)
    # Compare UTC nanoseconds directly to avoid NumPy generic-timedelta warnings.
    # Timestamp.value and the parsed UTC Series are both nanosecond-based.
    issue_ns = issue.value
    dates_ns = dates.astype("int64")
    published_delay_ns = int(PUBLISHED_DELAY_HOURS * 3600 * NS_PER_SECOND)
    lookback_ns = ERROR_LOOKBACK_DAYS * NS_PER_DAY
    mask = ((dates_ns <= issue_ns - published_delay_ns) &
            (dates_ns >= issue_ns - lookback_ns))
    older = completed.loc[mask]
    result = {"offset_mw": learned, "multiplier": 1.0, "error_q80_mw": None,
              "past_completed": int(len(older)), "reason": "insufficient_completed_errors",
              "latest_completed_issue_utc": (dates.loc[mask].max().isoformat() if len(older) else None)}
    if len(older) < MIN_COMPLETED_ERRORS:
        return result
    values = older[["learned_offset_mw", "optimal_offset_posthoc_mw"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (np.abs(values) > 1500.001).any():
        raise ValueError("Invalid completed offset errors")
    error = np.abs(values[:, 0] - values[:, 1])
    q80 = float(np.quantile(error, ERROR_QUANTILE))
    # Shrink toward zero more strongly when historical error is large relative
    # to the predicted signal. Exact 0/0 means no correction is needed.
    magnitude = abs(learned)
    weight = magnitude / (magnitude + q80) if magnitude + q80 > 0 else 0.0
    result.update(offset_mw=float(learned * weight), multiplier=float(weight),
                  error_q80_mw=q80, reason="past_only_error_scale")
    return result


def _summarize(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {"issuances": 0, "matched_targets": 0}
    maes = {m: round(float(rows[f"mae_{m}"].mean()), 3) for m in DECISION_METHODS}
    learned = rows["mae_learned"].to_numpy(float)
    guarded = rows["mae_uncertainty_guard"].to_numpy(float)
    base = rows["mae_uncorrected"].to_numpy(float)
    cal = rows["error_q80_mw"].notna()
    return {"issuances": int(len(rows)), "matched_targets": int(rows["matched_targets"].sum()),
            "mean_daily_mae_mw": maes,
            "guard_vs_learned_percent": (round(float(100*(learned.mean()-guarded.mean())/learned.mean()),2)
                                         if learned.mean()>0 else None),
            "guard_vs_baseline_percent": (round(float(100*(base.mean()-guarded.mean())/base.mean()),2)
                                          if base.mean()>0 else None),
            "days_guard_better_than_learned": int((guarded < learned-1e-8).sum()),
            "days_guard_worse_than_learned": int((guarded > learned+1e-8).sum()),
            "days_guard_equal_learned": int((np.abs(guarded-learned) <= 1e-8).sum()),
            "calibrated_issuances": int(cal.sum()),
            "mean_retained_correction_fraction": (round(float(rows.loc[cal,"multiplier"].mean()),3)
                                                  if cal.any() else None),
            "posthoc_q80_band_hit_fraction": (
                round(float(rows.loc[cal, "offset_error_inside_q80"].mean()), 3) if cal.any() else None),
            "harmful_learned_days_improved_by_guard": int(((learned>base) & (guarded<learned-1e-8)).sum()),
            "beneficial_learned_days_harmed_by_guard": int(((learned<base) & (guarded>learned+1e-8)).sum())}


def evaluate_from_outputs(audit: pd.DataFrame, reconstructed: dict) -> tuple[dict, pd.DataFrame]:
    """Re-evaluate original forecasts and new candidates on identical 15m targets."""
    if audit.empty or not audit["issue_time"].is_monotonic_increasing:
        raise ValueError("Expected chronological Phase 25 audit")
    all_issues = set(audit["issue_time"])
    if not all_issues.issubset(reconstructed):
        raise ValueError("Missing reconstructed historical prediction windows")
    records = []
    for row in audit.itertuples(index=False):
        issue = pd.Timestamp(row.issue_time)
        frame = reconstructed[issue]
        decision = uncertainty_decision(issue, row.learned_offset_mw, audit)
        truth, baseline, decay = frame["actual"], frame["baseline"], frame["decay"]
        methods = {"uncorrected":frame["curves"]["uncorrected"],
                   "six_hour_median":frame["curves"]["six_hour_median"],
                   "trend_gated":frame["curves"]["trend_gated"],
                   "learned":np.maximum(0,baseline+float(row.learned_offset_mw)*decay),
                   "half_learned":np.maximum(0,baseline+0.5*float(row.learned_offset_mw)*decay),
                   "uncertainty_guard":np.maximum(0,baseline+decision["offset_mw"]*decay)}
        # Phase 24's method was selected earlier, with its own past-only decision.
        selected = row.conditional_selected
        if selected not in ("uncorrected","six_hour_median","trend_gated"):
            raise ValueError("Invalid archived Phase 24 method")
        methods["conditional"] = methods[selected]
        if int(row.matched_targets) != len(truth):
            raise ValueError("Phase 25 matched target counts disagree")
        mae = {m:float(np.mean(np.abs(curve-truth))) for m,curve in methods.items()}
        for m in ("uncorrected","six_hour_median","trend_gated","conditional","learned"):
            if abs(mae[m] - float(getattr(row,f"mae_{m}")))>0.05:
                raise ValueError(f"Phase 25 {m} MAE mismatch on {issue.date()}: source data revised?")
        actual_optimal = float(row.optimal_offset_posthoc_mw)
        q80 = decision["error_q80_mw"]
        records.append({"issue_utc":issue.isoformat(), "month":issue.strftime("%Y-%m"),
                        "weekday":issue.tz_convert("Europe/Helsinki").day_name(),
                        "matched_targets":len(truth),
                        "learned_offset_mw":float(row.learned_offset_mw),
                        "optimal_offset_posthoc_mw":actual_optimal,
                        "guarded_offset_mw":round(float(decision["offset_mw"]),3),
                        "multiplier":round(float(decision["multiplier"]),6),
                        "error_q80_mw":round(q80,3) if q80 is not None else np.nan,
                        "offset_error_inside_q80": (abs(actual_optimal-float(row.learned_offset_mw))<=q80
                                                    if q80 is not None else np.nan),
                        "calibration_count":decision["past_completed"],
                        "latest_completed_issue_utc":decision["latest_completed_issue_utc"],
                        "reason":decision["reason"],
                        **{f"mae_{m}":round(value,3) for m,value in mae.items()},
                        "guard_minus_learned_mae_mw":round(mae["uncertainty_guard"]-mae["learned"],3)})
    outputs = pd.DataFrame(records)
    periods = {name:_summarize(outputs.loc[(outputs["issue_utc"]>=start) &
                                          (outputs["issue_utc"]<end)])
               for name,start,end in PERIODS}
    months = {month:_summarize(rows) for month,rows in outputs.groupby("month",sort=True)}
    weekdays = {day:_summarize(rows) for day,rows in outputs.groupby("weekday",sort=True)}
    worst = outputs.nlargest(5,"guard_minus_learned_mae_mw")
    report = {"schema_version":1, "kind":"residual_uncertainty_diagnostic",
              "status":"evaluated", "evaluated_at_utc":pd.Timestamp.now(tz="UTC").isoformat(),
              "coverage":{"issuances":len(outputs), "matched_targets":int(outputs["matched_targets"].sum())},
              "policy":{"error_lookback_days":ERROR_LOOKBACK_DAYS,
                        "min_completed_errors":MIN_COMPLETED_ERRORS,
                        "publication_embargo_hours":PUBLISHED_DELAY_HOURS,
                        "absolute_offset_error_quantile":ERROR_QUANTILE,
                        "guard":"learned_offset * abs(learned_offset)/(abs(learned_offset)+q80_error)",
                        "no_history_fallback":"unchanged Phase 25 learned offset",
                        "fixed_comparator":"0.5 * Phase 25 learned offset"},
              "evaluation_periods":periods,"by_month":months,"by_weekday":weekdays,
              "worst_five_guard_relative_to_learned":[
                  {"issue_utc":r.issue_utc,"extra_mae_mw":round(r.guard_minus_learned_mae_mw,3)}
                  for r in worst.itertuples(index=False)],
              "notes":["Exploratory historical replay of previously seen periods; not an untouched holdout.",
                       "Prequential Phase 25 predictions remain frozen, never refitted with future errors.",
                       "Uncertainty uses completed past Phase 25 offset errors only, after 26h embargo.",
                       "Q80 describes past optimal-offset errors, not a statistically calibrated prediction interval.",
                       "Original publication-time revisions cannot be reconstructed from current historical CSV.",
                       "No production change, new issuance, new training artifact or Render demo update."]}
    return report, outputs


def save_chart(report:dict,path:Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    months=list(report["by_month"])
    vals=np.arange(len(months)); methods=(("uncorrected","Baseline"),
        ("six_hour_median","Six-hour"),("trend_gated","Trend-gated"),
        ("learned","Phase 25"),("half_learned","Fixed half"),
        ("uncertainty_guard","Uncertainty-aware"))
    width=.135
    fig,ax=plt.subplots(figsize=(12,5))
    for i,(name,label) in enumerate(methods):
        ax.bar(vals+(i-2.5)*width,
               [report["by_month"][m]["mean_daily_mae_mw"][name] for m in months],
               width=width,label=label)
    ax.set_xticks(vals,[m[5:] for m in months]);ax.set_ylabel("Mean daily forecast MAE (MW)")
    ax.set_xlabel("2026 month"); ax.set_title("Phase 26: uncertainty adjustment — historical replay, NOT holdout")
    ax.set_ylim(bottom=0); ax.legend(ncol=3,fontsize=9); fig.tight_layout()
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=150);plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description="Phase 26 research-only uncertainty diagnostic")
    parser.add_argument("--root",type=Path,default=ROOT)
    args=parser.parse_args();root=args.root.resolve()
    daily_path=root/DAILY_CSV;phase25_path=root/LEARNED_DAILY
    report_path=root/LEARNED_REPORT; demand_path=root/DEMAND_CSV
    for path in (daily_path,report_path,demand_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 25 input missing: {path}")
    source_report=json.loads(report_path.read_text(encoding="utf-8"))
    if source_report.get("status")!="evaluated" or source_report.get("schema_version")!=1:
        raise ValueError("Phase 25 report is not evaluated")
    if (source_report.get("source_daily_csv_sha256")!=_hash(daily_path) or
            source_report.get("source_demand_csv_sha256")!=_hash(demand_path)):
        raise ValueError("Phase 25 source hashes differ; rerun Phase 23b and Phase 25 in order")
    daily=read_daily(daily_path)
    audit=read_learned_audit(phase25_path)
    if len(audit)!=int(source_report["coverage"]["evaluated_issuances"]):
        raise ValueError("Phase 25 audit does not match report issuance count")
    windows=reconstruct_windows(daily,prepared_history(root))
    report,detail=evaluate_from_outputs(audit,windows)
    report["source_phase25_csv_sha256"]=_hash(phase25_path)
    report["source_phase25_report_sha256"]=_hash(report_path)
    report["source_phase23b_csv_sha256"]=_hash(daily_path)
    report["source_demand_csv_sha256"]=_hash(demand_path)
    atomic_json(root/REPORT,report)
    out=root/AUDIT_CSV;out.parent.mkdir(parents=True,exist_ok=True)
    detail.to_csv(out,index=False)
    save_chart(report,root/CHART)
    print(f"Phase 26: {len(detail)} historical daily origins; {detail['matched_targets'].sum()} paired 15-minute targets")
    for name,p in report["evaluation_periods"].items():
        m=p["mean_daily_mae_mw"]
        print(f"  {name}: baseline {m['uncorrected']:.1f}, six-hour {m['six_hour_median']:.1f}, "
              f"trend {m['trend_gated']:.1f}, learned {m['learned']:.1f}, "
              f"half {m['half_learned']:.1f}, uncertainty guard {m['uncertainty_guard']:.1f} MW")
        print(f"    guard vs learned: {p['guard_vs_learned_percent']:+.2f}%; "
              f"calibrated {p['calibrated_issuances']}/{p['issuances']}; "
              f"better/worse/equal {p['days_guard_better_than_learned']}/"
              f"{p['days_guard_worse_than_learned']}/{p['days_guard_equal_learned']}")
    print(f"Saved: {root/REPORT}; {root/AUDIT_CSV}; {root/CHART}")
    print("Research-only; existing forecast archives and deployed model unchanged.")

if __name__=="__main__":
    main()
