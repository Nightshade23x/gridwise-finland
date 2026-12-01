"""Phase 23b: exploratory, issue-time-safe residual trend diagnostic.

Compares a frozen 48-hour/7-day blend with three predeclared corrections.
No training, selection, issuance, archive rewrite, or API calls occur.
All conclusions are retrospective (including the separate November 28 review).
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .forward import combined_demand, feature_table, utc_timestamp
from .level_shift import _valid, metrics, prepared_history
from .level_shift_shadow import validate_snapshot
from .refresh import ROOT, atomic_json

REFERENCE = "blend_50_50"
REPORT = Path("data/live/trend_shift_diagnostic.json")
DAILY_CSV = Path("data/model_outputs/trend_shift_daily.csv")
CHART = Path("data/model_outputs/trend_shift_monthly.png")
SNAPSHOT_20261128 = Path(
    "data/live/level_shift_shadow_archive/"
    "20261128T133150047618Z-a52c2c1d8272efd4910a.json"
)

# Predeclared for diagnosis, not tuned against the November 28 failure.
ORIGIN_HOUR_UTC = 13
ORIGIN_MINUTE_UTC = 30
OBSERVATION_BUFFER_MINUTES = 75  # Conservative: start-of-period timestamp + publication buffer
ANCHOR_HOURS = 6
EDGE_ROWS = 4
MIN_ANCHOR_ROWS = 16
MIN_TARGET_ROWS = 80
OFFSET_CAP_MW = 1500.0
DECAY_HOURS = 24.0
METHODS = ("uncorrected", "six_hour_median", "recent_four", "trend_gated")
PERIODS = (
    ("calibration_reference", "2026-01-01", "2026-04-01"),
    ("later_development", "2026-04-01", "2026-07-01"),
    ("previously_seen_stress", "2026-07-01", "2026-10-01"),
)


def anchor_summary(anchor: pd.DataFrame, baseline: str = REFERENCE) -> dict:
    """Inspect residual level and trend using only supplied observed anchor rows."""
    if baseline not in ("lag_48h", "lag_7d", "blend_50_50"):
        raise ValueError("Unsupported reference baseline")
    a = anchor.reset_index(drop=True).sort_values("timestamp_utc")
    if len(a) < MIN_ANCHOR_ROWS or not _valid(a, ["demand_mw", baseline]).all():
        raise ValueError("Missing or insufficient anchor values")
    residual = (a["demand_mw"] - a[baseline]).to_numpy(dtype=float)
    all_median = float(np.median(residual))
    early = float(np.median(residual[:EDGE_ROWS]))
    recent = float(np.median(residual[-EDGE_ROWS:]))
    # Never amplify the longer-window correction. If residual sign flips, stop correcting.
    if abs(all_median) < 1e-12 or np.sign(recent) != np.sign(all_median):
        gated = 0.0
    else:
        gated = float(np.sign(all_median) * min(abs(all_median), abs(recent)))
    return {
        "anchor_count": int(len(a)),
        "first_timestamp_utc": pd.Timestamp(a["timestamp_utc"].iloc[0]).isoformat(),
        "last_timestamp_utc": pd.Timestamp(a["timestamp_utc"].iloc[-1]).isoformat(),
        "median_6h_mw": round(float(np.clip(all_median, -OFFSET_CAP_MW, OFFSET_CAP_MW)), 3),
        "early_four_median_mw": round(early, 3),
        "recent_four_median_mw": round(recent, 3),
        "early_to_recent_change_mw": round(recent - early, 3),
        "gated_offset_mw": round(float(np.clip(gated, -OFFSET_CAP_MW, OFFSET_CAP_MW)), 3),
        "recent_offset_mw": round(float(np.clip(recent, -OFFSET_CAP_MW, OFFSET_CAP_MW)), 3),
        "trend_category": "falling" if recent < early - 1e-6 else
                          "rising" if recent > early + 1e-6 else "flat",
    }


def forecast_curves(reference: np.ndarray, lead_hours: np.ndarray, anchor: dict) -> dict[str, np.ndarray]:
    """The only difference between methods is a signed, decaying intercept."""
    old = np.asarray(reference, dtype=float)
    leads = np.asarray(lead_hours, dtype=float)
    if (old.ndim != 1 or leads.shape != old.shape or not np.isfinite(old).all() or
            not np.isfinite(leads).all() or (leads <= 0).any() or (leads > 24).any()):
        raise ValueError("Invalid reference curve or forecast leads")
    if (old < 0).any():
        raise ValueError("Reference demand must be nonnegative")
    decay = np.exp(-leads / DECAY_HOURS)
    return {
        "uncorrected": old,
        "six_hour_median": np.maximum(0, old + anchor["median_6h_mw"] * decay),
        "recent_four": np.maximum(0, old + anchor["recent_offset_mw"] * decay),
        "trend_gated": np.maximum(0, old + anchor["gated_offset_mw"] * decay),
    }


def historical_windows(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One issue at 13:30 UTC each day. Same measured targets for all strategies."""
    f = feature_table(data).set_index("timestamp_utc", drop=False)
    t = f["timestamp_utc"]
    windows = []
    exclusions: dict[str, int] = {}
    attempted = 0
    for _, start, stop in PERIODS:
        origin = pd.date_range(start, stop, freq="D", tz="UTC", inclusive="left")
        for day in origin:
            issue = day + timedelta(hours=ORIGIN_HOUR_UTC, minutes=ORIGIN_MINUTE_UTC)
            attempted += 1
            anchor = f.loc[
                (t > issue - timedelta(hours=ANCHOR_HOURS)) &
                (t <= issue - timedelta(minutes=OBSERVATION_BUFFER_MINUTES))
            ].copy()
            anchor = anchor.loc[_valid(anchor, ["demand_mw", REFERENCE])]
            if len(anchor) < MIN_ANCHOR_ROWS:
                exclusions["insufficient_anchor"] = exclusions.get("insufficient_anchor", 0) + 1
                continue
            targets = f.loc[(t > issue) & (t <= issue + timedelta(hours=24))].copy()
            if len(targets) != 96:
                exclusions["incomplete_target_grid"] = exclusions.get("incomplete_target_grid", 0) + 1
                continue
            targets = targets.loc[_valid(targets, ["demand_mw", REFERENCE])].copy()
            if len(targets) < MIN_TARGET_ROWS:
                exclusions["insufficient_measured_targets"] = exclusions.get("insufficient_measured_targets", 0) + 1
                continue
            summary = anchor_summary(anchor)
            assert pd.Timestamp(summary["last_timestamp_utc"]) <= issue - timedelta(minutes=OBSERVATION_BUFFER_MINUTES)
            lead = (targets["timestamp_utc"] - issue).dt.total_seconds().to_numpy() / 3600.0
            curves = forecast_curves(targets[REFERENCE].to_numpy(), lead, summary)
            truth = targets["demand_mw"].to_numpy()
            result = {"issue_utc": issue.isoformat(),
                      "month": issue.strftime("%Y-%m"),
                      "weekday": issue.tz_convert("Europe/Helsinki").day_name(),
                      "weekend": bool(issue.tz_convert("Europe/Helsinki").weekday() >= 5),
                      **summary, "matched_targets": int(len(targets))}
            for method in METHODS:
                result[f"mae_{method}"] = metrics(truth, curves[method])["mae_mw"]
                result[f"bias_{method}"] = metrics(truth, curves[method])["bias_mw"]
            windows.append(result)
    if not windows:
        raise ValueError("No eligible 2026 daily issuance windows")
    return pd.DataFrame(windows), {"attempted_issuances": attempted,
                                   "valid_issuances": len(windows),
                                   "excluded_issuances": exclusions,
                                   "origin_hour_utc": ORIGIN_HOUR_UTC,
                                   "origin_minute_utc": ORIGIN_MINUTE_UTC,
                                   "observation_buffer_minutes": OBSERVATION_BUFFER_MINUTES}


def summarize_rows(rows: pd.DataFrame) -> dict:
    """Each issuance is the unit of analysis, not each correlated 15-minute target."""
    out: dict = {"issuances": int(len(rows)),
                 "matched_targets": int(rows["matched_targets"].sum())}
    if rows.empty:
        return out
    for method in METHODS:
        # Report mean of per-issuance MAEs, not a fake independent point count.
        out[method] = {
            "mean_daily_mae_mw": round(float(rows[f"mae_{method}"].mean()), 3),
            "mean_daily_bias_mw": round(float(rows[f"bias_{method}"].mean()), 3),
            "median_daily_mae_mw": round(float(rows[f"mae_{method}"].median()), 3),
        }
    base = rows["mae_uncorrected"].to_numpy(dtype=float)
    for method in METHODS[1:]:
        other = rows[f"mae_{method}"].to_numpy(dtype=float)
        out[method]["days_better_than_uncorrected"] = int((other < base).sum())
        out[method]["days_worse_than_uncorrected"] = int((other > base).sum())
        out[method]["mean_daily_mae_change_percent"] = (
            round(float((base.mean() - other.mean()) / base.mean() * 100), 2)
            if base.mean() > 0 else None
        )
    return out


def historical_report(data: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    daily, coverage = historical_windows(data)
    period_results = {}
    for label, start, stop in PERIODS:
        piece = daily.loc[(daily["issue_utc"] >= start) & (daily["issue_utc"] < stop)]
        period_results[label] = {"start_utc": start, "end_exclusive_utc": stop,
                                 **summarize_rows(piece)}
    monthly = {name: summarize_rows(g) for name, g in daily.groupby("month", sort=True)}
    weekdays = {name: summarize_rows(g) for name, g in daily.groupby("weekday", sort=True)}
    trending = {name: summarize_rows(g) for name, g in daily.groupby("trend_category", sort=True)}
    report = {
        "schema_version": 1, "kind": "level_shift_trend_diagnostic", "status": "evaluated",
        "evaluated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "reference_baseline": REFERENCE,
        "method_definitions": {
            "uncorrected": "Frozen 50/50 blend of 48-hour and 7-day demand lags",
            "six_hour_median": "Existing six-hour median-residual correction with 24-hour exponential decay",
            "recent_four": "Median of last four available residuals, same exponential decay",
            "trend_gated": "Six-hour residual capped at recent-four magnitude; zero if sign reverses, same decay",
        },
        "coverage": coverage,
        "periods": period_results,
        "by_month": monthly,
        "by_weekday": weekdays,
        "by_trend": trending,
        "safeguards": [
            "Experiment uses a predeclared candidate set; no candidate is promoted or selected automatically.",
            "These historical 2026 periods have been inspected in earlier GridWise work; none is a fresh holdout.",
            "Measurements may be used only up to issue minus 75 minutes; targets are not used in features.",
            "A simulated issuance is fixed at 13:30 UTC daily; actual live issue times can differ.",
            "Daily summaries treat complete forecast issuances, not individual quarters, as comparison units.",
            "No production forecasts, immutable archives, public demo or model parameters are modified.",
        ],
    }
    return report, daily


def review_snapshot(root: Path, snapshot_path: Path) -> dict:
    """Reconstruct *only* values available at issuance, then score post-hoc.

    Never use this result for tuning. The archived source watermark controls
    the upper timestamp bound even if more data has since been downloaded.
    """
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    points = validate_snapshot(snapshot)
    issue = utc_timestamp(snapshot["issued_at_utc"])
    watermark = utc_timestamp(snapshot["source_latest_observation_utc"])
    combined = combined_demand(root)
    features = feature_table(combined)
    cutoff = min(watermark, issue - timedelta(minutes=OBSERVATION_BUFFER_MINUTES))
    anchor = features.loc[(features["timestamp_utc"] > issue - timedelta(hours=ANCHOR_HOURS)) &
                          (features["timestamp_utc"] <= cutoff)].copy()
    anchor = anchor.loc[_valid(anchor, ["demand_mw", snapshot["parameters"]["baseline"]])]
    stats = anchor_summary(anchor, snapshot["parameters"]["baseline"])
    if len(anchor) != snapshot["anchor_count"]:
        raise ValueError("As-of anchor count differs from immutable snapshot: inspect historical revisions")
    if not np.isclose(stats["median_6h_mw"], snapshot["offset_mw"], rtol=0, atol=.001):
        raise ValueError("As-of anchor median differs from archived correction")
    leads = (points["timestamp_utc"] - issue).dt.total_seconds().to_numpy() / 3600
    ours = forecast_curves(points["uncorrected_mw"].to_numpy(), leads, stats)
    if not np.allclose(ours["six_hour_median"], points["corrected_mw"].to_numpy(), atol=.003, rtol=0):
        raise ValueError("Archived original correction does not match reconstructed curve")
    actual = combined[["timestamp_utc", "demand_mw"]]
    joined = points.merge(actual, on="timestamp_utc", how="left", validate="one_to_one")
    observed = np.isfinite(joined["demand_mw"].to_numpy(dtype=float))
    report = {"issued_at_utc": issue.isoformat(),
              "source_latest_observation_utc": watermark.isoformat(),
              "as_of_anchor": stats, "status": "posthoc_explanatory_only",
              "matched_targets": int(observed.sum()), "total_targets": int(len(points)),
              "methods": {}}
    if observed.any():
        truth = joined.loc[observed, "demand_mw"].to_numpy(dtype=float)
        for name, pred in ours.items():
            report["methods"][name] = metrics(truth, pred[observed])
    return report


def save_chart(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = []
    original = []
    old = []
    gated = []
    for month, record in report["by_month"].items():
        labels.append(month[5:])
        original.append(record["uncorrected"]["mean_daily_mae_mw"])
        old.append(record["six_hour_median"]["mean_daily_mae_mw"])
        gated.append(record["trend_gated"]["mean_daily_mae_mw"])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = .26
    ax.bar(x-w, original, width=w, label="Uncorrected")
    ax.bar(x, old, width=w, label="Six-hour correction")
    ax.bar(x+w, gated, width=w, label="Trend-gated correction")
    ax.set_xticks(x, labels)
    ax.set_xlabel("2026 month")
    ax.set_ylabel("Mean per-issuance MAE (MW)")
    ax.set_title("Exploratory historical comparison — NOT an independent holdout")
    ax.legend()
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Issue-time-safe, research-only residual trend analysis")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--skip-snapshot", action="store_true", help="Do not inspect the November 28 archived issue")
    args = p.parse_args()
    root = args.root.resolve()
    report, daily = historical_report(prepared_history(root))
    if not args.skip_snapshot and (root / SNAPSHOT_20261128).is_file():
        report["november_28_posthoc"] = review_snapshot(root, root / SNAPSHOT_20261128)
    atomic_json(root / REPORT, report)
    out = root / DAILY_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out, index=False)
    save_chart(report, root / CHART)
    print(f"Evaluated {report['coverage']['valid_issuances']} daily 13:30 UTC origins")
    for label, row in report["periods"].items():
        print(f"  {label} ({row['issuances']} days): baseline={row['uncorrected']['mean_daily_mae_mw']:.1f} MW, "
              f"original correction={row['six_hour_median']['mean_daily_mae_mw']:.1f} MW, "
              f"trend gate={row['trend_gated']['mean_daily_mae_mw']:.1f} MW")
    if "november_28_posthoc" in report:
        snapshot = report["november_28_posthoc"]
        a = snapshot["as_of_anchor"]
        print(f"Nov 28 as-of: {a['anchor_count']} anchors, six-hour median={a['median_6h_mw']:.1f} MW, "
              f"last-four median={a['recent_four_median_mw']:.1f} MW, gated={a['gated_offset_mw']:.1f} MW")
        if snapshot["methods"]:
            print("  Post-hoc Nov 28 MAE:", ", ".join(
                f"{name}={v['mae_mw']:.1f}" for name, v in snapshot["methods"].items()))
    print(f"Saved: {root / REPORT}; {root / DAILY_CSV}; {root / CHART}")
    print("Research-only: no issued forecasts or immutable archives changed. No strategy selected.")


if __name__ == "__main__":
    main()
