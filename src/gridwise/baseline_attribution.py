"""Phase 40: audit the 48-hour/7-day blend's observed prospective errors.

Read-only with respect to *all* evidence. Source lag components are reconstructed
from the local measurement store, not from separately sealed issue-time inputs.
Therefore reconstruction is a descriptive counterfactual, never an issued forecast.

Only complete, nonoverlapping 96-target issues contribute to summary statistics.
The Phase 34 validator is reused to audit the original archive hashes, frozen
model, source fingerprint and every stored Phase 28 target-level score.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import math
from pathlib import Path
import statistics

import pandas as pd

from . import forecast_errors as errors
from .evidence_quality import MAX_OVERVIEW_AGE_HOURS, load_overview
from .refresh import ROOT, LIVE_CSV, atomic_csv, atomic_json, read_measurements

REPORT = Path("data/live/baseline_attribution.json")
DAILY = Path("data/model_outputs/baseline_attribution_daily.csv")
LAG_48 = timedelta(hours=48)
LAG_7D = timedelta(days=7)
BLEND_TOLERANCE_MW = .003
LEVEL_DOMINANT_FRACTION = .5
COLUMNS = (
    "cohort", "forecast_id", "issued_at_utc", "status", "matched_targets", "included",
    "excluded_reason", "baseline_mae_mw", "baseline_rmse_mw", "baseline_bias_mw",
    "shape_rmse_mw", "level_rmse_squared_fraction", "mean_ramp_absolute_error_mw",
    "reference_pair_status", "reference_pairs_available", "missing_reference_pairs",
    "reference_blend_max_difference_mw", "lag48_mae_mw", "lag7d_mae_mw",
    "lag48_bias_mw", "lag7d_bias_mw", "mean_abs_lag_disagreement_mw",
    "mean_lag48_minus_lag7d_mw", "reference_with_lower_mae", "first_six_hour_mae_mw",
    "last_six_hour_mae_mw", "worst_horizon", "worst_local_time_band",
)


def _mean(seq):
    return round(statistics.fmean(seq), 3) if seq else None


def _number(value):
    if value is None:
        return None
    f = float(value)
    if not math.isfinite(f) or f < 0:
        raise ValueError("Invalid reference demand")
    return f


def _scores(rows: list[dict]) -> dict:
    """Bias + centered RMSE is an exact MSE decomposition (not an MAE one)."""
    signed = [r["signed_error_mw"] for r in rows]
    bias = statistics.fmean(signed)
    mse = statistics.fmean(x*x for x in signed)
    rmse = math.sqrt(mse)
    shape = math.sqrt(max(0., mse - bias*bias))
    fraction = bias*bias/mse if mse > 0 else 0.
    return {"baseline_mae_mw": _mean([abs(x) for x in signed]),
            "baseline_rmse_mw": round(rmse, 3),
            "baseline_bias_mw": round(bias, 3),
            "shape_rmse_mw": round(shape, 3),
            "level_rmse_squared_fraction": round(fraction, 6),
            "mean_ramp_absolute_error_mw": _mean([
                abs((rows[i]["predicted_mw"]-rows[i-1]["predicted_mw"]) -
                    (rows[i]["actual_mw"]-rows[i-1]["actual_mw"]))
                for i in range(1, len(rows))]),
            "first_six_hour_mae_mw": _mean([r["absolute_error_mw"] for r in rows[:24]]),
            "last_six_hour_mae_mw": _mean([r["absolute_error_mw"] for r in rows[-24:]]),
            "worst_horizon": max(errors.HORIZONS, key=lambda h: statistics.fmean(
                r["absolute_error_mw"] for r in rows if r["horizon"] == h)),
            "worst_local_time_band": max(errors.BANDS, key=lambda b: statistics.fmean(
                r["absolute_error_mw"] for r in rows if r["local_time_band"] == b)),
            "by_horizon_mae_mw": {h: _mean([r["absolute_error_mw"] for r in rows if r["horizon"] == h])
                                  for h in errors.HORIZONS},
            "by_local_time_band_mae_mw": {b: _mean([r["absolute_error_mw"] for r in rows if r["local_time_band"] == b])
                                          for b in errors.BANDS},
            }


def _reference_components(rows: list[dict], measurements: pd.Series, issued_at: str) -> dict:
    issue_time = pd.Timestamp(issued_at)
    if issue_time.tzinfo is None:
        raise ValueError("Issue timestamp lacks timezone")
    lags = []
    missing = 0
    mismatch = 0
    max_difference = 0.
    for r in rows:
        target = pd.Timestamp(r["timestamp_utc"])
        t48, t7 = target - LAG_48, target - LAG_7D
        # All reconstructed references precede actual issuance. This does not
        # establish their original publication versions or availability.
        if t48 > issue_time - timedelta(minutes=75) or t7 > issue_time - timedelta(minutes=75):
            raise ValueError("Reference lag would leak future observations")
        a, b = _number(measurements.get(t48)), _number(measurements.get(t7))
        if a is None or b is None:
            missing += 1
            continue
        diff = abs((a + b)/2 - r["predicted_mw"])
        max_difference = max(max_difference, diff)
        if diff > BLEND_TOLERANCE_MW:
            mismatch += 1
        lags.append((a, b, r["actual_mw"]))
    # Never score an incomplete/mismatched reconstructed set of references as
    # if it were the same issued 96-target forecast.
    verified = not missing and not mismatch and len(lags) == 96
    status = "blend_matches" if verified else ("mismatch" if mismatch else "missing_reference")
    result = {
        "reference_pair_status": status, "reference_pairs_available": len(lags),
        "missing_reference_pairs": missing,
        "reference_blend_max_difference_mw": round(max_difference, 6) if lags else None,
        "lag48_mae_mw": None, "lag7d_mae_mw": None,
        "lag48_bias_mw": None, "lag7d_bias_mw": None,
        "mean_abs_lag_disagreement_mw": None,
        "mean_lag48_minus_lag7d_mw": None, "reference_with_lower_mae": None,
    }
    if verified:
        err48 = [a-actual for a, b, actual in lags]
        err7 = [b-actual for a, b, actual in lags]
        mae48 = statistics.fmean(abs(x) for x in err48)
        mae7 = statistics.fmean(abs(x) for x in err7)
        result.update({
            "lag48_mae_mw": round(mae48, 3), "lag7d_mae_mw": round(mae7, 3),
            "lag48_bias_mw": _mean(err48), "lag7d_bias_mw": _mean(err7),
            "mean_abs_lag_disagreement_mw": _mean([abs(a-b) for a, b, _ in lags]),
            "mean_lag48_minus_lag7d_mw": _mean([a-b for a, b, _ in lags]),
            "reference_with_lower_mae": "48h" if mae48 < mae7 - 1e-9 else ("7d" if mae7 < mae48 - 1e-9 else "tie"),
        })
    return result


def build_report(root: Path, *, as_of: str | None = None, write: bool = False) -> dict:
    """Verify source evidence then compute descriptive, noncausal baseline diagnostics."""
    root = Path(root).resolve()
    overview, overview_sha, age = load_overview(root, as_of=as_of)
    measured_path = root / LIVE_CSV
    measured = read_measurements(measured_path)
    # _parse_issues checks frozen-model identity, original snapshot fingerprints,
    # all 96 target observations, per-issuance and horizon MAE/RMSE/bias.
    _, all_rows = errors._parse_issues(root, overview, measured)
    data_sha = hashlib.sha256(measured_path.read_bytes()).hexdigest()
    if data_sha != overview.get("measurement_source_sha256"):
        raise ValueError("Measurement store changed during attribution")
    raw_truth = measured.set_index("timestamp_utc")["demand_mw"]
    raw = {}
    for row in all_rows:
        if row["method"] == "uncorrected":
            key = row["cohort"], row["forecast_id"]
            raw.setdefault(key, []).append(row)
    cohorts = []
    daily = []
    for cohort in overview["cohorts"]:
        individual = []
        for record in sorted(cohort["issuances"], key=lambda v: (v["issued_at_utc"], v["forecast_id"])):
            included = record["status"] == "complete" and record["nonoverlapping"]
            outcome = {"cohort": cohort["id"], "forecast_id": record["forecast_id"],
                       "issued_at_utc": record["issued_at_utc"], "status": record["status"],
                       "matched_targets": record["matched_targets"], "included": included,
                       "excluded_reason": (None if included else
                            ("overlapping" if not record["nonoverlapping"] else "not_complete_" + record["status"]))}
            if included:
                rows = sorted(raw[(cohort["id"], record["forecast_id"])], key=lambda r: r["target_index"])
                if len(rows) != 96 or [r["target_index"] for r in rows] != list(range(1, 97)):
                    raise ValueError("Archived baseline does not provide exactly 96 target rows")
                outcome.update(_scores(rows))
                outcome.update(_reference_components(rows, raw_truth, record["issued_at_utc"]))
                for key in ("baseline_mae_mw", "baseline_rmse_mw", "baseline_bias_mw"):
                    if abs(outcome[key] - record["methods"]["uncorrected"][{
                        "baseline_mae_mw":"mae_mw", "baseline_rmse_mw":"rmse_mw", "baseline_bias_mw":"bias_mw"}[key]]) > .00151:
                        raise ValueError("Phase 40 baseline error disagrees with Phase 28")
            individual.append(outcome)
            daily.append({k: outcome.get(k) for k in COLUMNS})
        complete = [d for d in individual if d["included"]]
        verified = [d for d in complete if d["reference_pair_status"] == "blend_matches"]
        sub = {"id": cohort["id"], "archived_issuances": len(individual),
               "completed_independent_issuances": len(complete),
               "pending_or_excluded_issuances": len(individual)-len(complete),
               "reference_blend_matched_issuances": len(verified),
               "reference_missing_issuances": sum(d["reference_pair_status"] == "missing_reference" for d in complete),
               "reference_mismatch_issuances": sum(d["reference_pair_status"] == "mismatch" for d in complete),
               "bias_dominated_issuances": sum(d["level_rmse_squared_fraction"] >= LEVEL_DOMINANT_FRACTION for d in complete),
               "mean_daily_baseline_mae_mw": _mean([d["baseline_mae_mw"] for d in complete]),
               "mean_daily_bias_mw": _mean([d["baseline_bias_mw"] for d in complete]),
               "mean_daily_level_rmse_squared_fraction": _mean([d["level_rmse_squared_fraction"] for d in complete]),
               "mean_daily_lag48_mae_mw": _mean([d["lag48_mae_mw"] for d in verified]),
               "mean_daily_lag7d_mae_mw": _mean([d["lag7d_mae_mw"] for d in verified]),
               "mean_daily_abs_reference_disagreement_mw": _mean([d["mean_abs_lag_disagreement_mw"] for d in verified]),
               "by_horizon": {h: {"issuances": len(complete),
                                  "mean_daily_mae_mw": _mean([d["by_horizon_mae_mw"][h] for d in complete])}
                              for h in errors.HORIZONS},
               "by_finland_time_band": {b: {"issuances": sum(d["by_local_time_band_mae_mw"][b] is not None for d in complete),
                                           "mean_daily_mae_mw": _mean([d["by_local_time_band_mae_mw"][b] for d in complete if d["by_local_time_band_mae_mw"][b] is not None])}
                                        for b in errors.BANDS},
               "issues": individual}
        if len(complete) != cohort["independent_complete_count"]:
            raise ValueError("Phase 28 independent completion count disagrees")
        actual_mae = sub["mean_daily_baseline_mae_mw"]
        expected_mae = cohort["aggregate_mae_mw"]["uncorrected"]
        if (actual_mae is None) != (expected_mae is None) or (actual_mae is not None and abs(actual_mae-expected_mae) > .002):
            raise ValueError("Phase 40 cohort MAE disagrees with Phase 28")
        cohorts.append(sub)
    # Fail before any report write if upstream evidence changed mid-calculation.
    if hashlib.sha256(measured_path.read_bytes()).hexdigest() != data_sha:
        raise ValueError("Measurements changed during attribution")
    now = pd.Timestamp(as_of or datetime.now(timezone.utc).isoformat())
    if now.tzinfo is None:
        raise ValueError("Report timestamp must have timezone")
    result = {"schema_version":1, "kind":"prospective_baseline_attribution",
              "status":"current" if age <= MAX_OVERVIEW_AGE_HOURS else "stale_overview",
              "generated_at_utc": now.tz_convert("UTC").isoformat(),
              "phase28_sha256": overview_sha, "measurement_source_sha256": data_sha,
              "reference_specification": {"reference":"blend_50_50", "lag_48h_hours":48,
                                          "lag_7d_hours":168, "weights":[.5,.5],
                                          "reconstruction_tolerance_mw": BLEND_TOLERANCE_MW,
                                          "bias_dominated_mse_fraction": LEVEL_DOMINANT_FRACTION},
              "cohorts":cohorts, "deployment_authorized":False,
              "notes":[
                  "Original 24-hour baseline MAE/bias/RMSE are independently verified against archived Phase 28 scores.",
                  "Only complete, nonoverlapping 96-target forecasts count. Two cohorts never pool their forecast dates.",
                  "Each daily issuance is one observation; 96 quarter-hours are correlated, not independent samples.",
                  "MSE identity: RMSE squared = signed bias squared + centered residual (shape) RMSE squared. This is NOT a decomposition of MAE.",
                  "Reconstructed 48-hour/7-day lag components come from today's local measurements, not archived publication-time values.",
                  "If a lag is missing or the reconstructed 50/50 blend differs from its sealed forecast, lag-level metrics are withheld, not fabricated.",
                  "Reconstructed individual 48h/7d reference MAEs were NOT separately issued prospective forecasts and cannot be ranked as live experiments.",
                  "Time-band and horizon differences are descriptive, not causal explanations. Ramp error is first-difference MAE within the 24h window.",
                  "Fingrid observations may have retrospective revisions. The model, original snapshots, scheduler and public demo stay unchanged.",
              ]}
    if write:
        atomic_csv(root / DAILY, pd.DataFrame(daily, columns=COLUMNS))
        atomic_json(root / REPORT, result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Phase 40: read-only prospective baseline error attribution")
    parser.add_argument("action", nargs="?", choices=("status", "report"), default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = build_report(args.root, write=args.action == "report")
    print(f"Phase 40 baseline attribution: {report['status']}")
    for c in report["cohorts"]:
        print(f"  {c['id']}: {c['completed_independent_issuances']} complete / {c['archived_issuances']} archived; "
              f"reconstructed lag blend matched on {c['reference_blend_matched_issuances']} issues "
              f"({c['reference_missing_issuances']} missing, {c['reference_mismatch_issuances']} mismatched)")
        print(f"    Baseline MAE: {c['mean_daily_baseline_mae_mw']} MW; "
              f"48h reference MAE: {c['mean_daily_lag48_mae_mw']} MW; "
              f"7-day reference MAE: {c['mean_daily_lag7d_mae_mw']} MW")
    if args.action == "report":
        print(f"Saved: {args.root.resolve() / REPORT}")
        print(f"Saved: {args.root.resolve() / DAILY}")
    print("Descriptive research only; no training, downloads, issuance, archive writes or deployment.")


if __name__ == "__main__":
    main()
