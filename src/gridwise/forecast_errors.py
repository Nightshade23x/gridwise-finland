"""Phase 34: immutable-archive, matched-target prospective error forensics.

Read-only with respect to measurements, frozen models and forecast snapshots.
``status`` computes without writing; ``report`` saves only disposable diagnostics.
All headline statistics use *complete, nonoverlapping 24h issues*, NOT 15-minute
rows as independent trials. Local clock bins use Europe/Helsinki (DST-aware).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import statistics

import pandas as pd

from . import learned_shadow, level_shift_shadow
from .evidence_quality import COMPARISONS, MAX_OVERVIEW_AGE_HOURS, load_overview
from .refresh import LIVE_CSV, ROOT, atomic_csv, atomic_json, read_measurements
from .shadow_overview import COHORT_METHODS

REPORT = Path("data/live/forecast_error_diagnostic.json")
ROWS = Path("data/model_outputs/forecast_error_rows.csv")
FINLAND = "Europe/Helsinki"
BANDS = ("00–06", "06–12", "12–18", "18–24")
HORIZONS = ("0–6 h", "6–12 h", "12–18 h", "18–24 h")
COLUMNS = (
    "cohort", "forecast_id", "issued_at_utc", "snapshot_sha256", "method",
    "target_index", "timestamp_utc", "timestamp_finland", "local_date",
    "local_hour", "local_time_band", "horizon", "actual_mw", "predicted_mw",
    "signed_error_mw", "absolute_error_mw",
)


def _mean(seq):
    return round(statistics.fmean(seq), 3) if seq else None


def _rounded(value):
    return round(float(value), 6)


def _band(hour: int) -> str:
    return BANDS[hour // 6]


def _check_reported(score: dict, errors: list[float], *, context: str) -> None:
    """Reconcile independently recomputed errors against Phase 28's 3-decimal scores."""
    if score.get("paired_rows") != len(errors) or not errors:
        raise ValueError(f"Phase 28 coverage mismatch: {context}")
    derived = {
        "mae_mw": statistics.fmean(abs(v) for v in errors),
        "rmse_mw": math.sqrt(statistics.fmean(v * v for v in errors)),
        "bias_mw": statistics.fmean(errors),
    }
    for key, value in derived.items():
        if abs(value - score[key]) > .00151:
            raise ValueError(f"Phase 28 {key} mismatch: {context}")


def _daily_slice(rows: list[dict], method: str, *, key: str | None = None,
                 value: str | None = None) -> tuple[float, float] | None:
    subset = [r for r in rows if r["method"] == method and (key is None or r[key] == value)]
    if not subset:
        return None
    return (statistics.fmean(r["absolute_error_mw"] for r in subset),
            statistics.fmean(r["signed_error_mw"] for r in subset))


def _slice_over_days(issues: list[list[dict]], method: str, *, key=None, value=None) -> dict:
    days = [_daily_slice(rows, method, key=key, value=value) for rows in issues]
    days = [d for d in days if d is not None]
    return {"issuances": len(days), "mean_daily_mae_mw": _mean([a for a, _ in days]),
            "mean_daily_bias_mw": _mean([b for _, b in days])}


def _compare_over_days(issues: list[list[dict]], candidate: str, reference: str,
                       *, key=None, value=None) -> dict:
    differences = []
    for rows in issues:
        c = _daily_slice(rows, candidate, key=key, value=value)
        r = _daily_slice(rows, reference, key=key, value=value)
        if (c is None) != (r is None):
            raise ValueError("Paired methods do not share the same target rows")
        if c is not None:
            differences.append(c[0] - r[0])
    return {"issuances": len(differences), "mean_daily_delta_mae_mw": _mean(differences)}


def _parse_issues(root: Path, overview: dict, measured: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Validate complete archive inventories, source matching and saved MAEs."""
    archives = {
        "level_shift": [(digest, doc, level_shift_shadow.validate_snapshot(doc))
                        for digest, doc in level_shift_shadow.archived_snapshots(root)],
        "learned": [(digest, doc, learned_shadow.validate_snapshot(doc))
                    for digest, doc in learned_shadow.archived_snapshots(root)],
    }
    if archives["learned"]:
        _, digest = learned_shadow.read_model(root)
        if any(doc["model_sha256"] != digest for _, doc, _ in archives["learned"]):
            raise ValueError("Learned forecast does not reference the frozen model on disk")
    truth = measured.set_index("timestamp_utc")["demand_mw"]
    rows_all = []
    results = []
    for cohort in overview["cohorts"]:
        name = cohort["id"]
        methods = COHORT_METHODS[name]
        lookup = {digest: (doc, target) for digest, doc, target in archives[name]}
        expected = {r["snapshot_sha256"] for r in cohort["issuances"]}
        if set(lookup) != expected or len(lookup) != cohort["issuance_count"]:
            raise ValueError(f"Phase 28 overview has a stale {name} archive inventory; run Phase 29 verify")
        if any(lookup[r["snapshot_sha256"]][0]["issued_at_utc"] != r["issued_at_utc"]
               for r in cohort["issuances"]):
            raise ValueError("Archived issue-time mismatch")
        included_issues = []
        for record in cohort["issuances"]:
            if record["status"] != "complete" or not record["nonoverlapping"]:
                continue
            digest = record["snapshot_sha256"]
            _, target = lookup[digest]
            if len(target) != 96 or not target["timestamp_utc"].isin(truth.index).all():
                raise ValueError("Complete Phase 28 issue is missing target measurements")
            observed = truth.reindex(target["timestamp_utc"]).to_numpy(dtype=float)
            if not all(math.isfinite(x) and x >= 0 for x in observed):
                raise ValueError("Invalid measured targets in completed issue")
            current = []
            for i, point in target.reset_index(drop=True).iterrows():
                t = point["timestamp_utc"]
                local = t.tz_convert(FINLAND)
                for method in methods:
                    predicted = float(point[f"{method}_mw"])
                    error = predicted - observed[i]
                    if not math.isfinite(error):
                        raise ValueError("Nonfinite forecast error")
                    current.append({
                        "cohort": name, "forecast_id": record["forecast_id"],
                        "issued_at_utc": record["issued_at_utc"], "snapshot_sha256": digest,
                        "method": method, "target_index": i + 1,
                        "timestamp_utc": t.isoformat(), "timestamp_finland": local.isoformat(),
                        "local_date": local.date().isoformat(), "local_hour": local.hour,
                        "local_time_band": _band(local.hour), "horizon": HORIZONS[i // 24],
                        "actual_mw": _rounded(observed[i]), "predicted_mw": _rounded(predicted),
                        "signed_error_mw": _rounded(error), "absolute_error_mw": _rounded(abs(error)),
                    })
            for method in methods:
                values = [r["signed_error_mw"] for r in current if r["method"] == method]
                context = f"{name} / {record['forecast_id']} / {method}"
                _check_reported(record["methods"][method], values, context=context)
                for i, bucket in enumerate(record["by_horizon"]):
                    subset = values[i * 24:(i + 1) * 24]
                    _check_reported(bucket["methods"][method], subset,
                                    context=f"{context} / {HORIZONS[i]}")
            included_issues.append(current)
            rows_all.extend(current)
        if len(included_issues) != cohort["independent_complete_count"]:
            raise ValueError("Disagreement in complete independent issue count")
        methods_summary = {}
        for method in methods:
            entries = [r for issue in included_issues for r in issue if r["method"] == method]
            highs = sorted(entries, key=lambda x: (-x["absolute_error_mw"], x["timestamp_utc"]))[:5]
            methods_summary[method] = {
                **_slice_over_days(included_issues, method),
                "positive_error_fraction": _mean([int(r["signed_error_mw"] > 0) for r in entries]),
                "abs_error_over_1000_mw_rows": sum(r["absolute_error_mw"] >= 1000 for r in entries),
                "by_horizon": {h: _slice_over_days(included_issues, method, key="horizon", value=h)
                               for h in HORIZONS},
                "by_finland_time_band": {b: _slice_over_days(included_issues, method,
                                                             key="local_time_band", value=b)
                                         for b in BANDS},
                "worst_five_target_errors": [{k: r[k] for k in (
                    "forecast_id", "timestamp_utc", "timestamp_finland", "actual_mw",
                    "predicted_mw", "signed_error_mw", "absolute_error_mw")}
                                             for r in highs],
            }
            expected_mae = cohort["aggregate_mae_mw"][method]
            derived = methods_summary[method]["mean_daily_mae_mw"]
            if (derived is None) != (expected_mae is None) or (derived is not None and abs(derived - expected_mae) > .002):
                raise ValueError(f"Phase 28 aggregate MAE mismatch: {name} / {method}")
        comparison_summary = []
        for candidate, reference in COMPARISONS[name]:
            stats = _compare_over_days(included_issues, candidate, reference)
            comparison_summary.append({
                "candidate": candidate, "reference": reference, **stats,
                "by_horizon": {h: _compare_over_days(included_issues, candidate, reference,
                                                     key="horizon", value=h)
                               for h in HORIZONS},
                "by_finland_time_band": {b: _compare_over_days(included_issues, candidate, reference,
                                                               key="local_time_band", value=b)
                                         for b in BANDS},
            })
        results.append({
            "id": name, "archived_issuances": cohort["issuance_count"],
            "complete_independent_issuances": len(included_issues),
            "excluded_or_incomplete_issuances": cohort["issuance_count"] - len(included_issues),
            "methods": methods_summary, "comparisons": comparison_summary,
        })
    return {"cohorts": results, "target_method_rows": len(rows_all)}, rows_all


def build_diagnostic(root: Path, *, as_of: str | None = None,
                     write: bool = False) -> dict:
    """Audit and optionally persist diagnostics. Never changes source evidence."""
    root = Path(root).resolve()
    overview, overview_sha, age = load_overview(root, as_of=as_of)
    store = root / LIVE_CSV
    expected_store_sha = overview["measurement_source_sha256"]
    measurement = read_measurements(store)
    results, rows = _parse_issues(root, overview, measurement)
    if expected_store_sha is not None and hashlib.sha256(store.read_bytes()).hexdigest() != expected_store_sha:
        raise ValueError("Measurement store changed while calculating forecast diagnostics")
    timestamp = pd.Timestamp(as_of or datetime.now(timezone.utc).isoformat())
    if timestamp.tzinfo is None:
        raise ValueError("Report time must have timezone")
    report = {
        "schema_version": 1, "kind": "prospective_error_diagnostic",
        "status": "current" if age <= MAX_OVERVIEW_AGE_HOURS else "stale_overview",
        "generated_at_utc": timestamp.tz_convert("UTC").isoformat(),
        "phase28_generated_at_utc": overview["generated_at_utc"],
        "phase28_sha256": overview_sha, "measurement_source_sha256": expected_store_sha,
        **results, "deployment_authorized": False,
        "notes": [
            "Target errors are predicted minus observed; positive means overprediction.",
            "Only 96-of-96 completed, nonoverlapping daily issues contribute to analysis.",
            "15-minute errors are correlated and are NOT counted as independent trials.",
            "Local clock buckets use Europe/Helsinki, including daylight-saving changes.",
            "Mean daily and time-bucket metrics weight each completed issue equally.",
            "Phase 22 and 27 cohorts are separate and have different issuance dates.",
            "This is exploratory, descriptive diagnostics, not model selection or a deployment decision.",
            "Current locally saved Fingrid data may differ from the original publication-time values.",
            "Original archived forecasts, frozen model and scheduler issuance rules are never modified.",
        ],
    }
    if write:
        # Fail all checks before writing either replaceable diagnostic output.
        atomic_csv(root / ROWS, pd.DataFrame(rows, columns=COLUMNS))
        atomic_json(root / REPORT, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 34 paired prospective forecast error diagnostics")
    parser.add_argument("action", nargs="?", choices=("status", "report"), default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    out = build_diagnostic(args.root, write=args.action == "report")
    print(f"Phase 34 forecast error diagnostics: {out['status']} | "
          f"{out['target_method_rows']} paired target-method rows")
    for cohort in out["cohorts"]:
        print(f"  {cohort['id']}: {cohort['complete_independent_issuances']} complete "
              f"/ {cohort['archived_issuances']} archived")
        for item in cohort["comparisons"]:
            delta = item["mean_daily_delta_mae_mw"]
            text = "not yet available" if delta is None else f"{delta:+.1f} MW"
            print(f"    {item['candidate']} - {item['reference']}: {text}")
    if args.action == "report":
        print(f"Saved: {args.root.resolve() / REPORT}")
        print(f"Saved: {args.root.resolve() / ROWS}")
    print("No forecast issue, model fitting, refresh or archive changes.")


if __name__ == "__main__":
    main()
