"""Phase 28: read-only, cohort-safe prospective shadow evaluation dashboard data.

This worker reads immutable Phase 22 and 27 archives and the locally refreshed
measurements. It writes ONLY its own replaceable overview JSON. Forecast
issuance, model fitting, downloads and modification of source archives are
forbidden. The two cohorts are never pooled or ranked against each other.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

REPORT = Path("data/live/shadow_overview.json")
COHORT_METHODS = {
    "level_shift": ("uncorrected", "corrected"),
    "learned": ("uncorrected", "six_hour", "learned"),
}
COHORT_LABELS = {
    "level_shift": "Phase 22 · Six-hour/level-shift shadow",
    "learned": "Phase 27 · Frozen learned-residual shadow",
}
VALID_STATUSES = {"pending", "partial", "complete", "incomplete_source_data"}
SLOTS = 96


def _average(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _finite_score(score: dict, expected_rows: int) -> None:
    if not isinstance(score, dict) or score.get("paired_rows") != expected_rows:
        raise ValueError("Method does not share the same measured target rows")
    for key in ("mae_mw", "rmse_mw", "bias_mw"):
        v = score.get(key)
        if expected_rows == 0:
            if v is not None:
                raise ValueError("Unmeasured issuance has a numerical score")
        elif not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("Invalid paired forecast score")
    if expected_rows and (score["mae_mw"] < 0 or score["rmse_mw"] < 0):
        raise ValueError("Invalid negative error statistic")


def _validate_record(record: dict, methods: tuple[str, ...]) -> None:
    if not isinstance(record, dict) or record.get("status") not in VALID_STATUSES:
        raise ValueError("Invalid shadow issuance status")
    if not isinstance(record.get("forecast_id"), str) or len(record["forecast_id"]) != 20:
        raise ValueError("Invalid archived forecast identifier")
    if not isinstance(record.get("snapshot_sha256"), str) or len(record["snapshot_sha256"]) != 64:
        raise ValueError("Invalid archived forecast fingerprint")
    if not record["snapshot_sha256"].startswith(record["forecast_id"]):
        raise ValueError("Forecast identifier disagrees with snapshot fingerprint")
    for key in ("issued_at_utc", "target_start_utc", "target_end_utc"):
        timestamp = pd.Timestamp(record[key])
        if timestamp.tzinfo is None:
            raise ValueError("Shadow timestamp must be timezone aware")
    start = pd.Timestamp(record["target_start_utc"])
    end = pd.Timestamp(record["target_end_utc"])
    if end - start != timedelta(hours=23, minutes=45):
        raise ValueError("A shadow issuance must cover exactly 96 quarter-hours")
    eligible, matched = record.get("eligible_targets"), record.get("matched_targets")
    if (type(eligible) is not int or type(matched) is not int or
            not 0 <= matched <= eligible <= SLOTS):
        raise ValueError("Invalid shadow target coverage")
    expected_status = ("pending" if eligible == 0 else
                       "complete" if matched == SLOTS else
                       "partial" if eligible < SLOTS else "incomplete_source_data")
    if record["status"] != expected_status:
        raise ValueError("Inconsistent shadow completion status")
    if type(record.get("nonoverlapping")) is not bool:
        raise ValueError("Missing independence annotation")
    if set(record.get("methods", {})) != set(methods):
        raise ValueError("Unexpected shadow methods")
    for method in methods:
        _finite_score(record["methods"][method], matched)
    buckets = record.get("by_horizon")
    if not isinstance(buckets, list) or len(buckets) != 4:
        raise ValueError("Expected four six-hour horizons")
    if sum(b["matched_targets"] for b in buckets) != matched:
        raise ValueError("Inconsistent horizon coverage")
    if sum(b["eligible_targets"] for b in buckets) != eligible:
        raise ValueError("Inconsistent eligible horizon coverage")
    for bucket in buckets:
        if not (0 <= bucket["matched_targets"] <= bucket["eligible_targets"] <= 24 and
                bucket.get("total_targets") == 24 and set(bucket["methods"]) == set(methods)):
            raise ValueError("Invalid horizon records")
        for method in methods:
            _finite_score(bucket["methods"][method], bucket["matched_targets"])


def validate_report(report: dict) -> None:
    """Strict validation for persisted read-only API payloads; no imports of workers."""
    if (not isinstance(report, dict) or report.get("schema_version") != 1 or
            report.get("kind") != "prospective_shadow_overview" or
            report.get("status") not in ("ok", "no_issuances") or
            not isinstance(report.get("cohorts"), list) or len(report["cohorts"]) != 2 or
            not isinstance(report.get("generated_at_utc"), str)):
        raise ValueError("Invalid Phase 28 report metadata")
    generated_at = pd.Timestamp(report["generated_at_utc"])
    if generated_at.tzinfo is None:
        raise ValueError("Phase 28 timestamp must be timezone aware")
    if report.get("measurement_source_mtime_ns") is not None and (
            type(report["measurement_source_mtime_ns"]) is not int or
            report["measurement_source_mtime_ns"] < 0):
        raise ValueError("Invalid measurement source watermark")
    if report.get("measurement_source_sha256") is not None and (
            not isinstance(report["measurement_source_sha256"], str) or
            len(report["measurement_source_sha256"]) != 64):
        raise ValueError("Invalid measurement source fingerprint")
    total = 0
    for cohort, (name, methods) in zip(report["cohorts"], COHORT_METHODS.items()):
        if (cohort.get("id") != name or cohort.get("label") != COHORT_LABELS[name] or
                cohort.get("methods") != list(methods) or
                not isinstance(cohort.get("issuances"), list) or
                len(cohort["issuances"]) > 5000 or
                cohort.get("issuance_count") != len(cohort["issuances"])):
            raise ValueError("Invalid shadow cohort metadata")
        records = cohort["issuances"]
        for record in records:
            _validate_record(record, methods)
        if len({r["snapshot_sha256"] for r in records}) != len(records):
            raise ValueError("Duplicate shadow snapshots")
        if any(pd.Timestamp(records[i]["issued_at_utc"]) < pd.Timestamp(records[i+1]["issued_at_utc"])
               for i in range(len(records)-1)):
            raise ValueError("Shadow issues must be newest first")
        if cohort.get("complete_count") != sum(r["status"] == "complete" for r in records):
            raise ValueError("Inconsistent completed-forecast count")
        independent = [r for r in records if r["status"] == "complete" and r["nonoverlapping"]]
        if cohort.get("independent_complete_count") != len(independent):
            raise ValueError("Inconsistent independent complete count")
        aggregate = cohort.get("aggregate_mae_mw")
        if not isinstance(aggregate, dict) or set(aggregate) != set(methods):
            raise ValueError("Invalid cohort aggregate")
        for method in methods:
            expected = _average([r["methods"][method]["mae_mw"] for r in independent])
            if aggregate[method] != expected:
                raise ValueError("Aggregate must use complete nonoverlapping daily MAEs")
        total += len(records)
    if report.get("status") != ("ok" if total else "no_issuances"):
        raise ValueError("Invalid overall shadow overview status")


def _cohort(name: str, snapshots: list[tuple[str, dict]], measured: pd.DataFrame,
            verifier, validator, as_of: pd.Timestamp) -> dict:
    """Choose nonoverlapping windows by issuance time BEFORE observing outcomes."""
    entries = []
    reserved_end = None
    ordered = sorted(snapshots, key=lambda pair: (pd.Timestamp(pair[1]["issued_at_utc"]), pair[0]))
    methods = COHORT_METHODS[name]
    for digest, snapshot in ordered:
        timeline = validator(snapshot)
        start = timeline["timestamp_utc"].iloc[0]
        end = timeline["timestamp_utc"].iloc[-1]
        nonoverlapping = reserved_end is None or start > reserved_end
        if nonoverlapping:
            reserved_end = end
        result = verifier(digest, snapshot, measured, as_of=as_of)
        record = {
            "forecast_id": result["forecast_id"],
            "snapshot_sha256": digest,
            "issued_at_utc": result["issued_at_utc"],
            "target_start_utc": start.isoformat(),
            "target_end_utc": end.isoformat(),
            "status": result["status"],
            "eligible_targets": result["eligible_targets"],
            "matched_targets": result["matched_targets"],
            "missing_eligible_targets": result["missing_eligible_targets"],
            "nonoverlapping": bool(nonoverlapping),
            "offset_mw": snapshot.get("learned_offset_mw" if name == "learned" else "offset_mw"),
            "model_sha256": snapshot.get("model_sha256") if name == "learned" else None,
            "methods": {method: result[method] for method in methods},
            "by_horizon": [{"range": bucket["range"],
                            "eligible_targets": bucket["eligible_targets"],
                            "matched_targets": bucket["matched_targets"],
                            "total_targets": bucket["total_targets"],
                            "methods": {method: bucket[method] for method in methods}}
                           for bucket in result["by_horizon"]],
        }
        _validate_record(record, methods)
        entries.append(record)
    complete_independent = [r for r in entries if r["status"] == "complete" and r["nonoverlapping"]]
    return {
        "id": name, "label": COHORT_LABELS[name], "methods": list(methods),
        "issuance_count": len(entries),
        "complete_count": sum(r["status"] == "complete" for r in entries),
        "independent_complete_count": len(complete_independent),
        "overlap_excluded_count": sum(not r["nonoverlapping"] for r in entries),
        "aggregate_mae_mw": {method: _average([r["methods"][method]["mae_mw"]
                                              for r in complete_independent])
                             for method in methods},
        "issuances": entries[::-1],
    }


def build_report(root: Path, *, as_of=None) -> dict:
    """Recalculate using locally saved observations; never alter an archived issue."""
    from .refresh import LIVE_CSV, atomic_json, read_measurements
    from . import learned_shadow, level_shift_shadow

    root = Path(root).resolve()
    now = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    if now.tzinfo is None:
        raise ValueError("Evaluation time must include timezone")
    now = now.tz_convert("UTC")
    old_snapshots = level_shift_shadow.archived_snapshots(root)
    learned_snapshots = learned_shadow.archived_snapshots(root)
    file = root / LIVE_CSV
    if (old_snapshots or learned_snapshots) and not file.is_file():
        raise FileNotFoundError("Recent observations absent; run python -m gridwise.refresh")
    measured = read_measurements(file) if file.is_file() else pd.DataFrame(columns=["timestamp_utc", "demand_mw"])
    cohorts = [
        _cohort("level_shift", old_snapshots, measured, level_shift_shadow.verify_snapshot,
                level_shift_shadow.validate_snapshot, now),
        _cohort("learned", learned_snapshots, measured, learned_shadow.verify_snapshot,
                learned_shadow.validate_snapshot, now),
    ]
    output = {
        "schema_version": 1, "kind": "prospective_shadow_overview",
        "status": "ok" if any(c["issuance_count"] for c in cohorts) else "no_issuances",
        "generated_at_utc": now.isoformat(),
        "measurement_source_mtime_ns": file.stat().st_mtime_ns if file.exists() else None,
        "measurement_source_sha256": hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() else None,
        "cohorts": cohorts,
        "notes": [
            "Research only; model fitting, forecast issuance and downloads are separate commands.",
            "Each MAE average equally weights complete, nonoverlapping 24-hour issues within its own experiment.",
            "Overlapping windows are excluded by chronological issuance order before checking their scores.",
            "Pending, partially measured and incomplete issues are shown but excluded from summary MAEs.",
            "Level-shift and learned-model cohorts were issued on different timestamps; do NOT pool or rank across cohorts.",
            "Measurements come from the locally refreshed file; source revisions may be retrospective.",
            "Original archived forecast files are read and hash-validated but never written or changed.",
        ],
    }
    validate_report(output)
    atomic_json(root / REPORT, output)
    return output


def main() -> None:
    from .refresh import ROOT
    parser = argparse.ArgumentParser(description="Build read-only prospective shadow comparison")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = build_report(args.root)
    print(f"Phase 28 overview | evaluated {report['generated_at_utc']}")
    for cohort in report["cohorts"]:
        print(f"  {cohort['label']}: {cohort['issuance_count']} archived | "
              f"{cohort['complete_count']} completed | "
              f"{cohort['independent_complete_count']} nonoverlapping completed | "
              f"{cohort['overlap_excluded_count']} overlaps excluded")
        if cohort["independent_complete_count"]:
            print("    Mean daily MAE: " + ", ".join(
                f"{name} {value:.1f} MW" for name, value in cohort["aggregate_mae_mw"].items()))
        else:
            print("    No eligible completed, nonoverlapping 24h issues for an aggregate yet.")
        for record in cohort["issuances"][:5]:
            print(f"    {record['issued_at_utc']}: {record['status']} "
                  f"({record['matched_targets']}/96 measured)"
                  f"{' · overlapping issue, excluded from aggregate' if not record['nonoverlapping'] else ''}")
    print(f"Saved overview: {Path(args.root).resolve() / REPORT}")
    print("Archives unchanged. No refresh, reissue or model training performed.")


if __name__ == "__main__":
    main()
