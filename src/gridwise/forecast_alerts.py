"""Phase 39: read-only, deterministic alerts for prospective forecast reliability.

Inputs are *saved* Phase 28 and Phase 38 reports, never a trained model,
future forecasts or reconstructed candidate sidecars. Alert thresholds are
fixed operational heuristics, not statistical evidence or deployment criteria.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from . import cautious_timeline as ct

REPORT = Path("data/live/forecast_alerts.json")
TIMELINE = ct.REPORT
OVERVIEW = ct.OVERVIEW
MEASUREMENTS = ct.MEASUREMENTS
POLICY = {
    "daily_mae_warning_mw": 1000.0,
    "original_signed_bias_warning_mw": 600.0,
    "harmful_delta_warning_mw": 150.0,
    "consecutive_completed_losses": 3,
}
METHODS = ("uncorrected", "learned", "cautious")
CANDIDATES = ("learned", "cautious")
MAX_AGE_HOURS = 36


def _time(s: str) -> datetime:
    if not isinstance(s, str):
        raise ValueError("Invalid timestamp")
    stamp = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timestamp must be timezone aware")
    return stamp.astimezone(timezone.utc)


def _value(x, *, positive=False) -> float:
    if type(x) not in (int, float) or not math.isfinite(x) or (positive and x < 0):
        raise ValueError("Score must be finite")
    return float(x)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _alert(category: str, forecast: dict, method: str, severity: str, magnitude: float | None,
           threshold: float | None, description: str) -> dict:
    return {"id": f"{category}:{forecast['forecast_id']}:{method}",
            "category": category, "severity": severity,
            "forecast_id": forecast["forecast_id"],
            "issued_at_utc": forecast["issued_at_utc"], "method": method,
            "observed_mw": round(magnitude, 3) if magnitude is not None else None,
            "threshold_mw": threshold,
            "message": description}


def derive_alerts(issues: list[dict]) -> list[dict]:
    """Fixed thresholds; do not score pending or partially measured forecasts."""
    alerts = []
    complete = [r for r in issues if r["included"]]
    for r in issues:
        if r["status"] == "missing_sidecar":
            alerts.append(_alert("missing_sidecar", r, "cautious", "critical", None, None,
                                 "Original forecast has no prospectively archived cautious sidecar; do not backfill."))
        if not r["included"]:
            continue
        for method in METHODS:
            mae = r["mae_mw"][method]
            if mae >= POLICY["daily_mae_warning_mw"]:
                alerts.append(_alert("high_mae", r, method, "warning", mae,
                                     POLICY["daily_mae_warning_mw"],
                                     "Daily 24-hour MAE exceeds the fixed monitoring threshold."))
        # Cautious bias is not available in Phase 36/38; never invent it.
        for method in ("uncorrected", "learned"):
            bias = r["bias_mw"][method]
            if abs(bias) >= POLICY["original_signed_bias_warning_mw"]:
                alerts.append(_alert("large_signed_bias", r, method, "warning", abs(bias),
                                     POLICY["original_signed_bias_warning_mw"],
                                     "Absolute signed bias of the original forecast is unusually large."))
        for method in CANDIDATES:
            delta = r["delta_vs_uncorrected_mw"][method]
            if delta >= POLICY["harmful_delta_warning_mw"]:
                alerts.append(_alert("harmful_correction", r, method, "warning", delta,
                                     POLICY["harmful_delta_warning_mw"],
                                     "Candidate increased daily MAE relative to the same-day uncorrected forecast."))
    n = POLICY["consecutive_completed_losses"]
    if len(complete) >= n:
        recent = complete[-n:]
        for method in CANDIDATES:
            if all(row["delta_vs_uncorrected_mw"][method] > 0 for row in recent):
                alerts.append(_alert("repeated_underperformance", recent[-1], method,
                                     "warning", round(sum(row["delta_vs_uncorrected_mw"][method]
                                                          for row in recent)/n, 3), 0,
                                     f"Candidate increased MAE on the last {n} completed independent issues."))
    return sorted(alerts, key=lambda a: (a["issued_at_utc"], a["category"], a["method"]))


def assemble(timeline: dict, overview: dict, *, at: str | None = None,
             timeline_hash: str, overview_hash: str) -> dict:
    """Reconcile Phase 38 paired metrics with archived Phase 28 daily scores."""
    from .shadow_overview import validate_report as validate_overview
    ct.validate_report(timeline)
    validate_overview(overview)
    if timeline.get("phase28_sha256") != overview_hash or timeline.get("measurement_source_sha256") != overview.get("measurement_source_sha256"):
        raise ValueError("Phase 38 source hashes disagree with Phase 28")
    if (len(timeline_hash) != 64 or len(overview_hash) != 64 or
            timeline.get("deployment_authorized") is not False):
        raise ValueError("Invalid evidence fingerprints or deployment state")
    now = _time(at or datetime.now(timezone.utc).isoformat())
    source_time = _time(timeline["generated_at_utc"])
    overview_time = _time(overview["generated_at_utc"])
    if now < source_time or now < overview_time or source_time < overview_time:
        raise ValueError("Report chronology disagrees")
    original_cohort = next(c for c in overview["cohorts"] if c["id"] == "learned")
    originals = {r["snapshot_sha256"]: r for r in original_cohort["issuances"]}
    records = []
    for record in timeline["issuances"]:
        original = originals.get(record["source_sha256"])
        if original is None or record["forecast_id"] != original["forecast_id"] or record["issued_at_utc"] != original["issued_at_utc"]:
            raise ValueError("Phase 38 forecast does not match Phase 28 issue")
        included = original["status"] == "complete" and original["nonoverlapping"]
        if record["included"] and not included:
            raise ValueError("Incomplete or overlapping issue was scored")
        if record["included"]:
            scores = {m: _value(record["mae_mw"][m], positive=True) for m in METHODS}
            if any(abs(scores[m] - _value(original["methods"][m]["mae_mw"], positive=True)) > .0031
                   for m in ("uncorrected", "learned")):
                raise ValueError("Paired Phase 38 and Phase 28 MAEs disagree")
            bias = {m: _value(original["methods"][m]["bias_mw"]) for m in ("uncorrected", "learned")}
            deltas = {m: round(scores[m]-scores["uncorrected"], 3) for m in CANDIDATES}
        else:
            scores = bias = deltas = None
        records.append({
            "forecast_id": record["forecast_id"], "issued_at_utc": record["issued_at_utc"],
            "status": record["status"], "matched_targets": record["matched_targets"],
            "included": record["included"], "mae_mw": scores, "bias_mw": bias,
            "delta_vs_uncorrected_mw": deltas,
        })
    alerts = derive_alerts(records)
    stale = (timeline["status"] != "current" or
             (now-source_time).total_seconds()/3600 > MAX_AGE_HOURS or
             (now-overview_time).total_seconds()/3600 > MAX_AGE_HOURS)
    result = {
        "schema_version": 1, "kind": "prospective_forecast_alerts",
        "status": "stale_evidence" if stale else "current",
        "generated_at_utc": now.isoformat(),
        "phase38_sha256": timeline_hash, "phase28_sha256": overview_hash,
        "phase36_sha256": timeline["phase36_sha256"],
        "measurement_source_sha256": overview.get("measurement_source_sha256"),
        "policy": POLICY.copy(),
        "summary": {"completed_issuances": sum(r["included"] for r in records),
                    "pending_or_excluded_issuances": sum(not r["included"] for r in records),
                    "alerts": len(alerts), "warnings": sum(a["severity"] == "warning" for a in alerts),
                    "critical": sum(a["severity"] == "critical" for a in alerts),
                    "missing_sidecars": sum(r["status"] == "missing_sidecar" for r in records)},
        "issues": records, "alerts": alerts, "deployment_authorized": False,
        "notes": ["Fixed exploratory alert thresholds; not calibrated risk limits or deployment evidence.",
                  "Only completed, nonoverlapping 24-hour issues count toward accuracy alerts.",
                  "Pending and partial forecasts are visible but not treated as inaccurate.",
                  "Cautious candidate signed bias is not available in the saved reports and is not inferred.",
                  "Missing sidecars are integrity issues, never retrospectively repaired.",
                  "No outbound notifications, training, data downloads, issuance or archive writes."],
    }
    validate_report(result)
    return result


def validate_report(report: dict) -> None:
    """Standard-library validation: API cannot serve inconsistent alert counts."""
    if (not isinstance(report, dict) or report.get("schema_version") != 1 or
            report.get("kind") != "prospective_forecast_alerts" or
            report.get("status") not in ("current", "stale_evidence") or
            report.get("policy") != POLICY or report.get("deployment_authorized") is not False):
        raise ValueError("Invalid prospective alert report")
    _time(report["generated_at_utc"])
    for h in ("phase38_sha256", "phase28_sha256", "phase36_sha256"):
        digest = report.get(h)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid upstream hash")
    issues = report.get("issues")
    if not isinstance(issues, list) or len(issues) > 10000:
        raise ValueError("Invalid issue inventory")
    seen = set()
    last = None
    for r in issues:
        if not isinstance(r, dict):
            raise ValueError("Invalid issue")
        key = r.get("forecast_id")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Invalid or duplicate issue")
        seen.add(key)
        time = _time(r["issued_at_utc"])
        if last is not None and time < last:
            raise ValueError("Issue history not chronological")
        last = time
        status = r.get("status")
        if status not in {"complete", "partial", "pending", "incomplete_source_data", "missing_sidecar"}:
            raise ValueError("Unexpected issue status")
        if type(r.get("included")) is not bool or type(r.get("matched_targets")) is not int or not 0 <= r["matched_targets"] <= 96:
            raise ValueError("Invalid inclusion or target count")
        if r["included"]:
            if status != "complete" or r["matched_targets"] != 96 or not all(isinstance(r.get(k), dict) for k in ("mae_mw", "bias_mw", "delta_vs_uncorrected_mw")):
                raise ValueError("Scored issue is not a complete forecast")
            if set(r["mae_mw"]) != set(METHODS) or set(r["bias_mw"]) != {"uncorrected", "learned"} or set(r["delta_vs_uncorrected_mw"]) != set(CANDIDATES):
                raise ValueError("Missing paired score or bias")
            for v in r["mae_mw"].values(): _value(v, positive=True)
            for v in r["bias_mw"].values(): _value(v)
            for method in CANDIDATES:
                if abs(_value(r["delta_vs_uncorrected_mw"][method]) -
                       (r["mae_mw"][method]-r["mae_mw"]["uncorrected"])) > .0031:
                    raise ValueError("Inconsistent daily paired difference")
        elif any(r.get(k) is not None for k in ("mae_mw", "bias_mw", "delta_vs_uncorrected_mw")):
            raise ValueError("Incomplete issue contains retrospective scores")
    expected = derive_alerts(issues)
    if report.get("alerts") != expected:
        raise ValueError("Alert records are inconsistent with fixed policy")
    summary = report.get("summary")
    if not isinstance(summary, dict) or summary != {
        "completed_issuances": sum(r["included"] for r in issues),
        "pending_or_excluded_issuances": sum(not r["included"] for r in issues),
        "alerts": len(expected), "warnings": sum(a["severity"] == "warning" for a in expected),
        "critical": sum(a["severity"] == "critical" for a in expected),
        "missing_sidecars": sum(r["status"] == "missing_sidecar" for r in issues),
    }:
        raise ValueError("Alert summary does not match evidence")


def build_report(root: Path, *, at: str | None = None, write=False) -> dict:
    root = Path(root).resolve()
    timeline, th = ct._file(root, TIMELINE)
    overview, oh = ct._file(root, OVERVIEW)
    measurements = root / MEASUREMENTS
    sha = overview.get("measurement_source_sha256")
    if sha is not None:
        if not measurements.is_file() or _digest(measurements) != sha:
            raise ValueError("Measured source has changed since evaluation")
    elif measurements.is_file():
        raise ValueError("Measurement provenance missing")
    # Phase38 is valid only for the exact saved Phase36 evaluation used to build it.
    candidate = root / ct.CANDIDATE
    if not candidate.is_file() or _digest(candidate) != timeline["phase36_sha256"]:
        raise ValueError("Phase 36 source has changed since Phase 38 evaluation")
    result = assemble(timeline, overview, at=at, timeline_hash=th, overview_hash=oh)
    if write:
        from .refresh import atomic_json
        atomic_json(root / REPORT, result)
    return result


def main():
    from .refresh import ROOT
    parser = argparse.ArgumentParser(description="Phase 39 read-only prospective alert monitoring")
    parser.add_argument("action", nargs="?", choices=("status", "report"), default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = build_report(args.root, write=args.action == "report")
    summary = report["summary"]
    print(f"Phase 39 alerts: {report['status']} | {summary['completed_issuances']} complete | "
          f"{summary['alerts']} signals ({summary['critical']} integrity, {summary['warnings']} accuracy) | "
          f"{summary['pending_or_excluded_issuances']} pending/excluded")
    for a in report["alerts"][-12:]:
        reading = f"{a['observed_mw']} MW" if a["observed_mw"] is not None else "sidecar absent"
        print(f"  {a['issued_at_utc']} {a['severity']} {a['category']} "
              f"{a['method']} {reading}")
    if args.action == "report":
        print(f"Saved {Path(args.root).resolve() / REPORT}")
    print("Read-only monitoring: no forecast issuance, retraining or notification.")


if __name__ == "__main__":
    main()
