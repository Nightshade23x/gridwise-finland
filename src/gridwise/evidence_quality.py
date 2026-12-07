"""Phase 31: cohort-safe, read-only analysis of prospective shadow evidence.

Uses the SAVED Phase 28 overview. It does not download data, run models,
issue forecasts, edit source archives, or combine unpaired experiments.

`status` is read-only. `report` atomically writes ONLY replaceable diagnostic
JSON and CSV; Windows Task Scheduler can call `report` after Phase 29/30.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

import pandas as pd

from .shadow_overview import COHORT_METHODS, REPORT as OVERVIEW, validate_report

REPORT = Path("data/live/prospective_evidence.json")
DAILY = Path("data/model_outputs/prospective_evidence_daily.csv")
MIN_ISSUANCES_FOR_INTERVAL = 30
BLOCK_ISSUANCES = 7
BOOTSTRAP_REPLICATES = 2000
MAX_OVERVIEW_AGE_HOURS = 36.0
COMPARISONS = {
    "level_shift": (("corrected", "uncorrected"),),
    "learned": (("six_hour", "uncorrected"),
                ("learned", "uncorrected"),
                ("learned", "six_hour")),
}
DAILY_COLUMNS = (
    "cohort", "forecast_id", "issued_at_utc", "status", "matched_targets",
    "nonoverlapping", "included_in_statistics", "excluded_reason", "candidate",
    "reference", "candidate_mae_mw", "reference_mae_mw", "delta_mae_mw",
)


def _timestamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("An offset-aware evidence timestamp is required")
    return stamp.astimezone(timezone.utc)


def _round(value: float | None) -> float | None:
    return round(float(value), 3) if value is not None else None


def _mean(seq: list[float]) -> float | None:
    return _round(statistics.fmean(seq)) if seq else None


def block_bootstrap_interval(deltas: list[float], *, label: str,
                             replicates: int = BOOTSTRAP_REPLICATES) -> list[float] | None:
    """Fixed-seed circular seven-issuance block bootstrap of MEAN daily deltas.

    This is exploratory and does NOT account for all calendar gaps, shifts,
    source revisions, optional stopping, or multiple comparisons.
    """
    n = len(deltas)
    if n < MIN_ISSUANCES_FOR_INTERVAL:
        return None
    if replicates < 100:
        raise ValueError("At least 100 bootstrap repetitions are required")
    if not all(math.isfinite(v) for v in deltas):
        raise ValueError("Bootstrap inputs must be finite")
    block = min(BLOCK_ISSUANCES, n)
    seed = int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    simulated = []
    for _ in range(replicates):
        sum_delta = 0.0
        remaining = n
        while remaining:
            start = rng.randrange(n)
            count = min(block, remaining)
            sum_delta += sum(deltas[(start + i) % n] for i in range(count))
            remaining -= count
        simulated.append(sum_delta / n)
    simulated.sort()
    # Deterministic empirical order-statistic quantiles, no NumPy dependency.
    lo = simulated[math.floor(.025 * (replicates - 1))]
    hi = simulated[math.ceil(.975 * (replicates - 1))]
    return [_round(lo), _round(hi)]


def _check_independence(cohort: dict) -> list[dict]:
    """Recalculate nonoverlap BEFORE selecting outcomes; reject tampered labels."""
    records = sorted(cohort["issuances"],
                     key=lambda r: (r["issued_at_utc"], r["forecast_id"]))
    reserved_end = None
    for record in records:
        start = _timestamp(record["target_start_utc"])
        end = _timestamp(record["target_end_utc"])
        issued = _timestamp(record["issued_at_utc"])
        if start <= issued or end < start:
            raise ValueError("Invalid forecast issue or target chronology")
        free = reserved_end is None or start > reserved_end
        if record["nonoverlapping"] is not free:
            raise ValueError("Reported nonoverlap flag contradicts forecast target windows")
        if free:
            reserved_end = end
    return records


def _horizons(records: list[dict], candidate: str, reference: str) -> list[dict]:
    output = []
    for i in range(4):
        names = {r["by_horizon"][i]["range"] for r in records}
        if len(names) > 1:
            raise ValueError("Inconsistent six-hour horizon labels")
        deltas = [r["by_horizon"][i]["methods"][candidate]["mae_mw"] -
                  r["by_horizon"][i]["methods"][reference]["mae_mw"] for r in records]
        if any(not math.isfinite(x) for x in deltas):
            raise ValueError("Nonfinite horizon MAE difference")
        output.append({"range": next(iter(names)) if names else ("0–6 h", "6–12 h", "12–18 h", "18–24 h")[i],
                       "issuances": len(deltas), "mean_delta_mae_mw": _mean(deltas)})
    return output


def _comparison(name: str, records: list[dict], candidate: str, reference: str) -> dict:
    delta = [r["methods"][candidate]["mae_mw"] - r["methods"][reference]["mae_mw"]
             for r in records]
    if any(not math.isfinite(v) for v in delta):
        raise ValueError("Nonfinite paired MAE difference")
    n = len(delta)
    baseline = _mean([r["methods"][reference]["mae_mw"] for r in records])
    candidate_mean = _mean([r["methods"][candidate]["mae_mw"] for r in records])
    average = _mean(delta)
    interval = block_bootstrap_interval(delta, label=f"{name}:{candidate}:{reference}")
    if not n or n < MIN_ISSUANCES_FOR_INTERVAL:
        result = "insufficient_evidence"
    elif interval[1] < 0:
        result = "exploratory_favorable"
    elif interval[0] > 0:
        result = "exploratory_unfavorable"
    else:
        result = "exploratory_inconclusive"
    worst = max(range(n), key=lambda k: delta[k]) if n else None
    best = min(range(n), key=lambda k: delta[k]) if n else None
    return {
        "candidate": candidate, "reference": reference, "issuances": n,
        "reference_mean_mae_mw": baseline, "candidate_mean_mae_mw": candidate_mean,
        "mean_delta_mae_mw": average,
        "median_delta_mae_mw": _round(statistics.median(delta)) if n else None,
        "mae_reduction_percent": _round(100 * (baseline - candidate_mean) / baseline)
        if baseline is not None and baseline > 0 else None,
        "wins": sum(x < -1e-8 for x in delta),
        "losses": sum(x > 1e-8 for x in delta),
        "ties": sum(abs(x) <= 1e-8 for x in delta),
        "worst_extra_mae_mw": _round(max(delta)) if n else None,
        "worst_issue_utc": records[worst]["issued_at_utc"] if worst is not None else None,
        "largest_improvement_mw": _round(-min(delta)) if n else None,
        "best_issue_utc": records[best]["issued_at_utc"] if best is not None else None,
        "last_7_mean_delta_mae_mw": _mean(delta[-7:]) if n >= 7 else None,
        "exploratory_block_bootstrap_95_interval_mw": interval,
        "assessment": result,
        "horizons": _horizons(records, candidate, reference),
    }


def analyze_overview(overview: dict, *, generated_at: str | None = None,
                     overview_sha256: str | None = None,
                     overview_age_hours: float | None = None) -> tuple[dict, list[dict]]:
    """Pure evidence analysis: accepts a validated in-memory Phase 28 report."""
    validate_report(overview)
    now = _timestamp(generated_at or datetime.now(timezone.utc).isoformat())
    stamp = _timestamp(overview["generated_at_utc"])
    if stamp > now:
        raise ValueError("Overview cannot be generated in the future")
    actual_age = (now - stamp).total_seconds() / 3600
    age = actual_age if overview_age_hours is None else float(overview_age_hours)
    if not math.isfinite(age) or age < 0:
        raise ValueError("Invalid overview age")
    fresh = age <= MAX_OVERVIEW_AGE_HOURS
    cohorts, daily = [], []
    for cohort in overview["cohorts"]:
        name = cohort["id"]
        if name not in COHORT_METHODS or name not in COMPARISONS:
            raise ValueError("Unexpected cohort identifier")
        ordered = _check_independence(cohort)
        complete = [r for r in ordered if r["status"] == "complete" and r["nonoverlapping"]]
        comparisons = [_comparison(name, complete, candidate, reference)
                       for candidate, reference in COMPARISONS[name]]
        for record in ordered:
            valid = record["status"] == "complete" and record["nonoverlapping"]
            reason = None if valid else ("overlapping_window" if not record["nonoverlapping"]
                                         else f"not_complete_{record['status']}")
            for candidate, reference in COMPARISONS[name]:
                cand = record["methods"][candidate]["mae_mw"] if valid else None
                ref = record["methods"][reference]["mae_mw"] if valid else None
                daily.append({
                    "cohort": name, "forecast_id": record["forecast_id"],
                    "issued_at_utc": record["issued_at_utc"], "status": record["status"],
                    "matched_targets": record["matched_targets"],
                    "nonoverlapping": record["nonoverlapping"],
                    "included_in_statistics": valid, "excluded_reason": reason,
                    "candidate": candidate, "reference": reference,
                    "candidate_mae_mw": _round(cand), "reference_mae_mw": _round(ref),
                    "delta_mae_mw": _round(cand - ref) if valid else None,
                })
        cohorts.append({
            "id": name, "issuances_archived": cohort["issuance_count"],
            "completed_independent_issuances": len(complete),
            "overlaps_excluded": cohort["overlap_excluded_count"],
            "incomplete_or_pending_issuances": sum(r["status"] != "complete" for r in ordered),
            "minimum_issuances_for_exploratory_interval": MIN_ISSUANCES_FOR_INTERVAL,
            "more_completed_issuances_for_interval": max(0, MIN_ISSUANCES_FOR_INTERVAL - len(complete)),
            "comparisons": comparisons,
        })
    result = {
        "schema_version": 1,
        "kind": "prospective_evidence_quality",
        "status": "current" if fresh else "stale_overview",
        "generated_at_utc": now.isoformat(),
        "phase28_generated_at_utc": stamp.isoformat(),
        "phase28_overview_age_hours": _round(age),
        "phase28_overview_sha256": overview_sha256,
        "measurement_source_sha256": overview["measurement_source_sha256"],
        "cohorts": cohorts,
        "deployment_authorized": False,
        "notes": [
            "Only completed nonoverlapping 24h issues count; 96 quarter-hours are not 96 independent trials.",
            "All comparisons use matched targets within each experiment; different cohorts are never pooled.",
            "Negative MAE delta means the candidate improved over the reference.",
            "30 independent complete issuances is an arbitrary minimum for exploratory intervals, not a deployment threshold.",
            "Intervals are reproducible 7-issuance moving-block bootstrap approximations; gaps, drift, model selection, repeated monitoring and data revisions limit interpretation.",
            "Historical calibration and retrospective research have already influenced model design; no causal claims or deployment recommendation.",
            "The report reads existing Phase 28 scores; it does not independently recheck raw archive bytes.",
            "No model fitting, downloads, forecast issuance, archived forecast changes, or API writes.",
        ],
    }
    return result, daily


def load_overview(root: Path, *, as_of: str | None = None) -> tuple[dict, str, float]:
    """Read and validate the saved report, rejecting changed measurement files."""
    from .refresh import LIVE_CSV

    root = Path(root).resolve()
    path = root / OVERVIEW
    if not path.is_file():
        raise FileNotFoundError("Phase 28 overview missing. Run: python -m gridwise.shadow_ops verify")
    content = path.read_bytes()
    overview = json.loads(content)
    validate_report(overview)
    measurement = root / LIVE_CSV
    expected = overview.get("measurement_source_sha256")
    if expected is not None:
        if not measurement.is_file():
            raise ValueError("Local measurement file missing; rebuild Phase 28 overview")
        if hashlib.sha256(measurement.read_bytes()).hexdigest() != expected:
            raise ValueError("Phase 28 overview references stale demand measurements; run Phase 29 verify")
    elif measurement.is_file():
        raise ValueError("Phase 28 overview has no measurement fingerprint but measurements exist")
    now = _timestamp(as_of or datetime.now(timezone.utc).isoformat())
    age = (now - _timestamp(overview["generated_at_utc"])).total_seconds() / 3600
    if age < -0.02:
        raise ValueError("Phase 28 overview timestamp is in the future")
    return overview, hashlib.sha256(content).hexdigest(), max(age, 0.)


def build_report(root: Path, *, as_of: str | None = None, write: bool = False) -> dict:
    """Read Phase 28 results; write replaceable Phase 31 reports only if opted in."""
    root = Path(root).resolve()
    report, digest, age = load_overview(root, as_of=as_of)
    result, daily = analyze_overview(report, generated_at=as_of,
                                     overview_sha256=digest, overview_age_hours=age)
    if write:
        from .refresh import atomic_json, atomic_csv
        atomic_json(root / REPORT, result)
        atomic_csv(root / DAILY, pd.DataFrame(daily, columns=DAILY_COLUMNS))
    return result


def main() -> None:
    from .refresh import ROOT
    parser = argparse.ArgumentParser(description="Paired prospective evidence quality, read-only except saved reports")
    parser.add_argument("action", choices=("status", "report"), nargs="?", default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = build_report(args.root, write=args.action == "report")
    print(f"Phase 31 prospective evidence: {result['status']} | Phase 28 age "
          f"{result['phase28_overview_age_hours']:.1f}h")
    for cohort in result["cohorts"]:
        print(f"  {cohort['id']}: {cohort['completed_independent_issuances']} independently "
              f"completed / {cohort['issuances_archived']} archived; "
              f"{cohort['overlaps_excluded']} overlap exclusions")
        for item in cohort["comparisons"]:
            delta = item["mean_delta_mae_mw"]
            print(f"    {item['candidate']} - {item['reference']}: "
                  f"{f'{delta:+.1f} MW' if delta is not None else 'not available'} "
                  f"(wins {item['wins']}, losses {item['losses']}; {item['assessment']})")
        if cohort["more_completed_issuances_for_interval"]:
            print(f"    Need {cohort['more_completed_issuances_for_interval']} more completed "
                  f"independent issues before exploratory confidence intervals")
    if args.action == "report":
        print(f"Saved: {Path(args.root).resolve() / REPORT}")
        print(f"Saved: {Path(args.root).resolve() / DAILY}")
    print("No deployment decision. Model, original archives and issuance workflow unchanged.")


if __name__ == "__main__":
    main()
