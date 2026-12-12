"""Phase 38: saved, paired, longitudinal presentation of Phase 36 cautious shadows.

Read-only: consumes the saved Phase 28 + Phase 36 reports, never issues,
reconstructs, trains or backfills forecasts. Completed nonoverlapping 24h
issuances are the unit; missing sidecars after trial start remain visible.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

OVERVIEW = Path("data/live/shadow_overview.json")
CANDIDATE = Path("data/live/guarded_candidate_evaluation.json")
MEASUREMENTS = Path("data/live/consumption_recent.csv")
REPORT = Path("data/live/cautious_timeline.json")
MIN_ISSUANCES = 30
MAX_AGE_HOURS = 36
POLICY = {"id": "phase36-cautious-v1", "fraction_of_frozen_offset": .5,
          "maximum_absolute_offset_mw": 150., "decay_hours": 24.,
          "reference": "uncorrected", "source": "frozen_learned_offset"}
PAIRS = (("cautious", "uncorrected"), ("cautious", "learned"),
         ("learned", "uncorrected"))


def _time(s: str) -> datetime:
    if not isinstance(s, str):
        raise ValueError("Timestamp must be a string")
    stamp = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timestamp must be timezone aware")
    return stamp.astimezone(timezone.utc)


def _num(value, *, nonnegative=False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError("Invalid finite numeric score")
    return float(value)


def _near(a: float, b: float, tolerance=.0031) -> bool:
    return abs(a - b) <= tolerance


def _mean(vals: list[float]) -> float | None:
    return round(statistics.fmean(vals), 3) if vals else None


def _file(root: Path, relative: Path) -> tuple[dict, str]:
    source = root / relative
    data = source.read_bytes()
    if len(data) > 15_000_000:
        raise ValueError("Evidence report exceeds safe file limit")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("Evidence report must be an object")
    return result, hashlib.sha256(data).hexdigest()


def assemble(phase28: dict, phase36: dict, *, at: str | None = None,
             phase28_hash: str, phase36_hash: str) -> dict:
    """Strictly reconcile saved Phase 36 scores with Phase 28 matched-day scores."""
    from .shadow_overview import validate_report as validate_overview
    validate_overview(phase28)
    if (phase36.get("schema_version") != 1 or
            phase36.get("kind") != "prospective_cautious_candidate_evaluation" or
            phase36.get("status") not in ("current", "stale_overview") or
            phase36.get("policy") != POLICY or
            phase36.get("deployment_authorized") is not False or
            phase36.get("phase28_sha256") != phase28_hash or
            phase36.get("measurement_source_sha256") != phase28.get("measurement_source_sha256")):
        raise ValueError("Phase 36 summary policy or source fingerprint disagrees with Phase 28")
    now = _time(at or datetime.now(timezone.utc).isoformat())
    age28 = (now - _time(phase28["generated_at_utc"])).total_seconds() / 3600
    age36 = (now - _time(phase36["generated_at_utc"])).total_seconds() / 3600
    if min(age28, age36) < -.02 or _time(phase36["generated_at_utc"]) < _time(phase28["generated_at_utc"]):
        raise ValueError("Report chronology is inconsistent")
    if len(phase28_hash) != 64 or len(phase36_hash) != 64:
        raise ValueError("Invalid source fingerprint")
    cohort = next(c for c in phase28["cohorts"] if c["id"] == "learned")
    originals = {r["snapshot_sha256"]: r for r in cohort["issuances"]}
    issued = phase36.get("issuances")
    summary = phase36.get("summary")
    if not isinstance(issued, list) or not isinstance(summary, dict) or len(issued) > len(originals):
        raise ValueError("Invalid candidate issuance inventory")
    if summary.get("archived_candidate_issues") != len(issued) or summary.get("unpaired_original_issues") != len(originals)-len(issued):
        raise ValueError("Phase 36 archive counts disagree with Phase 28")
    first = summary.get("trial_started_at_utc")
    if (first is None) != (len(issued) == 0):
        raise ValueError("Trial start must match archived candidate presence")
    started = _time(first) if first is not None else None
    registry: dict[str, dict] = {}
    for r in issued:
        if not isinstance(r, dict):
            raise ValueError("Invalid candidate record")
        source = r.get("source_sha256")
        if source not in originals or source in registry:
            raise ValueError("Orphan or duplicate cautious forecast")
        old = originals[source]
        if r.get("forecast_id") != old["forecast_id"] or r.get("issued_at_utc") != old["issued_at_utc"]:
            raise ValueError("Candidate/original issuance mismatch")
        if not isinstance(r.get("sidecar_sha256"), str) or len(r["sidecar_sha256"]) != 64:
            raise ValueError("Missing immutable candidate fingerprint")
        if started is None or _time(r["issued_at_utc"]) < started:
            raise ValueError("Retrospective candidate trial row")
        allowed = old["status"] == "complete" and old["nonoverlapping"]
        if (r.get("status") != old["status"] or type(r.get("included")) is not bool or
                r["included"] != allowed or r.get("matched_targets") != old["matched_targets"]):
            raise ValueError("Candidate status or independence gate changed")
        _num(r.get("cautious_offset_mw"))
        if abs(r["cautious_offset_mw"]) > 150.000001:
            raise ValueError("Cautious offset exceeds fixed policy cap")
        if allowed:
            candidate = _num(r.get("mae_mw"), nonnegative=True)
            delta_base = _num(r.get("delta_vs_uncorrected_mw"))
            delta_learned = _num(r.get("delta_vs_learned_mw"))
            if not (_near(candidate-delta_base, old["methods"]["uncorrected"]["mae_mw"]) and
                    _near(candidate-delta_learned, old["methods"]["learned"]["mae_mw"])):
                raise ValueError("Phase 36 paired scores disagree with Phase 28")
        elif any(r.get(k) is not None for k in ("mae_mw", "delta_vs_uncorrected_mw", "delta_vs_learned_mw")):
            raise ValueError("Excluded candidate has future-dependent score")
        registry[source] = r
    if started is not None and min(_time(r["issued_at_utc"]) for r in registry.values()) != started:
        raise ValueError("Trial start is not the first sidecar")
    after = [r for r in cohort["issuances"] if started is not None and _time(r["issued_at_utc"]) >= started]
    missing = len(after) - len(registry)
    complete = [r for r in registry.values() if r["included"]]
    if (summary.get("missing_candidate_since_trial_start") != missing or
            summary.get("completed_independent_candidate_issues") != len(complete) or
            summary.get("pending_or_excluded_issues") != len(registry)-len(complete)):
        raise ValueError("Phase 36 completeness or missing sidecar counts disagree")
    for name, attr in (("mean_candidate_mae_mw", "mae_mw"),
                       ("mean_delta_vs_uncorrected_mw", "delta_vs_uncorrected_mw"),
                       ("mean_delta_vs_learned_mw", "delta_vs_learned_mw")):
        expected = _mean([r[attr] for r in complete])
        found = summary.get(name)
        if (expected is None) != (found is None) or (expected is not None and not _near(expected, _num(found))):
            raise ValueError("Phase 36 aggregate metric disagrees: " + name)
    wins = sum(r["delta_vs_uncorrected_mw"] < 0 for r in complete)
    losses = sum(r["delta_vs_uncorrected_mw"] > 0 for r in complete)
    if summary.get("wins_vs_uncorrected") != wins or summary.get("losses_vs_uncorrected") != losses:
        raise ValueError("Phase 36 wins and losses disagree")

    calendar = []
    for original in sorted(after, key=lambda x: (_time(x["issued_at_utc"]), x["forecast_id"])):
        r = registry.get(original["snapshot_sha256"])
        calendar.append({
            "forecast_id": original["forecast_id"], "issued_at_utc": original["issued_at_utc"],
            "source_sha256": original["snapshot_sha256"],
            "candidate_sha256": r["sidecar_sha256"] if r else None,
            "status": r["status"] if r else "missing_sidecar",
            "matched_targets": r["matched_targets"] if r else original["matched_targets"],
            "included": r["included"] if r else False,
            "reason": (None if r and r["included"] else
                       ("missing_prospective_sidecar" if r is None else
                        ("overlapping_window" if not original["nonoverlapping"] else "not_complete_" + original["status"]))),
            "cautious_offset_mw": r["cautious_offset_mw"] if r else None,
            "mae_mw": {"uncorrected": original["methods"]["uncorrected"]["mae_mw"],
                       "learned": original["methods"]["learned"]["mae_mw"],
                       "cautious": r["mae_mw"] if r else None} if r and r["included"] else None,
        })
    comparisons = []
    for candidate, reference in PAIRS:
        deltas = []
        cvalues = []
        rvalues = []
        win = lose = tie = 0
        history = []
        for entry in calendar:
            score = entry["mae_mw"]
            delta = round(score[candidate]-score[reference], 3) if score else None
            if delta is not None:
                deltas.append(delta)
                cvalues.append(score[candidate]);rvalues.append(score[reference])
                if delta < -.0005: win += 1
                elif delta > .0005: lose += 1
                else: tie += 1
            history.append({"forecast_id": entry["forecast_id"],
                            "issued_at_utc": entry["issued_at_utc"],
                            "status": entry["status"], "matched_targets": entry["matched_targets"],
                            "included": entry["included"], "excluded_reason": entry["reason"],
                            "delta_mae_mw": delta,
                            "running_mean_delta_mae_mw": _mean(deltas),
                            "cumulative_wins": win, "cumulative_losses": lose,
                            "cumulative_ties": tie})
        comparisons.append({"candidate": candidate, "reference": reference,
                            "completed_issuances": len(deltas), "wins": win, "losses": lose,
                            "ties": tie, "mean_delta_mae_mw": _mean(deltas),
                            "candidate_mean_mae_mw": _mean(cvalues),
                            "reference_mean_mae_mw": _mean(rvalues), "series": history})
    result = {
        "schema_version": 1, "kind": "cautious_candidate_timeline",
        "status": ("stale_evidence" if max(age28, age36) > MAX_AGE_HOURS or
                   phase36["status"] != "current" else "current"),
        "generated_at_utc": now.isoformat(), "phase28_sha256": phase28_hash,
        "phase36_sha256": phase36_hash,
        "measurement_source_sha256": phase28.get("measurement_source_sha256"),
        "policy": dict(POLICY), "trial_started_at_utc": first,
        "completed_independent_issuances": len(complete),
        "archived_candidate_issuances": len(issued),
        "missing_sidecars_after_start": missing,
        "pending_or_excluded_issuances": len(calendar)-len(complete),
        "historical_original_issuances_excluded": len(originals)-len(after),
        "minimum_issuances_for_exploration": MIN_ISSUANCES,
        "comparisons": comparisons,
        "issuances": calendar,
        "deployment_authorized": False,
        "notes": ["Only real prospectively archived Phase 36 sidecars count; old originals are excluded.",
                  "All method MAEs compare the same completed nonoverlapping 24-hour targets.",
                  "Negative candidate-minus-reference daily MAE differences indicate improvement.",
                  "Missing sidecars after trial start are explicit exclusions and must not be backfilled.",
                  "Thirty completed issues is a reporting milestone, not a deployment decision.",
                  "Phase 36 was selected after examining earlier results; inference is exploratory.",
                  "Reports may reflect retrospectively revised Fingrid measurements.",
                  "This report does not train, issue, download, modify archived evidence or update public demo."],
    }
    validate_report(result)
    return result


def validate_report(report: dict) -> None:
    """Standard-library validation for API of saved report. No forecast imports."""
    if (not isinstance(report, dict) or report.get("schema_version") != 1 or
            report.get("kind") != "cautious_candidate_timeline" or
            report.get("status") not in ("current", "stale_evidence") or
            report.get("deployment_authorized") is not False or
            report.get("policy") != POLICY):
        raise ValueError("Invalid cautious timeline report or unapproved policy")
    _time(report["generated_at_utc"])
    if report.get("trial_started_at_utc") is not None:
        _time(report["trial_started_at_utc"])
    for key in ("phase28_sha256", "phase36_sha256"):
        h = report.get(key)
        if not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("Invalid upstream fingerprint")
    rows = report.get("issuances")
    pairs = report.get("comparisons")
    if not isinstance(rows, list) or not isinstance(pairs, list) or len(pairs) != len(PAIRS):
        raise ValueError("Invalid timeline records")
    if len(rows) > 10000:
        raise ValueError("Timeline too large")
    seen = set()
    for r in rows:
        key = r["source_sha256"]
        if key in seen:
            raise ValueError("Duplicate original forecast in cautious timeline")
        seen.add(key)
        _time(r["issued_at_utc"])
        if r["status"] not in ("complete", "partial", "pending", "incomplete_source_data", "missing_sidecar"):
            raise ValueError("Invalid cautious forecast status")
        if type(r["included"]) is not bool or r["included"] != (r["mae_mw"] is not None):
            raise ValueError("Invalid cautious inclusion marker")
        if r["included"]:
            if r["status"] != "complete" or r["matched_targets"] != 96 or r["reason"] is not None:
                raise ValueError("Completed candidate has inconsistent coverage")
            if set(r["mae_mw"]) != {"cautious", "learned", "uncorrected"}:
                raise ValueError("Missing same-day comparison scores")
            for v in r["mae_mw"].values():
                _num(v, nonnegative=True)
        elif r["mae_mw"] is not None or not r["reason"]:
            raise ValueError("Excluded candidate has score or missing reason")
    complete = sum(r["included"] for r in rows)
    missing = sum(r["status"] == "missing_sidecar" for r in rows)
    if (report.get("completed_independent_issuances") != complete or
            report.get("missing_sidecars_after_start") != missing or
            report.get("pending_or_excluded_issuances") != len(rows)-complete or
            report.get("archived_candidate_issuances") != len(rows)-missing or
            (report.get("trial_started_at_utc") is None) != (not rows)):
        raise ValueError("Inconsistent cautious trial counts")
    for pair, comparison in zip(PAIRS, pairs):
        if (comparison.get("candidate"), comparison.get("reference")) != pair or len(comparison.get("series", [])) != len(rows):
            raise ValueError("Unexpected cautious paired comparison")
        deltas = []; cv = []; rv = []
        wins = losses = ties = 0
        for base, point in zip(rows, comparison["series"]):
            if (point["forecast_id"] != base["forecast_id"] or
                    point["issued_at_utc"] != base["issued_at_utc"] or
                    point["included"] != base["included"]):
                raise ValueError("Cautious timeline dates or coverage disagree")
            if base["included"]:
                delta = round(base["mae_mw"][pair[0]]-base["mae_mw"][pair[1]], 3)
                if not _near(_num(point["delta_mae_mw"]), delta):
                    raise ValueError("Cautious timeline delta tampered")
                deltas.append(delta);cv.append(base["mae_mw"][pair[0]]);rv.append(base["mae_mw"][pair[1]])
                if delta < -.0005: wins += 1
                elif delta > .0005: losses += 1
                else: ties += 1
            elif point["delta_mae_mw"] is not None:
                raise ValueError("Excluded issue has a score")
            if (point["running_mean_delta_mae_mw"] != _mean(deltas) or
                    (point["cumulative_wins"], point["cumulative_losses"], point["cumulative_ties"]) != (wins, losses, ties)):
                raise ValueError("Cumulative cautious comparison changed")
        if ((comparison["completed_issuances"], comparison["wins"], comparison["losses"], comparison["ties"]) !=
                (len(deltas), wins, losses, ties) or
                comparison["mean_delta_mae_mw"] != _mean(deltas) or
                comparison["candidate_mean_mae_mw"] != _mean(cv) or
                comparison["reference_mean_mae_mw"] != _mean(rv)):
            raise ValueError("Cautious summary disagrees with daily comparisons")


def build_report(root: Path, *, at: str | None = None, write=False) -> dict:
    root = Path(root).resolve()
    overview, overview_sha = _file(root, OVERVIEW)
    cautious, cautious_sha = _file(root, CANDIDATE)
    stored = root / MEASUREMENTS
    sha = overview.get("measurement_source_sha256")
    if sha is not None:
        if not stored.is_file() or hashlib.sha256(stored.read_bytes()).hexdigest() != sha:
            raise ValueError("Measured source changed since the completed forecast scores")
    elif stored.is_file():
        raise ValueError("Measured source present but overview missing fingerprint")
    result = assemble(overview, cautious, at=at, phase28_hash=overview_sha, phase36_hash=cautious_sha)
    if write:
        # Atomic replacement of a REPLACEABLE report; not a forecast archive.
        from .refresh import atomic_json
        atomic_json(root / REPORT, result)
    return result


def main():
    from .refresh import ROOT
    parser = argparse.ArgumentParser(description="Phase 38 cautious-candidate paired timeline, read-only")
    parser.add_argument("action", nargs="?", choices=("status", "report"), default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = build_report(args.root, write=args.action == "report")
    print(f"Phase 38 cautious timeline: {report['status']} | "
          f"{report['completed_independent_issuances']} complete / "
          f"{report['archived_candidate_issuances']} sidecars | "
          f"{report['missing_sidecars_after_start']} missing after trial start")
    for pair in report["comparisons"]:
        print(f"  {pair['candidate']} vs {pair['reference']}: "
              f"delta {pair['mean_delta_mae_mw']} MW, "
              f"wins {pair['wins']}, losses {pair['losses']}")
    if args.action == "report":
        print(f"Saved {args.root.resolve() / REPORT}")
    print("Read-only research: no forecast issuance, retraining or archive modifications.")


if __name__ == "__main__":
    main()
