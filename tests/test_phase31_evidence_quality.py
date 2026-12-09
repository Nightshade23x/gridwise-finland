"""Phase 31 independent-issuance evidence and scheduling regression tests."""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

import pytest

from gridwise.evidence_quality import (
    BLOCK_ISSUANCES, DAILY, MIN_ISSUANCES_FOR_INTERVAL, REPORT,
    _check_independence, analyze_overview, block_bootstrap_interval,
    build_report, load_overview, main,
)
from gridwise.shadow_overview import COHORT_LABELS, COHORT_METHODS, REPORT as OVERVIEW, validate_report
from gridwise.refresh import LIVE_CSV


def _time(date: datetime) -> str:
    return date.isoformat()


def _score(v: float, count: int) -> dict:
    return {"paired_rows": count, "mae_mw": v if count else None,
            "rmse_mw": v if count else None, "bias_mw": 0. if count else None}


def _issuance(cohort: str, i: int, *, day: datetime, complete=True, overlap=False,
              mae: dict | None = None):
    issue = day + timedelta(hours=12)
    start = issue + timedelta(minutes=15)
    end = start + timedelta(hours=23, minutes=45)
    total = 96 if complete else 12
    methods = COHORT_METHODS[cohort]
    mae = mae or {x: 400. + i for x in methods}
    digest = hashlib.sha256(f"{cohort}-{i}".encode()).hexdigest()
    buckets = []
    for j in range(4):
        count = 24 if complete else (12 if j == 0 else 0)
        buckets.append({"range": ("0–6 h", "6–12 h", "12–18 h", "18–24 h")[j],
                        "total_targets": 24, "eligible_targets": count, "matched_targets": count,
                        "methods": {name: _score(mae[name], count) for name in methods}})
    return {
        "forecast_id": digest[:20], "snapshot_sha256": digest,
        "issued_at_utc": _time(issue), "target_start_utc": _time(start),
        "target_end_utc": _time(end), "status": "complete" if complete else "partial",
        "eligible_targets": total, "matched_targets": total,
        "missing_eligible_targets": 0, "nonoverlapping": not overlap,
        "methods": {name: _score(mae[name], total) for name in methods},
        "by_horizon": buckets,
    }


def _report(n: int = 2, *, learned_partial: bool = False, overlap=False) -> dict:
    first = datetime(2026, 8, 1, tzinfo=timezone.utc)
    cohorts = []
    for name, methods in COHORT_METHODS.items():
        day = first if name == "learned" else first - timedelta(days=120)
        records = []
        for i in range(n):
            good = not (learned_partial and name == "learned" and i == n - 1)
            over = overlap and name == "learned" and i == n - 1
            day_i = day + timedelta(days=i if not over else i - .75)
            if name == "learned":
                values = {"uncorrected": 400. + i, "six_hour": 380. + i,
                          "learned": 350. + i}
            else:
                values = {"uncorrected": 250. + i, "corrected": 270. + i}
            records.append(_issuance(name, i, day=day_i, complete=good, overlap=over, mae=values))
        independent = [r for r in records if r["status"] == "complete" and r["nonoverlapping"]]
        cohorts.append({
            "id": name, "label": COHORT_LABELS[name], "methods": list(methods),
            "issuance_count": len(records),
            "complete_count": sum(r["status"] == "complete" for r in records),
            "independent_complete_count": len(independent),
            "overlap_excluded_count": sum(not r["nonoverlapping"] for r in records),
            "aggregate_mae_mw": {m: round(sum(r["methods"][m]["mae_mw"] for r in independent) / len(independent), 3)
                                  if independent else None for m in methods},
            "issuances": list(reversed(records)),
        })
    return {"schema_version": 1, "kind": "prospective_shadow_overview", "status": "ok",
            "generated_at_utc": "2026-12-10T00:00:00+00:00",
            "measurement_source_mtime_ns": None, "measurement_source_sha256": None,
            "cohorts": cohorts, "notes": []}


def test_small_samples_have_no_intervals_or_deployment_claim():
    raw = _report(2)
    validate_report(raw)
    result, audit = analyze_overview(raw, generated_at="2026-12-10T00:05:00Z")
    assert result["deployment_authorized"] is False
    assert result["status"] == "current"
    learned = result["cohorts"][1]
    assert learned["completed_independent_issuances"] == 2
    assert learned["more_completed_issuances_for_interval"] == 28
    assert len(learned["comparisons"]) == 3
    comp = learned["comparisons"][1]
    assert comp["candidate"] == "learned" and comp["reference"] == "uncorrected"
    assert comp["mean_delta_mae_mw"] == -50.0
    assert comp["wins"] == 2 and comp["losses"] == 0 and comp["ties"] == 0
    assert comp["exploratory_block_bootstrap_95_interval_mw"] is None
    assert comp["assessment"] == "insufficient_evidence"
    assert comp["mae_reduction_percent"] > 0
    assert len(audit) == 8  # Phase 22: 2; learned: 6 pairwise rows
    assert all(r["included_in_statistics"] for r in audit)


def test_excludes_partial_forecasts_before_outcome_aggregation():
    result, audit = analyze_overview(_report(3, learned_partial=True),
                                     generated_at="2026-12-10T01:00Z")
    learned = result["cohorts"][1]
    assert learned["completed_independent_issuances"] == 2
    assert learned["incomplete_or_pending_issuances"] == 1
    assert all(c["issuances"] == 2 for c in learned["comparisons"])
    pending = [a for a in audit if a["cohort"] == "learned" and not a["included_in_statistics"]]
    assert len(pending) == 3
    assert all(a["excluded_reason"] == "not_complete_partial" and a["delta_mae_mw"] is None for a in pending)


def test_excludes_complete_overlaps_regardless_of_how_well_they_scored():
    report = _report(3, overlap=True)
    result, audit = analyze_overview(report, generated_at="2026-12-10T01:00Z")
    cohort = result["cohorts"][1]
    assert cohort["completed_independent_issuances"] == 2
    assert cohort["overlaps_excluded"] == 1
    excluded = [x for x in audit if x["cohort"] == "learned" and not x["included_in_statistics"]]
    assert len(excluded) == 3
    assert all(x["excluded_reason"] == "overlapping_window" for x in excluded)


def test_rejects_tampered_nonoverlap_flag_even_with_adjusted_summary():
    report = _report(3, overlap=True)
    report["cohorts"][1]["issuances"][0]["nonoverlapping"] = True
    report["cohorts"][1]["independent_complete_count"] = 3
    for name in report["cohorts"][1]["methods"]:
        report["cohorts"][1]["aggregate_mae_mw"][name] = round(
            sum(r["methods"][name]["mae_mw"] for r in report["cohorts"][1]["issuances"]) / 3, 3)
    with pytest.raises(ValueError, match="nonoverlap"):
        analyze_overview(report, generated_at="2026-12-10T01:00Z")


def test_bootstrap_is_deterministic_ordered_and_requires_thirty_issues():
    nums = [(-7 if i % 3 else 3) for i in range(30)]
    assert block_bootstrap_interval(nums[:29], label="one") is None
    a = block_bootstrap_interval(nums, label="one")
    assert a == block_bootstrap_interval(nums, label="one")
    assert len(a) == 2 and a[0] <= a[1]
    assert block_bootstrap_interval([-10.0] * 30, label="fixed") == [-10.0, -10.0]
    with pytest.raises(ValueError, match="finite"):
        block_bootstrap_interval([float("nan")] * 30, label="fixed")


def test_bootstrap_reports_exploratory_not_deployment_even_with_strong_improvement():
    report = _report(35)
    output, audit = analyze_overview(report, generated_at="2026-12-10T01:00Z")
    assert output["deployment_authorized"] is False
    assert len(audit) == 35 * 4
    comparison = output["cohorts"][1]["comparisons"][1]
    assert comparison["exploratory_block_bootstrap_95_interval_mw"] == [-50.0, -50.0]
    assert comparison["assessment"] == "exploratory_favorable"
    assert comparison["last_7_mean_delta_mae_mw"] == -50.
    assert all(h["mean_delta_mae_mw"] == -50. for h in comparison["horizons"])


def test_harmful_candidate_reports_losses_and_extreme_day():
    result, _ = analyze_overview(_report(3), generated_at="2026-12-10T01:00Z")
    corrected = result["cohorts"][0]["comparisons"][0]
    assert corrected["wins"] == 0 and corrected["losses"] == 3
    assert corrected["mean_delta_mae_mw"] == 20.
    assert corrected["worst_extra_mae_mw"] == 20.
    assert corrected["mae_reduction_percent"] < 0


def test_cohorts_not_pooled_or_ranked():
    output, _ = analyze_overview(_report(4), generated_at="2026-12-10T01:00Z")
    assert len(output["cohorts"]) == 2
    assert all("best_overall" not in c for c in output["cohorts"])
    assert {c["id"] for c in output["cohorts"]} == {"learned", "level_shift"}
    assert [len(c["comparisons"]) for c in output["cohorts"]] == [1, 3]


def test_nonfinite_or_malformed_source_fails_closed():
    bad = _report()
    bad["cohorts"][1]["issuances"][0]["methods"]["learned"]["mae_mw"] = float("nan")
    with pytest.raises(ValueError):
        analyze_overview(bad, generated_at="2026-12-10T01:00Z")
    with pytest.raises(ValueError, match="future"):
        analyze_overview(_report(), generated_at="2026-12-09T23:59Z")


def test_empty_cohorts_have_safe_null_results():
    data = _report(0)
    data["status"] = "no_issuances"
    result, audit = analyze_overview(data, generated_at="2026-12-10T01:00Z")
    assert audit == []
    assert all(c["completed_independent_issuances"] == 0 for c in result["cohorts"])
    assert all(x["mean_delta_mae_mw"] is None for c in result["cohorts"] for x in c["comparisons"])


def test_status_is_read_only_report_only_writes_two_diagnostics(tmp_path):
    saved = tmp_path / OVERVIEW
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(_report()), encoding="utf-8")
    before = saved.read_bytes()
    status = build_report(tmp_path, as_of="2026-12-10T01:00Z")
    assert status["status"] == "current"
    assert not (tmp_path / REPORT).exists()
    assert not (tmp_path / DAILY).exists()
    report = build_report(tmp_path, as_of="2026-12-10T01:00Z", write=True)
    assert report["phase28_overview_sha256"] == hashlib.sha256(before).hexdigest()
    assert (tmp_path / REPORT).is_file() and (tmp_path / DAILY).is_file()
    assert (tmp_path / REPORT).is_relative_to(tmp_path)
    assert saved.read_bytes() == before
    assert len([p for p in tmp_path.rglob("*") if p.is_file()]) == 3
    assert (tmp_path / DAILY).read_text().splitlines()[0].startswith("cohort,forecast_id")


def test_missing_or_changed_measurement_file_fails_closed(tmp_path):
    report = _report()
    report["measurement_source_sha256"] = hashlib.sha256(b"a").hexdigest()
    (tmp_path / OVERVIEW).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / OVERVIEW).write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_overview(tmp_path, as_of="2026-12-10T01:00Z")
    file = tmp_path / LIVE_CSV
    file.write_bytes(b"b")
    with pytest.raises(ValueError, match="stale"):
        load_overview(tmp_path, as_of="2026-12-10T01:00Z")
    file.write_bytes(b"a")
    assert load_overview(tmp_path, as_of="2026-12-10T01:00Z")[2] == 1.


def test_old_overview_is_explicitly_stale_not_evidence_ready(tmp_path):
    path = tmp_path / OVERVIEW
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_report()))
    output = build_report(tmp_path, as_of="2026-12-12T00:00:00Z")
    assert output["status"] == "stale_overview"
    assert not (tmp_path / REPORT).exists()


def test_cli_status_read_only_and_cli_report_persists(tmp_path, monkeypatch, capsys):
    file = tmp_path / OVERVIEW
    file.parent.mkdir(parents=True, exist_ok=True)
    doc = _report()
    doc["generated_at_utc"] = "2026-01-01T00:00:00+00:00"
    file.write_text(json.dumps(doc))
    monkeypatch.setattr(sys, "argv", ["evidence_quality", "status", "--root", str(tmp_path)])
    main()
    assert "insufficient_evidence" in capsys.readouterr().out
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [OVERVIEW.as_posix()]
    monkeypatch.setattr(sys, "argv", ["evidence_quality", "report", "--root", str(tmp_path)])
    main()
    assert "Saved:" in capsys.readouterr().out
    assert (tmp_path / REPORT).exists() and (tmp_path / DAILY).exists()


def test_scheduler_invokes_evidence_report_only_after_ops_and_health():
    script = Path(__file__).resolve().parents[1] / "scripts/run-shadow-ops.ps1"
    text = script.read_text(encoding="utf-8")
    assert "gridwise.shadow_retry run --attempts 3 --delay-minutes 10" in text
    assert "gridwise.shadow_health report" in text
    assert "gridwise.evidence_quality report" in text
    assert text.index("gridwise.shadow_retry run --attempts 3 --delay-minutes 10") < text.index("gridwise.shadow_health report")
    assert text.index("gridwise.shadow_health report") < text.index("gridwise.evidence_quality report")
    assert "exit $evidenceExit" in text
