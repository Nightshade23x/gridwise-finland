"""Phase 34 prospective-error forensics regression tests (Windows and Linux)."""
from __future__ import annotations

from datetime import timedelta
import copy
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from gridwise import learned_shadow as learned, level_shift_shadow as old
from gridwise import forecast_errors as errors, shadow_overview
from gridwise.refresh import LIVE_CSV, atomic_csv
from test_phase28_shadow_overview import _demand, _frozen, _params


@pytest.fixture(scope="module")
def source_old():
    return _demand("2026-01-01", "2026-02-01")


@pytest.fixture(scope="module")
def source_learned():
    return _demand("2026-11-06", "2026-12-07")


def make(root, source_old, source_learned, *, learned_partial=False, overlap=False):
    model = _frozen()
    model_path = root / learned.MODEL
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(old._canonical(model))
    model_sha = hashlib.sha256(old._canonical(model)).hexdigest()
    a = old.build_snapshot(source_old, "2026-01-26T12:00Z", _params(), "a" * 64)
    old.archive_snapshot(root, a)
    b = learned.build_snapshot(source_learned, "2026-12-02T13:34:11Z", model, model_sha)
    learned.archive_snapshot(root, b)
    old_extra = None
    if overlap:
        old_extra = old.build_snapshot(source_old, "2026-01-26T13:00Z", _params(), "a" * 64)
        old.archive_snapshot(root, old_extra)
    truth = []
    for snap in [a, b]:
        truth.append(pd.DataFrame({
            "timestamp_utc": pd.to_datetime([p["timestamp_utc"] for p in snap["points"]], utc=True),
            "demand_mw": [p["uncorrected_mw"] + 100 for p in snap["points"]],
        }))
    frame = pd.concat(truth, ignore_index=True)
    if old_extra is not None:
        last = frame.loc[frame.timestamp_utc < pd.Timestamp("2026-02-01", tz="UTC"), "timestamp_utc"].max()
        more = pd.DataFrame({
            "timestamp_utc": pd.to_datetime([p["timestamp_utc"] for p in old_extra["points"]], utc=True),
            "demand_mw": [p["uncorrected_mw"] + 100 for p in old_extra["points"]],
        })
        frame = pd.concat([frame, more.loc[more.timestamp_utc > last]], ignore_index=True)
    if learned_partial:
        first = pd.Timestamp(b["points"][0]["timestamp_utc"])
        frame = frame.loc[(frame.timestamp_utc < pd.Timestamp("2026-02-01", tz="UTC")) |
                          (frame.timestamp_utc < first + timedelta(hours=2))]
    csv = root / LIVE_CSV
    csv.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(csv, frame)
    shadow_overview.build_report(root, as_of="2026-12-06T00:00Z")
    return {"old": a, "learned": b, "model_path": model_path, "csv_path": csv}


def test_reports_recompute_all_methods_and_no_archives_modified(tmp_path, source_old, source_learned):
    docs = make(tmp_path, source_old, source_learned)
    sources = {p: p.read_bytes() for a in (old.ARCHIVE, learned.ARCHIVE)
               for p in (tmp_path / a).glob("*.json")}
    result = errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)
    assert result["status"] == "current"
    assert result["target_method_rows"] == (2 + 3) * 96
    assert [c["complete_independent_issuances"] for c in result["cohorts"]] == [1, 1]
    assert result["cohorts"][0]["methods"]["uncorrected"]["mean_daily_mae_mw"] == 100
    assert result["cohorts"][1]["methods"]["uncorrected"]["mean_daily_bias_mw"] == -100
    assert len(result["cohorts"][1]["comparisons"]) == 3
    assert all(p.read_bytes() == original for p, original in sources.items())
    assert docs["model_path"].is_file()
    assert (tmp_path / errors.REPORT).is_file()
    rows = pd.read_csv(tmp_path / errors.ROWS)
    assert len(rows) == 480
    assert set(rows.method) == {"corrected", "uncorrected", "six_hour", "learned"}
    assert set(rows.local_time_band) == set(errors.BANDS)
    assert rows.signed_error_mw.notna().all()
    assert rows.timestamp_finland.str.contains(r"\+02:00|\+03:00", regex=True).all()


def test_status_does_not_create_any_report_files(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z")
    assert not (tmp_path / errors.REPORT).exists()
    assert not (tmp_path / errors.ROWS).exists()


def test_empty_overview_reports_no_results(tmp_path):
    shadow_overview.build_report(tmp_path, as_of="2026-12-06T01:00Z")
    result = errors.build_diagnostic(tmp_path, as_of="2026-12-06T02:00Z", write=True)
    assert result["target_method_rows"] == 0
    assert all(c["complete_independent_issuances"] == 0 for c in result["cohorts"])
    assert pd.read_csv(tmp_path / errors.ROWS).empty
    assert all(m["mean_daily_mae_mw"] is None for c in result["cohorts"] for m in c["methods"].values())


def test_partial_excluded_from_all_target_diagnostics(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned, learned_partial=True)
    result = errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z")
    assert result["cohorts"][1]["complete_independent_issuances"] == 0
    assert result["cohorts"][1]["excluded_or_incomplete_issuances"] == 1
    assert result["target_method_rows"] == 192
    assert result["cohorts"][1]["comparisons"][0]["mean_daily_delta_mae_mw"] is None


def test_overlap_excluded_from_diagnostics(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned, overlap=True)
    result = errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z")
    assert result["cohorts"][0]["archived_issuances"] == 2
    assert result["cohorts"][0]["complete_independent_issuances"] == 1
    assert result["cohorts"][0]["excluded_or_incomplete_issuances"] == 1
    assert result["target_method_rows"] == 480


def test_stale_saved_overview_is_explicit(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    result = errors.build_diagnostic(tmp_path, as_of="2026-12-10T00:00Z")
    assert result["status"] == "stale_overview"


def test_source_measurement_change_fails_before_writes(tmp_path, source_old, source_learned):
    docs = make(tmp_path, source_old, source_learned)
    with docs["csv_path"].open("a", encoding="utf-8") as f:
        f.write("2026-12-06T00:00:00+00:00,12345\n")
    with pytest.raises(ValueError, match="stale demand measurements"):
        errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)
    assert not (tmp_path / errors.REPORT).exists()
    assert not (tmp_path / errors.ROWS).exists()


def test_new_archive_after_overview_fails_before_writes(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    extra = old.build_snapshot(source_old, "2026-01-27T14:00Z", _params(), "a" * 64)
    old.archive_snapshot(tmp_path, extra)
    with pytest.raises(ValueError, match="stale level_shift archive inventory"):
        errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)
    assert not (tmp_path / errors.REPORT).exists()


def test_tampered_archived_forecast_rejected(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    archive_path = next((tmp_path / old.ARCHIVE).glob("*.json"))
    payload = json.loads(archive_path.read_text())
    payload["points"][0]["uncorrected_mw"] += 100
    archive_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="changed"):
        errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)


def test_frozen_model_mismatch_rejected(tmp_path, source_old, source_learned):
    docs = make(tmp_path, source_old, source_learned)
    frozen = json.loads(docs["model_path"].read_text())
    frozen["weights"][0] += 0.001
    docs["model_path"].write_bytes(old._canonical(frozen))
    with pytest.raises(ValueError, match="frozen model"):
        errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)


def test_reconciles_source_scores_independently(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    report_path = tmp_path / shadow_overview.REPORT
    report = json.loads(report_path.read_text())
    report["cohorts"][1]["issuances"][0]["methods"]["learned"]["bias_mw"] += 1
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="bias_mw mismatch"):
        errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)


def test_reconciles_horizon_scores_independently(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    report_path = tmp_path / shadow_overview.REPORT
    report = json.loads(report_path.read_text())
    report["cohorts"][1]["issuances"][0]["by_horizon"][0]["methods"]["learned"]["rmse_mw"] += 2
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="rmse_mw mismatch"):
        errors.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)


def test_timezone_buckets_around_dst_switch():
    first = pd.Timestamp("2026-03-29T00:15:00Z").tz_convert(errors.FINLAND)
    second = pd.Timestamp("2026-03-29T01:15:00Z").tz_convert(errors.FINLAND)
    assert first.hour == 2 and first.utcoffset() == timedelta(hours=2)
    assert second.hour == 4 and second.utcoffset() == timedelta(hours=3)
    assert errors._band(first.hour) == "00–06"
    assert errors._band(second.hour) == "00–06"


def test_scheduler_invokes_worker_and_checks_exit_status():
    script = (Path(__file__).parents[1] / "scripts/run-shadow-ops.ps1").read_text()
    assert "-m gridwise.forecast_errors report" in script
    assert "$errorsExit = $LASTEXITCODE" in script
    assert "if ($errorsExit -ne 0)" in script
    assert "exit $errorsExit" in script


def test_cli_default_status_read_only(tmp_path, source_old, source_learned, monkeypatch, capsys):
    make(tmp_path, source_old, source_learned)
    monkeypatch.setattr(sys, "argv", ["forecast_errors", "status", "--root", str(tmp_path)])
    # test time is later than synthetic overview, so result may be stale but still useful.
    errors.main()
    assert "Phase 34" in capsys.readouterr().out
    assert not (tmp_path / errors.REPORT).exists()
