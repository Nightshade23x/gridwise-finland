"""Phase 35 prospective correction-failure explanations; cross-platform."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from gridwise import correction_failure as failure
from gridwise import shadow_overview, learned_shadow, level_shift_shadow
from test_phase34_forecast_errors import make, source_old, source_learned
from gridwise.refresh import LIVE_CSV


def test_exact_hindsight_oracle_and_cap():
    lead = np.arange(1, 97) / 4.0
    b = np.full(96, 10000.0)
    observed = b + 400 * np.exp(-lead / 24)
    result, loss = failure._hindsight_oracle(b, observed, lead, 24, 1500)
    assert result == pytest.approx(400, abs=1e-8)
    assert loss == pytest.approx(0, abs=1e-8)
    result, loss = failure._hindsight_oracle(b, observed, lead, 24, 100)
    assert result == pytest.approx(100)
    assert loss > 0


def test_oracle_handles_zero_floor_and_reversed_demand():
    lead = np.arange(1, 97) / 4.0
    base = np.full(96, 30.0)
    actual = np.zeros(96)
    result, loss = failure._hindsight_oracle(base, actual, lead, 24, 1500)
    assert result < 0 and loss == pytest.approx(0)
    with pytest.raises(ValueError, match="Invalid complete issue"):
        failure._hindsight_oracle(base[:10], actual[:10], lead[:10], 24, 1500)


def test_shape_identity_level_versus_shape():
    err = np.linspace(-100, 100, 96) + 60
    stat = failure._shape_metrics(err)
    assert stat["rmse_mw"]**2 == pytest.approx(stat["bias_mw"]**2 + stat["shape_rmse_mw"]**2, abs=0.3)
    assert stat["level_rms_fraction"] >= 0
    zero = failure._shape_metrics(np.zeros(96))
    assert zero["level_rms_fraction"] == 0


def test_only_snapshot_issue_time_anchor_used():
    doc = {"anchor_metadata": {"median_6h_mw": 650, "recent_four_median_mw": -100,
                                "early_to_recent_change_mw": -700},
           "learned_offset_mw": 140, "decay_hours": 24}
    offset, decay, flags = failure._offset(doc, "learned", "learned")
    assert offset == 140 and decay == 24
    assert flags["anchor_recent_sign_reversal"] is True
    assert flags["anchor_recent_magnitude_contracting"] is True
    offset, _, flags = failure._offset(doc, "six_hour", "learned")
    assert offset == 650
    assert flags["anchor_trend_available"] is True
    old = {"offset_mw": 500, "parameters": {"alpha": .5, "decay_hours": 24}}
    offset, _, flags = failure._offset(old, "corrected", "level_shift")
    assert offset == 250 and flags["anchor_trend_available"] is False
    assert flags["anchor_recent_sign_reversal"] is None


def test_report_both_cohorts_and_matched_real_snapshots(tmp_path, source_old, source_learned):
    docs = make(tmp_path, source_old, source_learned)
    source_bytes = {p: p.read_bytes() for path in (level_shift_shadow.ARCHIVE, learned_shadow.ARCHIVE)
                    for p in (tmp_path / path).glob("*.json")}
    report = failure.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)
    assert report["status"] == "current"
    assert report["completed_comparison_days"] == 3
    assert [c["completed_independent_issuances"] for c in report["cohorts"]] == [1, 1]
    day = pd.read_csv(tmp_path / failure.DAILY)
    assert list(day.candidate) == ["corrected", "six_hour", "learned"]
    assert day.delta_mae_mw.notna().all()
    assert (day.hindsight_potential_improvement_mw >= -0.003).all()
    assert day.anchor_trend_available.to_list() == [False, True, True]
    assert all(p.read_bytes() == value for p, value in source_bytes.items())
    assert docs["model_path"].is_file()
    assert report["deployment_authorized"] is False


def test_status_is_read_only(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    failure.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z")
    assert not (tmp_path / failure.REPORT).exists()
    assert not (tmp_path / failure.DAILY).exists()


def test_partial_excluded(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned, learned_partial=True)
    report = failure.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z")
    assert report["completed_comparison_days"] == 1
    assert report["cohorts"][1]["comparisons"][0]["issuances"] == 0


def test_overlap_excluded(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned, overlap=True)
    report = failure.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z")
    assert report["cohorts"][0]["completed_independent_issuances"] == 1
    assert report["cohorts"][0]["excluded_or_incomplete_issuances"] == 1


def test_no_archives_yields_empty_report(tmp_path):
    shadow_overview.build_report(tmp_path, as_of="2026-12-06T00:00Z")
    report = failure.build_diagnostic(tmp_path, as_of="2026-12-06T02:00Z", write=True)
    assert report["completed_comparison_days"] == 0
    assert all(m["mean_daily_delta_mae_mw"] is None
               for c in report["cohorts"] for m in c["comparisons"])
    assert pd.read_csv(tmp_path / failure.DAILY).empty


def test_stale_report_declared(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    assert failure.build_diagnostic(tmp_path, as_of="2026-12-11T00:00Z")["status"] == "stale_overview"


def test_changed_measurements_fails_without_writes(tmp_path, source_old, source_learned):
    docs = make(tmp_path, source_old, source_learned)
    with docs["csv_path"].open("a", encoding="utf-8") as file:
        file.write("2026-12-06T00:00:00+00:00,12345\n")
    with pytest.raises(ValueError, match="stale demand measurements"):
        failure.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)
    assert not (tmp_path / failure.REPORT).exists()


def test_changed_snapshot_fails_without_writes(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    path = next((tmp_path / learned_shadow.ARCHIVE).glob("*.json"))
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["points"][0]["uncorrected_mw"] += 40
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Shadow curves conflict|changed"):
        failure.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)
    assert not (tmp_path / failure.REPORT).exists()


def test_missing_frozen_model_matching_refused(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    (tmp_path / learned_shadow.MODEL).unlink()
    with pytest.raises(FileNotFoundError):
        failure.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)
    assert not (tmp_path / failure.REPORT).exists()


def test_missing_phase28_archive_inventory_refused(tmp_path, source_old, source_learned):
    make(tmp_path, source_old, source_learned)
    snap = next((tmp_path / level_shift_shadow.ARCHIVE).glob("*.json"))
    snap.unlink()
    with pytest.raises(ValueError, match="stale level_shift archive inventory"):
        failure.build_diagnostic(tmp_path, as_of="2026-12-06T01:00Z", write=True)
    assert not (tmp_path / failure.REPORT).exists()


def test_cli_status_prints_without_output_files(tmp_path, source_old, source_learned, monkeypatch, capsys):
    make(tmp_path, source_old, source_learned)
    monkeypatch.setattr(sys, "argv", ["correction_failure", "status", "--root", str(tmp_path)])
    failure.main()
    assert "Phase 35 correction failures" in capsys.readouterr().out
    assert not (tmp_path / failure.REPORT).exists()


def test_scheduler_includes_phase35_after_phase34():
    script = (Path(__file__).resolve().parents[1] / "scripts/run-shadow-ops.ps1").read_text(encoding="utf-8")
    assert "gridwise.forecast_errors report" in script
    assert "gridwise.correction_failure report" in script
    assert script.index("gridwise.forecast_errors report") < script.index("gridwise.correction_failure report")
    assert "if ($failureExit -ne 0)" in script
