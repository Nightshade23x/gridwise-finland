"""Phase 28: read-only, cohort-safe prospective dashboard regression tests."""
from __future__ import annotations

import copy
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from gridwise.api import create_app
from gridwise import learned_shadow as learned
from gridwise import level_shift_shadow as old
from gridwise.refresh import LIVE_CSV, atomic_csv
from gridwise.residual_regression import ISSUE_FEATURES
from gridwise.shadow_overview import REPORT, build_report, validate_report


def _demand(start: str, end: str) -> pd.DataFrame:
    stamps = pd.date_range(start, end, freq="15min", inclusive="left", tz="UTC")
    n = np.arange(len(stamps))
    return pd.DataFrame({"timestamp_utc": stamps,
                         "demand_mw": 10500 + 500 * np.sin(n * 2 * np.pi / 96) + n * .01})


def _params():
    return {"baseline": "blend_50_50", "alpha": 1., "decay_hours": 24.,
            "offset_cap_mw": 1500., "anchor_hours": 6,
            "measurement_buffer_minutes": 60}


def _frozen():
    return {"schema_version": 1, "kind": "frozen_learned_residual_model", "status": "frozen",
            "historical_cutoff_issue_utc": learned.FREEZE_AS_OF.isoformat(),
            "earliest_training_issue_utc": "2026-06-03T13:30:00+00:00",
            "latest_completed_training_issue_utc": "2026-09-29T13:30:00+00:00",
            "training_days": 119, "weights": [0., .3, .2, .1, 0, 0, 0, 0, 0],
            "features": list(ISSUE_FEATURES), "ridge_penalty": 12.,
            "reference": "blend_50_50", "decay_hours": 24., "offset_cap_mw": 1500.,
            "observation_cutoff_minutes": 75,
            "source_hashes": {"trend_shift_daily_csv": "a" * 64,
                              "phase25_daily_csv": "b" * 64,
                              "phase25_report_json": "c" * 64}}


@pytest.fixture(scope="module")
def source_old():
    return _demand("2026-01-01", "2026-02-01")


@pytest.fixture(scope="module")
def source_learned():
    return _demand("2026-11-06", "2026-12-07")


def _snapshots(tmp_path: Path, source_old, source_learned, *, extra_old=False):
    a = old.build_snapshot(source_old, "2026-01-26T12:00Z", _params(), "a" * 64)
    files = [old.archive_snapshot(tmp_path, a)]
    second = None
    if extra_old:
        second = old.build_snapshot(source_old, "2026-01-26T13:00Z", _params(), "a" * 64)
        files.append(old.archive_snapshot(tmp_path, second))
    b = learned.build_snapshot(source_learned, "2026-12-02T13:34:11Z", _frozen(), "d" * 64)
    files.append(learned.archive_snapshot(tmp_path, b))
    return a, b, second, files


def _measure(a, b):
    frames = []
    for doc in (a, b):
        frames.append(pd.DataFrame({
            "timestamp_utc": pd.to_datetime([p["timestamp_utc"] for p in doc["points"]], utc=True),
            "demand_mw": [p["uncorrected_mw"] + 100 for p in doc["points"]],
        }))
    return pd.concat(frames, ignore_index=True).sort_values("timestamp_utc")


def test_no_archives_or_measurements_is_clear_no_results(tmp_path):
    result = build_report(tmp_path, as_of="2026-12-05T00:00Z")
    assert result["status"] == "no_issuances"
    assert len(result["cohorts"]) == 2
    for cohort in result["cohorts"]:
        assert cohort["issuance_count"] == 0
        assert cohort["independent_complete_count"] == 0
        assert all(x is None for x in cohort["aggregate_mae_mw"].values())
    assert TestClient(create_app(tmp_path)).get("/api/shadow-overview").json()["status"] == "no_issuances"


def test_archives_need_measured_store(tmp_path, source_old, source_learned):
    _snapshots(tmp_path, source_old, source_learned)
    with pytest.raises(FileNotFoundError, match="refresh"):
        build_report(tmp_path, as_of="2026-12-05T00:00Z")
    assert not (tmp_path / REPORT).exists()


def test_complete_separate_cohorts_and_overlap_exclusion(tmp_path, source_old, source_learned):
    a, b, second, files = _snapshots(tmp_path, source_old, source_learned, extra_old=True)
    measured = _measure(a, b)
    last_a = pd.Timestamp(a["points"][-1]["timestamp_utc"])
    extra = pd.DataFrame({
        "timestamp_utc": pd.to_datetime([p["timestamp_utc"] for p in second["points"]], utc=True),
        "demand_mw": [p["uncorrected_mw"] + 100 for p in second["points"]],
    })
    measured = pd.concat([measured, extra.loc[extra.timestamp_utc > last_a]], ignore_index=True)
    csv = tmp_path / LIVE_CSV
    csv.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(csv, measured)
    originals = [p.read_bytes() for p in files]
    result = build_report(tmp_path, as_of="2026-12-06T00:00Z")
    validate_report(result)
    assert result["status"] == "ok"
    level, ridge = result["cohorts"]
    assert level["issuance_count"] == 2
    assert level["complete_count"] == 2
    assert level["independent_complete_count"] == 1
    assert level["overlap_excluded_count"] == 1
    assert level["aggregate_mae_mw"]["uncorrected"] == 100
    assert ridge["issuance_count"] == 1
    assert ridge["independent_complete_count"] == 1
    assert ridge["aggregate_mae_mw"]["uncorrected"] == 100
    assert set(ridge["aggregate_mae_mw"]) == {"uncorrected", "six_hour", "learned"}
    assert all(r["methods"][m]["paired_rows"] == 96 for r in ridge["issuances"] for m in ridge["methods"])
    assert [p.read_bytes() for p in files] == originals
    assert len(list((tmp_path / old.ARCHIVE).glob("*.json"))) == 2
    assert len(list((tmp_path / learned.ARCHIVE).glob("*.json"))) == 1
    client = TestClient(create_app(tmp_path))
    endpoint = client.get("/api/shadow-overview")
    assert endpoint.status_code == 200 and not endpoint.json()["stale_measurements"]
    assert len(endpoint.json()["cohorts"]) == 2
    assert "overview-cohorts" in client.get("/").text
    assert "updateShadowOverview" in client.get("/static/app.js").text


def test_pending_partial_and_source_incomplete_not_in_aggregates(tmp_path, source_old, source_learned):
    a, b, _, _ = _snapshots(tmp_path, source_old, source_learned)
    csv = tmp_path / LIVE_CSV
    csv.parent.mkdir(parents=True, exist_ok=True)
    # Full old measurements but learned forecast is in progress with only 9 readings.
    recent = _measure(a, b)
    earliest_learned = pd.Timestamp(b["points"][0]["timestamp_utc"])
    recent = recent.loc[(recent.timestamp_utc < pd.Timestamp("2026-02-01T00:00Z")) |
                        (recent.timestamp_utc < earliest_learned + timedelta(hours=2, minutes=15))]
    atomic_csv(csv, recent)
    report = build_report(tmp_path, as_of=earliest_learned + timedelta(hours=4))
    assert report["cohorts"][0]["independent_complete_count"] == 1
    ridge = report["cohorts"][1]
    assert ridge["issuances"][0]["status"] == "partial"
    assert ridge["issuances"][0]["matched_targets"] == 9
    assert ridge["independent_complete_count"] == 0
    assert ridge["aggregate_mae_mw"]["learned"] is None
    # Later all targets are eligible but source was not refreshed: incomplete rather than complete.
    later = build_report(tmp_path, as_of="2026-12-06T00:00Z")
    assert later["cohorts"][1]["issuances"][0]["status"] == "incomplete_source_data"
    assert later["cohorts"][1]["independent_complete_count"] == 0


def test_pending_before_any_target_is_eligible(tmp_path, source_learned):
    b = learned.build_snapshot(source_learned, "2026-12-02T13:34:11Z", _frozen(), "d" * 64)
    learned.archive_snapshot(tmp_path, b)
    csv = tmp_path / LIVE_CSV
    csv.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(csv, pd.DataFrame(columns=["timestamp_utc", "demand_mw"]))
    result = build_report(tmp_path, as_of="2026-12-02T13:46Z")
    record = result["cohorts"][1]["issuances"][0]
    assert record["status"] == "pending" and record["matched_targets"] == 0
    assert record["by_horizon"][0]["methods"]["learned"]["mae_mw"] is None


def test_tampering_with_archives_fails_before_overview_written(tmp_path, source_learned):
    b = learned.build_snapshot(source_learned, "2026-12-02T13:34:11Z", _frozen(), "d" * 64)
    path = learned.archive_snapshot(tmp_path, b)
    changed = copy.deepcopy(b)
    changed["points"][0]["learned_mw"] += 200
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError):
        build_report(tmp_path, as_of="2026-12-06T00:00Z")
    assert not (tmp_path / REPORT).exists()


def test_saved_report_rejects_nonfinite_and_fake_inclusion(tmp_path, source_old, source_learned):
    a, b, _, _ = _snapshots(tmp_path, source_old, source_learned)
    csv = tmp_path / LIVE_CSV
    csv.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(csv, _measure(a, b))
    good = build_report(tmp_path, as_of="2026-12-06T00:00Z")
    broken = copy.deepcopy(good)
    broken["cohorts"][1]["issuances"][0]["methods"]["learned"]["mae_mw"] = float("nan")
    with pytest.raises(ValueError):
        validate_report(broken)
    broken = copy.deepcopy(good)
    broken["cohorts"][1]["independent_complete_count"] = 0
    with pytest.raises(ValueError):
        validate_report(broken)
    (tmp_path / REPORT).write_text(json.dumps(broken), encoding="utf-8")
    assert TestClient(create_app(tmp_path)).get("/api/shadow-overview").status_code == 503


def test_report_is_stale_after_measurements_change(tmp_path, source_learned):
    b = learned.build_snapshot(source_learned, "2026-12-02T13:34:11Z", _frozen(), "d" * 64)
    learned.archive_snapshot(tmp_path, b)
    csv = tmp_path / LIVE_CSV
    csv.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(csv, pd.DataFrame(columns=["timestamp_utc", "demand_mw"]))
    build_report(tmp_path, as_of="2026-12-02T13:46Z")
    with csv.open("a", encoding="utf-8") as fp:
        fp.write("2026-12-02T13:45:00+00:00,11000\n")
    result = TestClient(create_app(tmp_path)).get("/api/shadow-overview")
    assert result.status_code == 200 and result.json()["stale_measurements"]


def test_api_is_read_only_without_worker_ml_import(tmp_path, source_learned, monkeypatch):
    import builtins
    from unittest.mock import patch

    b = learned.build_snapshot(source_learned, "2026-12-02T13:34:11Z", _frozen(), "d" * 64)
    learned.archive_snapshot(tmp_path, b)
    csv = tmp_path / LIVE_CSV
    csv.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(csv, pd.DataFrame(columns=["timestamp_utc", "demand_mw"]))
    build_report(tmp_path, as_of="2026-12-02T13:46Z")
    client = TestClient(create_app(tmp_path))
    original = builtins.__import__

    def no_workers(name, *args, **kwargs):
        if name.endswith(("learned_shadow", "level_shift_shadow", "lightgbm")):
            raise ModuleNotFoundError("Workers are not installed on API-only Docker image")
        return original(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=no_workers):
        response = client.get("/api/shadow-overview")
    assert response.status_code == 200
    monkeypatch.setenv("GRIDWISE_DEMO_MODE", "1")
    assert client.get("/api/shadow-overview").json()["status"] == "not_available_in_public_demo"


def test_missing_overview_has_readable_api_guidance(tmp_path):
    report = TestClient(create_app(tmp_path)).get("/api/shadow-overview").json()
    assert report["status"] == "not_run" and "gridwise.shadow_overview" in report["message"]
