"""Phase 27 tests: immutable frozen training, point-in-time safety and paired scoring."""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from gridwise.learned_shadow import (
    ARCHIVE, MODEL, REPORT, FREEZE_AS_OF, archive_snapshot, archived_snapshots,
    build_snapshot, freeze_training, read_model, run_verification, validate_model,
    validate_snapshot, verify_snapshot,
)
from gridwise.residual_regression import AUDIT_CSV, REPORT as P25_REPORT, ISSUE_FEATURES
from gridwise.refresh import LIVE_CSV, atomic_csv
from gridwise.trend_shift import DAILY_CSV


def _frozen():
    return {
        "schema_version": 1, "kind": "frozen_learned_residual_model", "status": "frozen",
        "historical_cutoff_issue_utc": FREEZE_AS_OF.isoformat(),
        "earliest_training_issue_utc": "2026-06-03T13:30:00+00:00",
        "latest_completed_training_issue_utc": "2026-09-29T13:30:00+00:00",
        "training_days": 119, "weights": [0.0, .3, .2, .1, 0, 0, 0, 0, 0],
        "features": list(ISSUE_FEATURES), "ridge_penalty": 12.,
        "reference": "blend_50_50", "decay_hours": 24., "offset_cap_mw": 1500.,
        "observation_cutoff_minutes": 75,
        "source_hashes": {"trend_shift_daily_csv": "a" * 64,
                          "phase25_daily_csv": "b" * 64,
                          "phase25_report_json": "c" * 64},
    }


@pytest.fixture(scope="module")
def source():
    ticks = pd.date_range("2026-11-06T00:00Z", "2026-12-04T00:00Z", freq="15min", inclusive="left")
    n = np.arange(len(ticks))
    return pd.DataFrame({"timestamp_utc": ticks,
                         "demand_mw": 11000. + 800 * np.sin(n * 2 * np.pi / 96) + 60 * np.sin(n / 800)})


def _issue(source, at="2026-12-02T13:34:11Z"):
    return build_snapshot(source, pd.Timestamp(at), _frozen(), "d" * 64)


def _measurements(doc):
    return pd.DataFrame({"timestamp_utc": pd.to_datetime([p["timestamp_utc"] for p in doc["points"]], utc=True),
                         "demand_mw": [p["uncorrected_mw"] + 100 for p in doc["points"]]})


def test_frozen_model_validates_expected_historical_cutoff():
    valid = _frozen()
    validate_model(valid)
    altered = copy.deepcopy(valid)
    altered["latest_completed_training_issue_utc"] = "2026-10-01T13:30:00Z"
    with pytest.raises(ValueError, match="training window"):
        validate_model(altered)
    altered = copy.deepcopy(valid)
    altered["ridge_penalty"] = 0
    with pytest.raises(ValueError, match="specification"):
        validate_model(altered)


def test_frozen_model_requires_saved_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="frozen"):
        read_model(tmp_path)


def test_build_snapshot_next_96_quarters_and_three_curves(source):
    result = _issue(source)
    points = validate_snapshot(result)
    assert len(points) == 96
    assert points["timestamp_utc"].iloc[0] == pd.Timestamp("2026-12-02T13:45:00Z")
    assert points["timestamp_utc"].iloc[-1] == pd.Timestamp("2026-12-03T13:30:00Z")
    assert result["anchor_count"] >= 16
    assert result["source_latest_observation_utc"] <= "2026-12-02T12:15:00+00:00"
    assert 0 < abs(result["learned_offset_mw"]) < 1500
    assert (points["learned_mw"] != points["uncorrected_mw"]).any()


def test_future_or_unpublished_data_cannot_influence_any_prediction(source):
    issue = pd.Timestamp("2026-12-02T13:34:11Z")
    base = _issue(source)
    changed = source.copy()
    changed.loc[changed["timestamp_utc"] > issue - timedelta(minutes=75), "demand_mw"] += 100000
    assert _issue(changed) == base


def test_stale_data_fails_closed(source):
    old = source.loc[source["timestamp_utc"] < pd.Timestamp("2026-12-02T03:00Z")]
    with pytest.raises(ValueError, match="too old"):
        _issue(old)


def test_bad_model_and_snapshot_content_rejected(source):
    with pytest.raises(ValueError, match="fingerprint"):
        build_snapshot(source, pd.Timestamp("2026-12-02T13:34:11Z"), _frozen(), "short")
    doc = _issue(source)
    for key in ("past", "gap", "nan", "curve", "source"):
        altered = copy.deepcopy(doc)
        if key == "past":
            altered["points"][0]["timestamp_utc"] = altered["issued_at_utc"]
        elif key == "gap":
            altered["points"][1]["timestamp_utc"] = "2026-12-02T14:01:00Z"
        elif key == "nan":
            altered["points"][1]["learned_mw"] = float("nan")
        elif key == "curve":
            altered["points"][1]["learned_mw"] += 100
        else:
            altered["source_latest_observation_utc"] = altered["issued_at_utc"]
        with pytest.raises(ValueError):
            validate_snapshot(altered)


def test_archive_is_write_once_and_tamper_evident(tmp_path, source):
    payload = _issue(source)
    path = archive_snapshot(tmp_path, payload)
    assert path.is_file() and len(archived_snapshots(tmp_path)) == 1
    with pytest.raises(FileExistsError, match="overwrite"):
        archive_snapshot(tmp_path, payload)
    tampered = copy.deepcopy(payload)
    tampered["note"] = "tampered"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="content changed"):
        archived_snapshots(tmp_path)


def test_pending_partial_complete_and_missing_are_paired(source):
    doc = _issue(source)
    measure = _measurements(doc)
    first = pd.Timestamp(doc["points"][0]["timestamp_utc"])
    pending = verify_snapshot("b" * 64, doc, measure, as_of=first + timedelta(minutes=74))
    assert pending["status"] == "pending" and pending["matched_targets"] == 0
    partial = verify_snapshot("b" * 64, doc, measure.iloc[:9], as_of=first + timedelta(hours=4))
    assert partial["status"] == "partial"
    assert partial["uncorrected"]["paired_rows"] == partial["learned"]["paired_rows"] == 9
    full = verify_snapshot("b" * 64, doc, measure, as_of=first + timedelta(days=2))
    assert full["status"] == "complete" and full["matched_targets"] == 96
    assert full["uncorrected"]["mae_mw"] == 100
    assert sum(group["matched_targets"] for group in full["by_horizon"]) == 96
    missing = verify_snapshot("b" * 64, doc, measure.drop(measure.index[0]), as_of=first + timedelta(days=2))
    assert missing["status"] == "incomplete_source_data" and missing["matched_targets"] == 95


def test_verification_does_not_change_archive_or_create_predictions(tmp_path, source):
    doc = _issue(source)
    path = archive_snapshot(tmp_path, doc)
    before = path.read_bytes()
    fresh = tmp_path / LIVE_CSV
    fresh.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(fresh, _measurements(doc))
    result = run_verification(tmp_path, as_of="2026-12-05T00:00Z")
    assert result["issuance_count"] == 1 and result["issuances"][0]["status"] == "complete"
    assert path.read_bytes() == before and (tmp_path / REPORT).is_file()
    assert len(list((tmp_path / ARCHIVE).glob("*.json"))) == 1


def test_invalid_actual_measurements_rejected(source):
    doc = _issue(source)
    bad = _measurements(doc)
    bad.loc[0, "demand_mw"] = -1
    with pytest.raises(ValueError, match="Invalid measured"):
        verify_snapshot("b" * 64, doc, bad, as_of="2026-12-05T00:00Z")


def _artifacts(tmp_path):
    times = pd.date_range("2026-01-01T13:30Z", "2026-10-01T13:30Z", freq="D", inclusive="left")
    n = np.arange(len(times))
    daily = pd.DataFrame({
        "issue_utc": times.astype(str), "weekend": (times.tz_convert("Europe/Helsinki").dayofweek >= 5),
        "median_6h_mw": 250 + 70 * np.sin(n / 3),
        "recent_four_median_mw": 290 + 30 * np.sin(n / 7),
        "early_to_recent_change_mw": 55 * np.cos(n / 8),
        "mae_uncorrected": 400., "mae_six_hour_median": 300., "mae_trend_gated": 290.,
        "matched_targets": 96,
    })
    audits = daily.loc[pd.to_datetime(daily["issue_utc"], utc=True) >= pd.Timestamp("2026-04-01T00:00Z")].copy()
    audits["optimal_offset_posthoc_mw"] = 230 + 30 * np.sin(np.arange(len(audits)) / 9)
    audits["learned_offset_mw"] = 160.0
    d = tmp_path / DAILY_CSV
    d.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(d, index=False)
    a = tmp_path / AUDIT_CSV
    audits.to_csv(a, index=False)
    report = {"schema_version": 1, "kind": "learned_residual_correction_diagnostic",
              "status": "evaluated", "source_daily_csv_sha256": hashlib.sha256(d.read_bytes()).hexdigest()}
    r = tmp_path / P25_REPORT
    r.parent.mkdir(parents=True, exist_ok=True)
    r.write_text(json.dumps(report), encoding="utf-8")
    return d, a, r


def test_freeze_is_historical_fixed_and_cannot_be_overwritten(tmp_path):
    _artifacts(tmp_path)
    frozen = freeze_training(tmp_path)
    assert frozen["training_days"] == 119
    assert pd.Timestamp(frozen["latest_completed_training_issue_utc"]) <= FREEZE_AS_OF - timedelta(hours=26)
    assert (tmp_path / MODEL).is_file()
    loaded, digest = read_model(tmp_path)
    assert loaded == frozen and len(digest) == 64
    with pytest.raises(FileExistsError, match="already exists"):
        freeze_training(tmp_path)


def test_freeze_rejects_changed_historical_source(tmp_path):
    d, _, _ = _artifacts(tmp_path)
    with d.open("a", encoding="utf-8") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        freeze_training(tmp_path)


def test_freeze_rejects_future_training_labels(tmp_path):
    _, a, _ = _artifacts(tmp_path)
    csv = pd.read_csv(a)
    csv.loc[csv.index[-1], "optimal_offset_posthoc_mw"] = 30000
    csv.to_csv(a, index=False)
    with pytest.raises(ValueError, match="training labels"):
        freeze_training(tmp_path)
