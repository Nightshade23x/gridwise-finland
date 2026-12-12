"""Phase 40 deterministic regression tests; exercise actual sealed archive schema."""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import timedelta

import pandas as pd
import pytest

from gridwise import baseline_attribution as ba
from gridwise import learned_shadow as ls, level_shift_shadow as old
from gridwise import shadow_overview
from gridwise.refresh import LIVE_CSV, atomic_csv
from test_phase28_shadow_overview import _demand, _frozen, _params


@pytest.fixture(scope="module")
def source_old():
    return _demand("2026-01-01", "2026-02-01")


@pytest.fixture(scope="module")
def source_learned():
    return _demand("2026-11-06", "2026-12-07")


def _dataset(root, old_data, recent, *, partial=False, older=None):
    frozen = _frozen()
    model_file = root / ls.MODEL
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(old._canonical(frozen))
    digest = hashlib.sha256(old._canonical(frozen)).hexdigest()
    a = old.build_snapshot(old_data, "2026-01-26T12:00Z", _params(), "a"*64)
    b = ls.build_snapshot(recent, "2026-12-02T13:34:11Z", frozen, digest)
    p1 = old.archive_snapshot(root, a)
    p2 = ls.archive_snapshot(root, b)
    data = pd.concat([old_data, recent], ignore_index=True)
    if partial:
        start = pd.Timestamp(b["points"][0]["timestamp_utc"])
        data = data.loc[~((data.timestamp_utc >= start + timedelta(hours=4)) &
                          (data.timestamp_utc < pd.Timestamp("2026-12-07T00:00Z")))].copy()
    if older is not None:
        stamp, modifier = older
        data.loc[data.timestamp_utc == pd.Timestamp(stamp), "demand_mw"] += modifier
    path = root / LIVE_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(path, data)
    report = shadow_overview.build_report(root, as_of="2026-12-06T00:00Z")
    return a, b, [p1, p2], report


def test_real_paired_references_are_reconstructed_from_source(tmp_path, source_old, source_learned):
    a, b, archived, overview = _dataset(tmp_path, source_old, source_learned)
    unchanged = [f.read_bytes() for f in archived]
    result = ba.build_report(tmp_path, as_of="2026-12-06T00:01Z", write=True)
    assert result["status"] == "current"
    assert result["deployment_authorized"] is False
    assert [c["id"] for c in result["cohorts"]] == ["level_shift", "learned"]
    for cohort in result["cohorts"]:
        assert cohort["completed_independent_issuances"] == 1
        assert cohort["reference_blend_matched_issuances"] == 1
        day = cohort["issues"][0]
        assert day["reference_pair_status"] == "blend_matches"
        assert day["reference_pairs_available"] == 96
        assert day["reference_blend_max_difference_mw"] < .002
        assert day["lag48_mae_mw"] is not None
        assert day["lag7d_mae_mw"] is not None
        assert day["mean_abs_lag_disagreement_mw"] is not None
        assert 0 <= day["level_rmse_squared_fraction"] <= 1
        assert abs(day["shape_rmse_mw"]**2 + day["baseline_bias_mw"]**2 - day["baseline_rmse_mw"]**2) < 3
        assert day["baseline_mae_mw"] == cohort["mean_daily_baseline_mae_mw"]
        assert sum(v["issuances"] for v in cohort["by_horizon"].values()) == 4
    assert [f.read_bytes() for f in archived] == unchanged
    assert (tmp_path / ba.REPORT).is_file() and (tmp_path / ba.DAILY).is_file()
    csv = pd.read_csv(tmp_path / ba.DAILY)
    assert len(csv) == 2
    assert list(csv) == list(ba.COLUMNS)


def test_status_is_read_only(tmp_path, source_old, source_learned):
    _dataset(tmp_path, source_old, source_learned)
    ba.build_report(tmp_path, as_of="2026-12-06T00:01Z", write=False)
    assert not (tmp_path / ba.REPORT).exists()
    assert not (tmp_path / ba.DAILY).exists()


def test_incomplete_issue_is_not_scored(tmp_path, source_old, source_learned):
    _, _, _, overview = _dataset(tmp_path, source_old, source_learned, partial=True)
    result = ba.build_report(tmp_path, as_of="2026-12-06T00:01Z")
    learned = result["cohorts"][1]
    assert learned["completed_independent_issuances"] == 0
    assert learned["pending_or_excluded_issuances"] == 1
    assert "baseline_mae_mw" not in learned["issues"][0]
    assert learned["issues"][0]["excluded_reason"].startswith("not_complete_")


def test_reference_source_mismatch_fails_closed_for_lag_metrics(tmp_path, source_old, source_learned):
    # Deliberately change a 7-day reference but not an observed forecast target.
    lag = pd.Timestamp("2026-11-25T13:45:00Z")
    _, _, _, overview = _dataset(tmp_path, source_old, source_learned, older=(lag, 100))
    result = ba.build_report(tmp_path, as_of="2026-12-06T00:01Z")
    c = result["cohorts"][1]
    assert c["reference_mismatch_issuances"] == 1
    day = c["issues"][0]
    assert day["reference_pair_status"] == "mismatch"
    assert day["reference_blend_max_difference_mw"] >= 49.9
    assert day["lag48_mae_mw"] is None and day["lag7d_mae_mw"] is None
    assert day["baseline_mae_mw"] is not None


def test_missing_reference_suppresses_lag_summaries_only(tmp_path, source_old, source_learned):
    lag = pd.Timestamp("2026-11-25T13:45:00Z")
    _, _, _, overview = _dataset(tmp_path, source_old, source_learned)
    path = tmp_path / LIVE_CSV
    data = pd.read_csv(path)
    data = data.loc[pd.to_datetime(data.timestamp_utc, utc=True) != lag].copy()
    # Rebuild only the *replaceable* evaluation after source change.
    atomic_csv(path, data)
    shadow_overview.build_report(tmp_path, as_of="2026-12-06T00:00Z")
    result = ba.build_report(tmp_path, as_of="2026-12-06T00:01Z")
    day = result["cohorts"][1]["issues"][0]
    assert day["reference_pair_status"] == "missing_reference"
    assert day["missing_reference_pairs"] >= 1
    assert day["lag48_mae_mw"] is None


def test_stale_source_hash_rejected(tmp_path, source_old, source_learned):
    _dataset(tmp_path, source_old, source_learned)
    with (tmp_path / LIVE_CSV).open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="stale"):
        ba.build_report(tmp_path, as_of="2026-12-06T00:01Z", write=True)
    assert not (tmp_path / ba.REPORT).exists()


def test_original_archive_and_frozen_fingerprints_are_enforced(tmp_path, source_old, source_learned):
    _, b, paths, _ = _dataset(tmp_path, source_old, source_learned)
    tampered = json.loads(paths[1].read_text(encoding="utf-8"))
    tampered["points"][0]["uncorrected_mw"] += 50
    paths[1].write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Shadow|changed|curves|forecast"):
        ba.build_report(tmp_path, as_of="2026-12-06T00:01Z", write=True)
    assert not (tmp_path / ba.REPORT).exists()


def test_source_model_replacement_rejected(tmp_path, source_old, source_learned):
    _dataset(tmp_path, source_old, source_learned)
    path = tmp_path / ls.MODEL
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["weights"][1] += .2
    path.write_bytes(old._canonical(doc))
    with pytest.raises(ValueError, match="frozen model"):
        ba.build_report(tmp_path, as_of="2026-12-06T00:01Z")


def test_report_rejects_bad_original_mae(tmp_path, source_old, source_learned):
    _dataset(tmp_path, source_old, source_learned)
    path = tmp_path / shadow_overview.REPORT
    report = json.loads(path.read_text(encoding="utf-8"))
    report["cohorts"][1]["issuances"][0]["methods"]["uncorrected"]["mae_mw"] += 25
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="mae|MAE|Aggregate|aggregate|score"):
        ba.build_report(tmp_path, as_of="2026-12-06T00:01Z")


def test_no_retroactive_hindsight_switch_or_overlap_claims(tmp_path, source_old, source_learned):
    _dataset(tmp_path, source_old, source_learned)
    result = ba.build_report(tmp_path, as_of="2026-12-06T00:01Z")
    for cohort in result["cohorts"]:
        assert "chosen_baseline" not in cohort
        assert "improved_model" not in cohort
    assert result["deployment_authorized"] is False
    assert "not archived publication-time values" in result["notes"][4]


def test_no_shadows_is_supported(tmp_path, source_old, source_learned):
    # Empty archive inventories still require a saved Phase 28 overview.
    atomic_csv(tmp_path / LIVE_CSV, pd.concat([source_old, source_learned], ignore_index=True))
    shadow_overview.build_report(tmp_path, as_of="2026-12-06T00:00Z")
    result = ba.build_report(tmp_path, as_of="2026-12-06T00:01Z")
    assert all(c["completed_independent_issuances"] == 0 for c in result["cohorts"])
    assert all(c["mean_daily_baseline_mae_mw"] is None for c in result["cohorts"])


def test_stale_overview_is_explicit(tmp_path, source_old, source_learned):
    _dataset(tmp_path, source_old, source_learned)
    result = ba.build_report(tmp_path, as_of="2026-12-09T00:01Z")
    assert result["status"] == "stale_overview"
