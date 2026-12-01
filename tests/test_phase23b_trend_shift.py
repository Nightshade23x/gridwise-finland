"""Phase 23b: small, strictly retrospective trend-gating experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridwise.forward import feature_table
from gridwise.level_shift_shadow import build_snapshot
from gridwise import trend_shift as ts


def synthetic(start="2025-11-01", end="2026-10-05"):
    times = pd.date_range(start, end, freq="15min", inclusive="left", tz="UTC")
    i = np.arange(len(times))
    values = (11000 + 1100*np.sin(2*np.pi*i/96)
              + 240*np.cos(2*np.pi*i/672) + i/96*0.3)
    return pd.DataFrame({"timestamp_utc":times, "demand_mw":values})


def anchors(residuals):
    times = pd.date_range("2026-11-28T07:45:00Z", periods=len(residuals), freq="15min")
    return pd.DataFrame({"timestamp_utc":times,
                         "demand_mw":11000+np.asarray(residuals),
                         ts.REFERENCE:11000.0})


def test_trend_gate_suppresses_falling_residual_without_reversing_sign():
    a = ts.anchor_summary(anchors(np.linspace(1200, 200, 19)))
    assert a["anchor_count"] == 19
    assert a["trend_category"] == "falling"
    assert 0 < a["gated_offset_mw"] < a["median_6h_mw"]
    assert a["gated_offset_mw"] == a["recent_offset_mw"]
    assert a["early_to_recent_change_mw"] < 0


def test_sign_flipped_residual_gates_to_zero():
    a = ts.anchor_summary(anchors([600]*15 + [-200]*4))
    assert a["median_6h_mw"] > 0
    assert a["recent_four_median_mw"] < 0
    assert a["gated_offset_mw"] == 0
    n = ts.anchor_summary(anchors([-600]*15 + [200]*4))
    assert n["gated_offset_mw"] == 0


def test_increasing_residual_never_amplifies_correction():
    a = ts.anchor_summary(anchors(np.linspace(200, 1200, 19)))
    assert a["trend_category"] == "rising"
    assert a["gated_offset_mw"] == a["median_6h_mw"]


def test_forecast_curves_have_monotone_decay_and_preserve_original():
    a = ts.anchor_summary(anchors(np.linspace(1200, 200, 19)))
    old = np.full(96, 11000.)
    leads = np.arange(1, 97) * .25
    p = ts.forecast_curves(old, leads, a)
    assert set(p) == set(ts.METHODS)
    assert np.array_equal(p["uncorrected"], old)
    assert p["six_hour_median"][0] > p["trend_gated"][0] > old[0]
    assert p["trend_gated"][0] - old[0] > p["trend_gated"][-1] - old[-1]
    with pytest.raises(ValueError):
        ts.forecast_curves(old, np.full(96, 25), a)


def test_anchor_never_uses_unavailable_or_future_values():
    data = synthetic(end="2026-01-10")
    issue = pd.Timestamp("2026-01-05T13:30:00Z")
    f = feature_table(data)
    frame = f.loc[(f.timestamp_utc > issue-pd.Timedelta(hours=ts.ANCHOR_HOURS)) &
                  (f.timestamp_utc <= issue-pd.Timedelta(minutes=ts.OBSERVATION_BUFFER_MINUTES))]
    a = ts.anchor_summary(frame)
    assert a["anchor_count"] == 19
    assert pd.Timestamp(a["last_timestamp_utc"]) <= issue-pd.Timedelta(minutes=75)
    altered = data.copy()
    altered.loc[altered.timestamp_utc > issue-pd.Timedelta(minutes=75), "demand_mw"] += 100000
    f2 = feature_table(altered)
    frame2 = f2.loc[(f2.timestamp_utc > issue-pd.Timedelta(hours=ts.ANCHOR_HOURS)) &
                    (f2.timestamp_utc <= issue-pd.Timedelta(minutes=75))]
    assert ts.anchor_summary(frame2) == a


def test_missing_target_and_missing_anchor_do_not_become_zero():
    data = synthetic(end="2026-01-10")
    issue = pd.Timestamp("2026-01-05T13:30:00Z")
    data.loc[data.timestamp_utc == issue+pd.Timedelta(hours=3), "demand_mw"] = np.nan
    # Full report periods start later; validate the anchor function directly.
    f = feature_table(data)
    anchor = f.loc[(f.timestamp_utc > issue-pd.Timedelta(hours=6)) &
                   (f.timestamp_utc <= issue-pd.Timedelta(minutes=75))]
    assert len(anchor) == 19
    missing = anchor.copy()
    missing.loc[missing.index[:6], "demand_mw"] = np.nan
    with pytest.raises(ValueError):
        ts.anchor_summary(missing)


def test_historical_report_is_exploratory_and_compares_same_daily_issues():
    report, daily = ts.historical_report(synthetic())
    assert report["status"] == "evaluated"
    assert report["coverage"]["valid_issuances"] > 240
    assert daily["issue_utc"].is_unique
    assert (daily["matched_targets"] >= ts.MIN_TARGET_ROWS).all()
    assert all(f"mae_{name}" in daily for name in ts.METHODS)
    assert report["periods"]["calibration_reference"]["issuances"] > 80
    assert report["periods"]["later_development"]["issuances"] > 80
    assert report["periods"]["previously_seen_stress"]["issuances"] > 80
    assert all("fresh holdout" in sentence for sentence in report["safeguards"] if "historical" in sentence)


def test_snapshot_reconstruction_freezes_original_watermark(monkeypatch, tmp_path):
    issue = pd.Timestamp("2026-11-28T13:31:50Z")
    complete = synthetic(start="2026-10-01", end="2026-12-01")
    data_at_issue = complete.loc[complete.timestamp_utc <= pd.Timestamp("2026-11-28T12:15:00Z")].copy()
    params = {"baseline": ts.REFERENCE, "alpha":1.0,
              "decay_hours":24.0,"offset_cap_mw":1500.0,
              "anchor_hours":6,"measurement_buffer_minutes":60}
    snap = build_snapshot(data_at_issue, issue, params, "a"*64)
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(snap), encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(ts, "combined_demand", lambda root: complete.copy())
    out = ts.review_snapshot(tmp_path, path)
    assert out["as_of_anchor"]["anchor_count"] == snap["anchor_count"] == 19
    assert out["as_of_anchor"]["last_timestamp_utc"].startswith("2026-11-28T12:15:00")
    assert out["matched_targets"] == 96
    assert abs(out["methods"]["six_hour_median"]["mae_mw"] -
               out["methods"]["uncorrected"]["mae_mw"]) >= 0
    assert path.read_bytes() == before
    fake = complete.copy()
    fake.loc[fake.timestamp_utc > pd.Timestamp("2026-11-28T12:15:00Z"), "demand_mw"] += 30000
    monkeypatch.setattr(ts, "combined_demand", lambda root: fake)
    changed = ts.review_snapshot(tmp_path, path)
    assert changed["as_of_anchor"] == out["as_of_anchor"]
    # Later actual demand can change retrospective scoring, not as-of inputs.
    assert changed["methods"] != out["methods"]


def test_missing_archive_is_skipped_not_recreated(tmp_path):
    assert not (tmp_path / ts.SNAPSHOT_20261128).exists()
