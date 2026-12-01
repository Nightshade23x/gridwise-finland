"""Phase 24: verify past-only decisions, loss embargo, and diagnostic outputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridwise.conditional_shift import (
    MIN_MEDIAN_OFFSET_MW, PUBLISHED_DELAY_HOURS,
    _distances, _summary, evaluate, pick_method, read_daily, save_chart,
)


def _days(n=100, start="2026-01-01"):
    dates = pd.date_range(start, periods=n, freq="D", tz="UTC") + pd.Timedelta(hours=13, minutes=30)
    values = []
    for t in dates:
        values.append({"issue_utc": t.isoformat(), "issue_time": t,
                       "weekend": t.tz_convert("Europe/Helsinki").weekday() >= 5,
                       "median_6h_mw": 700.0,
                       "recent_four_median_mw": 690.0,
                       "early_to_recent_change_mw": -10.0,
                       "matched_targets": 96,
                       "mae_uncorrected": 500.0,
                       "mae_six_hour_median": 220.0,
                       "mae_trend_gated": 250.0})
    return pd.DataFrame(values)


def test_read_daily_accepts_valid_original_2026_schema(tmp_path):
    frame = _days(3)
    file = tmp_path / "daily.csv"
    frame.drop(columns=["issue_time"]).to_csv(file, index=False)
    parsed = read_daily(file)
    assert len(parsed) == 3
    assert parsed["weekend"].dtype == bool
    assert parsed["issue_time"].dt.tz is not None


def test_read_daily_rejects_misleading_weekend_string(tmp_path):
    frame = _days(3).drop(columns=["issue_time"])
    frame["weekend"] = frame["weekend"].astype(object)
    frame.loc[0, "weekend"] = "not_a_boolean"
    file = tmp_path / "daily.csv"
    frame.to_csv(file, index=False)
    with pytest.raises(ValueError, match="weekend"):
        read_daily(file)


def test_read_daily_rejects_duplicate_issuance(tmp_path):
    frame = _days(3).drop(columns=["issue_time"])
    frame.loc[1, "issue_utc"] = frame.loc[0, "issue_utc"]
    file = tmp_path / "daily.csv"
    frame.to_csv(file, index=False)
    with pytest.raises(ValueError, match="unique"):
        read_daily(file)


def test_read_daily_rejects_future_or_nan_metrics(tmp_path):
    frame = _days(3).drop(columns=["issue_time"])
    frame.loc[1, "mae_uncorrected"] = np.nan
    file = tmp_path / "daily.csv"
    frame.to_csv(file, index=False)
    with pytest.raises(ValueError, match="mae_uncorrected"):
        read_daily(file)


def test_no_history_uses_uncorrected():
    frame = _days(2)
    decision = pick_method(frame.iloc[1], frame.iloc[:0])
    assert decision["selected_method"] == "uncorrected"
    assert decision["reason"] == "insufficient_history"


def test_strong_past_evidence_selects_six_hour():
    frame = _days(90)
    new = _days(1, "2026-04-01").iloc[0]
    selected = pick_method(new, frame)
    assert selected["selected_method"] == "six_hour_median"
    assert selected["reason"] == "historical_analog_support"
    assert selected["neighbor_count"] == 30
    assert selected["estimated_gain_mw"] > 0
    assert pd.Timestamp(selected["latest_completed_issue_utc"]) <= new["issue_time"] - pd.Timedelta(hours=26)


def test_a_change_to_current_day_outcome_cannot_change_its_decision():
    frame = _days(90)
    current = _days(1, "2026-04-01").iloc[0].copy()
    first = pick_method(current, frame)
    current["mae_uncorrected"] = 999999
    current["mae_six_hour_median"] = 0
    current["mae_trend_gated"] = 1e12
    assert pick_method(current, frame) == first


def test_next_day_unfinished_results_embargoed_even_when_huge():
    frame = _days(90)
    current = _days(1, "2026-04-01").iloc[0]
    unchanged = pick_method(current, frame)
    predecessor = _days(1, "2026-03-31").copy()
    predecessor[["mae_uncorrected", "mae_six_hour_median", "mae_trend_gated"]] = [0, 1e8, 1e8]
    combined = pd.concat([frame, predecessor], ignore_index=True)
    assert pick_method(current, combined) == unchanged


def test_nonfuture_only_and_availability_embargo():
    frame = _days(90)
    current = _days(1, "2026-04-01").iloc[0]
    future = _days(1, "2026-04-05").copy()
    future[["mae_uncorrected", "mae_six_hour_median", "mae_trend_gated"]] = [0, 1e12, 1e12]
    assert pick_method(current, pd.concat([frame, future], ignore_index=True)) == pick_method(current, frame)
    assert PUBLISHED_DELAY_HOURS >= 25.5


def test_weak_shift_falls_back_to_baseline():
    frame = _days(90)
    current = _days(1, "2026-04-01").iloc[0].copy()
    current["median_6h_mw"] = MIN_MEDIAN_OFFSET_MW - 0.001
    assert pick_method(current, frame)["reason"] == "small_issuance_shift"


def test_loss_does_not_override_safety():
    frame = _days(90)
    frame["mae_six_hour_median"] = 900
    frame["mae_trend_gated"] = 750
    current = _days(1, "2026-04-01").iloc[0]
    result = pick_method(current, frame)
    assert result["selected_method"] == "uncorrected"
    assert result["reason"] == "risk_guard_keeps_baseline"


def test_similarity_uses_only_issuance_metadata():
    frame = _days(3)
    current = _days(1, "2026-04-01").iloc[0]
    before = _distances(frame, current)
    frame["mae_uncorrected"] = 1e30
    frame["mae_six_hour_median"] = -1e30
    assert np.array_equal(before, _distances(frame, current))


def test_evaluation_uses_only_post_warmup_origins():
    frame = _days(120)
    report, audit = evaluate(frame)
    assert audit["issue_utc"].min().startswith("2026-04-01")
    assert len(audit) == 30
    assert report["coverage"]["evaluated_issuances"] == 30
    assert report["evaluation_periods"]["later_development"]["issuances"] == 30
    assert report["evaluation_periods"]["previously_seen_stress"]["issuances"] == 0
    assert report["by_month"]["2026-04"]["issuances"] == 30
    assert all(audit["latest_completed_issue_utc"].fillna("2020") < audit["issue_utc"])


def test_evaluation_rejects_nonchronological_input():
    frame = _days(95)
    frame = frame.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="chronological"):
        evaluate(frame)


def test_audit_accounting_includes_ties():
    frame = pd.DataFrame({"mae_uncorrected": [100, 100, 100],
                          "mae_six_hour_median": [80, 80, 80],
                          "mae_trend_gated": [90, 90, 90],
                          "selected_mae_mw": [80, 120, 100],
                          "selected_method": ["six_hour_median", "six_hour_median", "uncorrected"],
                          "matched_targets": [96, 96, 96]})
    scores = _summary(frame)
    assert scores["days_better_than_baseline"] == 1
    assert scores["days_worse_than_baseline"] == 1
    assert scores["days_equal_baseline"] == 1
    assert sum(scores["selections"].values()) == 3


def test_missing_source_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="trend_shift"):
        read_daily(tmp_path / "not_here.csv")


def test_chart_written_from_fake_report(tmp_path):
    report = {"by_month": {"2026-04": {"conditional_mae_mw": 260,
                                        "mean_daily_mae_mw": {"uncorrected": 400,
                                                             "six_hour_median": 300,
                                                             "trend_gated": 280}}}}
    output = tmp_path / "monthly.png"
    save_chart(report, output)
    assert output.is_file() and output.stat().st_size > 500
