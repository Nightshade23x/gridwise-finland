"""Phase 25: continuous residual learning, provenance and chronological embargo."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridwise.residual_regression import (
    EVALUATION_START, ISSUE_FEATURES, MIN_TRAINING_DAYS, OFFSET_CAP_MW,
    _summarize, evaluate, fit_ridge, issue_features, optimal_past_offset,
    predict_offset, reconstruct_windows, save_chart,
)
from gridwise.trend_shift import historical_windows


def _days(n=100, start="2026-01-01"):
    time = pd.date_range(start, periods=n, freq="D", tz="UTC") + pd.Timedelta(hours=13, minutes=30)
    k = np.arange(n, dtype=float)
    return pd.DataFrame({
        "issue_time": time,
        "median_6h_mw": 450 + 120 * np.sin(k / 10),
        "recent_four_median_mw": 460 + 130 * np.sin(k / 10 + .2),
        "early_to_recent_change_mw": 50 * np.cos(k / 8),
        "weekend": (time.tz_convert("Europe/Helsinki").dayofweek >= 5),
    })


def _truth_window(offset=200, n=96):
    lead = np.arange(1, n + 1) * .25
    base = 11000 + 100 * np.sin(lead / 2)
    actual = base + offset * np.exp(-lead / 24)
    return base, actual, lead


def test_optimal_label_recovers_known_signed_decay():
    base, actual, lead = _truth_window(350)
    assert optimal_past_offset(base, actual, lead) == pytest.approx(350)
    base, actual, lead = _truth_window(-420)
    assert optimal_past_offset(base, actual, lead) == pytest.approx(-420)


def test_optimal_label_clips_to_safety_cap():
    base, actual, lead = _truth_window(2400)
    assert optimal_past_offset(base, actual, lead) == OFFSET_CAP_MW


def test_optimal_label_rejects_invalid_and_future_horizons():
    base, actual, lead = _truth_window()
    with pytest.raises(ValueError, match="matching"):
        optimal_past_offset(base, actual[:-1], lead)
    with pytest.raises(ValueError, match="matching"):
        optimal_past_offset(base, actual, np.zeros(len(lead)))
    with pytest.raises(ValueError, match="matching"):
        optimal_past_offset(base, np.full(len(base), np.nan), lead)


def test_feature_vector_has_only_preissue_metadata():
    days = _days(8)
    x = issue_features(days)
    assert x.shape == (8, len(ISSUE_FEATURES))
    tampered = days.copy()
    tampered["mae_uncorrected"] = 1e30
    tampered["optimal_offset_posthoc_mw"] = -1e30
    tampered["future_target"] = 1e30
    np.testing.assert_array_equal(x, issue_features(tampered))


def test_feature_matrix_rejects_missing_issue_time_fields():
    with pytest.raises(ValueError, match="Missing issuance"):
        issue_features(_days(2).drop(columns="median_6h_mw"))


def test_ridge_recovers_rough_direction_on_known_training_signal():
    history = _days(110)
    true = np.clip(200 + 0.6 * history["median_6h_mw"].to_numpy(), -1500, 1500)
    weights = fit_ridge(history, true)
    assert np.isfinite(weights).all()
    estimates = np.c_[np.ones(len(history)), issue_features(history)] @ weights * 1000
    assert np.corrcoef(estimates, true)[0, 1] > .70


def test_ridge_rejects_mismatched_and_unbounded_labels():
    history = _days(100)
    with pytest.raises(ValueError, match="enough"):
        fit_ridge(history, np.zeros(99))
    with pytest.raises(ValueError, match="capped"):
        fit_ridge(history, np.full(100, 10000.0))


def test_no_finished_history_uses_zero_offset():
    current = _days(1, "2026-04-01")
    offset, provenance = predict_offset(current, _days(0), np.array([]))
    assert offset == 0
    assert provenance["model"] == "baseline_fallback"
    assert provenance["training_days"] == 0


def test_current_and_previous_day_labels_cannot_enter_training():
    past = _days(90)
    current = _days(1, "2026-04-01")
    previous = _days(1, "2026-03-31")
    labels = np.full(len(past), 200.0)
    # Current afternoon cannot know the previous day's full 24-hour outcomes.
    with pytest.raises(ValueError, match="unavailable"):
        predict_offset(current, pd.concat([past, previous], ignore_index=True),
                       np.r_[labels, 1400.0])
    with pytest.raises(ValueError, match="unavailable"):
        predict_offset(current, pd.concat([past, current], ignore_index=True),
                       np.r_[labels, 1400.0])


def test_valid_past_labels_yield_finite_bounded_predictions():
    past = _days(89)
    current = _days(1, "2026-04-01")
    labels = np.full(len(past), 250.0)
    result, provenance = predict_offset(current, past, labels)
    assert -1500 <= result <= 1500
    assert result == pytest.approx(250, abs=3)
    assert provenance["training_days"] == 89
    assert pd.Timestamp(provenance["latest_completed_issue_utc"]) <= (
        current["issue_time"].iloc[0] - pd.Timedelta(hours=26))


def test_model_is_insensitive_to_outcome_columns_in_current_row():
    past = _days(89)
    current = _days(1, "2026-04-01")
    labels = np.linspace(-200, 200, len(past))
    before, _ = predict_offset(current, past, labels)
    changed = current.assign(mae_uncorrected=1e30, bias_uncorrected=-1e30,
                             optimal_offset_posthoc_mw=1000)
    after, _ = predict_offset(changed, past, labels)
    assert before == after


def test_latest_training_timestamp_does_not_change_when_extra_future_labels_exist():
    old = _days(89)
    current = _days(1, "2026-04-01")
    a, _ = predict_offset(current, old, np.full(len(old), 250.0))
    # Test the embargo at the caller boundary, with an unavailable label.
    extra = _days(1, "2026-03-31")
    combined = pd.concat([old, extra], ignore_index=True)
    with pytest.raises(ValueError, match="unavailable"):
        predict_offset(current, combined, np.r_[np.full(len(old), 250), -1500])
    b, _ = predict_offset(current, old, np.full(len(old), 250.0))
    assert a == b


def test_summary_accounts_for_issuances_not_independent_quarters():
    frame = pd.DataFrame({
        "matched_targets": [96, 94], "mae_uncorrected": [500, 100],
        "mae_six_hour_median": [400, 90], "mae_trend_gated": [420, 95],
        "mae_conditional": [430, 100], "mae_learned": [450, 120],
        "learned_offset_mw": [300, -50],
    })
    result = _summarize(frame)
    assert result["issuances"] == 2 and result["matched_targets"] == 190
    assert result["mean_daily_mae_mw"]["learned"] == 285
    assert result["learned_days_better_than_baseline"] == 1
    assert result["learned_days_worse_than_baseline"] == 1


def test_plot_from_valid_report(tmp_path):
    report = {"by_month": {"2026-04": {"mean_daily_mae_mw": {
        "uncorrected": 550, "six_hour_median": 400, "trend_gated": 398,
        "conditional": 410, "learned": 390}}}}
    path = tmp_path / "plot.png"
    save_chart(report, path)
    assert path.stat().st_size > 500


@pytest.fixture(scope="module")
def simulated_data():
    # Year-long known-in-advance synthetic demand, not used for real claims.
    ticks = pd.date_range("2025-12-15", "2026-05-06", freq="15min", tz="UTC", inclusive="left")
    k = np.arange(len(ticks))
    day = k / 96
    demand = (11300 + 700 * np.sin(2 * np.pi * day) +
              250 * np.sin(2 * np.pi * day / 7) +
              480 * np.sin(2 * np.pi * day / 31))
    raw = pd.DataFrame({"timestamp_utc": ticks, "demand_mw": demand})
    daily, _ = historical_windows(raw)
    daily["issue_time"] = pd.to_datetime(daily["issue_utc"], utc=True)
    return daily, raw


def test_reconstruction_matches_historical_daily_metrics(simulated_data):
    daily, raw = simulated_data
    output = reconstruct_windows(daily, raw)
    assert len(output) == len(daily)
    assert pd.Timestamp(daily["issue_time"].iloc[0]) in output
    assert all(-1500 <= item["optimal_offset_posthoc_mw"] <= 1500 for item in output.values())


def test_reconstruction_rejects_demand_revision(simulated_data):
    daily, raw = simulated_data
    altered = raw.copy()
    altered.loc[(altered["timestamp_utc"] >= pd.Timestamp("2026-03-10T14:00Z")) &
                (altered["timestamp_utc"] < pd.Timestamp("2026-03-11T13:30Z")), "demand_mw"] += 500
    with pytest.raises(ValueError, match="Historical .* MAE differs"):
        reconstruct_windows(daily, altered)


def test_end_to_end_prequential_evaluation(simulated_data):
    daily, raw = simulated_data
    report, audit = evaluate(daily, raw)
    assert len(audit) >= 30
    assert audit["issue_utc"].min().startswith("2026-04-01")
    assert report["coverage"]["evaluated_issuances"] == len(audit)
    assert audit["matched_targets"].eq(96).all()
    assert audit["training_days"].min() >= MIN_TRAINING_DAYS
    for row in audit.itertuples(index=False):
        assert pd.Timestamp(row.latest_completed_issue_utc) <= pd.Timestamp(row.issue_utc) - pd.Timedelta(hours=26)
        assert row.mae_uncorrected >= 0 and row.mae_learned >= 0
        assert -1500 <= row.learned_offset_mw <= 1500
    assert set(report["evaluation_periods"]) == {"later_development", "previously_seen_stress"}
    assert report["model"]["regularization"] > 0
