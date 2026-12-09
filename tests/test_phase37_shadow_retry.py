"""Phase 37 bounded retry: failures, archive invariants, scheduling and real issuance."""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridwise import learned_shadow as learned
from gridwise import guarded_candidate, shadow_ops as ops, shadow_retry as retry
from gridwise.refresh import LIVE_CSV, atomic_csv
from gridwise.residual_regression import ISSUE_FEATURES

NOW = "2026-12-09T16:00:00Z"


def _clock():
    return pd.Timestamp(NOW)


def _log_failure(root: Path, *, error=retry.RETRYABLE_ERROR, issue="not_attempted",
                 refresh="ok", candidate_path=None, archive_path=None):
    ops._log_once(root, {"schema_version": 1, "kind": "shadow_ops_run", "status": "failed",
                         "started_at_utc": NOW, "refresh": refresh,
                         "issue": issue, "archive_path": archive_path,
                         "candidate_archive_path": candidate_path,
                         "error": f"ValueError: {error}"})


def _failure_then_success(failures: int, *, error=retry.RETRYABLE_ERROR,
                          write_audit=True, issue="not_attempted", refresh="ok"):
    seen = []

    def runner(root):
        seen.append(root)
        if len(seen) <= failures:
            if write_audit:
                _log_failure(root, error=error, issue=issue, refresh=refresh)
            raise ValueError(error)
        return {"status": "ok", "issue": "issued", "archive_path": "data/live/learned_shadow_archive/new.json",
                "candidate_archive_path": "data/live/guarded_candidate_archive/new.json"}
    return seen, runner


def _run(root, runner, *, max_attempts=3, sleeper=None, clock=_clock):
    return retry.run_with_retries(root, max_attempts=max_attempts, delay_minutes=10,
                                  run_cycle=runner, sleeper=sleeper or (lambda _: None), utc_now=clock)


def test_read_only_status_does_not_create_directory(tmp_path):
    status = retry.read_status(tmp_path)
    assert status["last_run"] is None
    assert status["network_requested"] is False
    assert status["defaults"] == {"max_attempts": 3, "delay_minutes": 10}
    assert list(tmp_path.iterdir()) == []
    assert retry.main(["status", "--root", str(tmp_path)]) == 0
    assert list(tmp_path.iterdir()) == []


def test_retries_only_audited_missing_anchor_and_then_succeeds(tmp_path):
    attempts, runner = _failure_then_success(2)
    waited = []
    result = _run(tmp_path, runner, sleeper=waited.append)
    assert result["status"] == "ok"
    assert result["reason"] == "phase29_cycle_succeeded"
    assert result["attempt_count"] == 3
    assert len(attempts) == 3 and waited == [600, 600]
    assert len(result["attempts"]) == 3
    assert result["attempts"][0]["retryable"] is True
    assert result["attempts"][2]["status"] == "ok"
    assert result["original_archive_unchanged_during_retries"] is True
    assert result["last_error"] is None  # earlier failure remains in per-attempt audit
    audit = list((tmp_path / retry.RETRY_AUDITS).glob("*.json"))
    assert len(audit) == 1
    saved = json.loads(audit[0].read_text())
    assert saved["status"] == "ok" and saved["attempt_count"] == 3
    assert len(list((tmp_path / ops.RUNS_DIR).glob("*.json"))) == 2
    assert not (tmp_path / learned.ARCHIVE).exists()
    assert not (tmp_path / guarded_candidate.ARCHIVE).exists()


def test_first_attempt_success_is_not_retried(tmp_path):
    seen, runner = _failure_then_success(0)
    report = _run(tmp_path, runner, sleeper=lambda _: pytest.fail("must not sleep"))
    assert report["status"] == "ok" and report["attempt_count"] == 1
    assert len(seen) == 1


def test_budget_exhausted_returns_failure(tmp_path):
    seen, runner = _failure_then_success(10)
    waited = []
    report = _run(tmp_path, runner, sleeper=waited.append)
    assert report["status"] == "failed"
    assert report["reason"] == "anchor_retry_budget_exhausted"
    assert report["attempt_count"] == 3 and len(seen) == 3
    assert waited == [600, 600]
    assert "Insufficient available anchor observations" in report["last_error"]


@pytest.mark.parametrize("error", ["Measured demand too old; run python -m gridwise.refresh",
                                          "Missing 48-hour/7-day historical baseline targets",
                                          "Source data invalid"])
def test_other_value_errors_never_retry(tmp_path, error):
    seen, runner = _failure_then_success(1, error=error)
    report = _run(tmp_path, runner, sleeper=lambda _: pytest.fail("do not retry"))
    assert report["status"] == "failed" and report["reason"] == "nonretryable_failure"
    assert len(seen) == 1


def test_network_or_backup_errors_never_retry(tmp_path):
    for i, error in enumerate((ConnectionError("Fingrid unavailable"),
                               RuntimeError("Archive backup mismatch"),
                               FileNotFoundError("frozen model missing"))):
        path = tmp_path / str(i)
        calls = []
        def fail(root):
            calls.append(1)
            raise error
        report = _run(path, fail, sleeper=lambda _: pytest.fail("do not retry"))
        assert report["status"] == "failed" and report["reason"] == "nonretryable_failure"
        assert len(calls) == 1


def test_no_audit_means_no_retry(tmp_path):
    seen, runner = _failure_then_success(1, write_audit=False)
    report = _run(tmp_path, runner, sleeper=lambda _: pytest.fail("must not sleep"))
    assert report["reason"] == "expected_exactly_one_new_phase29_audit"
    assert len(seen) == 1


@pytest.mark.parametrize("issue,refresh", [("issued", "ok"), ("not_attempted", "not_run"),
                                                ("failed", "ok")])
def test_unsafe_failed_audit_blocks_retries(tmp_path, issue, refresh):
    seen, runner = _failure_then_success(1, issue=issue, refresh=refresh)
    report = _run(tmp_path, runner, sleeper=lambda _: pytest.fail("must not sleep"))
    assert report["reason"] == "audit_not_safe_preissuance_failure"
    assert len(seen) == 1


def test_changed_original_archive_blocks_retry(tmp_path):
    calls = []
    target = tmp_path / learned.ARCHIVE / "manual.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"first")
    def failure(root):
        calls.append(1)
        target.write_bytes(b"altered")
        _log_failure(root)
        raise ValueError(retry.RETRYABLE_ERROR)
    report = _run(tmp_path, failure, sleeper=lambda _: pytest.fail("must not sleep"))
    assert report["reason"] == "evidence_changed_during_failed_attempt"
    assert report["original_archive_unchanged_during_retries"] is False
    assert len(calls) == 1


def test_new_candidate_sidecar_blocks_retry_even_if_original_unchanged(tmp_path):
    target = tmp_path / guarded_candidate.ARCHIVE / "unexpected.json"
    calls = []
    def failure(root):
        calls.append(1)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"unexpected")
        _log_failure(root)
        raise ValueError(retry.RETRYABLE_ERROR)
    report = _run(tmp_path, failure, sleeper=lambda _: pytest.fail("must not sleep"))
    assert report["reason"] == "evidence_changed_during_failed_attempt"
    assert len(calls) == 1


def test_gate_changed_blocks_retry(tmp_path, monkeypatch):
    seen, runner = _failure_then_success(1)
    monkeypatch.setattr(ops, "issue_decision", lambda root, now=None: {
        "can_issue": False, "reason": "overlapping_target_window"})
    report = _run(tmp_path, runner, sleeper=lambda _: pytest.fail("must not sleep"))
    assert report["reason"] == "issuance_no_longer_eligible"
    assert report["attempts"][0]["eligibility_reason"] == "overlapping_target_window"
    assert len(seen) == 1


def test_gate_error_fails_closed(tmp_path, monkeypatch):
    seen, runner = _failure_then_success(1)
    def break_gate(root, now=None):
        raise ValueError("corrupt archives")
    monkeypatch.setattr(ops, "issue_decision", break_gate)
    report = _run(tmp_path, runner, sleeper=lambda _: pytest.fail("must not sleep"))
    assert report["reason"] == "issuance_gate_unavailable"
    assert len(seen) == 1


def test_calendar_day_change_forbids_catchup(tmp_path):
    seen, runner = _failure_then_success(1)
    times = [pd.Timestamp("2026-12-09T21:59:00Z")] * 3 + [pd.Timestamp("2026-12-09T22:01:00Z")]
    # Dec 9 21:59 UTC -> Helsinki 23:59; Dec 9 22:01 UTC -> Dec 10 00:01.
    def clock():
        return times.pop(0) if times else pd.Timestamp("2026-12-09T22:01:00Z")
    report = _run(tmp_path, runner, clock=clock)
    assert report["status"] == "failed"
    assert report["reason"] == "local_calendar_day_changed"
    assert len(seen) == 1


@pytest.mark.parametrize("attempts,delay", [(0, 10), (7, 10), (2, 0), (3, 70), (True, 1)])
def test_rejects_bad_config_without_writing(tmp_path, attempts, delay):
    with pytest.raises(ValueError):
        retry.run_with_retries(tmp_path, max_attempts=attempts, delay_minutes=delay)
    assert list(tmp_path.iterdir()) == []


def test_scheduler_runs_retry_wrapper_and_keeps_health_reports():
    from gridwise.refresh import ROOT
    script = (ROOT / "scripts/run-shadow-ops.ps1").read_text(encoding="utf-8")
    assert "-m gridwise.shadow_retry run --attempts 3 --delay-minutes 10" in script
    assert "-m gridwise.shadow_ops run" not in script
    assert "-m gridwise.shadow_health report" in script
    assert "-m gridwise.guarded_candidate report" in script
    assert "Register-ScheduledTask" not in script


def _model():
    return {"schema_version": 1, "kind": "frozen_learned_residual_model", "status": "frozen",
            "historical_cutoff_issue_utc": learned.FREEZE_AS_OF.isoformat(),
            "earliest_training_issue_utc": "2026-06-03T13:30:00+00:00",
            "latest_completed_training_issue_utc": "2026-09-29T13:30:00+00:00",
            "training_days": 119, "weights": [0, .3, .2, .1, 0, 0, 0, 0, 0],
            "features": list(ISSUE_FEATURES), "ridge_penalty": 12.,
            "reference": "blend_50_50", "decay_hours": 24., "offset_cap_mw": 1500.,
            "observation_cutoff_minutes": 75,
            "source_hashes": {"trend_shift_daily_csv": "a" * 64,
                              "phase25_daily_csv": "b" * 64,
                              "phase25_report_json": "c" * 64}}


def test_real_phase29_cycle_preissuance_failure_then_success(tmp_path, monkeypatch):
    """Exercise the full Phase29/36 runner twice, not just a mocked wrapper."""
    stamp = "2026-12-04T13:34:11Z"
    source_stamps = pd.date_range("2026-11-06", "2026-12-05", freq="15min", inclusive="left", tz="UTC")
    ticks = np.arange(len(source_stamps))
    source = pd.DataFrame({"timestamp_utc": source_stamps,
                           "demand_mw": 10500 + 500 * np.sin(ticks * 2 * np.pi / 96) + ticks * 0.01})
    model_path = tmp_path / learned.MODEL
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(_model()), encoding="utf-8")
    monkeypatch.setattr("gridwise.forward.combined_demand", lambda root: source)

    def refresh(root):
        atomic_csv(root / LIVE_CSV, source.loc[source["timestamp_utc"] <= pd.Timestamp("2026-12-04T13:00Z")])

    real_build = learned.build_snapshot
    calls = []
    def first_invalid_anchor(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError(retry.RETRYABLE_ERROR)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(learned, "build_snapshot", first_invalid_anchor)
    result = retry.run_with_retries(
        tmp_path, max_attempts=2, delay_minutes=1,
        run_cycle=lambda root: ops.run_cycle(root, refresh=refresh, now=stamp),
        sleeper=lambda _: None, utc_now=lambda: pd.Timestamp(stamp))
    assert result["status"] == "ok"
    assert result["attempt_count"] == 2 and len(calls) == 2
    archived = learned.archived_snapshots(tmp_path)
    candidates = guarded_candidate.archived_sidecars(tmp_path)
    assert len(archived) == len(candidates) == 1
    assert len(list((tmp_path / ops.RUNS_DIR).glob("*.json"))) == 2
    assert len(list((tmp_path / retry.RETRY_AUDITS).glob("*.json"))) == 1
    assert not (tmp_path / ops.LOCK).exists()
    assert result["candidate_archive_path"] is not None
    assert ops.backup_evidence(tmp_path)["new_backups"] == 0


def test_frozen_model_modified_during_failure_blocks_retry(tmp_path):
    frozen = tmp_path / learned.MODEL
    frozen.parent.mkdir(parents=True, exist_ok=True)
    frozen.write_bytes(b"valid-original-model")
    calls = []
    def fail(root):
        calls.append(1)
        frozen.write_bytes(b"modified")
        _log_failure(root)
        raise ValueError(retry.RETRYABLE_ERROR)
    report = _run(tmp_path, fail, sleeper=lambda _: pytest.fail("must not sleep"))
    assert report["reason"] == "evidence_changed_during_failed_attempt"
    assert len(calls) == 1


def test_phase29_non_ok_return_does_not_count_as_success(tmp_path):
    result = _run(tmp_path, lambda root: {"status": "failed", "issue": "not_attempted"},
                  sleeper=lambda _: pytest.fail("must not sleep"))
    assert result["status"] == "failed" and result["reason"] == "phase29_did_not_return_ok"
    assert result["attempt_count"] == 1


def test_persisted_audit_includes_its_own_path(tmp_path):
    result = _run(tmp_path, lambda root: {"status": "ok", "issue": "skipped_overlapping_target_window"})
    assert result["status"] == "ok"
    saved = json.loads((tmp_path / result["audit_path"]).read_text())
    assert saved["audit_path"] == result["audit_path"]
    assert saved["final_issue"] == "skipped_overlapping_target_window"


def test_real_source_gap_then_later_publication_allows_prospective_issuance(tmp_path, monkeypatch):
    """Use a genuine missing-anchor window, not a fabricated ValueError."""
    stamp = "2026-12-04T13:34:11Z"
    times = pd.date_range("2026-11-06", "2026-12-05", freq="15min", inclusive="left", tz="UTC")
    ticks = np.arange(len(times))
    source = pd.DataFrame({"timestamp_utc": times,
                           "demand_mw": 10500 + 520 * np.sin(ticks * 2 * np.pi / 96) + ticks * 0.01})
    model_path = tmp_path / learned.MODEL
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(_model()), encoding="utf-8")
    from gridwise.refresh import read_measurements
    monkeypatch.setattr("gridwise.forward.combined_demand",
                        lambda root: read_measurements(root / LIVE_CSV))
    refresh_count = []
    def delayed_refresh(root):
        refresh_count.append(1)
        cutoff = ("2026-12-04T08:15Z" if len(refresh_count) == 1
                  else "2026-12-04T12:15Z")
        atomic_csv(root / LIVE_CSV, source.loc[source["timestamp_utc"] <= pd.Timestamp(cutoff)])

    report = retry.run_with_retries(
        tmp_path, max_attempts=2, delay_minutes=1,
        run_cycle=lambda root: ops.run_cycle(root, refresh=delayed_refresh, now=stamp),
        sleeper=lambda _: None, utc_now=lambda: pd.Timestamp(stamp))
    assert report["status"] == "ok" and report["attempt_count"] == 2
    assert report["attempts"][0]["error"] == "ValueError: Insufficient available anchor observations"
    assert len(refresh_count) == 2
    originals = learned.archived_snapshots(tmp_path)
    sidecars = guarded_candidate.archived_sidecars(tmp_path)
    assert len(originals) == len(sidecars) == 1
    assert report["archive_path"] and report["candidate_archive_path"]
    assert report["original_archive_unchanged_during_retries"] is True
