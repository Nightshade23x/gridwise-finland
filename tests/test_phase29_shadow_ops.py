"""Phase 29 fail-closed scheduling, immutable backups and audit coverage."""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from gridwise import learned_shadow as learned
from gridwise import level_shift_shadow as old
from gridwise import shadow_ops as ops
from gridwise.refresh import LIVE_CSV, atomic_csv
from gridwise.residual_regression import ISSUE_FEATURES


def _demand(start: str, end: str):
    timestamps = pd.date_range(start, end, freq="15min", inclusive="left", tz="UTC")
    ticks = np.arange(len(timestamps))
    return pd.DataFrame({"timestamp_utc": timestamps,
                         "demand_mw": 10500 + 500 * np.sin(ticks * 2 * np.pi / 96) + ticks * 0.01})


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


@pytest.fixture(scope="module")
def source():
    return _demand("2026-11-06", "2026-12-08")


@pytest.fixture(scope="module")
def old_source():
    return _demand("2026-01-01", "2026-02-02")


def _freeze(root):
    path = root / learned.MODEL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_model()), encoding="utf-8")
    return path


def _archive(root, source, stamp="2026-12-02T13:34:11Z"):
    model_hash = hashlib.sha256(learned._canonical(_model())).hexdigest()
    snap = learned.build_snapshot(source, stamp, _model(), model_hash)
    return learned.archive_snapshot(root, snap)


def _old_archive(root, old_source):
    params = {"baseline": "blend_50_50", "alpha": 1., "decay_hours": 24.,
              "offset_cap_mw": 1500., "anchor_hours": 6,
              "measurement_buffer_minutes": 60}
    snap = old.build_snapshot(old_source, "2026-01-26T12:00Z", params, "a" * 64)
    return old.archive_snapshot(root, snap)


def test_first_issuance_status_read_only(tmp_path):
    checked = ops.current_status(tmp_path, now="2026-12-02T13:34:11Z")
    assert checked["decision"]["reason"] == "missing_frozen_model"
    assert not checked["decision"]["can_issue"]
    assert checked["model_status"] == "missing"
    assert list(tmp_path.iterdir()) == []
    _freeze(tmp_path)
    good = ops.current_status(tmp_path, now="2026-12-02T13:34:11Z")
    assert good["decision"]["can_issue"]
    assert good["decision"]["reason"] == "first_issuance"
    assert not (tmp_path / ops.MANIFEST).exists()


def test_aware_utc_time_required(tmp_path):
    with pytest.raises(ValueError, match="aware"):
        ops.issue_decision(tmp_path, now="2026-12-02T13:00:00")


def test_nonoverlap_and_local_daily_gate(tmp_path, source):
    _freeze(tmp_path)
    _archive(tmp_path, source)
    assert ops.issue_decision(tmp_path, now="2026-12-02T20:00Z")["reason"] == "overlapping_target_window"
    assert ops.issue_decision(tmp_path, now="2026-12-03T13:14Z")["reason"] == "overlapping_target_window"
    assert ops.issue_decision(tmp_path, now="2026-12-03T13:46Z")["can_issue"]
    # Same Finnish calendar day with NO target overlap: another manual issue is still skipped.
    assert ops.issue_decision(tmp_path, now="2026-12-02T23:59Z")["reason"] == "overlapping_target_window"


def test_following_finland_calendar_day_is_eligible_when_nonoverlapping(tmp_path, source):
    _archive(tmp_path, source, "2026-12-02T00:02Z")
    # Past end of first 24-hour window but still Finland Dec 3 after first issue date Dec 2.
    assert ops.issue_decision(tmp_path, now="2026-12-03T01:00Z")["can_issue"]


def test_backup_model_and_two_archives_once(tmp_path, source, old_source):
    model = _freeze(tmp_path)
    new = _archive(tmp_path, source)
    older = _old_archive(tmp_path, old_source)
    originals = [p.read_bytes() for p in (model, new, older)]
    first = ops.backup_evidence(tmp_path, now="2026-12-03T12:00Z")
    assert first["new_backups"] == first["evidence_count"] == 3
    assert len(first["files"]) == 3
    assert all((tmp_path / item["backup"]).read_bytes() ==
               (tmp_path / item["source"]).read_bytes() for item in first["files"])
    second = ops.backup_evidence(tmp_path, now="2026-12-03T13:00Z")
    assert second["new_backups"] == 0
    assert [p.read_bytes() for p in (model, new, older)] == originals
    assert json.loads((tmp_path / ops.MANIFEST).read_text())["evidence_count"] == 3


def test_mismatching_backup_fails_without_overwrite(tmp_path, source):
    _freeze(tmp_path)
    _archive(tmp_path, source)
    ops.backup_evidence(tmp_path)
    archive_copy = next((tmp_path / ops.BACKUP_DIR / "learned_shadow_archive").glob("*.json"))
    archive_copy.write_bytes(b"corrupted backup")
    with pytest.raises(ValueError, match="Backup mismatch"):
        ops.backup_evidence(tmp_path)
    assert archive_copy.read_bytes() == b"corrupted backup"


def test_mutated_source_archived_snapshot_detected_before_copy(tmp_path, source):
    _freeze(tmp_path)
    archive = _archive(tmp_path, source)
    ops.backup_evidence(tmp_path)
    payload = json.loads(archive.read_text())
    payload["note"] = "tampered"
    archive.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="content changed"):
        ops.backup_evidence(tmp_path)


def test_archived_model_identity_mismatch_fails_closed(tmp_path, source):
    _freeze(tmp_path)
    snap = learned.build_snapshot(source, "2026-12-02T13:34:11Z", _model(), "d" * 64)
    learned.archive_snapshot(tmp_path, snap)
    with pytest.raises(ValueError, match="different frozen model"):
        ops.backup_evidence(tmp_path)
    assert ops.current_status(tmp_path)["decision"]["reason"] == "archived_model_hash_mismatch"


def test_changed_frozen_model_fails_closed(tmp_path):
    model = _freeze(tmp_path)
    ops.backup_evidence(tmp_path)
    changed = json.loads(model.read_text())
    changed["weights"][0] += .1
    model.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Backup mismatch"):
        ops.backup_evidence(tmp_path)


def test_missing_frozen_model_prohibits_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="do NOT refreeze"):
        ops.backup_evidence(tmp_path)


def test_lock_fails_closed(tmp_path):
    _freeze(tmp_path)
    lock = tmp_path / ops.LOCK
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("already running")
    with pytest.raises(RuntimeError, match="already running"):
        ops.run_cycle(tmp_path, refresh=lambda _: None)
    assert lock.read_text() == "already running"
    assert not list((tmp_path / ops.RUNS_DIR).glob("*.json")) if (tmp_path / ops.RUNS_DIR).exists() else True


def test_network_failure_logs_but_does_not_issue(tmp_path, source):
    _freeze(tmp_path)
    def fail(_):
        raise ConnectionError("Fingrid unreachable")
    with pytest.raises(ConnectionError, match="unreachable"):
        ops.run_cycle(tmp_path, refresh=fail, now="2026-12-02T13:34Z")
    assert not (tmp_path / learned.ARCHIVE).exists()
    assert not (tmp_path / ops.LOCK).exists()
    logs = list((tmp_path / ops.RUNS_DIR).glob("*.json"))
    assert len(logs) == 1
    entry = json.loads(logs[0].read_text())
    assert entry["status"] == "failed" and entry["refresh"] == "not_run"
    assert "Fingrid unreachable" in entry["error"]


def _fake_refresh(root):
    # Synthetic observations for offline tests only; real runner always calls Fingrid.
    source = _demand("2026-11-06", "2026-12-08")
    atomic_csv(root / LIVE_CSV, source.loc[source["timestamp_utc"] <= pd.Timestamp("2026-12-04T00:00Z")])


def test_verify_only_refreshes_scores_but_does_not_issue(tmp_path):
    _freeze(tmp_path)
    result = ops.run_cycle(tmp_path, refresh=_fake_refresh, issue=False, now="2026-12-02T13:34Z")
    assert result["status"] == "ok"
    assert result["issue"] == "disabled_by_verify_only"
    assert result["learned_verified"] == 0
    assert not (tmp_path / learned.ARCHIVE).exists()
    assert (tmp_path / ops.RUNS_DIR).is_dir()
    assert (tmp_path / ops.MANIFEST).exists()
    assert not (tmp_path / ops.LOCK).exists()


def test_full_cycle_issues_once_and_repeated_call_skips(tmp_path, source, monkeypatch):
    _freeze(tmp_path)
    monkeypatch.setattr("gridwise.forward.combined_demand", lambda _root: source)
    initial = ops.run_cycle(tmp_path, refresh=_fake_refresh, now="2026-12-02T13:34:11Z")
    assert initial["status"] == "ok" and initial["issue"] == "issued"
    assert initial["backed_up_count"] == 3  # frozen model + original + prospective cautious sidecar
    assert len(learned.archived_snapshots(tmp_path)) == 1
    assert (tmp_path / initial["archive_path"]).exists()
    repeat = ops.run_cycle(tmp_path, refresh=_fake_refresh, now="2026-12-02T14:00Z")
    assert repeat["issue"].startswith("skipped_")
    assert len(learned.archived_snapshots(tmp_path)) == 1
    assert len(list((tmp_path / ops.RUNS_DIR).glob("*.json"))) == 2
    assert json.loads((tmp_path / ops.MANIFEST).read_text())["evidence_count"] == 3
    assert not (tmp_path / ops.LOCK).exists()


def test_issue_failure_keeps_prev_evidence_and_logs(tmp_path, source, monkeypatch):
    _freeze(tmp_path)
    prior = _archive(tmp_path, source, "2026-12-02T13:34:11Z")
    before = prior.read_bytes()
    stale = source.loc[source["timestamp_utc"] < pd.Timestamp("2026-12-03T00:00Z")]
    monkeypatch.setattr("gridwise.forward.combined_demand", lambda _root: stale)
    # Later safe day but synthetic data is stale by then; should fail without editing old archives.
    with pytest.raises(ValueError, match="too old"):
        ops.run_cycle(tmp_path, refresh=_fake_refresh, now="2026-12-05T13:34Z")
    assert prior.read_bytes() == before
    assert len(learned.archived_snapshots(tmp_path)) == 1
    logs = list((tmp_path / ops.RUNS_DIR).glob("*.json"))
    assert len(logs) == 1
    assert json.loads(logs[0].read_text())["status"] == "failed"


def test_power_shell_script_exists_and_is_opt_in():
    from gridwise.refresh import ROOT
    script = ROOT / "scripts/run-shadow-ops.ps1"
    assert script.exists()
    data = script.read_text()
    assert "-m gridwise.shadow_retry run --attempts 3 --delay-minutes 10" in data
    assert "Register-ScheduledTask" not in data
    assert "data\\live" in data
