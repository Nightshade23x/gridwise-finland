"""Phase 30 passive monitoring: no new issuance, data downloads, or archive mutation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from gridwise import learned_shadow as learned
from gridwise import shadow_ops as ops
from gridwise import shadow_health as health
from gridwise import shadow_overview as overview
from gridwise.api import create_app
from gridwise.refresh import LIVE_CSV, STATUS_JSON, atomic_csv, atomic_json
from gridwise.residual_regression import ISSUE_FEATURES

NOW = datetime(2026, 12, 3, 14, 50, tzinfo=timezone.utc)
ISSUED = "2026-12-02T13:34:11Z"


def _demand():
    timestamps = pd.date_range("2026-11-05T00:00Z", "2026-12-03T14:30Z", freq="15min")
    ticks = np.arange(len(timestamps))
    return pd.DataFrame({"timestamp_utc": timestamps,
                         "demand_mw": 10500 + 400 * np.sin(ticks * 2 * np.pi / 96)})


def _model():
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
def source():
    return _demand()


def _setup(root: Path, source, *, back_up=True, run=True, show_overview=True):
    model = root / learned.MODEL
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(json.dumps(_model()), encoding="utf-8")
    snap = learned.build_snapshot(source, ISSUED, _model(),
                                  hashlib.sha256(learned._canonical(_model())).hexdigest())
    archived = learned.archive_snapshot(root, snap)
    atomic_csv(root / LIVE_CSV, source)
    atomic_json(root / STATUS_JSON, {"status": "ok", "last_7_days": {"missing_slots": 0}})
    if back_up:
        ops.backup_evidence(root, now=NOW)
    if run:
        logs = root / ops.RUNS_DIR
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "successful.json").write_text(json.dumps({
            "kind": "shadow_ops_run", "status": "ok",
            "started_at_utc": (NOW - timedelta(hours=1)).isoformat()}))
    if show_overview:
        overview.build_report(root, as_of=NOW)
    return archived


def _index(report):
    return {c["id"]: c for c in report["checks"]}


def test_fully_backed_up_case_is_healthy_and_read_only(tmp_path, source):
    archived = _setup(tmp_path, source)
    files = [archived, tmp_path / learned.MODEL, tmp_path / LIVE_CSV,
             tmp_path / ops.MANIFEST, tmp_path / overview.REPORT]
    before = {str(f): f.read_bytes() for f in files}
    result = health.build_report(tmp_path, as_of=NOW)
    health.validate_report(result)
    assert result["status"] == "healthy"
    assert set(_index(result)) == {"provenance", "backups", "measurements", "runs",
                                   "locks", "issuance", "evaluation"}
    assert result["summary"]["completed_learned"] == 1
    assert result["summary"]["completed_level_shift"] == 0
    assert result["summary"]["frozen_model_sha256"] == learned.read_model(tmp_path)[1]
    assert {str(f): f.read_bytes() for f in files} == before
    assert not (tmp_path / health.REPORT).exists()  # passive status never saves


def test_missing_model_reports_blocked_not_exception(tmp_path):
    result = health.build_report(tmp_path, as_of=NOW)
    assert result["status"] == "blocked"
    assert _index(result)["provenance"]["status"] == "critical"
    assert _index(result)["measurements"]["status"] == "critical"
    assert not list(tmp_path.iterdir())


def test_missing_backups_are_warnings_and_do_not_create_copies(tmp_path, source):
    _setup(tmp_path, source, back_up=False)
    result = health.build_report(tmp_path, as_of=NOW)
    assert result["status"] == "attention"
    assert _index(result)["backups"]["status"] == "warning"
    assert not (tmp_path / ops.BACKUP_DIR).exists()


def test_tampered_backup_is_critical_without_repair(tmp_path, source):
    _setup(tmp_path, source)
    destination = tmp_path / ops.BACKUP_DIR / "learned_shadow_frozen_model.json"
    destination.write_text("invalid backup", encoding="utf-8")
    output = health.build_report(tmp_path, as_of=NOW)
    assert _index(output)["backups"]["status"] == "critical"
    assert output["status"] == "blocked"
    assert destination.read_text() == "invalid backup"


def test_tampered_archived_snapshot_detected_without_rewrite(tmp_path, source):
    archive = _setup(tmp_path, source)
    archive.write_text(archive.read_text().replace('"schema_version":1', '"schema_version":2'))
    output = health.build_report(tmp_path, as_of=NOW)
    assert output["status"] == "blocked"
    assert _index(output)["provenance"]["status"] == "critical"


def test_fingrid_freshness_severity_is_age_based(tmp_path, source):
    _setup(tmp_path, source)
    warning = health.build_report(tmp_path, as_of=NOW + timedelta(hours=5))
    assert _index(warning)["measurements"]["status"] == "warning"
    critical = health.build_report(tmp_path, as_of=NOW + timedelta(hours=9))
    assert _index(critical)["measurements"]["status"] == "critical"


def test_failed_refresh_is_exposed_without_marking_data_old(tmp_path, source):
    _setup(tmp_path, source)
    atomic_json(tmp_path / STATUS_JSON, {"status": "failed", "last_7_days": {"missing_slots": 0}})
    output = health.build_report(tmp_path, as_of=NOW)
    assert _index(output)["measurements"]["status"] == "warning"


def test_last_audit_failed_warning_and_stale_lock_critical(tmp_path, source):
    _setup(tmp_path, source)
    logs = tmp_path / ops.RUNS_DIR
    (logs / "failed.json").write_text(json.dumps({
        "kind": "shadow_ops_run", "status": "failed",
        "started_at_utc": (NOW - timedelta(minutes=5)).isoformat()}))
    out = health.build_report(tmp_path, as_of=NOW)
    assert _index(out)["runs"]["status"] == "warning"
    lock = tmp_path / ops.LOCK
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("pid=0", encoding="utf-8")
    from os import utime
    old = (NOW - timedelta(hours=3)).timestamp()
    utime(lock, (old, old))
    result = health.build_report(tmp_path, as_of=NOW)
    assert _index(result)["locks"]["status"] == "critical"
    assert lock.read_text() == "pid=0"


def test_eligible_issuance_gap_is_not_mislabeled_scheduler_failure(tmp_path, source):
    _setup(tmp_path, source)
    t = NOW + timedelta(hours=7)
    out = health.build_report(tmp_path, as_of=t)
    assert _index(out)["issuance"]["status"] == "warning"
    assert "not proof of scheduler failure" in _index(out)["issuance"]["message"]
    assert _index(out)["issuance"]["details"]["can_issue"]


def test_overview_stale_measurements_and_bad_report(tmp_path, source):
    _setup(tmp_path, source)
    path = tmp_path / LIVE_CSV
    path.write_text(path.read_text() + "2026-12-03T14:45:00+00:00,10000\n")
    report = health.build_report(tmp_path, as_of=NOW)
    assert _index(report)["evaluation"]["status"] == "warning"
    prior = json.loads((tmp_path / overview.REPORT).read_text())
    prior["cohorts"] = []
    (tmp_path / overview.REPORT).write_text(json.dumps(prior))
    fail = health.build_report(tmp_path, as_of=NOW)
    assert _index(fail)["evaluation"]["status"] == "critical"


def test_saved_health_validation_rejects_mismatched_severity(tmp_path, source):
    _setup(tmp_path, source)
    good = health.build_report(tmp_path, as_of=NOW)
    good["status"] = "blocked"
    with pytest.raises(ValueError, match="severity"):
        health.validate_report(good)


def test_api_health_report_validation_and_missing_guidance(tmp_path, source):
    _setup(tmp_path, source)
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/shadow-health").json()["status"] == "not_run"
    health_report = health.build_report(tmp_path, as_of=NOW)
    atomic_json(tmp_path / health.REPORT, health_report)
    response = client.get("/api/shadow-health")
    assert response.status_code == 200 and response.json()["status"] == "healthy"
    assert "health-checks" in client.get("/").text
    assert "updateShadowHealth" in client.get("/static/app.js").text
    report = json.loads((tmp_path / health.REPORT).read_text())
    report["checks"][0]["status"] = "critical"
    atomic_json(tmp_path / health.REPORT, report)
    assert client.get("/api/shadow-health").status_code == 503


def test_api_no_worker_imports_and_public_demo_guard(tmp_path, source, monkeypatch):
    import builtins
    _setup(tmp_path, source)
    atomic_json(tmp_path / health.REPORT, health.build_report(tmp_path, as_of=NOW))
    client = TestClient(create_app(tmp_path))
    original = builtins.__import__

    def no_workers(name, *args, **kwargs):
        if name.endswith(("shadow_ops", "learned_shadow", "level_shift_shadow", "lightgbm")):
            raise ModuleNotFoundError("Workers must not run inside the dashboard server")
        return original(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=no_workers):
        assert client.get("/api/shadow-health").status_code == 200
    monkeypatch.setenv("GRIDWISE_DEMO_MODE", "1")
    assert client.get("/api/shadow-health").json()["status"] == "not_available_in_public_demo"


def test_main_status_is_read_only_and_report_only_writes_report(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["shadow_health", "status", "--root", str(tmp_path)])
    health.main()
    assert "blocked" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(sys, "argv", ["shadow_health", "report", "--root", str(tmp_path)])
    health.main()
    assert "Saved:" in capsys.readouterr().out
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [
        "data/live/shadow_health.json"]


def test_strict_check_has_nonzero_exit_for_attention(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["shadow_health", "status", "--root", str(tmp_path), "--strict"])
    with pytest.raises(SystemExit) as exc:
        health.main()
    assert exc.value.code == 2


def test_optional_windows_script_recalculates_health_after_attempt():
    from gridwise.refresh import ROOT
    entry = (ROOT / "scripts/run-shadow-ops.ps1").read_text(encoding="utf-8")
    assert "-m gridwise.shadow_retry run --attempts 3 --delay-minutes 10" in entry
    assert "-m gridwise.shadow_health report" in entry
    assert "Register-ScheduledTask" not in entry
    assert entry.index("-m gridwise.shadow_health report") > entry.index("-m gridwise.shadow_retry run --attempts 3 --delay-minutes 10")
