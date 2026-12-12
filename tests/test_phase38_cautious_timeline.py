"""Phase38: only sealed same-day candidate sidecars can influence paired history."""
from __future__ import annotations

import copy
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from gridwise import (cautious_timeline as ct, guarded_candidate as gc,
                      learned_shadow as learned, shadow_overview)
from gridwise.api import create_app
from gridwise.refresh import LIVE_CSV, atomic_csv
from gridwise.residual_regression import ISSUE_FEATURES

NOW = "2026-12-08T14:40:00Z"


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


@pytest.fixture
def archive(tmp_path):
    dates = pd.date_range("2026-11-05", "2026-12-11", freq="15min", inclusive="left", tz="UTC")
    n = np.arange(len(dates))
    demand = pd.DataFrame({"timestamp_utc": dates,
                           "demand_mw": 11000+500*np.sin(n*2*np.pi/96)+.03*n})
    frozen = _frozen()
    model = tmp_path / learned.MODEL
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(json.dumps(frozen), encoding="utf-8")
    digest = hashlib.sha256(learned._canonical(frozen)).hexdigest()
    original_times = ("2026-12-02T13:34:11Z", "2026-12-04T13:34:11Z",
                      "2026-12-06T13:34:11Z", "2026-12-08T13:34:11Z")
    for i, stamp in enumerate(original_times):
        doc = learned.build_snapshot(demand, stamp, frozen, digest)
        learned.archive_snapshot(tmp_path, doc)
        if i in (1, 3):
            sidecar = gc.create_sidecar(doc, gc._hash(doc),
                                        issued_at=pd.Timestamp(doc["issued_at_utc"])+timedelta(minutes=1))
            gc.archive_sidecar(tmp_path, sidecar, doc, gc._hash(doc))
    # The last issuance is still pending, earlier ones have 96 measured targets.
    store = tmp_path / LIVE_CSV
    store.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(store, demand.loc[demand.timestamp_utc <= pd.Timestamp("2026-12-08T13:30Z")])
    overview = shadow_overview.build_report(tmp_path, as_of=NOW)
    gc.build_evaluation(tmp_path, as_of=NOW, write=True)
    return tmp_path, overview


def _source_and_build(archive, *, write=False):
    root, _ = archive
    return ct.build_report(root, at=NOW, write=write)


def test_paired_trial_no_old_backfill_pending_and_missing_sidecar(archive):
    report = _source_and_build(archive)
    ct.validate_report(report)
    assert report["status"] == "current"
    assert report["historical_original_issuances_excluded"] == 1
    assert report["archived_candidate_issuances"] == 2
    assert report["completed_independent_issuances"] == 1
    assert report["missing_sidecars_after_start"] == 1
    assert report["pending_or_excluded_issuances"] == 2
    assert [r["status"] for r in report["issuances"]] == ["complete", "missing_sidecar", "pending"]
    assert report["deployment_authorized"] is False
    for p in report["comparisons"]:
        assert p["completed_issuances"] == 1
        assert p["wins"]+p["losses"]+p["ties"] == 1
        assert p["series"][1]["delta_mae_mw"] is None
        assert p["series"][2]["delta_mae_mw"] is None
        assert p["series"][2]["running_mean_delta_mae_mw"] == p["series"][0]["running_mean_delta_mae_mw"]
    assert all(r["mae_mw"] is None for r in report["issuances"][1:])


def test_report_mode_only_writes_report_and_status_is_read_only(archive):
    root, _ = archive
    before = {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert not (root/ct.REPORT).exists()
    report = _source_and_build(archive, write=True)
    assert (root/ct.REPORT).exists()
    assert ct.build_report(root, at=NOW) == report
    assert all((root/key).read_bytes() == value for key, value in before.items())


def test_report_fails_for_tampered_phase36_score_and_policy(archive):
    root, _ = archive
    f = root/ct.CANDIDATE
    original = json.loads(f.read_text())
    changed = copy.deepcopy(original)
    changed["issuances"][0]["delta_vs_learned_mw"] += 100
    f.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="paired scores"): ct.build_report(root,at=NOW)
    changed = copy.deepcopy(original)
    changed["policy"]["maximum_absolute_offset_mw"] = 200
    f.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="policy"): ct.build_report(root,at=NOW)


def test_rejects_missing_candidate_hiding_and_unauthorized_backfill(archive):
    root, _ = archive
    f = root/ct.CANDIDATE
    original = json.loads(f.read_text())
    changed = copy.deepcopy(original)
    changed["summary"]["missing_candidate_since_trial_start"] = 0
    f.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="missing sidecar counts"): ct.build_report(root,at=NOW)
    changed = copy.deepcopy(original)
    changed["issuances"][0]["issued_at_utc"] = "2026-12-01T10:00:00+00:00"
    f.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="issuance mismatch"): ct.build_report(root,at=NOW)


def test_measurement_change_fails_closed(archive):
    root,_ = archive
    (root/ct.MEASUREMENTS).write_bytes((root/ct.MEASUREMENTS).read_bytes()+b"\n")
    with pytest.raises(ValueError,match="Measured source"): ct.build_report(root,at=NOW)


def test_cumulative_or_delta_tamper_rejected(archive):
    report = _source_and_build(archive)
    broken = copy.deepcopy(report)
    broken["comparisons"][0]["series"][0]["running_mean_delta_mae_mw"] += 100
    with pytest.raises(ValueError,match="Cumulative"): ct.validate_report(broken)
    broken = copy.deepcopy(report)
    broken["comparisons"][0]["series"][0]["delta_mae_mw"] += 100
    with pytest.raises(ValueError,match="delta"): ct.validate_report(broken)
    broken = copy.deepcopy(report)
    broken["deployment_authorized"] = True
    with pytest.raises(ValueError,match="unapproved"): ct.validate_report(broken)


def test_stale_report_and_future_timestamp(archive):
    root, _ = archive
    stale = ct.build_report(root,at="2026-12-12T14:40:00Z")
    assert stale["status"] == "stale_evidence"
    with pytest.raises(ValueError, match="chronology"):
        ct.build_report(root,at="2026-12-01T14:40:00Z")


def test_api_saved_only_and_detects_changes(archive,monkeypatch):
    root,_ = archive
    monkeypatch.delenv("GRIDWISE_DEMO_MODE", raising=False)
    client=TestClient(create_app(root))
    assert client.get("/api/cautious-timeline").json()["status"] == "not_run"
    _source_and_build(archive, write=True)
    response=client.get("/api/cautious-timeline")
    assert response.status_code == 200 and response.json()["kind"] == "cautious_candidate_timeline"
    assert response.json()["completed_independent_issuances"] == 1
    assert "report_stale" in response.json()
    assert len(list((root / learned.ARCHIVE).glob('*.json'))) == 4
    (root/ct.CANDIDATE).write_bytes((root/ct.CANDIDATE).read_bytes()+b'\n')
    assert client.get("/api/cautious-timeline").status_code == 503


def test_api_public_demo_never_exposes_candidate_evidence(archive,monkeypatch):
    root,_ = archive
    _source_and_build(archive,write=True)
    monkeypatch.setenv("GRIDWISE_DEMO_MODE", "1")
    assert TestClient(create_app(root)).get('/api/cautious-timeline').json()['status'] == 'not_available_in_public_demo'


def test_scheduler_phase38_is_after_phase36_and_reuses_existing_task():
    root = Path(__file__).resolve().parents[1]
    script=(root/'scripts/run-shadow-ops.ps1').read_text(encoding='utf-8')
    assert script.index('gridwise.guarded_candidate report') < script.index('gridwise.cautious_timeline report')
    assert 'if ($cautiousTimelineExit -ne 0)' in script
    assert 'gridwise.shadow_retry run' in script
    index=(root/'src/gridwise/dashboard/index.html').read_text(encoding='utf-8')
    js=(root/'src/gridwise/dashboard/app.js').read_text(encoding='utf-8')
    assert 'cautious-daily' in index and 'cautious-cumulative' in index
    assert '/api/cautious-timeline' in js and 'updateCautiousTimeline' in js


def test_no_candidate_sidecars_does_not_invent_backfilled_results(archive):
    root,_=archive
    for f in (root/gc.ARCHIVE).glob('*.json'): f.unlink()
    # Phase36 report recomputed from originals, now with no sidecars.
    gc.build_evaluation(root,as_of=NOW,write=True)
    result=ct.build_report(root,at=NOW)
    ct.validate_report(result)
    assert result['trial_started_at_utc'] is None
    assert result['issuances'] == []
    assert result['archived_candidate_issuances'] == 0
    assert all(x['mean_delta_mae_mw'] is None for x in result['comparisons'])
