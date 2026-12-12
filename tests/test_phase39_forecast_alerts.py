"""Phase39: paired-only alerts, no retrospective correction or worker invocation."""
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

from gridwise import (forecast_alerts as fa, cautious_timeline as ct,
                      guarded_candidate as gc, learned_shadow as learned,
                      shadow_overview)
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
def evidence(tmp_path):
    dates = pd.date_range("2026-11-05", "2026-12-11", freq="15min", inclusive="left", tz="UTC")
    n = np.arange(len(dates))
    demand = pd.DataFrame({"timestamp_utc": dates,
                           "demand_mw": 11000 + 500 * np.sin(n*2*np.pi/96) + .03*n})
    frozen = _frozen()
    model = tmp_path / learned.MODEL
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(json.dumps(frozen), encoding="utf-8")
    digest = hashlib.sha256(learned._canonical(frozen)).hexdigest()
    times = ("2026-12-02T13:34:11Z", "2026-12-04T13:34:11Z",
             "2026-12-06T13:34:11Z", "2026-12-08T13:34:11Z")
    for i, stamp in enumerate(times):
        doc = learned.build_snapshot(demand, stamp, frozen, digest)
        learned.archive_snapshot(tmp_path, doc)
        if i in (1, 3):
            sidecar = gc.create_sidecar(doc, gc._hash(doc),
                                        issued_at=pd.Timestamp(doc["issued_at_utc"]) + timedelta(minutes=1))
            gc.archive_sidecar(tmp_path, sidecar, doc, gc._hash(doc))
    store = tmp_path / LIVE_CSV
    store.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(store, demand.loc[demand.timestamp_utc <= pd.Timestamp("2026-12-08T13:30Z")])
    shadow_overview.build_report(tmp_path, as_of=NOW)
    gc.build_evaluation(tmp_path, as_of=NOW, write=True)
    ct.build_report(tmp_path, at=NOW, write=True)
    return tmp_path


def _issue(i, *, done=True, method_delta=30, learned_delta=-20, baseline=400, bias=10):
    return {"forecast_id": f"f{i}", "issued_at_utc": f"2026-12-{i+1:02d}T12:00:00+00:00",
            "status": "complete" if done else "partial", "matched_targets": 96 if done else 55,
            "included": done,
            "mae_mw": {"uncorrected": baseline, "learned": baseline+learned_delta,
                       "cautious": baseline+method_delta} if done else None,
            "bias_mw": {"uncorrected": bias, "learned": bias+12} if done else None,
            "delta_vs_uncorrected_mw": {"learned": learned_delta,
                                        "cautious": method_delta} if done else None}


def test_report_reconciles_real_fixture_and_excludes_partial(evidence):
    report = fa.build_report(evidence, at=NOW)
    fa.validate_report(report)
    assert report["status"] == "current"
    assert report["summary"]["completed_issuances"] == 1
    assert report["summary"]["pending_or_excluded_issuances"] == 2
    assert report["summary"]["missing_sidecars"] == 1
    assert len(report["issues"]) == 3
    assert all(not a["forecast_id"] == report["issues"][-1]["forecast_id"] for a in report["alerts"])
    assert any(a["category"] == "missing_sidecar" for a in report["alerts"])
    assert report["deployment_authorized"] is False


def test_status_is_read_only_and_report_writes_only_saved_alerts(evidence):
    before = {p.relative_to(evidence).as_posix():p.read_bytes()
              for p in evidence.rglob('*') if p.is_file()}
    fa.build_report(evidence,at=NOW,write=False)
    assert not (evidence/fa.REPORT).exists()
    report=fa.build_report(evidence,at=NOW,write=True)
    assert (evidence/fa.REPORT).exists()
    assert all((evidence/path).read_bytes() == blob for path,blob in before.items())
    assert json.loads((evidence/fa.REPORT).read_text()) == report


def test_high_mae_signed_bias_harmful_delta_and_missing_sidecar():
    issues=[_issue(1,baseline=1101,bias=705,method_delta=170,learned_delta=210)]
    missing={"forecast_id":"lost", "issued_at_utc":"2026-12-03T12:00:00+00:00",
             "status":"missing_sidecar", "included":False, "matched_targets":96,
             "mae_mw":None, "bias_mw":None, "delta_vs_uncorrected_mw":None}
    issues.append(missing)
    alerts=fa.derive_alerts(issues)
    assert sum(a['category']=='high_mae' for a in alerts) == 3
    assert sum(a['category']=='large_signed_bias' for a in alerts) == 2
    assert sum(a['category']=='harmful_correction' for a in alerts) == 2
    assert sum(a['category']=='missing_sidecar' for a in alerts) == 1
    assert not any(a['category']=='large_signed_bias' and a['method']=='cautious' for a in alerts)


def test_partial_does_not_trigger_large_error_and_no_hindsight():
    r=_issue(1,done=False)
    assert fa.derive_alerts([r])==[]
    r['mae_mw']={"uncorrected":2000}
    with pytest.raises(ValueError,match="Incomplete"):
        report={"schema_version":1,"kind":"prospective_forecast_alerts","status":"current",
                "policy":fa.POLICY,"deployment_authorized":False,
                "generated_at_utc":NOW,"phase38_sha256":"a"*64,"phase28_sha256":"b"*64,
                "phase36_sha256":"c"*64,
                "issues":[r],"alerts":[],"summary":{}}
        fa.validate_report(report)


def test_three_last_completed_losses_trigger_single_repeat_alert():
    rows=[_issue(i,method_delta=10,learned_delta=-4) for i in (1,2,3)]
    alerts=fa.derive_alerts(rows)
    repeated=[a for a in alerts if a['category']=='repeated_underperformance']
    assert len(repeated)==1 and repeated[0]['method']=='cautious'
    assert repeated[0]['observed_mw']==10
    rows[-1]=_issue(3,method_delta=-1,learned_delta=-4)
    assert not any(a['category']=='repeated_underperformance' for a in fa.derive_alerts(rows))


def test_minimum_threshold_inclusive_and_negative_bias_counts():
    r=_issue(2, baseline=1000, bias=-612, method_delta=150, learned_delta=-100)
    found=fa.derive_alerts([r])
    assert any(a['category']=='high_mae' and a['method']=='uncorrected' for a in found)
    assert any(a['category']=='large_signed_bias' and a['method']=='uncorrected' for a in found)
    assert any(a['category']=='harmful_correction' and a['method']=='cautious' for a in found)


def test_phase38_tamper_fails_closed(evidence):
    p=evidence/fa.TIMELINE
    report=json.loads(p.read_text())
    report['issuances'][0]['mae_mw']['cautious']+=100
    p.write_text(json.dumps(report),encoding='utf-8')
    with pytest.raises(ValueError,match='score|delta|Cautious'):
        fa.build_report(evidence,at=NOW)


def test_phase28_hash_change_fails_closed(evidence):
    p=evidence/fa.OVERVIEW
    p.write_bytes(p.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='hashes'):
        fa.build_report(evidence,at=NOW)


def test_phase36_change_fails_closed(evidence):
    p=evidence/ct.CANDIDATE
    p.write_bytes(p.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='Phase 36 source'):
        fa.build_report(evidence,at=NOW)


def test_measurement_change_fails_closed(evidence):
    p=evidence/fa.MEASUREMENTS
    p.write_bytes(p.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='Measured source'):
        fa.build_report(evidence,at=NOW)


def test_stale_report_is_labeled_not_current(evidence):
    result=fa.build_report(evidence,at="2026-12-12T12:00:00Z")
    assert result['status']=='stale_evidence'
    with pytest.raises(ValueError,match='chronology'):
        fa.build_report(evidence,at='2026-12-01T12:00:00Z')


def test_cannot_tamper_alerts_counts_and_scored_deltas(evidence):
    report=fa.build_report(evidence,at=NOW)
    broken=copy.deepcopy(report)
    broken['summary']['warnings']+=1
    with pytest.raises(ValueError,match='summary'):fa.validate_report(broken)
    broken=copy.deepcopy(report)
    broken['alerts']=[]
    with pytest.raises(ValueError,match='Alert records'):fa.validate_report(broken)
    broken=copy.deepcopy(report)
    broken['issues'][0]['delta_vs_uncorrected_mw']['cautious']+=100
    with pytest.raises(ValueError,match='difference'):fa.validate_report(broken)
    broken=copy.deepcopy(report)
    broken['deployment_authorized']=True
    with pytest.raises(ValueError,match='Invalid prospective'):fa.validate_report(broken)


def test_saved_api_provenance_no_scoring_and_demo_mode(evidence,monkeypatch):
    monkeypatch.delenv('GRIDWISE_DEMO_MODE',raising=False)
    client=TestClient(create_app(evidence))
    assert client.get('/api/forecast-alerts').json()['status']=='not_run'
    fa.build_report(evidence,at=NOW,write=True)
    response=client.get('/api/forecast-alerts')
    assert response.status_code==200
    assert response.json()['kind']=='prospective_forecast_alerts'
    assert response.json()['summary']['completed_issuances']==1
    (evidence/ct.CANDIDATE).write_bytes((evidence/ct.CANDIDATE).read_bytes()+b'\n')
    assert client.get('/api/forecast-alerts').status_code==503
    monkeypatch.setenv('GRIDWISE_DEMO_MODE','1')
    assert client.get('/api/forecast-alerts').json()['status']=='not_available_in_public_demo'


def test_scheduler_and_dashboard_wired_after_phase38():
    root=Path(__file__).resolve().parents[1]
    script=(root/'scripts/run-shadow-ops.ps1').read_text(encoding='utf-8')
    assert script.index('gridwise.cautious_timeline report')<script.index('gridwise.forecast_alerts report')
    assert 'if ($alertsExit -ne 0)' in script
    assert 'gridwise.shadow_retry run' in script
    page=(root/'src/gridwise/dashboard/index.html').read_text(encoding='utf-8')
    js=(root/'src/gridwise/dashboard/app.js').read_text(encoding='utf-8')
    assert 'alerts-facts' in page and 'alerts-list' in page
    assert '/api/forecast-alerts' in js and 'updateForecastAlerts' in js


def test_empty_candidate_trial_is_valid_without_alerts(evidence):
    for p in (evidence/gc.ARCHIVE).glob('*.json'):p.unlink()
    gc.build_evaluation(evidence,as_of=NOW,write=True)
    ct.build_report(evidence,at=NOW,write=True)
    report=fa.build_report(evidence,at=NOW)
    assert report['summary']['completed_issuances']==0
    assert report['alerts']==[]
    fa.validate_report(report)
