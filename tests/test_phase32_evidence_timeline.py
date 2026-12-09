"""Phase 32 longitudinal presentation and source consistency regression tests."""
from __future__ import annotations

import copy
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

from gridwise import evidence_timeline as timeline
from gridwise.api import create_app

NOW = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)


def _rows_and_summary(*, pending=True):
    pairs = timeline.COMPARISONS
    rows = []
    cohorts = []
    for cohort, comparisons in pairs.items():
        start = datetime(2026, 12, 1 if cohort == 'learned' else 1, 13, tzinfo=timezone.utc)
        n = 3 if pending and cohort == 'learned' else 2
        for index in range(n):
            issue = (start + timedelta(days=index)).isoformat()
            forecast_id = hashlib.sha256(f'{cohort}:{index}'.encode()).hexdigest()[:20]
            included = index < 2
            metrics = {'uncorrected': 450 + 30*index, 'corrected': 470 + (50 if index else -70),
                       'six_hour': 430 + 60*index, 'learned': 420 + 25*index}
            for candidate, reference in comparisons:
                delta = metrics[candidate] - metrics[reference]
                rows.append({
                    'cohort': cohort, 'forecast_id': forecast_id,
                    'issued_at_utc': issue, 'status': 'complete' if included else 'pending',
                    'matched_targets': '96' if included else '0', 'nonoverlapping': 'True',
                    'included_in_statistics': 'True' if included else 'False',
                    'excluded_reason': '' if included else 'not_complete_pending',
                    'candidate': candidate, 'reference': reference,
                    'candidate_mae_mw': str(metrics[candidate]) if included else '',
                    'reference_mae_mw': str(metrics[reference]) if included else '',
                    'delta_mae_mw': str(delta) if included else '',
                })
        comp_summary = []
        for candidate, reference in comparisons:
            entries = [r for r in rows if r['cohort'] == cohort and r['candidate'] == candidate and
                       r['reference'] == reference and r['included_in_statistics'] == 'True']
            values = [float(r['delta_mae_mw']) for r in entries]
            cmae = [float(r['candidate_mae_mw']) for r in entries]
            rmae = [float(r['reference_mae_mw']) for r in entries]
            comp_summary.append({
                'candidate': candidate, 'reference': reference, 'issuances': 2,
                'wins': sum(x < 0 for x in values), 'losses': sum(x > 0 for x in values),
                'ties': sum(x == 0 for x in values),
                'candidate_mean_mae_mw': sum(cmae)/2,
                'reference_mean_mae_mw': sum(rmae)/2,
                'mean_delta_mae_mw': sum(values)/2, 'assessment': 'insufficient_evidence',
                'exploratory_block_bootstrap_95_interval_mw': None,
            })
        cohorts.append({
            'id': cohort, 'issuances_archived': n, 'completed_independent_issuances': 2,
            'overlaps_excluded': 0, 'incomplete_or_pending_issuances': n-2,
            'minimum_issuances_for_exploratory_interval': 30,
            'comparisons': comp_summary,
        })
    summary = {
        'schema_version': 1, 'kind': 'prospective_evidence_quality', 'status': 'current',
        'generated_at_utc': (NOW - timedelta(minutes=5)).isoformat(),
        'deployment_authorized': False,
        'measurement_source_sha256': hashlib.sha256(b'example-demand').hexdigest(),
        'cohorts': cohorts,
    }
    return summary, rows


def _assemble(summary, rows, at=NOW):
    return timeline.assemble(summary, rows, as_of=at.isoformat(),
                             source_json_sha256='a'*64, source_csv_sha256='b'*64)


def _write(root, summary, rows):
    jp, cp = root/timeline.EVIDENCE_JSON, root/timeline.EVIDENCE_CSV
    jp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(summary), encoding='utf-8')
    with cp.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=timeline.DAILY_COLUMNS)
        writer.writeheader(); writer.writerows(rows)
    measurement=root/timeline.MEASUREMENTS
    measurement.parent.mkdir(parents=True, exist_ok=True)
    measurement.write_bytes(b'example-demand')


def test_two_completed_forecasts_and_one_pending_are_not_pooled():
    summary, rows=_rows_and_summary()
    r=_assemble(summary, rows)
    timeline.validate_report(r)
    assert r['deployment_authorized'] is False
    assert r['status']=='current'
    assert len(r['cohorts'])==2
    learned=r['cohorts'][1]
    assert learned['completed_independent_issuances']==2
    assert learned['pending_or_incomplete_issuances']==1
    assert learned['archived_issuances']==3
    comparison=learned['comparisons'][1]
    assert comparison['candidate']=='learned'
    assert len(comparison['series'])==3
    assert comparison['series'][0]['delta_mae_mw']==-30
    assert comparison['series'][1]['delta_mae_mw']==-35
    assert comparison['series'][1]['running_mean_delta_mae_mw']==-32.5
    assert comparison['series'][2]['delta_mae_mw'] is None
    assert comparison['series'][2]['running_mean_delta_mae_mw']==-32.5
    assert comparison['series'][2]['cumulative_wins']==2


def test_sorted_by_issued_at_even_when_csv_reversed():
    summary, rows=_rows_and_summary()
    r=_assemble(summary, list(reversed(rows)))
    for cohort in r['cohorts']:
        dates=[x['issued_at_utc'] for x in cohort['comparisons'][0]['series']]
        assert dates==sorted(dates)


def test_rejects_tampered_delta_and_summary_before_writing(tmp_path):
    summary, rows=_rows_and_summary()
    altered=copy.deepcopy(rows); altered[0]['delta_mae_mw']='-10000'
    with pytest.raises(ValueError,match='difference'):_assemble(summary, altered)
    altered=copy.deepcopy(summary); altered['cohorts'][1]['comparisons'][1]['mean_delta_mae_mw']=-1000
    with pytest.raises(ValueError,match='summary metric'):_assemble(altered, rows)
    assert not (tmp_path/timeline.REPORT).exists()


def test_rejects_duplicate_or_missing_pairwise_rows():
    summary, rows=_rows_and_summary()
    with pytest.raises(ValueError,match='Duplicate'):_assemble(summary, rows+rows[:1])
    with pytest.raises(ValueError,match='Missing paired'):_assemble(summary, rows[:-1])


def test_rejects_false_inclusion_and_hidden_partial_errors():
    summary, rows=_rows_and_summary()
    altered=copy.deepcopy(rows); altered[-1]['included_in_statistics']='True'
    with pytest.raises(ValueError,match='completeness'):_assemble(summary,altered)
    altered=copy.deepcopy(rows); altered[-1]['candidate_mae_mw']='10'
    with pytest.raises(ValueError,match='Excluded'):_assemble(summary,altered)


def test_rejects_mismatched_metadata_across_compared_methods():
    summary, rows=_rows_and_summary()
    altered=copy.deepcopy(rows)
    for r in altered:
        if r['cohort']=='learned' and r['candidate']=='six_hour':
            r['matched_targets']='95'; break
    with pytest.raises(ValueError,match='Included 24-hour'):_assemble(summary,altered)


def test_stale_evidence_marked_and_future_report_rejected():
    summary, rows=_rows_and_summary()
    r=_assemble(summary,rows,NOW+timedelta(days=2))
    assert r['status']=='stale_evidence'
    summary['status']='stale_overview'
    assert _assemble(summary,rows)['status']=='stale_evidence'
    with pytest.raises(ValueError, match='future'):_assemble(summary,rows,NOW-timedelta(days=1))


def test_empty_cohort_still_renders_without_inventing_scores():
    summary, rows=_rows_and_summary(pending=False)
    # A fully empty experiment still has the same pre-registered comparisons.
    summary['cohorts'][0].update(issuances_archived=0,completed_independent_issuances=0,
                                incomplete_or_pending_issuances=0)
    for c in summary['cohorts'][0]['comparisons']:
        c.update(issuances=0,wins=0,losses=0,ties=0,
                 mean_delta_mae_mw=None,candidate_mean_mae_mw=None,reference_mean_mae_mw=None)
    rows=[r for r in rows if r['cohort']=='learned']
    data=_assemble(summary,rows)
    assert data['cohorts'][0]['comparisons'][0]['mean_delta_mae_mw'] is None
    assert data['cohorts'][0]['comparisons'][0]['series']==[]


def test_status_is_read_only_report_writes_only_diagnostic(tmp_path):
    summary, rows=_rows_and_summary()
    _write(tmp_path,summary,rows)
    initial={p.relative_to(tmp_path).as_posix():p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    result=timeline.build_report(tmp_path,as_of=NOW.isoformat())
    assert not (tmp_path/timeline.REPORT).exists()
    timeline.build_report(tmp_path,as_of=NOW.isoformat(),write=True)
    assert (tmp_path/timeline.REPORT).is_file()
    for rel,raw in initial.items():assert (tmp_path/rel).read_bytes()==raw
    assert timeline.build_report(tmp_path,as_of=NOW.isoformat())==result


def test_main_status_does_not_create_report(tmp_path, monkeypatch, capsys):
    summary, rows=_rows_and_summary()
    summary['generated_at_utc']=(datetime.now(timezone.utc)-timedelta(minutes=5)).isoformat()
    _write(tmp_path,summary,rows)
    monkeypatch.setattr(sys,'argv',['evidence_timeline','status','--root',str(tmp_path)])
    timeline.main()
    assert 'Phase 32 timeline: current' in capsys.readouterr().out
    assert not (tmp_path/timeline.REPORT).exists()
    monkeypatch.setattr(sys,'argv',['evidence_timeline','report','--root',str(tmp_path)])
    timeline.main()
    assert (tmp_path/timeline.REPORT).is_file()


def test_saved_report_validation_rejects_manipulated_cumulative_history():
    summary, rows=_rows_and_summary()
    valid=_assemble(summary,rows)
    broken=copy.deepcopy(valid)
    broken['cohorts'][1]['comparisons'][1]['series'][1]['running_mean_delta_mae_mw']=+100000
    with pytest.raises(ValueError,match='cumulative mean'):timeline.validate_report(broken)
    broken=copy.deepcopy(valid)
    broken['cohorts'][1]['comparisons'][1]['series'][2]['delta_mae_mw']=4
    with pytest.raises(ValueError,match='Excluded'):timeline.validate_report(broken)
    broken=copy.deepcopy(valid)
    broken['deployment_authorized']=True
    with pytest.raises(ValueError,match='document'):timeline.validate_report(broken)


def test_api_only_reads_saved_reports_without_recomputation(tmp_path, monkeypatch):
    summary, rows=_rows_and_summary()
    _write(tmp_path,summary,rows)
    timeline.build_report(tmp_path,as_of=NOW.isoformat(),write=True)
    monkeypatch.delenv('GRIDWISE_DEMO_MODE',raising=False)
    client=TestClient(create_app(tmp_path))
    result=client.get('/api/prospective-timeline')
    assert result.status_code==200
    payload=result.json()
    assert payload['kind']=='prospective_evidence_timeline'
    assert payload['cohorts'][1]['comparisons'][1]['completed_issuances']==2
    assert 'report_stale' in payload
    assert not (tmp_path/'data/live/learned_shadow_archive').exists()


def test_api_fails_closed_if_phase31_sources_change(tmp_path, monkeypatch):
    summary, rows=_rows_and_summary()
    _write(tmp_path,summary,rows)
    timeline.build_report(tmp_path,as_of=NOW.isoformat(),write=True)
    monkeypatch.delenv('GRIDWISE_DEMO_MODE',raising=False)
    client=TestClient(create_app(tmp_path))
    assert client.get('/api/prospective-timeline').status_code==200
    (tmp_path/timeline.EVIDENCE_CSV).write_bytes((tmp_path/timeline.EVIDENCE_CSV).read_bytes()+b'\n')
    assert client.get('/api/prospective-timeline').status_code==503


def test_api_fails_closed_when_measurement_revised(tmp_path, monkeypatch):
    summary, rows=_rows_and_summary()
    _write(tmp_path,summary,rows)
    timeline.build_report(tmp_path,as_of=NOW.isoformat(),write=True)
    monkeypatch.delenv('GRIDWISE_DEMO_MODE',raising=False)
    client=TestClient(create_app(tmp_path))
    (tmp_path/timeline.MEASUREMENTS).write_bytes(b'revised-demand')
    assert client.get('/api/prospective-timeline').status_code==503


def test_api_no_report_and_demo_mode(tmp_path, monkeypatch):
    monkeypatch.delenv('GRIDWISE_DEMO_MODE',raising=False)
    client=TestClient(create_app(tmp_path))
    assert client.get('/api/prospective-timeline').json()['status']=='not_run'
    monkeypatch.setenv('GRIDWISE_DEMO_MODE','1')
    assert client.get('/api/prospective-timeline').json()['status']=='not_available_in_public_demo'


def test_existing_task_invokes_phase32_and_dashboard_has_render_targets():
    project=Path(__file__).resolve().parents[1]
    script=(project/'scripts/run-shadow-ops.ps1').read_text(encoding='utf-8')
    assert 'gridwise.shadow_retry run --attempts 3 --delay-minutes 10' in script
    assert 'gridwise.evidence_quality report' in script
    assert 'gridwise.evidence_timeline report' in script
    assert '$timelineExit -ne 0' in script
    html=(project/'src/gridwise/dashboard/index.html').read_text(encoding='utf-8')
    js=(project/'src/gridwise/dashboard/app.js').read_text(encoding='utf-8')
    for item in ('timeline-status','timeline-cohort','timeline-comparison','timeline-daily',
                 'timeline-cumulative','timeline-history','reload-timeline'):
        assert f'id="{item}"' in html
    assert '/api/prospective-timeline' in js
    assert 'updateEvidenceTimeline();' in js
