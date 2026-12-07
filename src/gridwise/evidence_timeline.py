"""Phase 32: read-only, cohort-separated longitudinal forward-evidence timeline.

Only consumes SAVED Phase 31 JSON plus the Phase 31 daily comparison CSV.
It does not fetch, issue, refit, verify, or alter any archived forecast.
`status` is read-only. `report` atomically replaces one diagnostic JSON file.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path

EVIDENCE_JSON = Path('data/live/prospective_evidence.json')
EVIDENCE_CSV = Path('data/model_outputs/prospective_evidence_daily.csv')
REPORT = Path('data/live/prospective_timeline.json')
MEASUREMENTS = Path('data/live/consumption_recent.csv')
MAX_UPSTREAM_AGE_HOURS = 36.0
COMPARISONS = {
    'level_shift': (('corrected', 'uncorrected'),),
    'learned': (('six_hour', 'uncorrected'), ('learned', 'uncorrected'),
                ('learned', 'six_hour')),
}
DAILY_COLUMNS = ('cohort', 'forecast_id', 'issued_at_utc', 'status',
                 'matched_targets', 'nonoverlapping', 'included_in_statistics',
                 'excluded_reason', 'candidate', 'reference',
                 'candidate_mae_mw', 'reference_mae_mw', 'delta_mae_mw')
KNOWN_STATUSES = {'pending', 'partial', 'complete', 'incomplete_source_data'}


def _time(s: str) -> datetime:
    dt = datetime.fromisoformat(str(s).replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('UTC-offset-aware timestamp required')
    return dt.astimezone(timezone.utc)


def _finite(x: object, *, nonnegative: bool = False) -> float:
    val = float(x)
    if not math.isfinite(val) or (nonnegative and val < 0):
        raise ValueError('Invalid or non-finite forecast score')
    return val


def _bool(s: str) -> bool:
    if s not in ('True', 'False'):
        raise ValueError('Expected boolean string True or False')
    return s == 'True'


def _near(x: float, y: float, *, tol: float = .003) -> bool:
    return abs(x - y) <= tol


def _rounded(x: float | None) -> float | None:
    return round(x, 3) if x is not None else None


def _read_sources(root: Path) -> tuple[dict, list[dict], str, str]:
    jp, cp = root / EVIDENCE_JSON, root / EVIDENCE_CSV
    if not jp.is_file() or not cp.is_file():
        raise FileNotFoundError('Phase 31 JSON and daily CSV must exist; run python -m gridwise.evidence_quality report')
    json_bytes, csv_bytes = jp.read_bytes(), cp.read_bytes()
    summary = json.loads(json_bytes)
    try:
        reader = csv.DictReader(io.StringIO(csv_bytes.decode('utf-8-sig'), newline=''))
        if reader.fieldnames != list(DAILY_COLUMNS):
            raise ValueError('Unexpected Phase 31 CSV headers')
        rows = list(reader)
    except UnicodeDecodeError as exc:
        raise ValueError('Phase 31 CSV is not UTF-8') from exc
    if len(rows) > 25000:
        raise ValueError('Too many evidence rows for dashboard')
    return (summary, rows, hashlib.sha256(json_bytes).hexdigest(),
            hashlib.sha256(csv_bytes).hexdigest())


def assemble(summary: dict, rows: list[dict], *, as_of: str | None = None,
             source_json_sha256: str | None = None,
             source_csv_sha256: str | None = None) -> dict:
    """Strictly reconcile both Phase 31 outputs and create presentation-only series."""
    if not isinstance(summary, dict) or summary.get('schema_version') != 1 or summary.get('kind') != 'prospective_evidence_quality':
        raise ValueError('Not a Phase 31 evidence summary')
    if summary.get('status') not in ('current', 'stale_overview') or summary.get('deployment_authorized') is not False:
        raise ValueError('Unexpected Phase 31 evidence status or deployment flag')
    cohorts = summary.get('cohorts')
    if not isinstance(cohorts, list) or set(c.get('id') for c in cohorts) != set(COMPARISONS) or len(cohorts) != len(COMPARISONS):
        raise ValueError('Phase 31 cohort set is incomplete or inconsistent')
    now = _time(as_of or datetime.now(timezone.utc).isoformat())
    upstream = _time(summary['generated_at_utc'])
    age = (now - upstream).total_seconds() / 3600
    if age < -0.02:
        raise ValueError('Phase 31 evidence summary is future-dated')
    series_by_cohort = {}
    grouped = {}
    for r in rows:
        if not isinstance(r, dict) or None in r or set(r) != set(DAILY_COLUMNS):
            raise ValueError('Malformed Phase 31 CSV row')
        cid = r['cohort']
        pair = (r['candidate'], r['reference'])
        if cid not in COMPARISONS or pair not in COMPARISONS[cid]:
            raise ValueError('Unknown cohort or comparison')
        if r['status'] not in KNOWN_STATUSES:
            raise ValueError('Invalid issuance status')
        _time(r['issued_at_utc'])
        if not (r['forecast_id'] and len(r['forecast_id']) == 20 and all(c in '0123456789abcdef' for c in r['forecast_id'])):
            raise ValueError('Invalid forecast identifier')
        matched = int(r['matched_targets'])
        if str(matched) != r['matched_targets'] or not 0 <= matched <= 96:
            raise ValueError('Invalid matched target count')
        free = _bool(r['nonoverlapping'])
        included = _bool(r['included_in_statistics'])
        if included != (r['status'] == 'complete' and free):
            raise ValueError('Included row violates Phase 31 completeness/nonoverlap gate')
        reason = '' if included else ('overlapping_window' if not free else 'not_complete_' + r['status'])
        if r['excluded_reason'] != reason:
            raise ValueError('Invalid exclusion reason')
        if included and matched != 96:
            raise ValueError('Included 24-hour forecast must have 96 measured targets')
        if included:
            cand = _finite(r['candidate_mae_mw'], nonnegative=True)
            ref = _finite(r['reference_mae_mw'], nonnegative=True)
            delta = _finite(r['delta_mae_mw'])
            if not _near(cand - ref, delta):
                raise ValueError('Paired MAE difference disagrees with source metrics')
        else:
            if any(r[k] not in ('', None) for k in ('candidate_mae_mw', 'reference_mae_mw', 'delta_mae_mw')):
                raise ValueError('Excluded issue cannot contribute to statistics or chart')
            cand = ref = delta = None
        key = (cid, r['forecast_id'])
        record = grouped.setdefault(key, {'issued_at_utc': r['issued_at_utc'],
                                          'status': r['status'], 'matched_targets': matched,
                                          'nonoverlapping': free, 'included': included,
                                          'reason': reason, 'pairs': {}})
        if any(record[k] != v for k, v in (('issued_at_utc', r['issued_at_utc']),
                  ('status', r['status']), ('matched_targets', matched),
                  ('nonoverlapping', free), ('included', included), ('reason', reason))):
            raise ValueError('Inconsistent forecast metadata between comparisons')
        if pair in record['pairs']:
            raise ValueError('Duplicate forecast and comparison in CSV')
        record['pairs'][pair] = {'candidate_mae_mw': cand,
                                 'reference_mae_mw': ref, 'delta_mae_mw': delta}
    for (cid, _), record in grouped.items():
        if set(record['pairs']) != set(COMPARISONS[cid]):
            raise ValueError('Missing paired comparison for an archived forecast')
        # Every method must have the same MAE across the available pairwise rows.
        method_maes: dict[str, float] = {}
        for (candidate, reference), scores in record['pairs'].items():
            if not record['included']:
                continue
            for method, value in ((candidate, scores['candidate_mae_mw']),
                                  (reference, scores['reference_mae_mw'])):
                if method in method_maes and not _near(method_maes[method], value, tol=0.0011):
                    raise ValueError('Inconsistent method MAE across pairwise rows')
                method_maes[method] = value

    for cohort in cohorts:
        cid = cohort['id']
        issued = sorted([(fid, rec) for (c, fid), rec in grouped.items() if c == cid],
                        key=lambda r: (_time(r[1]['issued_at_utc']), r[0]))
        complete = sum(r['included'] for _, r in issued)
        overlaps = sum(not r['nonoverlapping'] for _, r in issued)
        pending = sum(r['status'] != 'complete' for _, r in issued)
        for key, actual in (('issuances_archived', len(issued)),
                            ('completed_independent_issuances', complete),
                            ('overlaps_excluded', overlaps),
                            ('incomplete_or_pending_issuances', pending)):
            if type(cohort.get(key)) is not int or cohort[key] != actual:
                raise ValueError('Phase 31 cohort count does not match daily CSV: ' + key)
        expected = COMPARISONS[cid]
        if len(cohort.get('comparisons', [])) != len(expected):
            raise ValueError('Phase 31 comparison count mismatch')
        by_pair = {}
        for c in cohort['comparisons']:
            pair = (c.get('candidate'), c.get('reference'))
            if pair not in expected or pair in by_pair:
                raise ValueError('Unexpected or repeated Phase 31 comparison')
            by_pair[pair] = c
        if set(by_pair) != set(expected):
            raise ValueError('Missing Phase 31 comparison')
        comparisons = []
        for pair in expected:
            candidate, reference = pair
            stated = by_pair[pair]
            records = []
            deltas = []
            cand_values, ref_values = [], []
            wins = losses = ties = 0
            for fid, record in issued:
                scores = record['pairs'][pair]
                delta = scores['delta_mae_mw']
                if record['included']:
                    deltas.append(delta)
                    cand_values.append(scores['candidate_mae_mw'])
                    ref_values.append(scores['reference_mae_mw'])
                    if delta < -1e-8: wins += 1
                    elif delta > 1e-8: losses += 1
                    else: ties += 1
                records.append({
                    'forecast_id': fid, 'issued_at_utc': record['issued_at_utc'],
                    'status': record['status'], 'matched_targets': record['matched_targets'],
                    'included': record['included'], 'excluded_reason': record['reason'] or None,
                    'delta_mae_mw': _rounded(delta),
                    'running_mean_delta_mae_mw': _rounded(sum(deltas) / len(deltas)) if deltas else None,
                    'cumulative_wins': wins, 'cumulative_losses': losses,
                    'cumulative_ties': ties,
                })
            if stated.get('issuances') != len(deltas) or (stated.get('wins'), stated.get('losses'), stated.get('ties')) != (wins, losses, ties):
                raise ValueError('Phase 31 win/loss or count mismatch')
            for key, seq in (('mean_delta_mae_mw', deltas),
                             ('candidate_mean_mae_mw', cand_values),
                             ('reference_mean_mae_mw', ref_values)):
                expected_value = sum(seq) / len(seq) if seq else None
                found = stated.get(key)
                if (expected_value is None) != (found is None) or (expected_value is not None and not _near(_finite(found), expected_value)):
                    raise ValueError('Phase 31 summary metric disagrees with daily rows: ' + key)
            comparisons.append({
                'candidate': candidate, 'reference': reference,
                'completed_issuances': len(deltas), 'wins': wins, 'losses': losses, 'ties': ties,
                'mean_delta_mae_mw': _rounded(sum(deltas) / len(deltas)) if deltas else None,
                'assessment': stated.get('assessment'),
                'exploratory_interval_mw': stated.get('exploratory_block_bootstrap_95_interval_mw'),
                'series': records,
            })
        series_by_cohort[cid] = {
            'id': cid, 'archived_issuances': len(issued),
            'completed_independent_issuances': complete,
            'pending_or_incomplete_issuances': pending,
            'overlaps_excluded': overlaps,
            'minimum_issuances_for_exploratory_interval': cohort['minimum_issuances_for_exploratory_interval'],
            'comparisons': comparisons,
        }
    status = ('current' if summary['status'] == 'current' and age <= MAX_UPSTREAM_AGE_HOURS
              else 'stale_evidence')
    result = {
        'schema_version': 1, 'kind': 'prospective_evidence_timeline',
        'status': status, 'generated_at_utc': now.isoformat(),
        'phase31_generated_at_utc': upstream.isoformat(),
        'phase31_evidence_age_hours': _rounded(max(age, 0.)),
        'phase31_json_sha256': source_json_sha256,
        'phase31_csv_sha256': source_csv_sha256,
        'measurement_source_sha256': summary.get('measurement_source_sha256'),
        'cohorts': [series_by_cohort[cid] for cid in COMPARISONS],
        'deployment_authorized': False,
        'notes': [
            'The unit is one complete nonoverlapping 24-hour forecast, not each 15-minute measurement.',
            'Daily delta = candidate MAE - reference MAE in MW; negative is better.',
            'Cumulative means and win/loss counts include only complete nonoverlapping forecasts.',
            'Pending, partial, missing-data and overlapping forecasts appear in history without scores.',
            'Separate Phase 22 and 27 cohorts do not have matched issuance dates and cannot be pooled.',
            'Read-only presentation of Phase 31 scores; no independent raw-archive re-verification.',
            'Exploratory intervals at 30+ issues are not deployment authorization.',
            'Model, original archive, scheduler eligibility and public historical demo unchanged.',
        ],
    }
    validate_report(result)
    return result


def validate_report(report: dict) -> None:
    """Fail-closed structural and arithmetic check for the saved HTTP artifact."""
    if not isinstance(report, dict) or report.get('kind') != 'prospective_evidence_timeline' or report.get('schema_version') != 1 or report.get('deployment_authorized') is not False:
        raise ValueError('Invalid Phase 32 timeline document')
    if report.get('status') not in ('current', 'stale_evidence'):
        raise ValueError('Invalid timeline freshness status')
    _time(report['generated_at_utc']); _time(report['phase31_generated_at_utc'])
    for key in ('phase31_json_sha256', 'phase31_csv_sha256'):
        digest = report.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(ch not in '0123456789abcdef' for ch in digest):
            raise ValueError('Missing or invalid Phase 31 source digest')
    if not isinstance(report.get('cohorts'), list) or len(report['cohorts']) != len(COMPARISONS):
        raise ValueError('Timeline cohort count incorrect')
    seen = set()
    for cohort in report['cohorts']:
        cid = cohort['id']
        if cid not in COMPARISONS or cid in seen:
            raise ValueError('Duplicate or unexpected timeline cohort')
        seen.add(cid)
        if not isinstance(cohort.get('comparisons'), list) or len(cohort['comparisons']) != len(COMPARISONS[cid]):
            raise ValueError('Invalid timeline comparison list')
        n = cohort['archived_issuances']
        if type(n) is not int or not 0 <= n <= 10000:
            raise ValueError('Invalid issuance count')
        for count_key in ('completed_independent_issuances', 'pending_or_incomplete_issuances', 'overlaps_excluded'):
            v = cohort[count_key]
            if type(v) is not int or not 0 <= v <= n:
                raise ValueError('Invalid cohort count')
        if cohort['minimum_issuances_for_exploratory_interval'] != 30:
            raise ValueError('Invalid exploratory interval threshold')
        pair_set = set()
        first_comparison_history = None
        for comp in cohort['comparisons']:
            pair = (comp['candidate'], comp['reference'])
            if pair not in COMPARISONS[cid] or pair in pair_set:
                raise ValueError('Duplicate or unexpected timeline comparison')
            pair_set.add(pair)
            if comp.get('assessment') not in ('insufficient_evidence', 'exploratory_favorable', 'exploratory_unfavorable', 'exploratory_inconclusive'):
                raise ValueError('Invalid evidence assessment')
            series = comp.get('series')
            if not isinstance(series, list) or len(series) != n:
                raise ValueError('Invalid issuance history length')
            n_valid = wins = losses = ties = 0
            running = []
            running_sum = 0.0
            previous = None
            metadata = []
            excluded_overlaps = 0
            incomplete = 0
            ids = set()
            for p in series:
                fid = p['forecast_id']
                if fid in ids:
                    raise ValueError('Duplicate timeline issuance')
                ids.add(fid)
                stamp = _time(p['issued_at_utc'])
                if previous is not None and stamp < previous:
                    raise ValueError('Timeline not sorted chronologically')
                previous = stamp
                included = p['included']
                if type(included) is not bool or p['status'] not in KNOWN_STATUSES:
                    raise ValueError('Invalid inclusion or status')
                if p['status'] != 'complete': incomplete += 1
                if p['excluded_reason'] == 'overlapping_window': excluded_overlaps += 1
                metadata.append((fid, p['issued_at_utc'], p['status'], p['matched_targets'], included, p['excluded_reason']))
                measured = p['matched_targets']
                if type(measured) is not int or not 0 <= measured <= 96:
                    raise ValueError('Invalid target coverage')
                if included:
                    if p['status'] != 'complete' or measured != 96 or p['excluded_reason'] is not None:
                        raise ValueError('Excluded or incomplete issue in statistics')
                    delta = _finite(p['delta_mae_mw'])
                    running.append(delta); running_sum += delta; n_valid += 1
                    if delta < -1e-8: wins += 1
                    elif delta > 1e-8: losses += 1
                    else: ties += 1
                else:
                    valid_reason = (p['excluded_reason'] == 'overlapping_window' or
                                    p['excluded_reason'] == 'not_complete_' + p['status'])
                    if (p['delta_mae_mw'] is not None or not valid_reason or
                            (p['status'] == 'complete' and p['excluded_reason'] != 'overlapping_window')):
                        raise ValueError('Excluded forecast must not have a score')
                expected_mean = running_sum / len(running) if running else None
                if (expected_mean is None) != (p['running_mean_delta_mae_mw'] is None) or (expected_mean is not None and not _near(_finite(p['running_mean_delta_mae_mw']), expected_mean)):
                    raise ValueError('Invalid cumulative mean')
                if (p['cumulative_wins'], p['cumulative_losses'], p['cumulative_ties']) != (wins, losses, ties):
                    raise ValueError('Invalid cumulative counts')
            if first_comparison_history is not None and metadata != first_comparison_history:
                raise ValueError('Inconsistent issuance history across Phase 32 comparisons')
            if first_comparison_history is None:
                first_comparison_history = metadata
            if excluded_overlaps != cohort['overlaps_excluded'] or incomplete != cohort['pending_or_incomplete_issuances']:
                raise ValueError('Inconsistent excluded issuance counts in Phase 32 report')
            if (comp['completed_issuances'], comp['wins'], comp['losses'], comp['ties']) != (n_valid, wins, losses, ties) or n_valid != cohort['completed_independent_issuances']:
                raise ValueError('Timeline statistics differ from completed issues')
            mean = running_sum / len(running) if running else None
            if (mean is None) != (comp['mean_delta_mae_mw'] is None) or (mean is not None and not _near(_finite(comp['mean_delta_mae_mw']), mean)):
                raise ValueError('Invalid final mean delta')
        if pair_set != set(COMPARISONS[cid]):
            raise ValueError('Missing comparison')
    if seen != set(COMPARISONS):
        raise ValueError('Missing cohort')


def build_report(root: Path, *, as_of: str | None = None, write: bool = False) -> dict:
    root = Path(root).resolve()
    summary, rows, jhash, chash = _read_sources(root)
    result = assemble(summary, rows, as_of=as_of, source_json_sha256=jhash,
                      source_csv_sha256=chash)
    if write:
        from .refresh import atomic_json
        atomic_json(root / REPORT, result)
    return result


def main() -> None:
    from .refresh import ROOT
    parser = argparse.ArgumentParser(description='Read-only paired forecast trend diagnostic')
    parser.add_argument('action', nargs='?', default='status', choices=('status', 'report'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    report = build_report(args.root, write=args.action == 'report')
    print(f"Phase 32 timeline: {report['status']}; "
          f"Phase 31 age {report['phase31_evidence_age_hours']:.1f}h")
    for cohort in report['cohorts']:
        print(f"  {cohort['id']}: {cohort['completed_independent_issuances']}/"
              f"{cohort['archived_issuances']} complete, independent issues")
        for comp in cohort['comparisons']:
            change = comp['mean_delta_mae_mw']
            print(f"    {comp['candidate']} - {comp['reference']}: "
                  f"{change:+.1f} MW" if change is not None else
                  f"    {comp['candidate']} - {comp['reference']}: awaiting results")
    if args.action == 'report':
        print('Saved:', Path(args.root).resolve() / REPORT)
    print('No models refitted, forecasts issued or archives altered.')


if __name__ == '__main__':
    main()
