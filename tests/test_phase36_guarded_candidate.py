"""Phase36 prospective-only conservative candidate and portable audit tests."""
from __future__ import annotations

import copy
from datetime import timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridwise import (guarded_candidate as gc, learned_shadow as learned,
                      shadow_ops as ops, shadow_overview, evidence_export)
from gridwise.refresh import LIVE_CSV, atomic_csv
from gridwise.residual_regression import ISSUE_FEATURES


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


@pytest.fixture(scope="module")
def source():
    dates = pd.date_range("2026-11-06", "2026-12-08", freq="15min", inclusive="left", tz="UTC")
    n = np.arange(len(dates))
    return pd.DataFrame({"timestamp_utc": dates,
                         "demand_mw": 10500 + 500 * np.sin(n * 2 * np.pi / 96) + n * 0.01})


def _issue(source, at="2026-12-02T13:34:11Z"):
    frozen = _frozen()
    model_hash = hashlib.sha256(learned._canonical(frozen)).hexdigest()
    return learned.build_snapshot(source, at, frozen, model_hash)


def _saved(root: Path, source, at="2026-12-02T13:34:11Z"):
    model = root / learned.MODEL
    model.parent.mkdir(parents=True, exist_ok=True)
    if not model.exists():
        model.write_text(json.dumps(_frozen()), encoding="utf-8")
    original = _issue(source, at)
    learned.archive_snapshot(root, original)
    return original, gc._hash(original)


def _sidecar(root, original, digest):
    t = pd.Timestamp(original["issued_at_utc"]) + timedelta(minutes=2)
    doc = gc.create_sidecar(original, digest, issued_at=t)
    return gc.archive_sidecar(root, doc, original, digest), doc


def test_fixed_policy_clips_and_is_not_trained():
    assert gc.cautious_offset(500) == 150
    assert gc.cautious_offset(-500) == -150
    assert gc.cautious_offset(200) == 100
    assert gc.cautious_offset(0) == 0
    assert gc.POLICY["id"] == "phase36-cautious-v1"
    with pytest.raises(ValueError):
        gc.cautious_offset(float("nan"))
    with pytest.raises(ValueError):
        gc.cautious_offset(10000)


def test_sidecar_is_issue_time_only_and_reproducible(source):
    original = _issue(source)
    digest = gc._hash(original)
    at = pd.Timestamp(original["issued_at_utc"])
    candidate = gc.create_sidecar(original, digest, issued_at=at + timedelta(minutes=2))
    gc.validate_sidecar(candidate, original, digest)
    assert len(candidate["points"]) == 96
    assert candidate["model_sha256"] == original["model_sha256"]
    changed = source.copy()
    changed.loc[changed["timestamp_utc"] > at - timedelta(minutes=75), "demand_mw"] += 100000
    future_unchanged = _issue(changed)
    assert future_unchanged == original
    assert candidate == gc.create_sidecar(future_unchanged, digest, issued_at=at + timedelta(minutes=2))


@pytest.mark.parametrize("delay", [-1, 11, 120, 1440])
def test_no_backfill_or_early_candidate_issuance(source, delay):
    original = _issue(source)
    with pytest.raises(ValueError, match="no backfilling"):
        gc.create_sidecar(original, gc._hash(original),
                          issued_at=pd.Timestamp(original["issued_at_utc"]) + timedelta(minutes=delay))


def test_disallow_unarchived_or_unlocked_sidecar_issuance(tmp_path, source):
    original = _issue(source)
    digest = gc._hash(original)
    with pytest.raises(ValueError, match="archived"):
        gc.issue_for_new_snapshot(tmp_path, original, digest,
                                  now=pd.Timestamp(original["issued_at_utc"]) + timedelta(minutes=1))
    learned.archive_snapshot(tmp_path, original)
    with pytest.raises(RuntimeError, match="locked"):
        gc.issue_for_new_snapshot(tmp_path, original, digest,
                                  now=pd.Timestamp(original["issued_at_utc"]) + timedelta(minutes=1))


def test_issue_once_from_lock_and_backups(tmp_path, source):
    original, digest = _saved(tmp_path, source)
    lock = tmp_path / ops.LOCK
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("running")
    moment = pd.Timestamp(original["issued_at_utc"]) + timedelta(minutes=1)
    path = gc.issue_for_new_snapshot(tmp_path, original, digest, now=moment)
    lock.unlink()
    assert path.is_file()
    assert len(gc.archived_sidecars(tmp_path)) == 1
    audit = ops.backup_evidence(tmp_path)
    assert audit["evidence_count"] == 3
    assert audit["new_backups"] == 3
    assert any("guarded_candidate_archive" in f["source"] for f in audit["files"])
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        gc.archive_sidecar(tmp_path, json.loads(path.read_text()), original, digest)
    assert ops.backup_evidence(tmp_path)["new_backups"] == 0
    copy_path = ops._backup_path(tmp_path, path)
    copy_path.write_text("corrupt backup", encoding="utf-8")
    with pytest.raises(ValueError, match="Backup mismatch"):
        ops.backup_evidence(tmp_path)


def test_policy_tampering_and_source_mismatch_fails(source):
    original = _issue(source)
    digest = gc._hash(original)
    candidate = gc.create_sidecar(original, digest, issued_at=pd.Timestamp(original["issued_at_utc"]))
    for key in ("offset", "curve", "policy", "timestamp", "model", "hash"):
        modified = copy.deepcopy(candidate)
        if key == "offset":
            modified["cautious_offset_mw"] += 1
        elif key == "curve":
            modified["points"][22]["cautious_mw"] += 1
        elif key == "policy":
            modified["policy"]["fraction_of_frozen_offset"] = 0.8
        elif key == "timestamp":
            modified["points"][0]["timestamp_utc"] = "2026-12-02T00:00Z"
        elif key == "model":
            modified["model_sha256"] = "f" * 64
        else:
            modified["source_snapshot_sha256"] = "f" * 64
        with pytest.raises(ValueError):
            gc.validate_sidecar(modified, original, digest)


def test_sidecar_hash_and_orphan_detected(tmp_path, source):
    original, digest = _saved(tmp_path, source)
    path, _ = _sidecar(tmp_path, original, digest)
    payload = json.loads(path.read_text())
    payload["notes"].append("tampered")
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="filename/content"):
        gc.archived_sidecars(tmp_path)
    path.unlink()
    doc = gc.create_sidecar(original, digest, issued_at=pd.Timestamp(original["issued_at_utc"]))
    doc["source_snapshot_sha256"] = "f" * 64
    changed_hash = gc._hash(doc)
    stamp = pd.Timestamp(doc["issued_at_utc"]).strftime("%Y%m%dT%H%M%S%fZ")
    (tmp_path / gc.ARCHIVE / f"{stamp}-{changed_hash[:20]}.json").write_bytes(learned._canonical(doc))
    with pytest.raises(ValueError, match="orphaned"):
        gc.archived_sidecars(tmp_path)


def _full_evaluation_project(root: Path, source):
    older, older_hash = _saved(root, source, "2026-12-02T13:34:11Z")
    original, digest = _saved(root, source, "2026-12-03T14:00:11Z")
    path, candidate = _sidecar(root, original, digest)
    measurements = []
    for doc in (older, original):
        for p in doc["points"]:
            measurements.append({"timestamp_utc": p["timestamp_utc"], "demand_mw": p["uncorrected_mw"] + 100})
    data = pd.DataFrame(measurements)
    assert not data["timestamp_utc"].duplicated().any()
    atomic_csv(root / LIVE_CSV, data)
    return older, original, path, candidate


def test_evaluation_excludes_old_archives_and_matches_only_original_issue(tmp_path, source):
    older, original, path, candidate = _full_evaluation_project(tmp_path, source)
    original_bytes = {p: p.read_bytes() for p in [path, *list((tmp_path / learned.ARCHIVE).glob("*.json"))]}
    shadow_overview.build_report(tmp_path, as_of="2026-12-07T01:00Z")
    report = gc.build_evaluation(tmp_path, as_of="2026-12-07T02:00Z", write=True)
    assert report["status"] == "current"
    assert report["summary"]["archived_candidate_issues"] == 1
    assert report["summary"]["completed_independent_candidate_issues"] == 1
    assert report["summary"]["unpaired_original_issues"] == 1 and report["summary"]["missing_candidate_since_trial_start"] == 0
    assert len(report["issuances"]) == 1
    assert report["issuances"][0]["status"] == "complete"
    assert report["issuances"][0]["mae_mw"] is not None
    assert report["deployment_authorized"] is False
    assert all(p.read_bytes() == value for p, value in original_bytes.items())
    assert (tmp_path / gc.REPORT).is_file()


def test_evaluation_pending_issues_excluded(tmp_path, source):
    _full_evaluation_project(tmp_path, source)
    shadow_overview.build_report(tmp_path, as_of="2026-12-03T15:00Z")
    report = gc.build_evaluation(tmp_path, as_of="2026-12-03T15:01Z")
    assert report["summary"]["completed_independent_candidate_issues"] == 0
    assert report["summary"]["pending_or_excluded_issues"] == 1
    assert report["summary"]["mean_candidate_mae_mw"] is None


def test_stale_measurement_file_blocks_evaluation(tmp_path, source):
    _full_evaluation_project(tmp_path, source)
    shadow_overview.build_report(tmp_path, as_of="2026-12-07T01:00Z")
    with (tmp_path / LIVE_CSV).open("a", encoding="utf-8") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="stale"):
        gc.build_evaluation(tmp_path, as_of="2026-12-07T02:00Z")


def test_portable_export_includes_and_validates_cautious_sidecars(tmp_path, source):
    original, digest = _saved(tmp_path / "repo", source)
    root = tmp_path / "repo"
    path, _ = _sidecar(root, original, digest)
    ops.backup_evidence(root)
    destination = tmp_path / "offsite"
    destination.mkdir()
    created = evidence_export.create_export(root, destination)
    assert created["evidence_count"] == 3
    archive = Path(created["archive"])
    assert evidence_export.verify_export(archive)["status"] == "verified"
    assert evidence_export.restore_check(archive)["files_test_restored"] == 3
    with __import__("zipfile").ZipFile(archive) as zip_file:
        assert any("guarded_candidate_archive" in name for name in zip_file.namelist())
    assert path.exists()


def test_script_calls_candidate_report_and_does_not_reregister():
    from gridwise.refresh import ROOT
    script = (ROOT / "scripts/run-shadow-ops.ps1").read_text(encoding="utf-8")
    assert "-m gridwise.guarded_candidate report" in script
    assert "Register-ScheduledTask" not in script


def test_missing_candidate_after_trial_start_is_reported_not_backfilled(tmp_path, source):
    _full_evaluation_project(tmp_path, source)
    # Third Phase27 issue exists, but for any operational reason its companion
    # sidecar was not produced. The evaluator must not manufacture one later.
    _saved(tmp_path, source, "2026-12-04T14:00:11Z")
    shadow_overview.build_report(tmp_path, as_of="2026-12-07T01:00Z")
    report = gc.build_evaluation(tmp_path, as_of="2026-12-07T02:00Z")
    assert report["summary"]["unpaired_original_issues"] == 2
    assert report["summary"]["missing_candidate_since_trial_start"] == 1
    assert len(report["issuances"]) == 1
    assert len(list((tmp_path / gc.ARCHIVE).glob("*.json"))) == 1


def test_offline_portable_verifier_rejects_modified_candidate_policy(tmp_path, source):
    root = tmp_path / "repo"
    original, digest = _saved(root, source)
    _sidecar(root, original, digest)
    ops.backup_evidence(root)
    destination = tmp_path / "offsite"
    destination.mkdir()
    archive_path = Path(evidence_export.create_export(root, destination)["archive"])
    import zipfile
    with zipfile.ZipFile(archive_path, "r") as zipped:
        members = {member: zipped.read(member) for member in zipped.namelist()}
    target = next(x for x in members if x.startswith("evidence/data/live/guarded_candidate_archive/"))
    doc = json.loads(members[target])
    doc["policy"]["fraction_of_frozen_offset"] = 0.9
    changed = evidence_export._canonical(doc)
    new_name = target.rsplit("-", 1)[0] + "-" + evidence_export._sha(changed)[:20] + ".json"
    manifest = json.loads(members["manifest.json"])
    row = next(item for item in manifest["files"] if "guarded_candidate_archive/" in item["path"])
    row["path"] = new_name.removeprefix("evidence/")
    row["sha256"] = evidence_export._sha(changed)
    row["size_bytes"] = len(changed)
    members.pop(target)
    members[new_name] = changed
    members["manifest.json"] = evidence_export._canonical(manifest)
    with zipfile.ZipFile(archive_path, "w") as zipped:
        for member, content in members.items():
            zipped.writestr(member, content)
    Path(str(archive_path) + ".sha256").write_text(
        f"{evidence_export._hash_file(archive_path)}  {archive_path.name}\n")
    with pytest.raises(ValueError, match="policy"):
        evidence_export.verify_export(archive_path)
