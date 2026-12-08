"""Phase 33 portable evidence export/standalone verification regression tests."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from gridwise import evidence_export as exp, shadow_ops as ops


def _dataset(root: Path, monkeypatch):
    frozen = {"kind": "frozen_learned_residual_model", "status": "frozen", "weights": [0.1]}
    model_hash = exp._sha(exp._canonical(frozen))
    model = root / "data/live/learned_shadow_frozen_model.json"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(exp._canonical(frozen))
    issued = "2026-12-02T16:09:20.482821+00:00"
    snap = {"kind": "learned_residual_shadow", "status": "issued",
            "issued_at_utc": issued, "model_sha256": model_hash, "points": []}
    filename = datetime.fromisoformat(issued).strftime("%Y%m%dT%H%M%S%fZ") + "-" + exp._sha(exp._canonical(snap))[:20] + ".json"
    learned = root / "data/live/learned_shadow_archive" / filename
    learned.parent.mkdir(parents=True, exist_ok=True)
    learned.write_bytes(exp._canonical(snap))
    old_stamp = "2026-11-28T13:31:50.047618+00:00"
    legacy_doc = {"kind": "level_shift_shadow", "status": "issued", "issued_at_utc": old_stamp}
    legacy_name = datetime.fromisoformat(old_stamp).strftime("%Y%m%dT%H%M%S%fZ") + "-" + exp._sha(exp._canonical(legacy_doc))[:20] + ".json"
    legacy = root / "data/live/level_shift_shadow_archive" / legacy_name
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(exp._canonical(legacy_doc))
    files = [model, learned, legacy]
    for p in files:
        backup = ops._backup_path(root, p)
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(p.read_bytes())
    monkeypatch.setattr(ops, "_sources", lambda check_root: files)
    return files


def _create(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    sources = _dataset(root, monkeypatch)
    out = tmp_path / "external"
    out.mkdir()
    report = exp.create_export(root, out, now=datetime(2026, 12, 8, 14, 15, tzinfo=timezone.utc))
    return root, out, sources, report


def test_create_and_verify_roundtrip_read_only(tmp_path, monkeypatch):
    root, out, sources, result = _create(tmp_path, monkeypatch)
    archive = Path(result["archive"])
    original_bytes = [p.read_bytes() for p in sources]
    assert result["status"] == "verified"
    assert result["evidence_count"] == 3
    assert archive.parent == out
    assert archive.name.startswith("gridwise-evidence-20261208T141500Z-")
    assert Path(result["checksum_file"]).is_file()
    assert exp.verify_export(archive)["sidecar_verified"]
    assert original_bytes == [p.read_bytes() for p in sources]
    assert not (root / "data/live/prospective_timeline.json").exists()
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == 4
        assert all(".env" not in member for member in z.namelist())
        manifest = json.loads(z.read("manifest.json"))
        assert manifest["evidence_count"] == 3
        assert all(member.startswith("evidence/data/live/") or member == "manifest.json"
                   for member in z.namelist())


def test_verifier_runs_standalone_without_gridwise_dependency(tmp_path, monkeypatch):
    _, _, _, result = _create(tmp_path, monkeypatch)
    module_file = Path(exp.__file__)
    check = subprocess.run([sys.executable, str(module_file), "verify", "--archive", result["archive"]],
                           cwd=tmp_path, env={"PATH": ""}, capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    assert '"status": "verified"' in check.stdout


def test_mismatching_backup_blocks_export_without_mutating_sources(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    sources = _dataset(root, monkeypatch)
    destination = tmp_path / "offsite"
    destination.mkdir()
    ops._backup_path(root, sources[1]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="backup mismatch"):
        exp.create_export(root, destination)
    assert list(destination.iterdir()) == []
    assert sources[1].read_bytes().startswith(b"{")


def test_running_task_blocks_export(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    _dataset(root, monkeypatch)
    (root / ops.LOCK).write_text("busy")
    destination = tmp_path / "offsite"
    destination.mkdir()
    with pytest.raises(RuntimeError, match="Phase 29 is running"):
        exp.create_export(root, destination)
    assert list(destination.iterdir()) == []


def test_export_destination_must_be_existing_and_outside_project(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    _dataset(root, monkeypatch)
    with pytest.raises(NotADirectoryError):
        exp.create_export(root, tmp_path / "not_created")
    with pytest.raises(ValueError, match="outside"):
        exp.create_export(root, root / "data")


def test_missing_sidecar_and_modified_zip_rejected(tmp_path, monkeypatch):
    _, _, _, result = _create(tmp_path, monkeypatch)
    archive = Path(result["archive"])
    original = archive.read_bytes()
    sidecar = Path(result["checksum_file"])
    sidecar.unlink()
    with pytest.raises(FileNotFoundError, match="sidecar missing"):
        exp.verify_export(archive)
    assert not exp.verify_export(archive, require_sidecar=False)["sidecar_verified"]
    sidecar.write_text(f"{hashlib.sha256(original).hexdigest()}  {archive.name}\n")
    archive.write_bytes(original + b"modified")
    with pytest.raises(ValueError, match="sidecar mismatch"):
        exp.verify_export(archive)


def test_modified_evidence_member_rejected_even_when_outer_checksum_recomputed(tmp_path, monkeypatch):
    _, _, _, result = _create(tmp_path, monkeypatch)
    archive = Path(result["archive"])
    with zipfile.ZipFile(archive) as z:
        content = {name: z.read(name) for name in z.namelist()}
    name = next(name for name in content if "learned_shadow_archive" in name)
    content[name] = content[name] + b" "
    with zipfile.ZipFile(archive, "w") as z:
        for entry, raw in content.items():
            z.writestr(entry, raw)
    Path(result["checksum_file"]).write_text(f"{exp._hash_file(archive)}  {archive.name}\n")
    with pytest.raises(ValueError, match="checksum or length"):
        exp.verify_export(archive)


@pytest.mark.parametrize("bad_member", ["../.env", "evidence/../../.env", "data/live/.env", "extra.txt"])
def test_unknown_or_traversal_member_rejected(tmp_path, monkeypatch, bad_member):
    _, _, _, result = _create(tmp_path, monkeypatch)
    archive = Path(result["archive"])
    with zipfile.ZipFile(archive) as z:
        contents = {name: z.read(name) for name in z.namelist()}
    contents[bad_member] = b"secret"
    with zipfile.ZipFile(archive, "w") as z:
        for name, raw in contents.items():
            z.writestr(name, raw)
    Path(result["checksum_file"]).write_text(f"{exp._hash_file(archive)}  {archive.name}\n")
    with pytest.raises(ValueError, match="Unexpected ZIP member|Extra ZIP entries"):
        exp.verify_export(archive)


def test_duplicate_zip_members_rejected(tmp_path, monkeypatch):
    _, _, _, result = _create(tmp_path, monkeypatch)
    archive = Path(result["archive"])
    with zipfile.ZipFile(archive, "a") as z:
        with pytest.warns(UserWarning, match="Duplicate name"):
            z.writestr("manifest.json", z.read("manifest.json"))
    Path(result["checksum_file"]).write_text(f"{exp._hash_file(archive)}  {archive.name}\n")
    with pytest.raises(ValueError, match="Duplicate"):
        exp.verify_export(archive)


def test_learned_model_mismatch_rejected(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    sources = _dataset(root, monkeypatch)
    name = sources[1]
    document = json.loads(name.read_bytes())
    document["model_sha256"] = "f" * 64
    name.write_bytes(exp._canonical(document))
    backup = ops._backup_path(root, name)
    backup.write_bytes(name.read_bytes())
    out = tmp_path / "offsite"
    out.mkdir()
    with pytest.raises(ValueError, match="Snapshot content digest does not match"):
        exp.create_export(root, out)


def test_export_detects_new_issuance_between_reads(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    sources = _dataset(root, monkeypatch)
    calls = 0

    def changing(check_root):
        nonlocal calls
        calls += 1
        return sources if calls == 1 else sources[:-1]

    monkeypatch.setattr(ops, "_sources", changing)
    dest = tmp_path / "offsite"
    dest.mkdir()
    with pytest.raises(RuntimeError, match="Evidence changed"):
        exp.create_export(root, dest)
    assert list(dest.iterdir()) == []


def test_verification_does_not_import_forecasting_dependencies(tmp_path, monkeypatch):
    _, _, _, result = _create(tmp_path, monkeypatch)
    assert exp.verify_export(Path(result["archive"]))["status"] == "verified"
    # The source file is portable and imports only the standard library at module import time.
    source = Path(exp.__file__).read_text()
    assert "from . import shadow_ops" in source
    assert "import pandas" not in source


def test_restore_check_reads_every_file_into_disposable_folder(tmp_path, monkeypatch):
    _, _, _, result = _create(tmp_path, monkeypatch)
    checked = exp.restore_check(Path(result["archive"]))
    assert checked["status"] == "verified"
    assert checked["restore_status"] == "verified"
    assert checked["files_test_restored"] == 3
    assert "automatically removed" in checked["restore_location"]


def test_standalone_restore_check_without_dependencies(tmp_path, monkeypatch):
    _, _, _, result = _create(tmp_path, monkeypatch)
    check = subprocess.run([sys.executable, str(exp.__file__), "restore-check", "--archive", result["archive"]],
                           cwd=tmp_path, env={"PATH": ""}, capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    assert '"restore_status": "verified"' in check.stdout
