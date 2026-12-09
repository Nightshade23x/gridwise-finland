"""Phase 33: immutable, portable, independently verifiable shadow-evidence exports.

Create requires the installed GridWise project and already verified Phase 29 local
backups. Verify is standard-library-only and can run by copying this .py file
onto a different computer (no GridWise installation is required to verify).

Neither command reads environment secrets, fetches data, issues forecasts,
trains a model, alters original archives, or updates scheduled tasks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import uuid
import zipfile

MANIFEST_NAME = "manifest.json"
FORMAT_KIND = "gridwise_portable_shadow_evidence"
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_FILES = 20000
ARCHIVE_PATTERN = re.compile(r"\d{8}T\d{12}Z-[0-9a-f]{20}\.json\Z")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _relative_allowed(value: str) -> bool:
    if not isinstance(value, str) or "\\" in value or "\0" in value:
        return False
    p = PurePosixPath(value)
    if p.is_absolute() or any(piece in ("", ".", "..") for piece in value.split("/")):
        return False
    parts = p.parts
    if parts == ("data", "live", "learned_shadow_frozen_model.json"):
        return True
    if len(parts) != 4 or parts[:2] != ("data", "live"):
        return False
    return (parts[2] in ("learned_shadow_archive", "level_shift_shadow_archive", "guarded_candidate_archive")
            and bool(ARCHIVE_PATTERN.fullmatch(parts[3])))


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_exclusive(path: Path, raw: bytes) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _archive_metadata(raw: bytes, path: str) -> dict:
    """Check basic cross-file provenance without relying on forecasting packages."""
    try:
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise ValueError("JSON object required")
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid evidence JSON: {path}: {exc}") from exc
    if path == "data/live/learned_shadow_frozen_model.json":
        if doc.get("kind") != "frozen_learned_residual_model" or doc.get("status") != "frozen":
            raise ValueError("Portable evidence frozen model has invalid identity")
        return {"model_hash": _sha(_canonical(doc))}
    prefix, name = path.rsplit("/", 1)
    kind = ("learned_residual_shadow" if prefix.endswith("learned_shadow_archive")
            else "cautious_residual_shadow" if prefix.endswith("guarded_candidate_archive")
            else "level_shift_shadow")
    if doc.get("kind") != kind or doc.get("status") != "issued":
        raise ValueError(f"Unexpected shadow snapshot kind/status: {path}")
    if _sha(_canonical(doc))[:20] != name.rsplit("-", 1)[-1].removesuffix(".json"):
        raise ValueError(f"Snapshot content digest does not match its filename: {path}")
    try:
        issued = datetime.fromisoformat(doc["issued_at_utc"].replace("Z", "+00:00"))
        if issued.tzinfo is None:
            raise ValueError("missing UTC offset")
        stamp = issued.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid issued timestamp: {path}") from exc
    if not name.startswith(stamp + "-"):
        raise ValueError(f"Shadow snapshot timestamp differs from filename: {path}")
    return {"model_hash": doc.get("model_sha256") if kind in ("learned_residual_shadow", "cautious_residual_shadow") else None,
            "source_hash": doc.get("source_snapshot_sha256") if kind == "cautious_residual_shadow" else None}




def _verify_candidate_without_gridwise(candidate: dict, original: dict) -> None:
    """Independent standard-library replay of the fixed Phase36 sidecar policy."""
    expected_policy = {"id": "phase36-cautious-v1", "fraction_of_frozen_offset": 0.5,
                       "maximum_absolute_offset_mw": 150.0, "decay_hours": 24.0,
                       "reference": "uncorrected", "source": "frozen_learned_offset"}
    if candidate.get("policy") != expected_policy or candidate.get("issued_at_utc") != original.get("issued_at_utc"):
        raise ValueError("Candidate policy/source timestamp mismatch")
    try:
        issued = datetime.fromisoformat(original["issued_at_utc"].replace("Z", "+00:00"))
        created = datetime.fromisoformat(candidate["created_at_utc"].replace("Z", "+00:00"))
        learned_offset = float(original["learned_offset_mw"])
        offset = max(-150., min(150., 0.5 * learned_offset))
        points = candidate["points"]
        originals = original["points"]
        if (issued.tzinfo is None or created.tzinfo is None or
                not issued <= created <= issued + timedelta(minutes=10) or
                not math.isfinite(offset) or len(points) != 96 or len(originals) != 96 or
                not math.isclose(float(candidate["cautious_offset_mw"]), offset, abs_tol=0.000001)):
            raise ValueError("Invalid candidate issuance timing, offset or length")
        for point, old in zip(points, originals):
            if set(point) != {"timestamp_utc", "cautious_mw"} or point["timestamp_utc"] != old["timestamp_utc"]:
                raise ValueError("Mismatched candidate/source targets")
            t = datetime.fromisoformat(old["timestamp_utc"].replace("Z", "+00:00"))
            lead = (t - issued).total_seconds() / 3600.0
            base = float(old["uncorrected_mw"])
            pred = max(0., base + offset * math.exp(-lead / 24.))
            if (not math.isfinite(pred) or lead <= 0 or
                    not math.isclose(float(point["cautious_mw"]), round(pred, 3), abs_tol=0.000001)):
                raise ValueError("Candidate prediction differs from predeclared policy")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid cautious candidate source/curve: {exc}") from exc


def _inspect_evidence(entries: dict[str, bytes]) -> str:
    model_name = "data/live/learned_shadow_frozen_model.json"
    if model_name not in entries:
        raise ValueError("The frozen model is missing from this evidence bundle")
    if len(entries) < 2:
        raise ValueError("At least one archived prospective forecast is required")
    model_hash = _archive_metadata(entries[model_name], model_name)["model_hash"]
    original_by_sha = {}
    cautious_sidecars = []
    for path, raw in entries.items():
        if not _relative_allowed(path):
            raise ValueError(f"Unexpected/unsafe evidence path: {path}")
        if len(raw) > MAX_MEMBER_BYTES:
            raise ValueError(f"Evidence member exceeds size limit: {path}")
        if path != model_name:
            record = _archive_metadata(raw, path)
            if path.startswith("data/live/learned_shadow_archive/"):
                if record["model_hash"] != model_hash:
                    raise ValueError(f"Learned archive references a different frozen model: {path}")
                original_by_sha[_sha(_canonical(json.loads(raw)))] = json.loads(raw)
            if path.startswith("data/live/guarded_candidate_archive/"):
                if record["model_hash"] != model_hash:
                    raise ValueError(f"Cautious candidate references a different frozen model: {path}")
                cautious_sidecars.append((json.loads(raw), record["source_hash"]))
    seen = set()
    for doc, source_digest in cautious_sidecars:
        if not isinstance(source_digest, str) or source_digest not in original_by_sha or source_digest in seen:
            raise ValueError("Cautious candidate orphaned/duplicate original source")
        seen.add(source_digest)
        _verify_candidate_without_gridwise(doc, original_by_sha[source_digest])
    return model_hash


def create_export(root: Path, destination: Path, *, now=None) -> dict:
    """Make a new, create-only archive plus checksum sidecar in an existing folder."""
    # Lazy import so that `verify` runs with just Python's standard library.
    from . import shadow_ops

    root = root.resolve()
    destination = destination.resolve()
    if not destination.is_dir():
        raise NotADirectoryError("Destination must be an existing folder on another drive or synced location")
    if destination == root or root in destination.parents:
        raise ValueError("Export destination must be outside the GridWise project")
    if (root / shadow_ops.LOCK).exists():
        raise RuntimeError("Phase 29 is running: export after the scheduled job has finished")
    originals = shadow_ops._sources(root)  # validates original archive names/model identity
    if len(originals) > MAX_FILES:
        raise ValueError("Too many immutable evidence files")
    entries: dict[str, bytes] = {}
    for source in originals:
        if source.is_symlink():
            raise ValueError(f"Refusing a symbolic-link source: {source}")
        relative = source.relative_to(root).as_posix()
        if not _relative_allowed(relative):
            raise ValueError(f"Unexpected original path: {relative}")
        local_backup = shadow_ops._backup_path(root, source)
        if not local_backup.is_file() or local_backup.is_symlink():
            raise ValueError(f"Phase 29 local backup missing: {relative}; run shadow_ops verify first")
        raw = source.read_bytes()
        if _hash_file(local_backup) != _sha(raw):
            raise ValueError(f"Phase 29 backup mismatch: {relative}")
        entries[relative] = raw
    model_hash = _inspect_evidence(entries)
    if sum(map(len, entries.values())) > MAX_TOTAL_BYTES:
        raise ValueError("Evidence export exceeds maximum size")
    if (root / shadow_ops.LOCK).exists() or set(shadow_ops._sources(root)) != set(originals):
        raise RuntimeError("Evidence changed while preparing export; retry after Phase 29 completes")
    for source in originals:
        if _hash_file(source) != _sha(entries[source.relative_to(root).as_posix()]):
            raise RuntimeError("Immutable evidence changed while preparing export")
    stamp = now or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        raise ValueError("Aware UTC timestamp required")
    utc_stamp = stamp.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = {
        "schema_version": 1,
        "kind": FORMAT_KIND,
        "created_at_utc": stamp.astimezone(timezone.utc).isoformat(),
        "frozen_model_canonical_sha256": model_hash,
        "evidence_count": len(entries),
        "files": [{"path": name, "sha256": _sha(entries[name]), "size_bytes": len(entries[name])}
                  for name in sorted(entries)],
        "notes": ["Original frozen model and immutable forecast snapshots only.",
                  "No secrets, API tokens, refreshed measurement files or performance reports included.",
                  "A SHA-256 checksum detects accidental changes, not malicious tampering.",
                  "A synced folder is off-device only after synchronization has completed."]}
    name = f"gridwise-evidence-{utc_stamp}-{uuid.uuid4().hex[:8]}.zip"
    archive_path = destination / name
    sidecar_path = destination / (name + ".sha256")
    temp = destination / ("." + name + "." + uuid.uuid4().hex + ".partial")
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6, allowZip64=True) as z:
            z.writestr(MANIFEST_NAME, _canonical(manifest))
            for name in sorted(entries):
                z.writestr("evidence/" + name, entries[name])
        # Validate before exposing a final archive.
        verify_export(temp, require_sidecar=False)
        archive_digest = _hash_file(temp)
        with temp.open("rb") as handle:
            fd = os.open(archive_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                with os.fdopen(fd, "wb") as stream:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        stream.write(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
            except BaseException:
                archive_path.unlink(missing_ok=True)
                raise
        if _hash_file(archive_path) != archive_digest:
            raise RuntimeError("Export file differs from its verified temporary source")
        _write_exclusive(sidecar_path, f"{archive_digest}  {archive_path.name}\n".encode("ascii"))
        result = verify_export(archive_path)
        return {"status": "verified", "archive": str(archive_path),
                "checksum_file": str(sidecar_path), "archive_sha256": result["archive_sha256"],
                "evidence_count": result["evidence_count"],
                "frozen_model_canonical_sha256": model_hash,
                "off_device_backup_confirmed": False}
    except BaseException:
        # Do not destroy a successfully completed previous export or arbitrary files.
        if not sidecar_path.exists():
            archive_path.unlink(missing_ok=True)
        raise
    finally:
        temp.unlink(missing_ok=True)


def verify_export(archive: Path, *, require_sidecar=True) -> dict:
    """Read-only standalone check; no GridWise libraries or internet required."""
    archive = Path(archive)
    sidecar = Path(str(archive) + ".sha256")
    digest = _hash_file(archive)
    if sidecar.exists():
        text = sidecar.read_text(encoding="ascii")
        if text != f"{digest}  {archive.name}\n":
            raise ValueError("Archive SHA-256 sidecar mismatch")
    elif require_sidecar:
        raise FileNotFoundError(f"SHA-256 sidecar missing: {sidecar}")
    entries: dict[str, bytes] = {}
    with zipfile.ZipFile(archive, "r") as z:
        infos = z.infolist()
        if not infos or len(infos) > MAX_FILES + 1:
            raise ValueError("Invalid number of archive entries")
        names = [entry.filename for entry in infos]
        if len(names) != len(set(names)) or MANIFEST_NAME not in names:
            raise ValueError("Duplicate members or missing manifest")
        if any((info.is_dir() or (info.create_system == 3 and
                                 stat.S_ISLNK(info.external_attr >> 16)) or
                info.file_size < 0 or info.file_size > MAX_MEMBER_BYTES)
               for info in infos):
            raise ValueError("Invalid, symbolic-link or oversized ZIP member")
        total = sum(info.file_size for info in infos)
        if total > MAX_TOTAL_BYTES:
            raise ValueError("ZIP expands to more than the maximum permitted size")
        if set(names) != {MANIFEST_NAME} | {name for name in names if name.startswith("evidence/")}:
            raise ValueError("Unexpected ZIP member")
        manifest = json.loads(z.read(MANIFEST_NAME))
        if not isinstance(manifest, dict) or manifest.get("kind") != FORMAT_KIND or manifest.get("schema_version") != 1:
            raise ValueError("Unexpected export manifest")
        rows = manifest.get("files")
        if not isinstance(rows, list) or not rows or len(rows) > MAX_FILES or manifest.get("evidence_count") != len(rows):
            raise ValueError("Manifest evidence count mismatch")
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"path", "sha256", "size_bytes"}:
                raise ValueError("Invalid manifest file record")
            name = row["path"]
            if not _relative_allowed(name) or name in entries or "evidence/" + name not in names:
                raise ValueError("Unexpected/duplicate evidence path")
            raw = z.read("evidence/" + name)
            if (not isinstance(row["size_bytes"], int) or len(raw) != row["size_bytes"] or
                    _sha(raw) != row["sha256"]):
                raise ValueError("Evidence checksum or length mismatch")
            entries[name] = raw
        if set(names) != {MANIFEST_NAME} | {"evidence/" + name for name in entries}:
            raise ValueError("Extra ZIP entries not listed in manifest")
        model_hash = _inspect_evidence(entries)
        if manifest.get("frozen_model_canonical_sha256") != model_hash:
            raise ValueError("Frozen-model hash differs from manifest")
    return {"status": "verified", "archive": str(archive),
            "archive_sha256": digest, "sidecar_verified": sidecar.exists(),
            "evidence_count": len(entries), "frozen_model_canonical_sha256": model_hash}


def restore_check(archive: Path) -> dict:
    """Prove every bundled byte can be extracted and rehashed in a throwaway folder.

    This is deliberately NOT a command to restore into the active project: doing
    so could overwrite new prospective evidence or the frozen training model.
    """
    summary = verify_export(archive)
    with tempfile.TemporaryDirectory(prefix="gridwise-evidence-restore-test-") as temp:
        scratch = Path(temp)
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read(MANIFEST_NAME))
            for item in manifest["files"]:
                relative = item["path"]
                if not _relative_allowed(relative):
                    raise ValueError(f"Unsafe restore destination in archive: {relative}")
                restored = scratch.joinpath(*PurePosixPath(relative).parts)
                restored.parent.mkdir(parents=True, exist_ok=True)
                payload = z.read("evidence/" + relative)
                _write_exclusive(restored, payload)
                if _hash_file(restored) != item["sha256"]:
                    raise ValueError(f"Restored evidence SHA-256 mismatch: {relative}")
        summary["restore_status"] = "verified"
        summary["files_test_restored"] = len(manifest["files"])
        summary["restore_location"] = "temporary folder automatically removed"
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 33: portable, verifiable shadow-evidence backups")
    actions = parser.add_subparsers(dest="action", required=True)
    create = actions.add_parser("create", help="export immutable research evidence to a chosen folder")
    create.add_argument("--root", type=Path, default=None)
    create.add_argument("--destination", type=Path, required=True)
    verify = actions.add_parser("verify", help="offline verify an exported ZIP and checksum sidecar")
    verify.add_argument("--archive", type=Path, required=True)
    restore = actions.add_parser("restore-check", help="temporarily extract and hash every original evidence file")
    restore.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "create":
        if __package__ in (None, ""):
            parser.error("Create using python -m gridwise.evidence_export; standalone script supports verify only")
        from .refresh import ROOT
        result = create_export(args.root or ROOT, args.destination)
    elif args.action == "restore-check":
        result = restore_check(args.archive)
    else:
        result = verify_export(args.archive)
    print(json.dumps(result, indent=2))
    print("No forecast issuance, retraining, data refresh, scheduler or original archive changes.")


if __name__ == "__main__":
    main()
