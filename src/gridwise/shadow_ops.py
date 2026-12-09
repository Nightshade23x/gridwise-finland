"""Phase 29: fail-closed, opt-in orchestration of prospective shadow evaluation.

This worker does not select, fit or modify a model. Its default ``status`` action
is read-only. ``run`` explicitly refreshes local measurements, backs up immutable
source evidence, conditionally archives ONE new learned-model forecast, and
recalculates already-existing verifiers and the Phase 28 overview.

Daily scheduling is optional and handled outside Python by Windows Task Scheduler.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from typing import Callable

import pandas as pd

from . import guarded_candidate, learned_shadow, level_shift_shadow, shadow_overview
from .refresh import LIVE_CSV, ROOT, atomic_json

BACKUP_DIR = Path("data/live/shadow_ops_backups")
MANIFEST = Path("data/live/shadow_ops_manifest.json")
RUNS_DIR = Path("data/live/shadow_ops_runs")
LOCK = Path("data/live/shadow_ops.lock")
MAX_ISSUES_PER_LOCAL_DAY = 1


def _timestamp(value=None) -> pd.Timestamp:
    stamp = pd.Timestamp.now(tz="UTC") if value is None else pd.Timestamp(value)
    if stamp.tzinfo is None or pd.isna(stamp):
        raise ValueError("An aware UTC timestamp is required")
    return stamp.tz_convert("UTC")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources(root: Path) -> list[Path]:
    """Validate complete archives and frozen model before handling any backup."""
    learned_archived = learned_shadow.archived_snapshots(root)  # content-addressed checks
    level_shift_shadow.archived_snapshots(root)
    model = root / learned_shadow.MODEL
    if not model.is_file():
        raise FileNotFoundError(f"Frozen Phase 27 model missing: {model}; do NOT refreeze it")
    _, model_digest = learned_shadow.read_model(root)  # validates frozen configuration
    if any(doc["model_sha256"] != model_digest for _, doc in learned_archived):
        raise ValueError("An archived learned forecast references a different frozen model; refusing issuance")
    paths = [model]
    paths += sorted((root / learned_shadow.ARCHIVE).glob("*.json"))
    paths += sorted((root / level_shift_shadow.ARCHIVE).glob("*.json"))
    # New Phase36 sidecars must be source-linked and match the fixed policy.
    guarded_candidate.archived_sidecars(root, originals=dict(learned_archived))
    paths += sorted((root / guarded_candidate.ARCHIVE).glob("*.json"))
    return paths


def _backup_path(root: Path, source: Path) -> Path:
    relative = source.relative_to(root)
    # Mirror data/live subpaths to avoid colliding filenames across experiments.
    if relative.parts[:2] != ("data", "live"):
        raise ValueError("Cannot back up a source outside data/live")
    return root / BACKUP_DIR / Path(*relative.parts[2:])


def backup_evidence(root: Path, *, now=None) -> dict:
    """Copy evidence only once, then verify every existing backup byte-for-byte.

    This is a local duplicate and tamper alarm, not an off-device disaster backup.
    Existing backups are never replaced. A mismatch fails before new issuance.
    """
    root = root.resolve()
    sources = _sources(root)
    planned = []
    for path in sources:
        expected = _digest(path)
        copy = _backup_path(root, path)
        if copy.exists() and _digest(copy) != expected:
            raise ValueError(f"Backup mismatch, refusing to continue: {copy}")
        planned.append((path, copy, expected))
    created = 0
    for source, target, expected in planned:
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            handle = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if _digest(target) != expected:
                raise ValueError(f"Concurrent backup conflict: {target}") from None
            continue
        try:
            with os.fdopen(handle, "wb") as stream:
                with source.open("rb") as incoming:
                    while True:
                        chunk = incoming.read(1024 * 1024)
                        if not chunk:
                            break
                        stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            if _digest(target) != expected or _digest(source) != expected:
                raise ValueError(f"Source changed during backup: {source}")
            created += 1
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    items = [{"source": str(source.relative_to(root)).replace("\\", "/"),
              "backup": str(copy.relative_to(root)).replace("\\", "/"),
              "sha256": expected} for source, copy, expected in planned]
    report = {"schema_version": 1, "kind": "shadow_ops_evidence_manifest",
              "generated_at_utc": _timestamp(now).isoformat(),
              "evidence_count": len(items), "new_backups": created,
              "files": items,
              "limitations": ["Local backup copies are on the same computer; make an off-device copy.",
                              "Refresh may add newly published demand measurements, but never changes archived forecasts."]}
    atomic_json(root / MANIFEST, report)
    return report


def issue_decision(root: Path, *, now=None) -> dict:
    """Policy based solely on issuance/target timestamps, never forecast errors."""
    now_utc = _timestamp(now)
    archived = learned_shadow.archived_snapshots(root.resolve())
    first_target = now_utc.floor("15min") + timedelta(minutes=15)
    if not archived:
        return {"can_issue": True, "reason": "first_issuance", "existing_issuances": 0,
                "next_target_start_utc": first_target.isoformat(),
                "latest_target_end_utc": None}
    snapshots = [doc for _, doc in archived]
    last_target = max(_timestamp(doc["points"][-1]["timestamp_utc"]) for doc in snapshots)
    same_day = any(_timestamp(doc["issued_at_utc"]).tz_convert("Europe/Helsinki").date() ==
                   now_utc.tz_convert("Europe/Helsinki").date() for doc in snapshots)
    # Strictly disjoint target windows, even if a manual issue was made midday.
    if first_target <= last_target:
        reason = "overlapping_target_window"
    elif same_day:
        reason = "already_issued_on_finland_calendar_day"
    else:
        reason = "nonoverlapping_day_available"
    return {"can_issue": reason == "nonoverlapping_day_available", "reason": reason,
            "existing_issuances": len(snapshots),
            "next_target_start_utc": first_target.isoformat(),
            "latest_target_end_utc": last_target.isoformat()}


def current_status(root: Path, *, now=None) -> dict:
    """Read-only inspection: no network requests and no writes to the project."""
    root = root.resolve()
    decision = issue_decision(root, now=now)
    model_path = root / learned_shadow.MODEL
    if model_path.is_file():
        _, digest = learned_shadow.read_model(root)
        if any(doc["model_sha256"] != digest for _, doc in learned_shadow.archived_snapshots(root)):
            decision["can_issue"] = False
            decision["reason"] = "archived_model_hash_mismatch"
        model_status = "frozen"
    else:
        digest, model_status = None, "missing"
        decision["can_issue"] = False
        decision["reason"] = "missing_frozen_model"
    return {"schema_version": 1, "kind": "shadow_ops_status",
            "checked_at_utc": _timestamp(now).isoformat(),
            "model_status": model_status, "model_sha256": digest,
            "decision": decision,
            "level_shift_archived": len(level_shift_shadow.archived_snapshots(root)),
            "backup_manifest_exists": (root / MANIFEST).is_file(),
            "measurement_store_exists": (root / LIVE_CSV).is_file(),
            "refresh_performed": False, "issued": False}


def _refresh_local(root: Path) -> None:
    """Same local venv, same .env, same root as manual `gridwise.refresh`."""
    env = os.environ.copy()
    env["GRIDWISE_PROJECT_ROOT"] = str(root)
    subprocess.run([sys.executable, "-m", "gridwise.refresh"],
                   cwd=root, env=env, check=True)


def _log_once(root: Path, data: dict) -> Path:
    directory = root / RUNS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    name = _timestamp(data["started_at_utc"]).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"{name}-{uuid.uuid4().hex[:12]}.json"
    payload = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def run_cycle(root: Path, *, refresh: Callable[[Path], None] | None = None,
              issue: bool = True, now=None) -> dict:
    """Run once with an exclusive lock; never schedule internally.

    A failure is audit-logged and propagated. Already issued immutable files
    survive later report failure; rerunning does not duplicate their target span.
    """
    root = root.resolve()
    root.joinpath(LOCK).parent.mkdir(parents=True, exist_ok=True)
    lock_path = root / LOCK
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"Shadow operations already running or stale lock: {lock_path}") from None
    started = _timestamp(now)
    result: dict = {"schema_version": 1, "kind": "shadow_ops_run",
                    "started_at_utc": started.isoformat(), "status": "running",
                    "refresh": "not_run", "issue": "not_attempted", "archive_path": None,
                    "candidate_archive_path": None,
                    "error": None}
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"pid={os.getpid()} started={started.isoformat()}\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # Detect corrupt archives/backups before contacting the source.
            before = backup_evidence(root, now=started)
            result["backups_preflight"] = before["evidence_count"]
            if refresh is None:
                _refresh_local(root)
            else:
                refresh(root)
            result["refresh"] = "ok"
            # Verify old experiments first; verify also checks archived fingerprints.
            phase22 = level_shift_shadow.run_verification(root)
            result["level_shift_verified"] = phase22["issuance_count"]
            current = _timestamp() if now is None else started
            decision = issue_decision(root, now=current)
            result["decision"] = decision
            if not issue:
                result["issue"] = "disabled_by_verify_only"
            elif not decision["can_issue"]:
                result["issue"] = f"skipped_{decision['reason']}"
            else:
                frozen, model_hash = learned_shadow.read_model(root)
                # Avoid relying on old source observations after a failed refresh.
                from .forward import combined_demand
                snapshot = learned_shadow.build_snapshot(combined_demand(root), current, frozen, model_hash)
                # A second check immediately before create-exclusive archive.
                if not issue_decision(root, now=current)["can_issue"]:
                    raise RuntimeError("Another issuance appeared during the current run")
                path = learned_shadow.archive_snapshot(root, snapshot)
                result["issue"] = "issued"
                result["archive_path"] = str(path.relative_to(root)).replace("\\", "/")
                snapshot_hash = hashlib.sha256(learned_shadow._canonical(snapshot)).hexdigest()
                result["forecast_id"] = snapshot_hash[:20]
                # NEW issues only. Never backfill any previously sealed forecast.
                candidate_path = guarded_candidate.issue_for_new_snapshot(
                    root, snapshot, snapshot_hash, now=_timestamp() if now is None else current)
                result["candidate_archive_path"] = str(candidate_path.relative_to(root)).replace("\\", "/")
            # Archive the new issuance before touching replaceable verification reports.
            manifest = backup_evidence(root)
            result["backed_up_count"] = manifest["evidence_count"]
            result["new_backups"] = before["new_backups"] + manifest["new_backups"]
            learned_report = learned_shadow.run_verification(root)
            overview = shadow_overview.build_report(root)
            result["learned_verified"] = learned_report["issuance_count"]
            result["overview_complete_learned"] = next(c["independent_complete_count"]
                    for c in overview["cohorts"] if c["id"] == "learned")
            result["overview_complete_level_shift"] = next(c["independent_complete_count"]
                    for c in overview["cohorts"] if c["id"] == "level_shift")
            result["status"] = "ok"
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"[:1000]
            raise
        finally:
            result["finished_at_utc"] = _timestamp().isoformat()
            _log_once(root, result)
        return result
    finally:
        lock_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 29: local, opt-in prospective shadow operations")
    parser.add_argument("action", choices=("status", "run", "verify"), nargs="?", default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == "status":
        value = current_status(args.root)
        print(json.dumps(value, indent=2))
        print("Read-only status; no forecast issued or refreshed.")
        return
    result = run_cycle(args.root, issue=args.action == "run")
    print(f"Phase 29 {args.action}: {result['status']} | refresh={result['refresh']} | "
          f"issue={result['issue']} | backed up={result['backed_up_count']} evidence files")
    if result["archive_path"]:
        print(f"New immutable forecast: {result['archive_path']}")
    if result["candidate_archive_path"]:
        print(f"New immutable cautious candidate: {result['candidate_archive_path']}")
    print(f"Complete learned forecasts: {result['overview_complete_learned']} | "
          f"complete Phase 22 forecasts: {result['overview_complete_level_shift']}")
    print(f"Audit logs: {args.root.resolve() / RUNS_DIR}")
    print("No model refit, operational forecast update or public demo change.")


if __name__ == "__main__":
    main()
