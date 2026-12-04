"""Phase 30: passive, evidence-aware health monitor for local shadow operations.

The default CLI action is strictly read-only. Report generation writes only its
replaceable health JSON. No downloads, model fitting, forecast issuance, archive
edits, backups, or scheduled tasks occur in this module.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

REPORT = Path("data/live/shadow_health.json")
MAX_MEASUREMENT_LAG_HOURS = 4.0
CRITICAL_MEASUREMENT_LAG_HOURS = 8.0
ISSUANCE_GAP_NOTICE_HOURS = 30.0
RUN_STALE_HOURS = 36.0
OVERVIEW_STALE_HOURS = 36.0
LOCK_STALE_HOURS = 2.0
STATUSES = {"ok", "warning", "critical"}


def _now(value=None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        stamp = value
    else:
        # Accept ISO8601 with a trailing Z in offline tests and CLI callers.
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("An offset-aware timestamp is required")
    return stamp.astimezone(timezone.utc)


def _age_hours(then: datetime, now: datetime) -> float:
    return round((now - then).total_seconds() / 3600, 3)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(checks: list[dict], key: str, status: str, message: str, **details: Any) -> None:
    if status not in STATUSES:
        raise ValueError("Unrecognized health severity")
    checks.append({"id": key, "status": status, "message": message, "details": details})


def _backup_health(root: Path, sources: list[Path], checks: list[dict]) -> None:
    from . import shadow_ops as ops

    destination = root / ops.BACKUP_DIR
    missing, mismatched = [], []
    expected_paths = set()
    for src in sources:
        target = ops._backup_path(root, src)
        expected_paths.add(target.resolve())
        if not target.is_file():
            missing.append(str(src.relative_to(root)).replace("\\", "/"))
        elif _sha(src) != _sha(target):
            mismatched.append(str(src.relative_to(root)).replace("\\", "/"))
    orphaned = [str(p.relative_to(root)).replace("\\", "/") for p in
                destination.rglob("*.json") if p.resolve() not in expected_paths] if destination.exists() else []
    manifest_path = root / ops.MANIFEST
    inventory_missing = []
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("schema_version") != 1 or
                    manifest.get("kind") != "shadow_ops_evidence_manifest" or
                    manifest.get("evidence_count") != len(manifest.get("files", []))):
                raise ValueError("Invalid backup inventory schema")
            recorded = {i["source"]: i["sha256"] for i in manifest["files"]}
            if len(recorded) != len(manifest["files"]):
                raise ValueError("Duplicate backup manifest paths")
            for item in manifest["files"]:
                source = root / item["source"]
                expected_backup = ops._backup_path(root, source)
                if (item.get("backup") != str(expected_backup.relative_to(root)).replace("\\", "/") or
                        not isinstance(item["sha256"], str) or len(item["sha256"]) != 64):
                    raise ValueError("Manifest backup location or fingerprint is invalid")
            for src in sources:
                relative = str(src.relative_to(root)).replace("\\", "/")
                if relative not in recorded:
                    inventory_missing.append(relative)
                elif recorded[relative] != _sha(src):
                    mismatched.append(relative + " (inventory)")
            for original in recorded:
                if not (root / original).is_file():
                    orphaned.append(original + " (inventory)")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            _check(checks, "backups", "critical", f"Backup manifest is invalid: {exc}",
                   evidence_files=len(sources))
            return
    if mismatched or orphaned:
        _check(checks, "backups", "critical", "Backup/inventory integrity mismatch; investigate before another issuance.",
               evidence_files=len(sources), mismatched=mismatched[:10], orphaned=orphaned[:10],
               missing_count=len(missing))
    elif missing or inventory_missing or not manifest_path.is_file():
        _check(checks, "backups", "warning", "Local immutable evidence is not fully backed up; run Phase 29 verify.",
               evidence_files=len(sources), missing_count=len(missing),
               missing=missing[:10], unlisted_evidence=inventory_missing[:10],
               manifest_exists=manifest_path.is_file())
    else:
        _check(checks, "backups", "ok", "All frozen-model and archive backups match their sources.",
               evidence_files=len(sources), matched_backups=len(sources), off_device_backup_confirmed=False)


def _measurements_health(root: Path, now: datetime, checks: list[dict]) -> dict:
    from .refresh import LIVE_CSV, STATUS_JSON, read_measurements

    path = root / LIVE_CSV
    if not path.is_file():
        _check(checks, "measurements", "critical", "Recent Fingrid measurement store is missing.")
        return {"latest_measurement_utc": None, "lag_hours": None, "rows": 0}
    try:
        data = read_measurements(path)
        if data.empty:
            raise ValueError("Recent measurement store is empty")
        latest = data["timestamp_utc"].max().to_pydatetime().astimezone(timezone.utc)
        lag = _age_hours(latest, now)
        if lag < -0.02:
            raise ValueError("Source measurements extend into the future")
        status_file = root / STATUS_JSON
        refresh = json.loads(status_file.read_text(encoding="utf-8")) if status_file.is_file() else {}
        failed_refresh = refresh.get("status") == "failed"
        source_gaps = refresh.get("last_7_days", {}).get("missing_slots", 0)
        if lag > CRITICAL_MEASUREMENT_LAG_HOURS:
            severity, msg = "critical", "Latest measured demand is too old for reliable shadow monitoring."
        elif lag > MAX_MEASUREMENT_LAG_HOURS or failed_refresh or source_gaps:
            severity, msg = "warning", "Demand source is delayed, a refresh failed, or recent gaps were reported."
        else:
            severity, msg = "ok", "Recent measured demand appears up to date."
        _check(checks, "measurements", severity, msg, lag_hours=lag,
               latest_measurement_utc=latest.isoformat(), rows=len(data),
               last_refresh_status=refresh.get("status", "unknown"), recent_source_gaps=source_gaps)
        return {"latest_measurement_utc": latest.isoformat(), "lag_hours": lag, "rows": len(data)}
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        _check(checks, "measurements", "critical", f"Saved measurements are invalid: {exc}")
        return {"latest_measurement_utc": None, "lag_hours": None, "rows": 0}


def _run_history(root: Path, now: datetime, checks: list[dict]) -> dict:
    from .shadow_ops import RUNS_DIR, LOCK
    logs = sorted((root / RUNS_DIR).glob("*.json"))
    latest = None
    if logs:
        try:
            entries = []
            for path in logs[-300:]:
                item = json.loads(path.read_text(encoding="utf-8"))
                if (item.get("kind") != "shadow_ops_run" or
                        item.get("status") not in ("ok", "failed")):
                    raise ValueError(f"Invalid Phase 29 audit: {path.name}")
                begun = _now(item["started_at_utc"])
                if begun > now + timedelta(minutes=5):
                    raise ValueError("Audit timestamp is in the future")
                entries.append((begun, item))
            begun, latest = max(entries, key=lambda x: x[0])
            age = _age_hours(begun, now)
            if latest["status"] == "failed":
                severity, msg = "warning", "The most recent Phase 29 run failed; inspect its audit."
            elif age > RUN_STALE_HOURS:
                severity, msg = "warning", "No Phase 29 run has been recorded recently; scheduling is optional."
            else:
                severity, msg = "ok", "The most recent local shadow-operations run succeeded."
            _check(checks, "runs", severity, msg, latest_run_utc=begun.isoformat(),
                   hours_since_run=age, latest_run_status=latest["status"],
                   run_log_count=len(logs), scheduling_confirmed=False)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            _check(checks, "runs", "critical", f"Shadow-operation audit cannot be trusted: {exc}")
    else:
        _check(checks, "runs", "warning", "No Phase 29 audit runs yet. Manual operation is possible; scheduling is opt-in.",
               run_log_count=0, scheduling_confirmed=False)
    # A running lock may be legitimate. Never delete or rewrite one automatically.
    lock_states = []
    for relative in (LOCK, Path("data/live/refresh.lock")):
        path = root / relative
        if path.exists():
            age = _age_hours(datetime.fromtimestamp(path.stat().st_mtime, timezone.utc), now)
            lock_states.append({"path": str(relative).replace("\\", "/"), "age_hours": age})
    if not lock_states:
        _check(checks, "locks", "ok", "No shadow-operations or refresh lock files are present.")
    elif any(x["age_hours"] > LOCK_STALE_HOURS for x in lock_states):
        _check(checks, "locks", "critical", "A lock may be stale; inspect the process before manual recovery.", locks=lock_states)
    else:
        _check(checks, "locks", "warning", "A lock exists; an operation might be running.", locks=lock_states)
    return {"latest_run_status": latest["status"] if latest else None, "run_log_count": len(logs)}


def _overview_health(root: Path, now: datetime, checks: list[dict]) -> dict:
    from .shadow_overview import REPORT as OVERVIEW, validate_report
    from .refresh import LIVE_CSV

    path = root / OVERVIEW
    if not path.is_file():
        _check(checks, "evaluation", "warning", "No saved prospective overview; run python -m gridwise.shadow_overview.")
        return {"completed_learned": None, "completed_level_shift": None, "overview_generated_at_utc": None}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        validate_report(report)
        generated = _now(report["generated_at_utc"])
        if generated > now + timedelta(minutes=5):
            raise ValueError("Overview was generated in the future")
        measured = root / LIVE_CSV
        source_mtime = report.get("measurement_source_mtime_ns")
        stale_data = (measured.exists() and (source_mtime != measured.stat().st_mtime_ns or
                      report.get("measurement_source_sha256") != _sha(measured))) or (
                      not measured.exists() and source_mtime is not None)
        age = _age_hours(generated, now)
        severity = "warning" if stale_data or age > OVERVIEW_STALE_HOURS else "ok"
        msg = "Saved evaluation is stale; recalculate before interpreting scores." if severity == "warning" else (
              "Latest saved evaluation is current; cohorts remain separate.")
        counts = {c["id"]: c["independent_complete_count"] for c in report["cohorts"]}
        _check(checks, "evaluation", severity, msg, generated_at_utc=generated.isoformat(),
               age_hours=age, stale_measurements=stale_data,
               complete_learned=counts["learned"], complete_level_shift=counts["level_shift"])
        return {"completed_learned": counts["learned"],
                "completed_level_shift": counts["level_shift"], "overview_generated_at_utc": generated.isoformat()}
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        _check(checks, "evaluation", "critical", f"Saved prospective overview is invalid: {exc}")
        return {"completed_learned": None, "completed_level_shift": None, "overview_generated_at_utc": None}


def build_report(root: Path, *, as_of=None) -> dict:
    """Compute health without ANY file writes, API requests, model fitting or issuance.

    This is an operational diagnostic, not a decision to deploy or a statistical
    assessment of MAE. 'Issuance gap' does not mean a scheduled job failed.
    """
    from . import shadow_ops as ops, learned_shadow

    root = Path(root).resolve()
    now = _now(as_of)
    checks: list[dict] = []
    frozen_digest = None
    sources = []
    try:
        sources = ops._sources(root)  # validates immutable snapshot fingerprints and frozen model relationship
        _, frozen_digest = learned_shadow.read_model(root)
        _check(checks, "provenance", "ok", "Frozen model and immutable forecast fingerprints are valid.",
               frozen_model_sha256=frozen_digest, evidence_files=len(sources))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _check(checks, "provenance", "critical", f"Frozen-model or archive integrity failed: {exc}")
    if sources:
        _backup_health(root, sources, checks)
    else:
        _check(checks, "backups", "critical", "Cannot verify backups until model/archive provenance is valid.")

    measurements = _measurements_health(root, now, checks)
    audits = _run_history(root, now, checks)
    try:
        if frozen_digest is None:
            raise ValueError("Frozen-model provenance is invalid; eligibility was not evaluated")
        decision = ops.issue_decision(root, now=now.isoformat())
        snapshots = learned_shadow.archived_snapshots(root)
        last_issued = max((_now(d["issued_at_utc"]) for _, d in snapshots), default=None)
        hours = _age_hours(last_issued, now) if last_issued else None
        if decision["can_issue"] and (hours is None or hours >= ISSUANCE_GAP_NOTICE_HOURS):
            _check(checks, "issuance", "warning", "Nonoverlapping issuance is eligible but none has been made recently. This is not proof of scheduler failure.",
                   reason=decision["reason"], last_issued_utc=last_issued.isoformat() if last_issued else None,
                   hours_since_last_issuance=hours, can_issue=True)
        else:
            _check(checks, "issuance", "ok", "Issuance eligibility is consistent with the nonoverlap gate.",
                   reason=decision["reason"], last_issued_utc=last_issued.isoformat() if last_issued else None,
                   hours_since_last_issuance=hours, can_issue=decision["can_issue"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _check(checks, "issuance", "critical", f"Issuance eligibility cannot be trusted: {exc}")
    evaluation = _overview_health(root, now, checks)
    overall = ("blocked" if any(c["status"] == "critical" for c in checks) else
               "attention" if any(c["status"] == "warning" for c in checks) else "healthy")
    return {"schema_version": 1, "kind": "prospective_shadow_health", "status": overall,
            "generated_at_utc": now.isoformat(),
            "checks": checks, "summary": {**measurements, **audits, **evaluation,
                                         "frozen_model_sha256": frozen_digest},
            "notes": ["Read-only inspection; no refresh, issuance, training, or archive changes.",
                      "Issuance eligibility is not evidence that a Windows scheduled task was enabled.",
                      "Freshness limits are operational heuristics, not forecast accuracy thresholds.",
                      "Cohort performance is reported separately by Phase 28; do not pool experiments.",
                      "Local integrity checks do not replace off-device backups."]}


def validate_report(report: dict) -> None:
    """Lightweight standalone validator: safe for use by API-only Docker image."""
    if (not isinstance(report, dict) or report.get("schema_version") != 1 or
            report.get("kind") != "prospective_shadow_health" or
            report.get("status") not in {"healthy", "attention", "blocked"} or
            not isinstance(report.get("summary"), dict)):
        raise ValueError("Invalid saved health report")
    _now(report["generated_at_utc"])
    checks = report.get("checks")
    if not isinstance(checks, list) or not checks or len(checks) > 30:
        raise ValueError("Invalid health checks")
    ids = set()
    for c in checks:
        if (not isinstance(c, dict) or not isinstance(c.get("id"), str) or
                c["id"] in ids or c.get("status") not in STATUSES or
                not isinstance(c.get("message"), str) or
                not isinstance(c.get("details"), dict)):
            raise ValueError("Invalid health check entry")
        ids.add(c["id"])
    expected = ("blocked" if any(c["status"] == "critical" for c in checks) else
                "attention" if any(c["status"] == "warning" for c in checks) else "healthy")
    if report["status"] != expected:
        raise ValueError("Overall health severity does not match check severities")


def main() -> None:
    from .refresh import ROOT, atomic_json

    parser = argparse.ArgumentParser(description="Passive, local shadow-operations health monitor")
    parser.add_argument("action", nargs="?", choices=("status", "report"), default="status",
                        help="status is read-only; report writes only the replaceable health JSON")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--strict", action="store_true", help="Exit 2 on any warning/critical finding")
    args = parser.parse_args()
    report = build_report(args.root)
    validate_report(report)
    if args.action == "report":
        atomic_json(args.root / REPORT, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    print("Health check only. No download, forecast issuance or model refit.")
    if args.action == "report":
        print(f"Saved: {(args.root / REPORT).resolve()}")
    if args.strict and report["status"] != "healthy":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
