"""Phase 37: bounded, audited retry of pre-issuance Fingrid anchor delays.

This wrapper never constructs or backfills predictions. Every attempt calls the
original Phase 29/36 fail-closed runner afresh, with its independent archive,
model, lock, freshness, nonoverlap and candidate-sidecar protections.

Only an EXACT, audited pre-issuance anchor-availability failure may be retried.
A missing audit, an issued snapshot, another failure or a changed local day
prevents retry. No implicit catch-up for past forecast windows.
"""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid
from typing import Callable

import pandas as pd

from . import guarded_candidate, learned_shadow, level_shift_shadow, shadow_ops
from .refresh import ROOT

RETRY_AUDITS = Path("data/live/shadow_retry_runs")
RETRYABLE_ERROR = "Insufficient available anchor observations"
DEFAULT_ATTEMPTS = 3
DEFAULT_DELAY_MINUTES = 10


def _timestamp(value=None) -> pd.Timestamp:
    stamp = pd.Timestamp.now(tz="UTC") if value is None else pd.Timestamp(value)
    if stamp.tzinfo is None or pd.isna(stamp):
        raise ValueError("An aware UTC timestamp is required")
    return stamp.tz_convert("UTC")


def _local_day(value) -> date:
    return _timestamp(value).tz_convert("Europe/Helsinki").date()


def _audit_paths(root: Path) -> set[Path]:
    return set((root / shadow_ops.RUNS_DIR).glob("*.json"))


def _evidence_fingerprints(root: Path) -> dict[str, str]:
    """Detect any original or cautious sidecar created or changed on failure."""
    result = {}
    for directory in (learned_shadow.ARCHIVE, level_shift_shadow.ARCHIVE, guarded_candidate.ARCHIVE):
        for path in (root / directory).glob("*.json"):
            name = path.relative_to(root).as_posix()
            result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    model = root / learned_shadow.MODEL
    if model.is_file():
        result[model.relative_to(root).as_posix()] = hashlib.sha256(model.read_bytes()).hexdigest()
    return result


def _audit_confirms_preissue_failure(root: Path, previous: set[Path]) -> tuple[bool, str]:
    newly_written = _audit_paths(root) - previous
    if len(newly_written) != 1:
        return False, "expected_exactly_one_new_phase29_audit"
    try:
        report = json.loads(next(iter(newly_written)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "invalid_phase29_audit"
    if (report.get("schema_version") != 1 or report.get("kind") != "shadow_ops_run" or
            report.get("status") != "failed" or report.get("refresh") != "ok" or
            report.get("issue") != "not_attempted" or
            report.get("error") != f"ValueError: {RETRYABLE_ERROR}" or
            report.get("archive_path") is not None or
            report.get("candidate_archive_path") is not None):
        return False, "audit_not_safe_preissuance_failure"
    return True, "audited_preissuance_anchor_delay"


def _append_audit(root: Path, report: dict) -> Path:
    directory = root / RETRY_AUDITS
    directory.mkdir(parents=True, exist_ok=True)
    name = _timestamp(report["started_at_utc"]).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"{name}-{uuid.uuid4().hex[:12]}.json"
    report["audit_path"] = path.relative_to(root).as_posix()
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def run_with_retries(root: Path, *, max_attempts: int = DEFAULT_ATTEMPTS,
                     delay_minutes: int = DEFAULT_DELAY_MINUTES,
                     run_cycle: Callable[[Path], dict] | None = None,
                     sleeper: Callable[[float], None] | None = None,
                     utc_now: Callable[[], object] | None = None) -> dict:
    """Run with a small, fixed retry budget; return an append-only audited result.

    A single failure is never hidden: the Phase 29 audit stays in place. Failure
    after issuing any evidence cannot retry; Phase 36 sidecars must not be
    backfilled by a subsequent attempt. The caller receives a failed status.
    """
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or not 1 <= max_attempts <= 6:
        raise ValueError("max_attempts must be between 1 and 6")
    if isinstance(delay_minutes, bool) or not isinstance(delay_minutes, int) or not 1 <= delay_minutes <= 60:
        raise ValueError("delay_minutes must be between 1 and 60")
    root = root.resolve()
    execute = shadow_ops.run_cycle if run_cycle is None else run_cycle
    pause = time.sleep if sleeper is None else sleeper
    clock = (lambda: pd.Timestamp.now(tz="UTC")) if utc_now is None else utc_now
    first_time = _timestamp(clock())
    initial_day = _local_day(first_time)
    report = {
        "schema_version": 1,
        "kind": "prospective_shadow_retry_run",
        "started_at_utc": first_time.isoformat(),
        "finland_issue_day": initial_day.isoformat(),
        "max_attempts": max_attempts,
        "delay_minutes": delay_minutes,
        "status": "running",
        "reason": None,
        "attempt_count": 0,
        "attempts": [],
        "original_archive_unchanged_during_retries": True,
        "model_refitted": False,
        "backfills_permitted": False,
        "last_error": None,
    }
    try:
        for attempt_no in range(1, max_attempts + 1):
            if _local_day(clock()) != initial_day:
                report.update(status="failed", reason="local_calendar_day_changed")
                break
            previous_audits = _audit_paths(root)
            before = _evidence_fingerprints(root)
            attempt = {"attempt": attempt_no, "started_at_utc": _timestamp(clock()).isoformat()}
            report["attempts"].append(attempt)
            report["attempt_count"] = attempt_no
            try:
                result = execute(root)
            except Exception as exc:
                description = f"{type(exc).__name__}: {exc}"[:1000]
                attempt.update(status="failed", error=description)
                report["last_error"] = description
                after = _evidence_fingerprints(root)
                if after != before:
                    report["original_archive_unchanged_during_retries"] = False
                    report.update(status="failed", reason="evidence_changed_during_failed_attempt")
                    break
                if type(exc) is not ValueError or str(exc) != RETRYABLE_ERROR:
                    report.update(status="failed", reason="nonretryable_failure")
                    break
                audited, reason = _audit_confirms_preissue_failure(root, previous_audits)
                if not audited:
                    report.update(status="failed", reason=reason)
                    break
                if attempt_no == max_attempts:
                    report.update(status="failed", reason="anchor_retry_budget_exhausted")
                    break
                # Fail closed when an overlapping issuance or another calendar-day
                # limit appears while handling a delayed source.
                try:
                    eligibility = shadow_ops.issue_decision(root, now=_timestamp(clock()))
                except Exception as gate_exc:
                    attempt["eligibility_error"] = f"{type(gate_exc).__name__}: {gate_exc}"[:1000]
                    report.update(status="failed", reason="issuance_gate_unavailable")
                    break
                if not eligibility["can_issue"]:
                    report.update(status="failed", reason="issuance_no_longer_eligible")
                    attempt["eligibility_reason"] = eligibility["reason"]
                    break
                attempt["retryable"] = True
                attempt["retry_delay_minutes"] = delay_minutes
                print(f"Phase 37 attempt {attempt_no}/{max_attempts}: audited missing anchor; "
                      f"retrying after {delay_minutes} minutes with a fresh Fingrid refresh.", flush=True)
                pause(delay_minutes * 60)
                continue
            if result.get("status") != "ok":
                attempt.update(status="failed", error="Phase 29 returned non-ok without raising")
                report.update(status="failed", reason="phase29_did_not_return_ok",
                              last_error="Phase 29 returned non-ok without raising")
                break
            attempt.update(status="ok", issue=result.get("issue"),
                           archive_path=result.get("archive_path"),
                           candidate_archive_path=result.get("candidate_archive_path"))
            report.update(status="ok", reason="phase29_cycle_succeeded",
                          last_error=None, final_issue=result.get("issue"),
                          archive_path=result.get("archive_path"),
                          candidate_archive_path=result.get("candidate_archive_path"))
            break
        else:
            report.update(status="failed", reason="retry_loop_exited_without_success")
    except BaseException as exc:
        # Interrupted runs are still recorded but never assumed successful.
        report.update(status="failed", reason="retry_runner_interrupted",
                      last_error=f"{type(exc).__name__}: {exc}"[:1000])
        raise
    finally:
        report["finished_at_utc"] = _timestamp(clock()).isoformat()
        _append_audit(root, report)
    return report


def read_status(root: Path) -> dict:
    """Read-only summary of retry configuration and last recorded attempt."""
    paths = sorted((root.resolve() / RETRY_AUDITS).glob("*.json"))
    report = None
    if paths:
        report = json.loads(paths[-1].read_text(encoding="utf-8"))
    return {"schema_version": 1, "kind": "shadow_retry_status",
            "defaults": {"max_attempts": DEFAULT_ATTEMPTS,
                         "delay_minutes": DEFAULT_DELAY_MINUTES},
            "last_run": report, "network_requested": False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 37: bounded retries of audited pre-issuance anchor delays")
    parser.add_argument("action", choices=("run", "status"), nargs="?", default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS)
    parser.add_argument("--delay-minutes", type=int, default=DEFAULT_DELAY_MINUTES)
    args = parser.parse_args(argv)
    if args.action == "status":
        print(json.dumps(read_status(args.root), indent=2))
        print("Read-only status. No refresh, archive or retry attempted.")
        return 0
    report = run_with_retries(args.root, max_attempts=args.attempts,
                              delay_minutes=args.delay_minutes)
    print(f"Phase 37: status={report['status']} | attempts={report['attempt_count']} | "
          f"reason={report['reason']}")
    if report.get("final_issue"):
        print(f"Phase 29 issuance={report['final_issue']} | candidate={report.get('candidate_archive_path')}")
    if report.get("last_error"):
        print(f"Last attempt error: {report['last_error']}")
    print(f"Append-only audit: {args.root.resolve() / report['audit_path']}")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
