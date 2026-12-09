"""Phase 36: prospectively issued conservative-correction research sidecars.

No retrospective backfilling, no model fitting, no change to sealed Phase 27
forecasts. Phase 29 invokes issue_for_new_snapshot ONLY immediately after it
creates a new Phase 27 archive. This is a fixed exploratory comparison, not a
promoted forecasting model or a claim of superiority.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import learned_shadow
from .evidence_quality import load_overview, MAX_OVERVIEW_AGE_HOURS
from .level_shift_shadow import _canonical
from .refresh import ROOT, LIVE_CSV, atomic_json, read_measurements

ARCHIVE = Path("data/live/guarded_candidate_archive")
REPORT = Path("data/live/guarded_candidate_evaluation.json")
# Predefined ahead of the first real issuance; never refit these parameters.
POLICY = {"id": "phase36-cautious-v1", "fraction_of_frozen_offset": 0.5,
          "maximum_absolute_offset_mw": 150.0, "decay_hours": 24.0,
          "reference": "uncorrected", "source": "frozen_learned_offset"}
MAX_ISSUANCE_DELAY_MINUTES = 10
MIN_COMPLETE_ISSUES_FOR_EXPLORATION = 30


def _hash(doc: dict) -> str:
    return hashlib.sha256(_canonical(doc)).hexdigest()


def _timestamp(value) -> pd.Timestamp:
    return learned_shadow.utc_timestamp(value)


def cautious_offset(learned_offset_mw: float) -> float:
    value = float(learned_offset_mw)
    if not math.isfinite(value) or abs(value) > learned_shadow.OFFSET_CAP_MW + 0.00001:
        raise ValueError("Invalid learned offset for cautious shadow")
    return float(np.clip(value * POLICY["fraction_of_frozen_offset"],
                         -POLICY["maximum_absolute_offset_mw"],
                         POLICY["maximum_absolute_offset_mw"]))


def _curve(source: dict) -> tuple[float, list[dict]]:
    target = learned_shadow.validate_snapshot(source)
    offset = cautious_offset(float(source["learned_offset_mw"]))
    stamp = _timestamp(source["issued_at_utc"])
    points = []
    for t, base in zip(target["timestamp_utc"], target["uncorrected_mw"]):
        lead = (t - stamp).total_seconds() / 3600.0
        value = max(0.0, float(base) + offset * math.exp(-lead / POLICY["decay_hours"]))
        points.append({"timestamp_utc": t.isoformat(), "cautious_mw": round(value, 3)})
    return offset, points


def create_sidecar(source: dict, source_digest: str, *, issued_at) -> dict:
    """Use issue-time inputs only; reject delayed or retrospective creation."""
    if source_digest != _hash(source):
        raise ValueError("Source forecast fingerprint mismatch")
    now = _timestamp(issued_at)
    original_time = _timestamp(source["issued_at_utc"])
    if not original_time <= now <= original_time + timedelta(minutes=MAX_ISSUANCE_DELAY_MINUTES):
        raise ValueError("Candidate issuance must accompany the new original forecast; no backfilling")
    offset, predictions = _curve(source)
    return {
        "schema_version": 1, "kind": "cautious_residual_shadow", "status": "issued",
        "issued_at_utc": source["issued_at_utc"], "created_at_utc": now.isoformat(),
        "source_snapshot_sha256": source_digest,
        "model_sha256": source["model_sha256"],
        "policy": dict(POLICY), "cautious_offset_mw": round(offset, 6),
        "points": predictions,
        "notes": ["Predeclared deterministic research candidate; no model fitting.",
                  "No actual outcomes available at issuance; do not backfill old forecasts."],
    }


def validate_sidecar(doc: dict, source: dict, source_digest: str) -> None:
    """Recompute every prediction from the original immutable issue-time bytes."""
    if (not isinstance(doc, dict) or doc.get("schema_version") != 1 or
            doc.get("kind") != "cautious_residual_shadow" or doc.get("status") != "issued" or
            doc.get("policy") != POLICY or doc.get("source_snapshot_sha256") != source_digest or
            source_digest != _hash(source) or doc.get("model_sha256") != source["model_sha256"] or
            doc.get("issued_at_utc") != source["issued_at_utc"]):
        raise ValueError("Cautious sidecar/source provenance or fixed policy mismatch")
    started = _timestamp(source["issued_at_utc"])
    created = _timestamp(doc["created_at_utc"])
    if not started <= created <= started + timedelta(minutes=MAX_ISSUANCE_DELAY_MINUTES):
        raise ValueError("Cautious candidate was not issued promptly with source; no backfill")
    offset, expected = _curve(source)
    if (not isinstance(doc.get("cautious_offset_mw"), (float, int)) or
            not math.isfinite(doc["cautious_offset_mw"]) or
            abs(doc["cautious_offset_mw"] - offset) > 1e-6):
        raise ValueError("Cautious offset does not match fixed policy")
    points = doc.get("points")
    if not isinstance(points, list) or len(points) != 96:
        raise ValueError("Cautious sidecar must contain 96 targets")
    for observed, exp in zip(points, expected):
        if (not isinstance(observed, dict) or set(observed) != {"timestamp_utc", "cautious_mw"} or
                observed["timestamp_utc"] != exp["timestamp_utc"] or
                type(observed["cautious_mw"]) not in (int, float) or
                not math.isfinite(observed["cautious_mw"]) or
                abs(observed["cautious_mw"] - exp["cautious_mw"]) > 0.000001):
            raise ValueError("Cautious sidecar curve does not match frozen issue-time inputs")


def archive_sidecar(root: Path, sidecar: dict, source: dict, digest: str) -> Path:
    validate_sidecar(sidecar, source, digest)
    stamp = _timestamp(sidecar["issued_at_utc"])
    path = root / ARCHIVE / f"{stamp.strftime('%Y%m%dT%H%M%S%fZ')}-{_hash(sidecar)[:20]}.json"
    return learned_shadow._write_once(path, sidecar)


def issue_for_new_snapshot(root: Path, source: dict, source_digest: str, *, now=None) -> Path:
    """Only called by Phase29 while it holds its exclusive issuance lock."""
    root = Path(root).resolve()
    known = {digest: doc for digest, doc in learned_shadow.archived_snapshots(root)}
    if source_digest not in known or _hash(known[source_digest]) != _hash(source):
        raise ValueError("Original forecast must be archived and validated before the sidecar")
    if any(doc.get("source_snapshot_sha256") == source_digest
           for _, doc in archived_sidecars(root, originals=known)):
        raise FileExistsError("A candidate sidecar already exists for the original issuance")
    from .shadow_ops import LOCK
    if not (root / LOCK).is_file():
        raise RuntimeError("Cautious issuance is only allowed within the Phase29 locked run")
    moment = pd.Timestamp.now(tz="UTC") if now is None else _timestamp(now)
    sidecar = create_sidecar(source, source_digest, issued_at=moment)
    return archive_sidecar(root, sidecar, source, source_digest)


def archived_sidecars(root: Path, *, originals: dict[str, dict] | None = None) -> list[tuple[str, dict]]:
    """Validate byte identity, source linkage and forecasting logic on every read."""
    root = Path(root).resolve()
    if originals is None:
        originals = dict(learned_shadow.archived_snapshots(root))
    output = []
    used = set()
    for path in sorted((root / ARCHIVE).glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        digest = _hash(doc)
        issued = _timestamp(doc["issued_at_utc"])
        if path.name != f"{issued.strftime('%Y%m%dT%H%M%S%fZ')}-{digest[:20]}.json":
            raise ValueError(f"Candidate sidecar filename/content fingerprint mismatch: {path.name}")
        source_digest = doc.get("source_snapshot_sha256")
        if source_digest not in originals or source_digest in used:
            raise ValueError("Cautious sidecar orphaned or duplicated source")
        validate_sidecar(doc, originals[source_digest], source_digest)
        used.add(source_digest)
        output.append((digest, doc))
    return output


def _metric(actual: np.ndarray, predicted: np.ndarray) -> dict:
    err = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite measured/predicted demand")
    return {"mae_mw": round(float(np.abs(err).mean()), 3),
            "bias_mw": round(float(err.mean()), 3)}


def build_evaluation(root: Path, *, as_of=None, write=False) -> dict:
    """Score only completed, nonoverlapping same-issuance forecasts, never old days."""
    root = Path(root).resolve()
    overview, overview_sha, age_hours = load_overview(root, as_of=as_of)
    originals = dict(learned_shadow.archived_snapshots(root))
    learned = next(c for c in overview["cohorts"] if c["id"] == "learned")
    records = {r["snapshot_sha256"]: r for r in learned["issuances"]}
    if set(originals) != set(records):
        raise ValueError("Phase28 report inventory differs from original immutable forecasts")
    evidence = archived_sidecars(root, originals=originals)
    if evidence:
        _, digest = learned_shadow.read_model(root)
        if any(doc["model_sha256"] != digest for _, doc in evidence):
            raise ValueError("Cautious sidecar references wrong frozen model")
    store = root / LIVE_CSV
    if not store.is_file():
        raise FileNotFoundError("Measured demand missing; run Phase29 verify")
    source_hash = hashlib.sha256(store.read_bytes()).hexdigest()
    if source_hash != overview["measurement_source_sha256"]:
        raise ValueError("Measured demand has changed since Phase28 verification")
    measured = read_measurements(store).set_index("timestamp_utc")["demand_mw"]
    rows = []
    scored = []
    for sidecar_sha, doc in evidence:
        original = originals[doc["source_snapshot_sha256"]]
        phase28 = records[doc["source_snapshot_sha256"]]
        eligible = phase28["status"] == "complete" and phase28["nonoverlapping"]
        result = {"forecast_id": phase28["forecast_id"], "source_sha256": doc["source_snapshot_sha256"],
                  "sidecar_sha256": sidecar_sha, "issued_at_utc": doc["issued_at_utc"],
                  "status": phase28["status"], "included": eligible,
                  "matched_targets": phase28["matched_targets"], "cautious_offset_mw": doc["cautious_offset_mw"],
                  "mae_mw": None, "delta_vs_uncorrected_mw": None, "delta_vs_learned_mw": None}
        if eligible:
            target = pd.DatetimeIndex([_timestamp(x["timestamp_utc"]) for x in doc["points"]])
            if not target.isin(measured.index).all():
                raise ValueError("Complete candidate issue lacks published actuals")
            observed = measured.reindex(target).to_numpy(dtype=float)
            if not np.isfinite(observed).all() or (observed < 0).any():
                raise ValueError("Complete candidate issue contains missing or invalid measured demand")
            preds = np.array([x["cautious_mw"] for x in doc["points"]])
            base = np.array([x["uncorrected_mw"] for x in original["points"]])
            previous = np.array([x["learned_mw"] for x in original["points"]])
            ma = _metric(observed, preds)
            mb = _metric(observed, base)
            ml = _metric(observed, previous)
            for method, observed_score in (("uncorrected", mb), ("learned", ml)):
                saved = phase28["methods"][method]["mae_mw"]
                if abs(observed_score["mae_mw"] - saved) > .002:
                    raise ValueError("Recomputed candidate pairing disagrees with Phase28 scores")
            result.update({"mae_mw": ma["mae_mw"],
                           "delta_vs_uncorrected_mw": round(ma["mae_mw"] - mb["mae_mw"], 3),
                           "delta_vs_learned_mw": round(ma["mae_mw"] - ml["mae_mw"], 3)})
            scored.append(result)
        rows.append(result)
    def mean(key):
        return round(float(np.mean([r[key] for r in scored])), 3) if scored else None
    first_trial_time = min((_timestamp(doc["issued_at_utc"]) for _, doc in evidence), default=None)
    registered = {doc["source_snapshot_sha256"] for _, doc in evidence}
    missed_after_start = sum(digest not in registered and _timestamp(snap["issued_at_utc"]) >= first_trial_time
                             for digest, snap in originals.items()) if first_trial_time is not None else 0
    summary = {"completed_independent_candidate_issues": len(scored),
               "archived_candidate_issues": len(evidence),
               "pending_or_excluded_issues": len(evidence) - len(scored),
               "unpaired_original_issues": len(originals) - len(evidence),
               "trial_started_at_utc": first_trial_time.isoformat() if first_trial_time is not None else None,
               "missing_candidate_since_trial_start": missed_after_start,
               "mean_candidate_mae_mw": mean("mae_mw"),
               "mean_delta_vs_uncorrected_mw": mean("delta_vs_uncorrected_mw"),
               "mean_delta_vs_learned_mw": mean("delta_vs_learned_mw"),
               "wins_vs_uncorrected": sum(r["delta_vs_uncorrected_mw"] < 0 for r in scored),
               "losses_vs_uncorrected": sum(r["delta_vs_uncorrected_mw"] > 0 for r in scored),
               "minimum_exploratory_complete_issues": MIN_COMPLETE_ISSUES_FOR_EXPLORATION}
    current = pd.Timestamp.now(tz="UTC") if as_of is None else _timestamp(as_of)
    payload = {"schema_version": 1, "kind": "prospective_cautious_candidate_evaluation",
               "status": "current" if age_hours <= MAX_OVERVIEW_AGE_HOURS else "stale_overview",
               "generated_at_utc": current.isoformat(), "phase28_sha256": overview_sha,
               "measurement_source_sha256": source_hash,
               "policy": dict(POLICY), "summary": summary, "issuances": rows,
               "deployment_authorized": False,
               "notes": ["Only prospective candidate sidecars generated alongside a NEW Phase27 issuance are included.",
                         "Earlier Phase27 forecasts cannot be retrospectively backfilled into this experiment.",
                         "A missing sidecar after trial start is counted but cannot be repaired using hindsight.",
                         "MAE averages are paired by original issuance and include only completed independent 24h windows.",
                         "The policy was selected after examining earlier retrospective/prospective diagnostics; trial is exploratory.",
                         "No model refit, original archive alteration or deployment authorization."]}
    if write:
        atomic_json(root / REPORT, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase36 fixed cautious prospective candidate")
    parser.add_argument("action", choices=("status", "report"), nargs="?", default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = build_evaluation(args.root, write=args.action == "report")
    print(json.dumps(report, indent=2))
    print("No historical forecast backfill, model training, demand download or operational forecast changes.")


if __name__ == "__main__":
    main()
