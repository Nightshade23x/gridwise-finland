"""Phase 27: frozen learned residual model, prospective shadow issuance, later verification.

Research-only. ``freeze`` consumes existing Phase 23b/25 retrospective artifacts
and is explicitly separate from ``issue``. ``issue`` reads only the frozen
coefficients and pre-issuance demand. ``verify`` reads only sealed snapshots
and already downloaded measurements. Nothing changes operational forecasts.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .conditional_shift import MAX_TRAINING_AGE_DAYS, PUBLISHED_DELAY_HOURS, read_daily
from .forward import combined_demand, feature_table, utc_timestamp
from .level_shift import _valid
from .level_shift_shadow import _canonical, score, BUCKETS
from .refresh import ROOT, LIVE_CSV, atomic_json, read_measurements
from .residual_regression import (AUDIT_CSV, REPORT as PHASE25_REPORT, ISSUE_FEATURES,
                                  OFFSET_CAP_MW, RIDGE_PENALTY, fit_ridge, issue_features)
from .trend_shift import (DAILY_CSV, DECAY_HOURS, REFERENCE, ANCHOR_HOURS,
                          MIN_ANCHOR_ROWS, anchor_summary)

MODEL = Path("data/live/learned_shadow_frozen_model.json")
ARCHIVE = Path("data/live/learned_shadow_archive")
REPORT = Path("data/live/learned_shadow_verification.json")
FREEZE_AS_OF = pd.Timestamp("2026-10-01T13:30:00Z")
STEPS = 96
# Interval-start timestamps: 15 minutes until interval end + 60 minutes for publication.
OBSERVATION_CUTOFF_MINUTES = 75
VERIFICATION_BUFFER_MINUTES = 60
MAX_SOURCE_AGE_HOURS = 6


def _write_once(path: Path, payload: dict) -> Path:
    """Filesystem create-exclusive, followed by fsync: never replace evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical(payload)
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise FileExistsError(f"Already frozen/issued; refusing to overwrite: {path}") from None
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_training(root: Path) -> dict:
    """Fit a fixed ridge from Apr-Sep completed labels, cut at October 1.

    This is retrospective training; original source publication times cannot
    be proven. The frozen model is used *prospectively* only after it exists.
    """
    root = root.resolve()
    if (root / MODEL).exists():
        raise FileExistsError(f"Frozen model already exists: {root / MODEL}")
    trend_path = root / DAILY_CSV
    audit_path = root / AUDIT_CSV
    report_path = root / PHASE25_REPORT
    if not audit_path.is_file() or not report_path.is_file():
        raise FileNotFoundError("Phase 25 results absent; run python -m gridwise.residual_regression")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("schema_version") != 1 or report.get("kind") != "learned_residual_correction_diagnostic" or
            report.get("status") != "evaluated" or report.get("source_daily_csv_sha256") != _sha(trend_path)):
        raise ValueError("Phase 25 report/Phase 23b source hash mismatch; reconcile input files")
    history = read_daily(trend_path)
    audit = pd.read_csv(audit_path)
    if not {"issue_utc", "optimal_offset_posthoc_mw", "matched_targets", "learned_offset_mw"}.issubset(audit.columns):
        raise ValueError("Phase 25 audit missing required columns")
    stamps = pd.to_datetime(audit["issue_utc"], utc=True, errors="raise")
    if stamps.isna().any() or stamps.duplicated().any() or not stamps.is_monotonic_increasing:
        raise ValueError("Invalid Phase 25 audit dates")
    audit = audit.assign(issue_time=stamps)
    audit["optimal_offset_posthoc_mw"] = pd.to_numeric(audit["optimal_offset_posthoc_mw"], errors="coerce")
    if (audit["optimal_offset_posthoc_mw"].isna().any() or
            not np.isfinite(audit["optimal_offset_posthoc_mw"].to_numpy(dtype=float)).all() or
            (audit["optimal_offset_posthoc_mw"].abs() > OFFSET_CAP_MW + 0.001).any()):
        raise ValueError("Invalid Phase 25 completed training labels")
    cutoff = FREEZE_AS_OF - timedelta(hours=PUBLISHED_DELAY_HOURS)
    oldest = FREEZE_AS_OF - timedelta(days=MAX_TRAINING_AGE_DAYS)
    training = history.loc[(history["issue_time"] >= oldest) & (history["issue_time"] <= cutoff)].copy()
    merged = training.merge(audit[["issue_time", "optimal_offset_posthoc_mw", "matched_targets"]],
                            on="issue_time", how="left", suffixes=("_trend", "_audit"),
                            validate="one_to_one")
    if (len(merged) < 45 or merged["optimal_offset_posthoc_mw"].isna().any() or
            not (merged["matched_targets_audit"] == merged["matched_targets_trend"]).all()):
        raise ValueError("Incomplete Phase 25 training labels or inconsistent matched targets")
    if (merged["issue_time"].max() > cutoff or merged["issue_time"].min() < oldest):
        raise AssertionError("Historical training exceeds frozen cutoff")
    weights = fit_ridge(merged, merged["optimal_offset_posthoc_mw"].to_numpy(dtype=float))
    if len(weights) != 1 + len(ISSUE_FEATURES) or not np.isfinite(weights).all():
        raise ValueError("Invalid frozen ridge weights")
    result = {
        "schema_version": 1, "kind": "frozen_learned_residual_model",
        "status": "frozen", "frozen_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "historical_cutoff_issue_utc": FREEZE_AS_OF.isoformat(),
        "latest_completed_training_issue_utc": merged["issue_time"].max().isoformat(),
        "earliest_training_issue_utc": merged["issue_time"].min().isoformat(),
        "training_days": int(len(merged)),
        "weights": [float(x) for x in weights],
        "features": list(ISSUE_FEATURES), "ridge_penalty": RIDGE_PENALTY,
        "reference": REFERENCE, "decay_hours": DECAY_HOURS,
        "offset_cap_mw": OFFSET_CAP_MW, "observation_cutoff_minutes": OBSERVATION_CUTOFF_MINUTES,
        "source_hashes": {"trend_shift_daily_csv": _sha(trend_path),
                          "phase25_daily_csv": _sha(audit_path),
                          "phase25_report_json": _sha(report_path)},
        "limitations": ["Historical fit uses previously studied, retrospectively reconstructed labels.",
                        "Model coefficients will NOT update automatically after freezing.",
                        "Training-source publication-time revisions cannot be independently proven."],
    }
    validate_model(result)
    _write_once(root / MODEL, result)
    return result


def validate_model(doc: dict) -> None:
    if (not isinstance(doc, dict) or doc.get("schema_version") != 1 or
            doc.get("kind") != "frozen_learned_residual_model" or doc.get("status") != "frozen" or
            doc.get("historical_cutoff_issue_utc") != FREEZE_AS_OF.isoformat() or
            doc.get("reference") != REFERENCE or doc.get("features") != list(ISSUE_FEATURES) or
            doc.get("ridge_penalty") != RIDGE_PENALTY or doc.get("decay_hours") != DECAY_HOURS or
            doc.get("offset_cap_mw") != OFFSET_CAP_MW or
            doc.get("observation_cutoff_minutes") != OBSERVATION_CUTOFF_MINUTES or
            not isinstance(doc.get("source_hashes"), dict)):
        raise ValueError("Unexpected or altered frozen-model specification")
    if (set(doc["source_hashes"]) != {"trend_shift_daily_csv", "phase25_daily_csv", "phase25_report_json"} or
            not all(isinstance(v, str) and len(v) == 64 for v in doc["source_hashes"].values())):
        raise ValueError("Missing model training provenance hashes")
    weights = np.asarray(doc.get("weights"), dtype=float)
    if weights.shape != (len(ISSUE_FEATURES) + 1,) or not np.isfinite(weights).all():
        raise ValueError("Invalid frozen-model weights")
    first = utc_timestamp(doc["earliest_training_issue_utc"])
    last = utc_timestamp(doc["latest_completed_training_issue_utc"])
    if (first < FREEZE_AS_OF - timedelta(days=MAX_TRAINING_AGE_DAYS) or
            last > FREEZE_AS_OF - timedelta(hours=PUBLISHED_DELAY_HOURS) or
            int(doc["training_days"]) < 45 or first > last):
        raise ValueError("Frozen model violates historical training window")


def read_model(root: Path) -> tuple[dict, str]:
    path = root / MODEL
    if not path.is_file():
        raise FileNotFoundError("No frozen Phase 27 model; run python -m gridwise.learned_shadow freeze")
    payload = json.loads(path.read_text(encoding="utf-8"))
    validate_model(payload)
    return payload, hashlib.sha256(_canonical(payload)).hexdigest()


def build_snapshot(demand: pd.DataFrame, issue_time, frozen: dict, model_sha256: str) -> dict:
    validate_model(frozen)
    if not isinstance(model_sha256, str) or len(model_sha256) != 64:
        raise ValueError("Invalid model fingerprint")
    issue = utc_timestamp(issue_time)
    if issue <= FREEZE_AS_OF:
        raise ValueError("Shadow issuance must occur after historical model cutoff")
    if not {"timestamp_utc", "demand_mw"}.issubset(demand.columns):
        raise ValueError("Missing source demand fields")
    frame = demand[["timestamp_utc", "demand_mw"]].copy()
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="raise")
    if frame["timestamp_utc"].isna().any() or frame["timestamp_utc"].duplicated().any():
        raise ValueError("Invalid demand timestamps")
    visible_cutoff = issue - timedelta(minutes=OBSERVATION_CUTOFF_MINUTES)
    frame = frame.loc[frame["timestamp_utc"] <= visible_cutoff].copy()
    valid = frame.loc[_valid(frame, ["demand_mw"])]
    if valid.empty:
        raise ValueError("No pre-issuance measured demand")
    last_actual = valid["timestamp_utc"].max()
    if issue - last_actual > timedelta(hours=MAX_SOURCE_AGE_HOURS):
        raise ValueError("Measured demand too old; run python -m gridwise.refresh")
    first_target = issue.floor("15min") + timedelta(minutes=15)
    future = pd.DataFrame({"timestamp_utc": pd.date_range(first_target, periods=STEPS, freq="15min", tz="UTC"),
                           "demand_mw": np.nan})
    gaps = pd.DataFrame({"timestamp_utc": pd.date_range(frame["timestamp_utc"].max() + timedelta(minutes=15),
                                                          first_target - timedelta(minutes=15),
                                                          freq="15min", tz="UTC"),
                         "demand_mw": np.nan})
    f = feature_table(pd.concat([frame, gaps, future], ignore_index=True))
    t = f["timestamp_utc"]
    anchor = f.loc[(t > issue - timedelta(hours=ANCHOR_HOURS)) &
                   (t <= visible_cutoff)].copy()
    anchor = anchor.loc[_valid(anchor, ["demand_mw", REFERENCE])]
    if len(anchor) < MIN_ANCHOR_ROWS:
        raise ValueError("Insufficient available anchor observations")
    stats = anchor_summary(anchor)
    horizon = f.tail(STEPS)
    if not _valid(horizon, [REFERENCE]).all():
        raise ValueError("Missing 48-hour/7-day historical baseline targets")
    current = pd.DataFrame([{"issue_time": issue, "median_6h_mw": stats["median_6h_mw"],
                             "recent_four_median_mw": stats["recent_four_median_mw"],
                             "early_to_recent_change_mw": stats["early_to_recent_change_mw"],
                             "weekend": bool(issue.tz_convert("Europe/Helsinki").dayofweek >= 5)}])
    x = np.r_[1.0, issue_features(current)[0]]
    offset = float(np.clip(x @ np.asarray(frozen["weights"], dtype=float) * 1000,
                           -OFFSET_CAP_MW, OFFSET_CAP_MW))
    t_future = horizon["timestamp_utc"]
    lead = (t_future - issue).dt.total_seconds().to_numpy(dtype=float) / 3600
    decay = np.exp(-lead / DECAY_HOURS)
    baseline = horizon[REFERENCE].to_numpy(dtype=float)
    learned = np.maximum(0, baseline + offset * decay)
    six_hour = np.maximum(0, baseline + float(stats["median_6h_mw"]) * decay)
    doc = {"schema_version": 1, "kind": "learned_residual_shadow", "status": "issued",
           "issued_at_utc": issue.isoformat(),
           "source_latest_observation_utc": last_actual.isoformat(),
           "model_sha256": model_sha256,
           "reference": REFERENCE, "horizon_steps": STEPS, "resolution_minutes": 15,
           "decay_hours": DECAY_HOURS, "observation_cutoff_minutes": OBSERVATION_CUTOFF_MINUTES,
           "anchor_count": stats["anchor_count"],
           "anchor_metadata": {key: stats[key] for key in (
               "first_timestamp_utc", "last_timestamp_utc", "median_6h_mw",
               "recent_four_median_mw", "early_to_recent_change_mw")},
           "learned_offset_mw": round(offset, 6),
           "points": [{"timestamp_utc": stamp.isoformat(),
                       "uncorrected_mw": round(float(b), 3),
                       "six_hour_mw": round(float(s), 3),
                       "learned_mw": round(float(l), 3)}
                      for stamp, b, s, l in zip(t_future, baseline, six_hour, learned)],
           "note": "Research-only, frozen retrospective training. No production forecast changes."}
    validate_snapshot(doc)
    return doc


def validate_snapshot(snapshot: dict) -> pd.DataFrame:
    if (not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1 or
            snapshot.get("kind") != "learned_residual_shadow" or snapshot.get("status") != "issued" or
            snapshot.get("reference") != REFERENCE or snapshot.get("horizon_steps") != STEPS or
            snapshot.get("resolution_minutes") != 15 or snapshot.get("decay_hours") != DECAY_HOURS or
            snapshot.get("observation_cutoff_minutes") != OBSERVATION_CUTOFF_MINUTES or
            not isinstance(snapshot.get("model_sha256"), str) or len(snapshot["model_sha256"]) != 64):
        raise ValueError("Invalid learned-shadow snapshot metadata")
    issue = utc_timestamp(snapshot["issued_at_utc"])
    source = utc_timestamp(snapshot["source_latest_observation_utc"])
    if issue <= FREEZE_AS_OF or source > issue - timedelta(minutes=OBSERVATION_CUTOFF_MINUTES) or issue - source > timedelta(hours=MAX_SOURCE_AGE_HOURS):
        raise ValueError("Shadow snapshot violates source availability")
    if (not isinstance(snapshot.get("points"), list) or len(snapshot["points"]) != STEPS or
            not isinstance(snapshot.get("anchor_metadata"), dict) or
            not MIN_ANCHOR_ROWS <= int(snapshot.get("anchor_count", 0)) <= 24):
        raise ValueError("Invalid shadow snapshot target/anchor counts")
    m = snapshot["anchor_metadata"]
    if (utc_timestamp(m["last_timestamp_utc"]) > source or
            utc_timestamp(m["first_timestamp_utc"]) > utc_timestamp(m["last_timestamp_utc"])):
        raise ValueError("Anchor metadata violates source watermark")
    offset = float(snapshot["learned_offset_mw"])
    if not np.isfinite(offset) or abs(offset) > OFFSET_CAP_MW + 1e-6:
        raise ValueError("Invalid shadow offset")
    six_offset = float(m["median_6h_mw"])
    if not np.isfinite(six_offset) or abs(six_offset) > OFFSET_CAP_MW + 1e-6:
        raise ValueError("Invalid six-hour offset")
    stamps = pd.DatetimeIndex([utc_timestamp(p["timestamp_utc"]) for p in snapshot["points"]])
    first_target = issue.floor("15min") + timedelta(minutes=15)
    if (stamps.has_duplicates or stamps[0] != first_target or
            not (stamps[1:] - stamps[:-1] == timedelta(minutes=15)).all() or
            (stamps.minute % 15 != 0).any() or (stamps.second != 0).any() or
            (stamps.microsecond != 0).any()):
        raise ValueError("Shadow target timestamps must be the 96 next future quarters")
    predictions = np.asarray([[p[key] for key in ("uncorrected_mw", "six_hour_mw", "learned_mw")]
                              for p in snapshot["points"]], dtype=float)
    if not np.isfinite(predictions).all() or (predictions < 0).any():
        raise ValueError("Shadow predictions must be finite and nonnegative")
    lead = (stamps - issue).total_seconds() / 3600
    expected_six = np.maximum(0, predictions[:, 0] + six_offset * np.exp(-lead / DECAY_HOURS))
    expected_learned = np.maximum(0, predictions[:, 0] + offset * np.exp(-lead / DECAY_HOURS))
    if not (np.allclose(predictions[:, 1], expected_six, rtol=0, atol=0.002) and
            np.allclose(predictions[:, 2], expected_learned, rtol=0, atol=0.002)):
        raise ValueError("Shadow curves conflict with declared offsets")
    return pd.DataFrame({"timestamp_utc": stamps,
                         "uncorrected_mw": predictions[:, 0],
                         "six_hour_mw": predictions[:, 1],
                         "learned_mw": predictions[:, 2]})


def archive_snapshot(root: Path, doc: dict) -> Path:
    validate_snapshot(doc)
    digest = hashlib.sha256(_canonical(doc)).hexdigest()
    stamp = utc_timestamp(doc["issued_at_utc"])
    path = root / ARCHIVE / f"{stamp.strftime('%Y%m%dT%H%M%S%fZ')}-{digest[:20]}.json"
    return _write_once(path, doc)


def archived_snapshots(root: Path) -> list[tuple[str, dict]]:
    output = []
    for path in sorted((root / ARCHIVE).glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        validate_snapshot(doc)
        digest = hashlib.sha256(_canonical(doc)).hexdigest()
        issue = utc_timestamp(doc["issued_at_utc"])
        expected = f"{issue.strftime('%Y%m%dT%H%M%S%fZ')}-{digest[:20]}.json"
        if path.name != expected:
            raise ValueError(f"Shadow snapshot content changed: {path.name}")
        output.append((digest, doc))
    return output


def verify_snapshot(digest: str, snapshot: dict, measured: pd.DataFrame, *, as_of) -> dict:
    now = utc_timestamp(as_of)
    forecast = validate_snapshot(snapshot)
    if not {"timestamp_utc", "demand_mw"}.issubset(measured.columns):
        raise ValueError("Missing measured demand fields")
    actual = measured[["timestamp_utc", "demand_mw"]].copy()
    actual["timestamp_utc"] = pd.to_datetime(actual["timestamp_utc"], utc=True, errors="raise")
    actual["demand_mw"] = pd.to_numeric(actual["demand_mw"], errors="raise")
    if (actual["timestamp_utc"].isna().any() or actual["timestamp_utc"].duplicated().any() or
            (actual["demand_mw"].notna() &
             (~np.isfinite(actual["demand_mw"]) | (actual["demand_mw"] < 0))).any()):
        raise ValueError("Invalid measured actuals")
    joined = forecast.merge(actual, on="timestamp_utc", how="left", validate="one_to_one")
    cutoff = now - timedelta(minutes=15 + VERIFICATION_BUFFER_MINUTES)

    def _paired(piece: pd.DataFrame) -> tuple[dict, int]:
        eligible = piece["timestamp_utc"] <= cutoff
        observed = piece.loc[eligible & piece["demand_mw"].notna()]
        scores = {name: score(observed["demand_mw"].to_numpy(dtype=float),
                              observed[f"{name}_mw"].to_numpy(dtype=float))
                  for name in ("uncorrected", "six_hour", "learned")}
        return scores, int(eligible.sum())

    summary, eligible = _paired(joined)
    matched = summary["uncorrected"]["paired_rows"]
    status = ("pending" if eligible == 0 else "complete" if matched == STEPS else
              "partial" if eligible < STEPS else "incomplete_source_data")
    blocks = []
    for start, stop, label in BUCKETS:
        part, count = _paired(joined.iloc[start:stop])
        blocks.append({"range": label, "total_targets": stop - start,
                       "eligible_targets": count, "matched_targets": part["uncorrected"]["paired_rows"],
                       **part})
    old = summary["uncorrected"]["mae_mw"]
    new = summary["learned"]["mae_mw"]
    reduction = None if old is None or old == 0 else round((old - new) / old * 100, 2)
    return {"forecast_id": digest[:20], "snapshot_sha256": digest,
            "issued_at_utc": snapshot["issued_at_utc"],
            "model_sha256": snapshot["model_sha256"],
            "status": status, "total_targets": STEPS,
            "eligible_targets": eligible, "matched_targets": matched,
            "missing_eligible_targets": eligible - matched,
            "learned_offset_mw": snapshot["learned_offset_mw"],
            **summary, "learned_mae_reduction_percent": reduction,
            "by_horizon": blocks}


def run_verification(root: Path, *, as_of=None) -> dict:
    root = root.resolve()
    now = pd.Timestamp.now(tz="UTC") if as_of is None else utc_timestamp(as_of)
    snapshots = archived_snapshots(root)
    if snapshots and not (root / LIVE_CSV).is_file():
        raise FileNotFoundError("Recent observations missing; run python -m gridwise.refresh")
    measured = read_measurements(root / LIVE_CSV) if snapshots else pd.DataFrame(columns=["timestamp_utc", "demand_mw"])
    issuances = [verify_snapshot(digest, snap, measured, as_of=now) for digest, snap in snapshots]
    issuances.sort(key=lambda i: (i["issued_at_utc"], i["forecast_id"]), reverse=True)
    result = {"schema_version": 1, "kind": "learned_shadow_verification", "status": "ok" if issuances else "no_issuances",
              "verified_at_utc": now.isoformat(), "issuance_count": len(issuances),
              "issuances": issuances,
              "notes": ["Prospective evaluation only: model was frozen from retrospective Jan-Sep inputs.",
                        "Score methods on identical, already-published targets only.",
                        "Each independently issued 24-hour forecast is the unit of analysis.",
                        "Overlapping issuance windows do not count as independent samples.",
                        "No model refit, new forecast, API call or Fingrid download during verification."]}
    atomic_json(root / REPORT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 27 research-only frozen learned shadow")
    parser.add_argument("action", choices=("freeze", "issue", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "freeze":
        doc = freeze_training(root)
        print(f"Frozen {doc['training_days']} completed historical issues through "
              f"{doc['latest_completed_training_issue_utc']}")
        print(f"Saved immutable frozen model: {root / MODEL}")
        print("Historical training is retrospective; not a new independent test.")
    elif args.action == "issue":
        model, digest = read_model(root)
        doc = build_snapshot(combined_demand(root), pd.Timestamp.now(tz="UTC"), model, digest)
        saved = archive_snapshot(root, doc)
        local = utc_timestamp(doc["issued_at_utc"]).tz_convert("Europe/Helsinki")
        print(f"Issued 96 future targets at {doc['issued_at_utc']} "
              f"({local.strftime('%Y-%m-%d %H:%M:%S %Z')} in Finland)")
        print(f"Source: {doc['source_latest_observation_utc']} | anchors: {doc['anchor_count']} | "
              f"learned offset: {doc['learned_offset_mw']:+.1f} MW")
        print(f"Saved immutable snapshot: {saved}")
        print("Uncorrected, six-hour and frozen learned curves preserved side by side.")
    else:
        result = run_verification(root)
        print(f"Archived learned-shadow issues: {result['issuance_count']} | verified {result['verified_at_utc']}")
        for item in result["issuances"]:
            print(f"  {item['issued_at_utc']} | {item['status']} | {item['matched_targets']}/96 measured")
            if item["matched_targets"]:
                print(f"    Baseline MAE: {item['uncorrected']['mae_mw']:.1f} | "
                      f"six-hour MAE: {item['six_hour']['mae_mw']:.1f} | "
                      f"learned MAE: {item['learned']['mae_mw']:.1f} MW")
        print(f"Saved: {root / REPORT}; verification did not issue or retrain forecasts.")


if __name__ == "__main__":
    main()
