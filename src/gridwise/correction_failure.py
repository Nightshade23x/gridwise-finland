"""Phase 35: read-only, archive-grounded correction-failure explanations.

This is NOT a new forecasting strategy. Recorded issue-time anchors come only from
immutable snapshots; the comparison to a hindsight-optimal decaying offset uses
future outcomes and MUST NEVER be used as a live feature or model selection rule.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import statistics

import numpy as np
import pandas as pd

from . import forecast_errors, learned_shadow, level_shift_shadow
from .evidence_quality import COMPARISONS, MAX_OVERVIEW_AGE_HOURS, load_overview
from .refresh import LIVE_CSV, ROOT, atomic_csv, atomic_json, read_measurements

REPORT = Path("data/live/correction_failure_diagnostic.json")
DAILY = Path("data/model_outputs/correction_failure_daily.csv")
COLUMNS = (
    "cohort", "forecast_id", "issued_at_utc", "snapshot_sha256", "candidate", "reference",
    "offset_at_issue_mw", "reference_mae_mw", "candidate_mae_mw", "delta_mae_mw",
    "reference_bias_mw", "candidate_bias_mw", "reference_shape_rmse_mw",
    "candidate_shape_rmse_mw", "reference_level_rms_fraction", "candidate_level_rms_fraction",
    "offset_oracle_mae_mw", "hindsight_optimal_offset_mw", "offset_sign_agrees_with_oracle",
    "offset_abs_ratio_to_oracle", "hindsight_oracle_mae_mw", "hindsight_potential_improvement_mw",
    "anchor_median_6h_mw", "anchor_recent_four_mw", "anchor_early_to_recent_change_mw",
    "anchor_recent_sign_reversal", "anchor_recent_magnitude_contracting", "anchor_trend_available",
    "first_6h_delta_mae_mw", "last_6h_delta_mae_mw",
)


def _n(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        raise ValueError("Nonfinite correction diagnostic metric")
    return round(float(value), 3)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """An exact minimizer of sum(weights * abs(values - offset))."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if v.ndim != 1 or v.shape != w.shape or not len(v) or not np.isfinite(v).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Invalid values/weights for hindsight offset")
    order = np.argsort(v, kind="stable")
    sorted_w = w[order]
    position = int(np.searchsorted(np.cumsum(sorted_w), sorted_w.sum() * 0.5, side="left"))
    return float(v[order[position]])


def _hindsight_oracle(base: np.ndarray, observed: np.ndarray, lead_hours: np.ndarray,
                      decay_hours: float, cap_mw: float) -> tuple[float, float]:
    """Post-hoc best signed decayed intercept by L1; never available at issuance.

    This mirrors the actual nonnegative clipping of the forecast curves.  The
    weighted-median solution minimizes MAE when clipping is inactive. If
    nonnegative clipping is active, also test the interval's clipping breakpoints
    and ±cap; a piecewise-linear objective has a minimizer at a breakpoint.
    """
    base, observed, lead_hours = (np.asarray(z, dtype=float) for z in (base, observed, lead_hours))
    if (base.shape != (96,) or observed.shape != base.shape or lead_hours.shape != base.shape or
            not np.isfinite(base).all() or not np.isfinite(observed).all() or
            (base < 0).any() or (observed < 0).any() or not np.isfinite(lead_hours).all() or
            (lead_hours <= 0).any() or decay_hours <= 0 or cap_mw <= 0):
        raise ValueError("Invalid complete issue for hindsight analysis")
    decay = np.exp(-lead_hours / decay_hours)
    median_offset = _weighted_median((observed - base) / decay, decay)
    # Clip-induced kinks: the clipped curve is convex only in restricted ranges.
    # Evaluating all kinks guarantees the global piecewise-linear minimum.
    roots = (observed - base) / decay
    lower_bound = -base / decay
    candidates = np.concatenate((
        np.asarray([-cap_mw, cap_mw, 0, np.clip(median_offset, -cap_mw, cap_mw)]),
        np.clip(roots, -cap_mw, cap_mw),
        np.clip(lower_bound, -cap_mw, cap_mw),
    ))
    candidates = np.unique(candidates)
    forecast = np.maximum(0, base[None, :] + candidates[:, None] * decay[None, :])
    losses = np.abs(forecast - observed[None, :]).mean(axis=1)
    idx = int(np.argmin(losses))
    return float(candidates[idx]), float(losses[idx])


def _shape_metrics(error: np.ndarray) -> dict:
    """RMSE² = signed-bias² + demeaned-error RMSE², NOT an MAE decomposition."""
    err = np.asarray(error, dtype=float)
    if err.shape != (96,) or not np.isfinite(err).all():
        raise ValueError("Shape analysis requires a complete 96-target issue")
    bias = float(np.mean(err))
    total_squared = float(np.mean(err ** 2))
    centered_squared = float(np.mean((err - bias) ** 2))
    return {
        "mae_mw": _n(np.mean(np.abs(err))),
        "bias_mw": _n(bias),
        "rmse_mw": _n(math.sqrt(total_squared)),
        "shape_rmse_mw": _n(math.sqrt(centered_squared)),
        "level_rms_fraction": _n(bias * bias / total_squared) if total_squared > 1e-12 else 0.0,
    }


def _offset(doc: dict, candidate: str, cohort: str) -> tuple[float, float, dict]:
    """Recover issue-time information; never reconstruct historical anchors."""
    if cohort == "level_shift":
        if candidate != "corrected":
            raise ValueError("Unknown Phase 22 candidate")
        params = doc["parameters"]
        raw = float(doc["offset_mw"])
        alpha = float(params["alpha"])
        return raw * alpha, float(params["decay_hours"]), {
            "anchor_median_6h_mw": _n(raw),
            "anchor_recent_four_mw": None,
            "anchor_early_to_recent_change_mw": None,
            "anchor_recent_sign_reversal": None,
            "anchor_recent_magnitude_contracting": None,
            "anchor_trend_available": False,
        }
    meta = doc["anchor_metadata"]
    six = float(meta["median_6h_mw"])
    recent = float(meta["recent_four_median_mw"])
    change = float(meta["early_to_recent_change_mw"])
    if candidate == "six_hour":
        initial = six
    elif candidate == "learned":
        initial = float(doc["learned_offset_mw"])
    else:
        raise ValueError("Unknown Phase 27 candidate")
    return initial, float(doc["decay_hours"]), {
        "anchor_median_6h_mw": _n(six),
        "anchor_recent_four_mw": _n(recent),
        "anchor_early_to_recent_change_mw": _n(change),
        "anchor_recent_sign_reversal": bool(six * recent < 0),
        "anchor_recent_magnitude_contracting": bool(abs(recent) < abs(six)),
        "anchor_trend_available": True,
    }


def _analyze_issue(rows: list[dict], doc: dict, cohort: str, candidate: str, reference: str) -> dict:
    methods = {}
    for name in (candidate, reference):
        chosen = sorted((r for r in rows if r["method"] == name), key=lambda r: r["target_index"])
        if len(chosen) != 96 or [r["target_index"] for r in chosen] != list(range(1, 97)):
            raise ValueError("Expected complete and aligned method rows")
        methods[name] = chosen
    one, two = methods[candidate], methods[reference]
    if any(a["timestamp_utc"] != b["timestamp_utc"] or a["actual_mw"] != b["actual_mw"]
           for a, b in zip(one, two)):
        raise ValueError("Candidate and reference targets are not paired")
    actual = np.array([r["actual_mw"] for r in one], dtype=float)
    base = np.array([r["predicted_mw"] for r in two], dtype=float)
    changed = np.array([r["predicted_mw"] for r in one], dtype=float)
    before = _shape_metrics(base - actual)
    after = _shape_metrics(changed - actual)
    offset, decay, anchors = _offset(doc, candidate, cohort)
    if reference != "uncorrected":
        raise ValueError("Phase 35 requires the original uncorrected curve as reference")
    issued = pd.Timestamp(doc["issued_at_utc"])
    leads = np.array([(pd.Timestamp(r["timestamp_utc"]) - issued).total_seconds() / 3600
                      for r in one])
    decays = np.exp(-leads / decay)
    expected = np.maximum(0, base + offset * decays)
    if not np.allclose(expected, changed, atol=.00301, rtol=0):
        raise ValueError("Archive correction curve does not match issue-time offset and decay")
    hindsight, hindsight_mae = _hindsight_oracle(base, actual, leads, decay, 1500)
    same_sign = None if abs(hindsight) < 1e-9 or abs(offset) < 1e-9 else bool(hindsight * offset > 0)
    ratio = abs(offset) / abs(hindsight) if abs(hindsight) > 1e-6 else None
    result = {
        "cohort": cohort, "forecast_id": one[0]["forecast_id"],
        "issued_at_utc": one[0]["issued_at_utc"], "snapshot_sha256": one[0]["snapshot_sha256"],
        "candidate": candidate, "reference": reference, "offset_at_issue_mw": _n(offset),
        "reference_mae_mw": before["mae_mw"], "candidate_mae_mw": after["mae_mw"],
        "delta_mae_mw": _n(after["mae_mw"] - before["mae_mw"]),
        "reference_bias_mw": before["bias_mw"], "candidate_bias_mw": after["bias_mw"],
        "reference_shape_rmse_mw": before["shape_rmse_mw"],
        "candidate_shape_rmse_mw": after["shape_rmse_mw"],
        "reference_level_rms_fraction": before["level_rms_fraction"],
        "candidate_level_rms_fraction": after["level_rms_fraction"],
        "hindsight_optimal_offset_mw": _n(hindsight),
        "offset_sign_agrees_with_oracle": same_sign,
        "offset_abs_ratio_to_oracle": _n(ratio),
        "hindsight_oracle_mae_mw": _n(hindsight_mae),
        "hindsight_potential_improvement_mw": _n(after["mae_mw"] - hindsight_mae),
        **anchors,
        "first_6h_delta_mae_mw": _n(np.mean(np.abs(changed[:24] - actual[:24])) - np.mean(np.abs(base[:24] - actual[:24]))),
        "last_6h_delta_mae_mw": _n(np.mean(np.abs(changed[-24:] - actual[-24:])) - np.mean(np.abs(base[-24:] - actual[-24:]))),
    }
    return result


def _summary(records: list[dict], candidates: tuple[str, ...]) -> list[dict]:
    summaries = []
    for method in candidates:
        group = [r for r in records if r["candidate"] == method]
        if not group:
            summaries.append({"candidate": method, "issuances": 0, "mean_daily_delta_mae_mw": None,
                              "harmful_days": 0, "helpful_days": 0,
                              "sign_opposition_to_hindsight_days": 0, "large_issued_offset_days": 0,
                              "mean_bias_change_mw": None, "mean_shape_rmse_change_mw": None,
                              "mean_hindsight_gap_mw": None, "anchor_reversal_days": None})
            continue
        summaries.append({
            "candidate": method, "issuances": len(group),
            "mean_daily_delta_mae_mw": _n(statistics.fmean(r["delta_mae_mw"] for r in group)),
            "harmful_days": sum(r["delta_mae_mw"] > 0 for r in group),
            "helpful_days": sum(r["delta_mae_mw"] < 0 for r in group),
            "sign_opposition_to_hindsight_days": sum(r["offset_sign_agrees_with_oracle"] is False for r in group),
            "large_issued_offset_days": sum(r["offset_abs_ratio_to_oracle"] is not None and
                                            r["offset_abs_ratio_to_oracle"] > 2 for r in group),
            "mean_bias_change_mw": _n(statistics.fmean(r["candidate_bias_mw"] - r["reference_bias_mw"] for r in group)),
            "mean_shape_rmse_change_mw": _n(statistics.fmean(r["candidate_shape_rmse_mw"] - r["reference_shape_rmse_mw"] for r in group)),
            "mean_hindsight_gap_mw": _n(statistics.fmean(r["hindsight_potential_improvement_mw"] for r in group)),
            "anchor_reversal_days": sum(r["anchor_recent_sign_reversal"] is True for r in group)
            if group[0]["anchor_trend_available"] else None,
        })
    return summaries


def build_diagnostic(root: Path, *, as_of: str | None = None, write: bool = False) -> dict:
    root = Path(root).resolve()
    overview, overview_sha, age = load_overview(root, as_of=as_of)
    source = root / LIVE_CSV
    measured = read_measurements(source)
    _, rows = forecast_errors._parse_issues(root, overview, measured)
    if overview["measurement_source_sha256"] is not None and hashlib.sha256(source.read_bytes()).hexdigest() != overview["measurement_source_sha256"]:
        raise ValueError("Measurement store changed while calculating correction diagnostics")
    archives = {
        "level_shift": {digest: doc for digest, doc in level_shift_shadow.archived_snapshots(root)},
        "learned": {digest: doc for digest, doc in learned_shadow.archived_snapshots(root)},
    }
    groups = {(r["cohort"], r["forecast_id"]): [] for r in rows}
    for r in rows:
        groups[(r["cohort"], r["forecast_id"])].append(r)
    records = []
    cohorts = []
    for cohort in overview["cohorts"]:
        name = cohort["id"]
        included = [r for r in cohort["issuances"] if r["status"] == "complete" and r["nonoverlapping"]]
        for issue in included:
            key = (name, issue["forecast_id"])
            snap = archives[name][issue["snapshot_sha256"]]
            for candidate, reference in COMPARISONS[name]:
                if reference != "uncorrected":
                    continue  # only original-curve decomposition; no pseudo-oracles for secondary comparisons
                record = _analyze_issue(groups[key], snap, name, candidate, reference)
                original_mae = issue["methods"][reference]["mae_mw"]
                candidate_mae = issue["methods"][candidate]["mae_mw"]
                if (abs(record["reference_mae_mw"] - original_mae) > .002 or
                        abs(record["candidate_mae_mw"] - candidate_mae) > .002):
                    raise ValueError("Phase 35 paired score differs from Phase 28")
                records.append(record)
        expected = [c for c, ref in COMPARISONS[name] if ref == "uncorrected"]
        by_name = [r for r in records if r["cohort"] == name]
        cohorts.append({
            "id": name, "archived_issuances": cohort["issuance_count"],
            "completed_independent_issuances": cohort["independent_complete_count"],
            "excluded_or_incomplete_issuances": cohort["issuance_count"] - cohort["independent_complete_count"],
            "comparisons": _summary(by_name, tuple(expected)),
        })
    asof = pd.Timestamp(as_of or datetime.now(timezone.utc).isoformat())
    if asof.tzinfo is None:
        raise ValueError("Report time must be timezone aware")
    output = {
        "schema_version": 1, "kind": "correction_failure_diagnostic",
        "status": "current" if age <= MAX_OVERVIEW_AGE_HOURS else "stale_overview",
        "generated_at_utc": asof.tz_convert("UTC").isoformat(),
        "phase28_sha256": overview_sha, "phase28_generated_at_utc": overview["generated_at_utc"],
        "measurement_source_sha256": overview["measurement_source_sha256"],
        "cohorts": cohorts, "completed_comparison_days": len(records),
        "deployment_authorized": False,
        "notes": [
            "Only completed nonoverlapping 96-target issues contribute; 15-min targets are correlated.",
            "Anchors are read exclusively from archived issue-time metadata, never reconstructed with later observations.",
            "Phase 22 archives do not include a recent-four trend; it is unavailable, not inferred.",
            "Hindsight-optimal offsets use future actual demand and are counterfactual explanatory bounds, NOT live predictors.",
            "Hindsight optimal offset minimizes 24-hour MAE for this SAME decaying-intercept family, with 1500 MW cap and zero floor.",
            "Level RMS fraction is signed-bias squared divided by RMSE squared; it is NOT a decomposition of MAE.",
            "All comparisons use matched forecast targets and separate cohorts; daily issues are the analysis unit.",
            "The known sample is too small for feature selection, causal attribution or deployment decisions.",
            "Current locally saved Fingrid measurements may include retrospective revisions.",
            "No archive, frozen model, scheduled issuance rule, or public demo changes.",
        ],
    }
    if write:
        atomic_csv(root / DAILY, pd.DataFrame(records, columns=COLUMNS))
        atomic_json(root / REPORT, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 35 prospective correction-failure diagnostic")
    parser.add_argument("action", nargs="?", choices=("status", "report"), default="status")
    parser.add_argument("--root", type=Path, default=ROOT)
    options = parser.parse_args()
    result = build_diagnostic(options.root, write=options.action == "report")
    print(f"Phase 35 correction failures: {result['status']} | "
          f"{result['completed_comparison_days']} completed candidate/day comparisons")
    for cohort in result["cohorts"]:
        print(f"  {cohort['id']}: {cohort['completed_independent_issuances']} complete ")
        for item in cohort["comparisons"]:
            delta = item["mean_daily_delta_mae_mw"]
            print(f"    {item['candidate']} - uncorrected: "
                  f"{'pending' if delta is None else f'{delta:+.1f} MW'}")
    if options.action == "report":
        print(f"Saved: {options.root.resolve() / REPORT}")
        print(f"Saved: {options.root.resolve() / DAILY}")
    print("Explanatory research only: no forecast, training, refresh or archive changes.")


if __name__ == "__main__":
    main()
