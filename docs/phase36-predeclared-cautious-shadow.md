# Phase 36 — predeclared cautious prospective shadow

Research-only. This phase is **not** a model deployment, an improved baseline claim, a fit to new labels, or a revision of the frozen Phase 27 model. It introduces a **new immutable sidecar** for future Phase 27 forecasts issued by Phase 29 after this patch is installed. It never writes a sidecar for forecasts issued before Phase 36 was installed.

## Why a new, prospective candidate?

Phase 35 found that the frozen learned adjustment and six-hour adjustment occasionally worsened an already inaccurate 24-hour demand forecast. In a two-day learned-model comparison, one day's hindsight-optimal adjustment had the opposite sign from the issued adjustment. The recent-four anchor did **not** display a sign reversal on either completed day. These findings do **not** establish a predictive failure detector; they motivate evaluating a modest, mechanically conservative correction in a separate **forward-only** trial.

### Fixed candidate specification (`phase36-cautious-v1`)

For *new* immutable Phase 27 snapshot only, take its uncorrected 96-point baseline and frozen learned signed offset. For each lead `h` in hours:

```text
cautious_offset = clip(0.5 * learned_offset, -150 MW, +150 MW)
cautious_prediction(h) = max(0, uncorrected_prediction(h)
                                    + cautious_offset * exp(-h / 24))
```

All constants are fixed. The factor and cap were chosen as an **exploratory research specification** after viewing earlier results, not estimated by a holdout or fitted to Phase 36 outcomes. **No automatic parameter update.** `POLICY` is embedded in every new candidate record. Future revisions require a new version and a new, separately labeled cohort—not rewriting this policy or past issue files.

### Critical prospective constraints

- Phase 29 acquires its exclusive operations lock, checks source/backup provenance, refreshes measurements and creates a new Phase 27 forecast if eligible.
- Immediately after the original Phase 27 archive is sealed, Phase 29 creates a new Phase 36 sidecar, **within 10 minutes of the original forecast's issue timestamp**, before a target interval could be verified. No CLI command for independent or historical backfilling is available.
- The sidecar records the source's full SHA-256, frozen-model SHA, exact issue and sidecar-created UTC timestamps, fixed policy, 96 target predictions and selected conservative offset.
- Each sidecar is content-addressed, create-exclusive and validated against its original archive on every read. The Phase 29 backup manifest now includes the sidecar, and Phase 33 portable exports can include/independently verify them.
- If a Phase 27 archive is successfully created but the sidecar creation fails, that original remains immutable; the Phase 29 run fails and is logged. **Do not repair the missing sidecar retrospectively.** The evaluation reports missing sidecars after trial start, but does not silently backfill.
- Historical Phase 27 snapshots remain in their original experimental cohort and are **never** evaluated as cautious candidates.

### How to install

From the existing PowerShell project root:

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
Expand-Archive "$env:USERPROFILE\Downloads\gridwise-phase36-cautious-prospective-shadow.zip" -DestinationPath . -Force
.\.venv\Scripts\python.exe -m pytest -q
```

Reconstructed regression: **372 passing tests**. Local count can vary if your repository has additional tests or changes. Do **not** run `learned_shadow freeze` or issue a retrospective candidate.

### Checking the new experiment

Use read-only candidate inspection (no issue):

```powershell
.\.venv\Scripts\python.exe -m gridwise.guarded_candidate status
```

To refresh measurements and update Phase 28 without issuing a new forecast, then regenerate the Phase 36 report:

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
.\.venv\Scripts\python.exe -m gridwise.guarded_candidate report
```

After installation, your already registered `GridWiseShadowResearch` Windows task will call the updated `scripts/run-shadow-ops.ps1` at its **existing** daily trigger time. The script runs Phase 29, then Phases 30–35 and Phase 36 report. **Do not register another task.** To check scheduling (read-only):

```powershell
Get-ScheduledTaskInfo -TaskName "GridWiseShadowResearch" |
    Select-Object LastRunTime, NextRunTime, LastTaskResult
```

When a **new eligible** Phase 27 issuance occurs, expect `data/live/guarded_candidate_archive/` to gain one hash-addressed sidecar and Phase 29's local backup count to increase. A new issuance is not guaranteed on installation day: if a full 24-hour window overlaps, Phase 29 will skip it safely. If no new Phase 36 sidecars exist yet, the report shows zero eligible candidate issues; this is correct.

`data/live/guarded_candidate_evaluation.json` is a replaceable report, never a forecast archive. The report compares cautious versus uncorrected and cautious versus frozen learned **on precisely the same completed nonoverlapping 24-hour forecast windows**. Pending, partial and overlapping windows are listed but excluded from headline MAE. 96 quarter-hour points are **one daily trial**, not 96 independent ones. A reported minimum of 30 complete issues is an exploratory reporting milestone, **not sufficient for deployment**, and model-selection bias remains relevant because the policy was designed after observing previous results.

### Portable backups and protection

Phase 29 automatically produces create-only local backup copies for Phase 36 sidecars, and Phase 33 exports include their immutable originals after new issuances. Copy the exported ZIP **and** `.sha256` sidecar off-device and verify there. Local archive/backup folders are under `data/live/` and are excluded by `.gitignore`. Never commit them, modify them, or copy secret `.env` files into evidence bundles.

### Limits

- The current Fingrid observation file may have undergone later revisions, so publication-time actuals cannot be independently guaranteed.
- The original frozen model was trained using historically inspected data. Phase 36 is a fresh, **subsequent** candidate design whose forward evaluation only begins when sidecars are issued prospectively.
- A small favorable result is not sufficient to authorize deployment or alter the frozen model. Historical forecasts, Phase 28's earlier aggregate methods, the public historical demo and operational forecast endpoints are unchanged.
- A Windows laptop must be running and signed in for the existing interactive scheduled task to run. Shutdown/sleep can result in missed genuinely prospective issuances.
