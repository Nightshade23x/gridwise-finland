# Phase 33 — Portable, independently verifiable shadow-evidence backups

GridWise's Phase 29 backups (`data/live/shadow_ops_backups/`) are local copies on **the same laptop**. Phase 33 makes **create-only** portable ZIP archives containing the original frozen Phase 27 model and the original Phase 22/27 issued forecast snapshots, with per-file SHA-256 manifest records and a separately stored ZIP `.sha256` checksum.

This is strictly a disaster-recovery/reproducibility feature. It **does not** refit the model, issue or verify forecasts against measured demand, download data, update existing model/archive files, modify Phase 28–32 reports, touch the hosted demo, or change the Windows scheduled task. It includes **neither** `.env` nor the Fingrid API key, dynamically refreshed demand, user directories, or experiment score reports.

## Install and test (Windows PowerShell)

```powershell
cd D:\Projects\gridwise-finland-starter\gridwise-finland
Expand-Archive "$env:USERPROFILE\Downloads\gridwise-phase33-portable-evidence.zip" -DestinationPath . -Force
.\.venv\Scripts\python.exe -m pytest -q
```

## Make an actual off-device copy

Choose **your own** existing removable-drive folder, NAS, or cloud-synced folder. The example `E:\GridWiseEvidence` is only an example: **replace it with a real destination you have available**. A cloud folder is only off-device when its files have finished uploading; an external drive is only a separate copy once unplugged/stored safely. The code does not test that a destination has physically left the computer.

First, if any Phase 29 source backup is missing, run the established refresh/verification procedure once, which itself does **not** create a forecast:

```powershell
.\.venv\Scripts\python.exe -m gridwise.shadow_ops verify
```

Then use a destination outside the project. Make sure the destination drive is connected and that its parent exists:

```powershell
$backupDir = 'E:\GridWiseEvidence'  # REPLACE with your own external/synced location
New-Item -ItemType Directory -Force -Path $backupDir | Out-Null

.\.venv\Scripts\python.exe -m gridwise.evidence_export create --destination $backupDir
```

You should get two **new files** in the chosen folder:

- `gridwise-evidence-YYYYMMDDTHHMMSSZ-XXXXXXXX.zip` — original model plus immutable forecast snapshots and their manifest.
- `gridwise-evidence-YYYYMMDDTHHMMSSZ-XXXXXXXX.zip.sha256` — separately stored whole-ZIP SHA-256 checksum.

**Copy and keep both files together.** They are create-only and are never overwritten by the exporter. Every export represents the archive inventory at the moment it was created. Later forecasts require a new export. The daily `GridWiseShadowResearch` task remains scheduled separately at 18:00 Finland time and **does not automatically export to an unspecified off-device location**.

## Verify and perform a safe restore drill

```powershell
$latest = Get-ChildItem -LiteralPath $backupDir -Filter 'gridwise-evidence-*.zip' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1

.\.venv\Scripts\python.exe -m gridwise.evidence_export verify --archive $latest.FullName
.\.venv\Scripts\python.exe -m gridwise.evidence_export restore-check --archive $latest.FullName
```

`verify` checks both the `.sha256` sidecar and the ZIP's member-level hashes, permitted paths, content-addressed forecast filenames, and frozen-model references. `restore-check` additionally extracts every original snapshot into an automatically deleted temporary directory and hashes the extracted bytes. These commands are read-only with respect to the active GridWise project.

The `src/gridwise/evidence_export.py` file can be copied to another computer and run with **standard Python only**, without the GridWise package, pandas, NumPy, a virtual environment, or network access:

```powershell
python .\evidence_export.py verify --archive 'E:\GridWiseEvidence\gridwise-evidence-...zip'
python .\evidence_export.py restore-check --archive 'E:\GridWiseEvidence\gridwise-evidence-...zip'
```

On an independent computer, copy the `.py` verifier and the `.zip` **and** `.sha256` files. The exporter deliberately does **not** offer an automated restore into `data/live` because overwriting existing prospective snapshots or the frozen model would destroy research provenance. If disaster recovery is ever needed, manually inspect the validated archive and plan a controlled restoration to a fresh repo.

## Trust, concurrency, and limitations

- Before export, Phase 29 checks model provenance and original archive names, and Phase 33 verifies every corresponding local backup. If the Phase 29 lock exists, or archive inventory/source bytes change mid-export, the export fails closed.
- The ZIP is written to a new unique filename, then independently verified. An SHA-256 sidecar is generated only for a complete ZIP. The target directory must already exist and must be **outside the project**.
- Self-verifying SHA-256 checksums catch accidental file damage, but **do not authenticate against a malicious actor** who can alter both the archive and checksum. There is no digital signature or third-party timestamping.
- These files prove the preservation of the observed local issuance artifacts; they do **not** independently prove the timestamps when the laptop originally saved them, or the exact historical publication-time versions of Fingrid measurements.
- Keep multiple dated exports and verify one on your actual external destination. Do not put secret `.env` files into Git or the exported evidence package. The 30-issue exploratory evidence threshold remains unrelated to this backup work.
- Test coverage uses synthetic archives and Windows-independent paths; verify once with your actual local evidence before considering the off-device backup complete.
