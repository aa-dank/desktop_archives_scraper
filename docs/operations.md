# Operations

## Launching on Workstations

The standard workstation invocation is `powershell -ExecutionPolicy Bypass -File`, followed by the quoted full script path and its arguments.
`-ExecutionPolicy Bypass` applies to the launched PowerShell process and does not permanently change the workstation execution policy.
Full paths allow these commands to run without first changing the current directory.

```powershell
powershell -ExecutionPolicy Bypass -File "N:\PPDO\BS\Records Department\Tools\desktop_archives_scraper\Orchestrator.ps1"
```

The shared launcher folder contains `Orchestrator.ps1`, `Update-Code.ps1`, `Run-App.ps1`, `Scrape-Hashes.ps1`, and `run-params.env`.
Normal runs use `Orchestrator.ps1`, which updates local code and dependencies before invoking `Run-App.ps1`.
Each workstation keeps its installation and credentials under `%LOCALAPPDATA%\desktop_archives_scraper` by default.
Machine credentials belong in `app\.env`, while shared runtime settings live in `run-params.env` beside the launchers.

## Multi-Instance Runbook (Desktop + Linux)

Target coexistence pattern:

- 1 Linux `archives_scraper` worker set
- 3–4 Windows desktop `desktop_archives_scraper` instances

## Recommended Startup Sequence

1. Validate DB connectivity from each desktop with `--limit 1 --dry-run`.
2. Start one desktop instance and observe logs for 5–10 minutes.
3. Add additional desktops gradually (one at a time).

## Suggested Baseline Knobs

- `POLL_BATCH_SIZE=10`
- `WRITE_BATCH_SIZE=25`
- `COMMIT_INTERVAL_SECONDS=5`
- `POLL_SECONDS=5`

For stronger desktops and stable DB latency, increase `WRITE_BATCH_SIZE` first before increasing `POLL_BATCH_SIZE`.

## Monitoring Signals

- `ok`, `error`, and `no_extractor` counts per batch
- Frequency of failure upserts in `file_content_failures`
- Volume of `file_content_fts_chunks` rebuilds during normal scraping
- Volume of `file_date_mentions` refreshes during normal scraping
- Unexpected spikes in duplicate/retry behavior

## Subsystem Resilience

- The worker has built-in connection retry logic for tracking broken DB connections (`sqlalchemy.exc.OperationalError`). If DB connection is briefly lost, the session connection drops, wait exponentially to reconnect up to 3 times before failing the run.
- Tuning DB engine pool behavior via `DB_CONNECT_TIMEOUT_SECONDS` and `DB_POOL_RECYCLE_SECONDS` provides further flexibility when deployed in restrictive network configurations.

## Failure Semantics

- Extraction/embedding failures are persisted with stage and attempt count.
- PDFium bitmap-rendering failures are classified as `ocr_rasterization_failed` in failure metadata for targeted review.
- Successful content upsert clears existing failure rows for that file hash.
- Successful content upsert replaces existing `file_content_fts_chunks` rows for that file hash with a fresh chunk set derived from the latest extracted text.
- When date extraction is enabled, successful content upsert replaces any existing `file_date_mentions` rows for that file hash with the newly extracted set.
- Known concurrency duplicates are absorbed by upsert behavior rather than treated as hard failures.

## Troubleshooting

- Path issues: verify `FILE_SERVER_MOUNT` maps to the same server root semantics as `file_locations.file_server_directories`. Windows extended-length paths (`\\?\`) are natively handled by the worker to bypass the 260-character `MAX_PATH` limitation.
- Targeting specific files: Use `--hashes` CLI flag or `TARGET_HASHES` env var to limit processing to specific file hashes. Helpful for re-processing failed files. This puts the worker in targeted mode, so it logs the target set and exits once no targeted hashes remain eligible for processing instead of continuing normal polling. If targeting already-processed files, delete them from `file_contents` first.
- Tesseract issues: verify `C:\Program Files\Tesseract-OCR\tesseract.exe` exists, or set `TESSERACT_CMD` to the real executable path.
- OCR crashes: tune extractor `*_SUBPROCESS_*` and memory knobs.
- Slow writes: increase `WRITE_BATCH_SIZE` and/or `COMMIT_INTERVAL_SECONDS` carefully.

## Targeted workstation runs from a hash file

Use `deployment_scripts/Scrape-Hashes.ps1` alongside the existing `Update-Code.ps1` and `run-params.env`.
The companion launcher updates the workstation installation by default and uses its local credentials.
It does not modify the shared runtime settings.

```powershell
powershell -ExecutionPolicy Bypass -File "N:\PPDO\BS\Records Department\Tools\desktop_archives_scraper\Scrape-Hashes.ps1" -HashFile "N:\PPDO\BS\Records Department\Tools\desktop_archives_scraper\file_hashes_image_size_failures.csv"
```

Validate the same list without launching the scraper:

```powershell
powershell -ExecutionPolicy Bypass -File "N:\PPDO\BS\Records Department\Tools\desktop_archives_scraper\Scrape-Hashes.ps1" -HashFile "N:\PPDO\BS\Records Department\Tools\desktop_archives_scraper\file_hashes_image_size_failures.csv" -PreviewOnly
```

For an extraction dry run using installed code and a higher retry threshold:

```powershell
powershell -ExecutionPolicy Bypass -File "N:\PPDO\BS\Records Department\Tools\desktop_archives_scraper\Scrape-Hashes.ps1" -HashFile "N:\PPDO\BS\Records Department\Tools\desktop_archives_scraper\file_hashes_image_size_failures.csv" -RetryThreshold 5 -SkipUpdate -DryRun
```

TXT files contain one 40-character SHA1 hash per line, with optional blank lines and `#` comment lines.
CSV files require a `file_hash` column, or another column selected with `-HashColumn`.
Duplicate hashes are removed, and invalid or empty inputs stop the launcher before any update or scraping.
`-PreviewOnly` validates and prints the unique hashes without updating code or connecting to the database.
`-DryRun` runs extraction without persisting results; it still reads the database and source files.
`-SkipUpdate` uses the already-installed workstation code.

The default `-RetryThreshold 3` includes failed files only when their attempt count is below three.
Already successful files are skipped; this launcher never deletes existing content to force reprocessing.
Targets are passed in batches of up to 100 to avoid Windows environment size limits.
Each batch has a processing limit equal to its hash count and exits when no eligible targets remain.
The count is a processing-attempt cap, not a guarantee that every requested file succeeds.
Shared extension, target-hash, randomization, and file-count settings are overridden for this run.
Other shared settings, including any runtime cap, remain in effect.
The caller's environment and working directory are restored after the scraper finishes.
The launcher stops if an update or scraper process fails, and individual file outcomes remain in the scraper logs.

Example TXT contents:

```text
# Files selected for retry
ac1e12d22782391e6e0c5781340b4b9063978e75
4a29797bf18abd744df5f8196e457ec1645e55d8
```

Equivalent CSV contents:

```csv
file_hash
ac1e12d22782391e6e0c5781340b4b9063978e75
4a29797bf18abd744df5f8196e457ec1645e55d8
```

Use `-HashColumn hash` if a CSV uses `hash` instead of `file_hash` as its column header.
Use `-LocalRoot` to select a non-default workstation installation directory.
Use `-HashBatchSize` to select between 1 and 100 hashes per scraper process; the default is 100.
No runtime-hours prompt is shown by this launcher.
A configured runtime cap applies separately to each batch process.
The file is a selection list, not a completion report; review scraper logs for files that succeeded, failed, or were ineligible.
