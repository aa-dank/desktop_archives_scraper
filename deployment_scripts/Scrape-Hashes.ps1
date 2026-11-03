<#
.SYNOPSIS
Scrape only the SHA1 hashes listed in a text or CSV file.
.DESCRIPTION
Text files contain one hash per line; blank lines and # comments are ignored.
CSV files require a file_hash column (or specify -HashColumn).
Updates local code using the sibling Update-Code.ps1 unless -SkipUpdate is set.
Loads local .env and shared run-params.env, then applies targeted-run overrides.
Successful files are skipped; failed files are eligible only below RetryThreshold.
No database records are deleted to force reprocessing.
.EXAMPLE
.\Scrape-Hashes.ps1 -HashFile .\retry-hashes.txt
.EXAMPLE
.\Scrape-Hashes.ps1 -HashFile .\failures.csv -RetryThreshold 5 -PreviewOnly
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$HashFile,
    [string]$HashColumn = 'file_hash',
    [ValidateRange(1, 2147483647)]
    [int]$RetryThreshold = 3,
    [ValidateRange(1, 100)]
    [int]$HashBatchSize = 100,
    [string]$LocalRoot = "$env:LOCALAPPDATA\desktop_archives_scraper",
    [string]$RepoZipUrl = 'https://codeload.github.com/aa-dank/desktop_archives_scraper/zip/refs/heads/master',
    [string]$PythonVersion = '3.13',
    [switch]$SkipUpdate,
    [switch]$PreviewOnly,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Import-HashRunEnvironment {
    param([string]$Path)
    foreach ($rawLine in (Get-Content -LiteralPath $Path)) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith('#')) { continue }
        $parts = $line.Split('=', 2)
        if ($parts.Count -ne 2 -or -not $parts[0].Trim()) {
            throw "Malformed configuration line in $Path"
        }
        $value = $parts[1].Trim()
        if ($value.Length -ge 2 -and (
            ($value.StartsWith('"') -and $value.EndsWith('"')) -or
            ($value.StartsWith("'") -and $value.EndsWith("'")))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        [Environment]::SetEnvironmentVariable($parts[0].Trim(), $value, 'Process')
    }
}

if (-not (Test-Path -LiteralPath $HashFile -PathType Leaf)) {
    throw "Hash file not found: $HashFile"
}
$extension = [IO.Path]::GetExtension($HashFile).ToLowerInvariant()
$candidates = @()
switch ($extension) {
    '.txt' {
        $candidates = @(Get-Content -LiteralPath $HashFile | Where-Object {
            $_.Trim() -and -not $_.Trim().StartsWith('#')
        })
    }
    '.csv' {
        $rows = @(Import-Csv -LiteralPath $HashFile)
        if ($rows.Count -eq 0 -or $rows[0].PSObject.Properties.Name -notcontains $HashColumn) {
            throw "CSV must contain rows and a '$HashColumn' column."
        }
        $candidates = @($rows | ForEach-Object { $_.$HashColumn })
    }
    default { throw 'Use a .txt file (one SHA1 per line) or .csv file with a file_hash column.' }
}
$seen = New-Object 'System.Collections.Generic.HashSet[string]'
$hashes = @(
    foreach ($candidate in $candidates) {
        $value = ([string]$candidate).Trim().ToLowerInvariant()
        if ($value -notmatch '^[0-9a-f]{40}$') {
            throw "Invalid SHA1 hash in input: '$value'. Expected exactly 40 hexadecimal characters."
        }
        if ($seen.Add($value)) { $value }
    }
)
if ($hashes.Count -eq 0) { throw 'The hash file contains no hashes; nothing will be launched.' }
Write-Host "[hashes] $($hashes.Count) unique hashes from $HashFile"
Write-Host "[hashes] Failed files are eligible only when attempts < $RetryThreshold."
Write-Host '[hashes] Already successful files are skipped; the run exits when targets are exhausted.'
if ($PreviewOnly) {
    $hashes | ForEach-Object { Write-Output $_ }
    return
}

$updateScript = Join-Path $PSScriptRoot 'Update-Code.ps1'
$runParams = Join-Path $PSScriptRoot 'run-params.env'
if (-not (Test-Path -LiteralPath $runParams -PathType Leaf)) {
    throw "Shared run parameters not found: $runParams"
}
if (-not $SkipUpdate) {
    if (-not (Test-Path -LiteralPath $updateScript -PathType Leaf)) {
        throw "Updater not found: $updateScript"
    }
    # Isolate the updater's exit statements from this launcher and check its status.
    $shellExe = (Get-Process -Id $PID).Path
    & $shellExe -NoProfile -ExecutionPolicy Bypass -File $updateScript -LocalRoot $LocalRoot -RepoZipUrl $RepoZipUrl -PythonVersion $PythonVersion
    if ($LASTEXITCODE -ne 0) { throw "Code update failed (exit $LASTEXITCODE)." }
}
$appDir = Join-Path $LocalRoot 'app'
$venvPython = Join-Path $LocalRoot '.venv\Scripts\python.exe'
$dotEnv = Join-Path $appDir '.env'
foreach ($requiredPath in @($appDir, $venvPython, $dotEnv)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) { throw "Required local path missing: $requiredPath" }
}

# Restore the caller's environment and directory, including after launch failures.
$savedEnvironment = @{}
Get-ChildItem Env: | ForEach-Object { $savedEnvironment[$_.Name] = $_.Value }
try {
    Import-HashRunEnvironment $dotEnv
    Import-HashRunEnvironment $runParams
    foreach ($key in @('DB_HOST', 'DB_PORT', 'DB_NAME', 'DB_USERNAME', 'DB_PASSWORD', 'FILE_SERVER_MOUNT')) {
        if (-not [Environment]::GetEnvironmentVariable($key, 'Process')) {
            throw "Missing required setting: $key"
        }
    }
    $sourceHost = $env:COMPUTERNAME
    try {
        $serial = (Get-CimInstance -ClassName Win32_BIOS).SerialNumber
        if ($serial -and $serial.Trim()) { $sourceHost = $serial.Trim() }
    } catch { Write-Host '[hashes] Using computer name as source host identifier.' }
    $env:SCRAPER_HOST_NAME = $sourceHost
    # Override shared selection settings for this specific hash list.
    # A comma represents an empty extension set while preventing dotenv reload.
    $env:EXTENSIONS = ','
    $env:RANDOMIZE = 'false'
    Push-Location -LiteralPath $appDir
    try {
        for ($offset = 0; $offset -lt $hashes.Count; $offset += $HashBatchSize) {
            $last = [Math]::Min($offset + $HashBatchSize, $hashes.Count) - 1
            $batch = @($hashes[$offset..$last])
            # Small environment batches avoid Windows command-line/environment limits.
            $env:TARGET_HASHES = $batch -join ','
            $cliArgs = @('-m', 'desktop_archives_scraper.cli', '--limit', [string]$batch.Count,
                '--failure_retry_treshold', [string]$RetryThreshold)
            if ($DryRun) { $cliArgs += '--dry-run' }
            Write-Host "[hashes] Starting targets $($offset + 1)-$($last + 1) of $($hashes.Count)"
            & $venvPython @cliArgs
            if ($LASTEXITCODE -ne 0) { throw "Scraper failed (exit $LASTEXITCODE); remaining batches were not started." }
        }
    } finally { Pop-Location }
} finally {
    foreach ($entry in @(Get-ChildItem Env:)) {
        if (-not $savedEnvironment.ContainsKey($entry.Name)) {
            [Environment]::SetEnvironmentVariable($entry.Name, $null, 'Process')
        }
    }
    foreach ($key in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($key, $savedEnvironment[$key], 'Process')
    }
}
Write-Host '[hashes] Finished targeted run. Check scraper logs for individual results and skipped files.'

