# Makes or renews the copy of Open Library's catalogue on this computer: downloads the latest
# monthly files (about 18 GB), then makes the index bookspotter searches. An interrupted
# download carries on where it stopped. The Windows twin of build-library.sh.
#   -Keep          don't delete the downloaded files afterwards
#   -DownloadOnly  stop before making the index, which needs: cargo build --release
param([switch]$Keep, [switch]$DownloadOnly)
$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $PSScriptRoot
$cache = if ($env:BOOKSPOTTER_CACHE) { $env:BOOKSPOTTER_CACHE } else { Join-Path $env:USERPROFILE '.cache\bookspotter' }
$folder = Join-Path $cache 'dumps'
$index = Join-Path $here 'target\release\index_books.exe'
if (-not $DownloadOnly -and -not (Test-Path $index)) { throw 'First run: cargo build --release' }
New-Item -ItemType Directory -Force $folder | Out-Null

# The address of the latest file names its month: .../ol_dump_2026-11-30/ol_dump_works_...
$latest = & curl.exe -fsS -o NUL -w '%{redirect_url}' https://openlibrary.org/data/ol_dump_works_latest.txt.gz
if ($LASTEXITCODE -ne 0 -or "$latest" -notmatch '^(?<at>https://.+)/ol_dump_works_(?<date>[0-9-]+)\.txt\.gz$') {
    throw 'Could not tell which month is the latest'
}
$at, $date = $Matches.at, $Matches.date
$files = foreach ($kind in 'other', 'authors', 'works', 'editions') {
    $name = "ol_dump_${kind}_$date.txt.gz"
    $file = Join-Path $folder $name
    if (-not (Test-Path $file)) {
        Write-Host "Downloading $name"
        & curl.exe -fL --retry 20 --retry-delay 5 --retry-all-errors -C - -o "$file.part" "$at/$name" | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Downloading $name failed; run this again to carry on" }
        Move-Item "$file.part" $file
    }
    $file
}
if ($DownloadOnly) { Write-Host "Downloaded to $folder"; exit 0 }
& $index $folder
if ($LASTEXITCODE -ne 0) { throw 'Making the index failed; the downloaded files were kept' }
if (-not $Keep) { Remove-Item $files }
