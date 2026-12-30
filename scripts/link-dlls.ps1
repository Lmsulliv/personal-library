# Puts the DLLs that a program needs beside it, for run-with-dlls.cmd, as links that take no space.
param([string]$program)
$beside = Split-Path -Parent (Resolve-Path -LiteralPath $program)
foreach ($dll in Get-ChildItem (Join-Path $PSScriptRoot '..\target\dlls') -Filter '*.dll') {
    $place = Join-Path $beside $dll.Name
    $there = Get-Item -LiteralPath $place -ErrorAction SilentlyContinue
    if ($there) {
        if ($there.Length -eq $dll.Length -and $there.LastWriteTime -eq $dll.LastWriteTime) { continue }
        Remove-Item -LiteralPath $place -ErrorAction SilentlyContinue  # from before an update
    }
    try { New-Item -ItemType HardLink -Path $place -Value $dll.FullName -ErrorAction Stop | Out-Null }
    catch { if (-not (Test-Path -LiteralPath $place)) { Copy-Item -LiteralPath $dll.FullName $place } }
}
