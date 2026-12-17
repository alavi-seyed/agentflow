# Build the submission archive: dist/AgentFlow-submission.zip
# Excludes git metadata, caches and local scratch files.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root "dist"
$zip = Join-Path $dist "AgentFlow-submission.zip"

New-Item -ItemType Directory -Force -Path $dist | Out-Null
if (Test-Path $zip) { Remove-Item $zip -Force }

$staging = Join-Path $env:TEMP ("awf-stage-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $staging | Out-Null

$excludeDirs = @(".git", "__pycache__", ".mypy_cache", ".pytest_cache", "dist", ".pytest_cache")
$excludeFiles = @("preview.png", "ast-demo.txt", "collect.log", "collect.err")

Get-ChildItem $root -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($root.Length + 1)
    $parts = $rel -split '[\\/]'
    if ($parts | Where-Object { $excludeDirs -contains $_ }) { return }
    if ($excludeFiles -contains $_.Name) { return }
    if ($_.Extension -eq ".pyc") { return }
    $target = Join-Path $staging $rel
    $dir = Split-Path $target -Parent
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    Copy-Item $_.FullName $target -Force
}

Compress-Archive -Path (Join-Path $staging "*") -DestinationPath $zip -CompressionLevel Optimal
Remove-Item $staging -Recurse -Force

$size = [math]::Round((Get-Item $zip).Length / 1KB, 1)
Write-Output "built $zip ($size KB)"
