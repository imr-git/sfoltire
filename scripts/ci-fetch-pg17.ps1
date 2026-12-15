#Requires -Version 5.1
<#
.SYNOPSIS
    Fetch the pinned portable PostgreSQL 17 Windows x64 binaries for CI.

.DESCRIPTION
    Shared by .github/workflows/ci.yml (Windows compile check) and
    .github/workflows/release.yml (pgvector artifact build).

    The archive is downloaded to a cache file, its SHA-256 is verified, and it is
    then extracted into -Destination so that -Destination\pgsql\bin\initdb.exe
    exists. The hash is checked BEFORE extraction; a mismatch is a hard failure.

.PARAMETER Destination
    Directory that will receive the extracted `pgsql` tree (e.g. C:\pg17).

.PARAMETER CacheFile
    Path of the cached .zip. Reused when its SHA-256 already matches.

.EXAMPLE
    .\scripts\ci-fetch-pg17.ps1 -Destination C:\pg17 -CacheFile D:\a\_temp\pg17.zip
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Destination,
    [Parameter(Mandatory = $true)][string]$CacheFile
)

$ErrorActionPreference = 'Stop'

# Pinned release. 17.13 / 17.14 are not published on the EDB binaries mirror
# (HTTP 403), so 17.12 is the newest downloadable build for this asset family.
$PgVersion = '17.12'
$ArchiveName = 'postgresql-17.12-1-windows-x64-binaries.zip'
$ArchiveUrl = 'https://get.enterprisedb.com/postgresql/' + $ArchiveName
$ArchiveSha256 = 'a2cd8a774389347b70be7748ac4a37ef43cb6ee539c5fc3e85ae264b15e4a04c'

function Write-Step([string]$Message) { Write-Host ''; Write-Host "== $Message ==" }
function Write-Ok([string]$Message) { Write-Host "[ok] $Message" }
function Write-Info([string]$Message) { Write-Host "-- $Message" }

function Get-FileSha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function New-ParentDirectory([string]$Path) {
    $parent = Split-Path -Parent $Path
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
}

function Save-Archive([string]$Url, [string]$Path) {
    New-ParentDirectory $Path
    Write-Info "downloading $Url"
    $previous = $ProgressPreference
    try {
        # Progress rendering is very slow for large files on CI; disable it.
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri $Url -OutFile $Path -UseBasicParsing
    }
    finally {
        $ProgressPreference = $previous
    }
}

function Expand-PgArchive([string]$Archive, [string]$Into) {
    if (-not (Test-Path -LiteralPath $Into)) {
        New-Item -ItemType Directory -Path $Into -Force | Out-Null
    }
    # bsdtar ships with Windows 10+ and is far faster than Expand-Archive for
    # this archive (22k entries).
    $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
    if (Test-Path -LiteralPath $tar) {
        Write-Info 'extracting with tar.exe'
        & $tar -xf $Archive -C $Into
        if ($LASTEXITCODE -ne 0) {
            throw "tar extraction failed with exit code $LASTEXITCODE"
        }
    }
    else {
        Write-Info 'extracting with Expand-Archive'
        Expand-Archive -LiteralPath $Archive -DestinationPath $Into -Force
    }
}

function Assert-PgTree([string]$Root) {
    $missing = @()
    foreach ($rel in @(
            'bin\initdb.exe',
            'bin\pg_ctl.exe',
            'bin\postgres.exe',
            'bin\psql.exe',
            'bin\createdb.exe',
            'bin\pg_isready.exe',
            'lib\postgres.lib',
            'include\server\pg_config.h',
            'share\extension'
        )) {
        if (-not (Test-Path -LiteralPath (Join-Path $Root $rel))) {
            $missing += $rel
        }
    }
    if ($missing.Count -gt 0) {
        throw ("PostgreSQL tree is incomplete under {0}: missing {1}" -f $Root, ($missing -join ', '))
    }
}

function Get-CachedArchive([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $actual = Get-FileSha256 $Path
    if ($actual -eq $ArchiveSha256) {
        Write-Info "reusing cached archive $Path"
        return $true
    }
    Write-Info "cached archive has a stale hash ($actual), downloading again"
    Remove-Item -LiteralPath $Path -Force
    return $false
}

Write-Step "PostgreSQL $PgVersion portable binaries (win64)"
if (-not (Get-CachedArchive $CacheFile)) {
    Save-Archive $ArchiveUrl $CacheFile
}

$actual = Get-FileSha256 $CacheFile
if ($actual -ne $ArchiveSha256) {
    throw "SHA-256 mismatch for $ArchiveName (expected $ArchiveSha256, got $actual)"
}
Write-Ok "SHA-256 verified: $actual"

$pgRoot = Join-Path $Destination 'pgsql'
if ((Test-Path -LiteralPath (Join-Path $pgRoot 'bin\initdb.exe')) -and (Test-Path -LiteralPath (Join-Path $pgRoot 'lib\postgres.lib'))) {
    Write-Info "reusing existing extraction at $pgRoot"
}
else {
    Expand-PgArchive $CacheFile $Destination
}

Assert-PgTree $pgRoot
Write-Ok "PostgreSQL tree ready at $pgRoot"

$version = & (Join-Path $pgRoot 'bin\postgres.exe') --version
Write-Info $version
