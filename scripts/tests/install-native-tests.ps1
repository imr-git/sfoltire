#Requires -Version 5.1
# Unit tests for the pure helpers of scripts/install.ps1 (no Pester).
# Dot-sources the installer with SFOLTIRE_NO_MAIN=1. Exit 1 on any failure.
$ErrorActionPreference = 'Continue'
$script:Failures = 0

function Check {
    param([string]$Name, [bool]$Condition)
    if ($Condition) {
        Write-Host "[ok] $Name"
    } else {
        Write-Host "[fail] $Name"
        $script:Failures++
    }
}

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("sfoltire-install-tests-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null
$env:LOCALAPPDATA = $tmpRoot
$env:SFOLTIRE_NO_MAIN = '1'

try {
    $installPath = Join-Path (Split-Path -Parent $PSScriptRoot) 'install.ps1'
    . $installPath
    if (-not (Get-Command New-PgPassword -ErrorAction SilentlyContinue)) {
        Write-Host '[fail] dot-source defines New-PgPassword'
        exit 1
    }
    if (-not (Get-Command Install-NativeStack -ErrorAction SilentlyContinue)) {
        Write-Host '[fail] dot-source defines Install-NativeStack'
        exit 1
    }

    # Password generator: length, charset and class coverage over samples.
    $passwordsOk = $true
    for ($i = 0; $i -lt 5; $i++) {
        $candidate = New-PgPassword
        if ($candidate.Length -ne 24) { $passwordsOk = $false }
        if ($candidate -notmatch '^[A-Za-z0-9]{24}$') { $passwordsOk = $false }
        if ($candidate -notmatch '(?=.*[A-Z])(?=.*[a-z])(?=.*\d)') { $passwordsOk = $false }
    }
    Check 'New-PgPassword: 24 chars, alnum, upper+lower+digit' $passwordsOk

    # URL encoding and DATABASE_URL assembly.
    Check 'ConvertTo-UrlComponent encodes @ : / space' `
        ((ConvertTo-UrlComponent -Value 'p@ss:word/x y') -eq 'p%40ss%3Aword%2Fx%20y')
    Check 'Get-DatabaseUrl assembles encoded URL' `
        ((Get-DatabaseUrl -User 'sfoltire' -Password 'a@b:c' -Port 5433 -Database 'sfoltire') -eq
            'postgres://sfoltire:a%40b%3Ac@127.0.0.1:5433/sfoltire')

    # PG data-dir detection.
    $pgData = Join-Path $tmpRoot 'pgdata'
    New-Item -ItemType Directory -Path $pgData -Force | Out-Null
    Check 'Test-PgDataInitialized: false without PG_VERSION' (-not (Test-PgDataInitialized -PgDataPath $pgData))
    New-Item -ItemType File -Path (Join-Path $pgData 'PG_VERSION') -Force | Out-Null
    Check 'Test-PgDataInitialized: true with PG_VERSION' (Test-PgDataInitialized -PgDataPath $pgData)

    # Idempotent postgresql.conf append.
    $conf = Join-Path $tmpRoot 'postgresql.conf'
    Set-Content -Path $conf -Encoding ASCII -Value @('#port = 5432', 'max_connections = 100')
    $first = Add-PgConfigLine -Path $conf -Key 'port' -Line 'port = 5433'
    $second = Add-PgConfigLine -Path $conf -Key 'port' -Line 'port = 5433'
    $portLines = @(Get-Content -Path $conf | Where-Object { $_ -notmatch '^\s*#' -and $_ -match '^\s*port\s*=' })
    Check 'Add-PgConfigLine: first append adds, second is a no-op' ($first -and -not $second -and $portLines.Count -eq 1)

    # pgvector layout assertion (both directions).
    $pgRoot = Join-Path $tmpRoot 'pgsql'
    $libDir = Join-Path $pgRoot 'lib'
    $extDir = Join-Path (Join-Path $pgRoot 'share') 'extension'
    New-Item -ItemType Directory -Path $libDir -Force | Out-Null
    New-Item -ItemType Directory -Path $extDir -Force | Out-Null
    New-Item -ItemType File -Path (Join-Path $libDir 'vector.dll') -Force | Out-Null
    New-Item -ItemType File -Path (Join-Path $extDir 'vector.control') -Force | Out-Null
    Check 'Assert-PgVectorLayout: passes on a complete layout' (Assert-PgVectorLayout -PgRootPath $pgRoot)
    $emptyRoot = Join-Path $tmpRoot 'empty-pgsql'
    New-Item -ItemType Directory -Path $emptyRoot -Force | Out-Null
    $threw = $false
    try { Assert-PgVectorLayout -PgRootPath $emptyRoot | Out-Null } catch { $threw = $true }
    Check 'Assert-PgVectorLayout: throws on an incomplete layout' $threw

    # Argument quoting.
    Check 'Format-NativeArgument: plain arg untouched' ((Format-NativeArgument -Value 'plain') -eq 'plain')
    Check 'Format-NativeArgument: space is quoted' ((Format-NativeArgument -Value 'a b') -eq '"a b"')
    Check 'Format-NativeArgument: embedded quote escaped' ((Format-NativeArgument -Value 'a"b') -eq '"a\"b"')
    Check 'Format-NativeArgument: trailing backslash doubled' `
        ((Format-NativeArgument -Value 'C:\a b\') -eq '"C:\a b\\"')
    Check 'Format-NativeArgument: interior backslashes kept single' `
        ((Format-NativeArgument -Value 'C:\a b\c') -eq '"C:\a b\c"')

    # Elevation decision matrix.
    Check 'Resolve-AdminDecision: non-admin continues' `
        ((Resolve-AdminDecision -IsAdmin $false -Choice '2') -eq 'continue')
    Check 'Resolve-AdminDecision: admin + 1 de-elevates' `
        ((Resolve-AdminDecision -IsAdmin $true -Choice '1') -eq 'de-elevate')
    Check 'Resolve-AdminDecision: admin + 2 aborts' `
        ((Resolve-AdminDecision -IsAdmin $true -Choice '2') -eq 'abort')
    Check 'Resolve-AdminDecision: admin + empty aborts' `
        ((Resolve-AdminDecision -IsAdmin $true -Choice '') -eq 'abort')

    # Extension statements are idempotent by construction.
    $statements = (Get-PgExtensionStatements) -join "`n"
    Check 'Get-PgExtensionStatements: IF NOT EXISTS vector + pg_trgm' `
        (($statements -match 'CREATE EXTENSION IF NOT EXISTS vector;') -and
            ($statements -match 'CREATE EXTENSION IF NOT EXISTS pg_trgm;'))

    # .env reading: last assignment wins, quotes stripped.
    $envFile = Join-Path $tmpRoot '.env'
    Set-Content -Path $envFile -Encoding ASCII -Value @(
        'DATABASE_URL=postgres://old:old@127.0.0.1:5432/old'
        'DATABASE_URL="postgres://sfoltire:pw@127.0.0.1:5433/sfoltire"'
    )
    Check 'Get-EnvValue: last wins, quotes stripped' `
        ((Get-EnvValue -Path $envFile -Key 'DATABASE_URL') -eq 'postgres://sfoltire:pw@127.0.0.1:5433/sfoltire')

    # initdb argv: '--pwfile' and its path are separate tokens (regression:
    # the old '--pwfile=' + path form split into two array elements and
    # initdb rejected the path as a surplus positional argument on Win11).
    $initArgs = @(Get-InitDbArguments -DataDirPath 'C:\a b\pgdata' -PwFilePath 'C:\a b\x.pwfile' -User 'sfoltire')
    Check 'Get-InitDbArguments: --pwfile is its own token' ($initArgs[4] -eq '--pwfile')
    Check 'Get-InitDbArguments: pwfile path is the next token' ($initArgs[5] -eq 'C:\a b\x.pwfile')
    $initText = ($initArgs | ForEach-Object { Format-NativeArgument -Value "$_" }) -join ' '
    Check 'initdb command line quotes the pwfile path' ($initText.Contains('--pwfile "C:\a b\x.pwfile"'))
    Check 'initdb command line quotes the data dir' ($initText.Contains('-D "C:\a b\pgdata"'))

    # Optional-tools catalog: no winget PostgreSQL, exactly one LLM pick group.
    $catalog = @(Get-ToolCatalog)
    $catalogIds = @($catalog | ForEach-Object { $_.Id })
    Check 'tool catalog has no PostgreSQL.PostgreSQL.17' ($catalogIds -notcontains 'PostgreSQL.PostgreSQL.17')
    $llmGroup = @($catalog | Where-Object { $_.Group -match 'LLM runtime' })
    Check 'tool catalog LLM group is llama.cpp/Ollama/LM Studio' (
        ($llmGroup.Count -eq 3) -and
        ($llmGroup.Name -contains 'llama.cpp') -and
        ($llmGroup.Name -contains 'Ollama') -and
        ($llmGroup.Name -contains 'LM Studio'))

    # Recorded external tools: registration dedupes and persists ids.
    Register-ExternalTool -Id 'Docker.DockerDesktop' -Name 'Docker Desktop'
    Register-ExternalTool -Id 'Docker.DockerDesktop' -Name 'Docker Desktop'
    Register-ExternalTool -Id 'ggml.llamacpp' -Name 'llama.cpp'
    $recorded = @(Get-RecordedExternalTools -Path $InstalledToolsFile)
    Check 'recorded tools dedupe by id' ($recorded.Count -eq 2)
    Check 'recorded tools keep ids and names' (
        (($recorded | ForEach-Object { $_.Id }) -contains 'ggml.llamacpp') -and
        (($recorded | ForEach-Object { $_.Name }) -contains 'Docker Desktop'))

    # Stop-before-replace: with nothing running from $InstallDir it is a no-op
    # success (the live-stop path is covered by the Win11 VM run).
    Check 'Stop-RunningInstalledBinaries: no-op success when nothing runs' `
        (Stop-RunningInstalledBinaries)

    # Summary formatting.
    $summary = Format-NativeSummary -InstallDirPath $InstallDir -PgDataPath $PgDataDir -Port 5433 -WebUiUrl 'http://127.0.0.1:8083'
    Check 'Format-NativeSummary mentions port, data dir and uninstall' `
        (($summary -match '5433') -and ($summary -match 'pgdata') -and ($summary -match 'uninstall'))
} finally {
    Remove-Item -Path $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item Env:SFOLTIRE_NO_MAIN -ErrorAction SilentlyContinue
}

if ($script:Failures -gt 0) {
    Write-Host "FAILURES: $script:Failures"
    exit 1
}
Write-Host 'all install-native tests passed'
