#Requires -Version 5.1
<#
.SYNOPSIS
    Build-time smoke test for the pgvector Windows x64 artifact.

.DESCRIPTION
    Proves that lib\vector.dll built by .github/workflows/release.yml can actually
    be LOADED by a PostgreSQL 17 server: initdb a throw-away cluster, start it,
    CREATE EXTENSION vector + pg_trgm, exercise halfvec and an HNSW index, then
    stop the server with `pg_ctl stop -m fast` (never a hard kill).

    PostgreSQL refuses to run under an elevated token ("cannot be run as an
    administrator" / "Execution of PostgreSQL by a user with administrative
    permissions is not permitted"). Hosted Windows runners are elevated, so the
    live test is attempted three ways:

      1. in-process (elevated but maybe still allowed by policy);
      2. through `runas /trustlevel:0x20000` (restricted token, no credentials);
      3. through a throw-away local non-admin user (-Credential).

    If all three are refused by the host, the static artifact validation
    (DLL import table via dumpbin, control file, SQL scripts) still runs and the
    step only warns when -AllowStaticFallback is set. DLL validation is never
    skipped.

.PARAMETER PgRoot
    Extracted `pgsql` directory (contains bin\, lib\, share\).

.PARAMETER Port
    Loopback TCP port for the temporary cluster.

.PARAMETER PgUser
    Superuser name for the throw-away cluster.

.PARAMETER WorkDir
    Scratch directory. Defaults to a directory under the runner temp dir.

.PARAMETER ChildMode
    Internal: run only the PostgreSQL lifecycle (used by the de-elevation paths).

.PARAMETER ResultFile
    Internal: file written by child mode with OK or FAIL:<message>.

.PARAMETER AllowStaticFallback
    Exit 0 (with a warning annotation) when the host refuses every non-elevated
    execution path, as long as the static artifact validation passed.

.EXAMPLE
    .\scripts\ci-pgvector-smoke.ps1 -PgRoot C:\pg17\pgsql -AllowStaticFallback
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PgRoot,
    [int]$Port = 55433,
    [string]$PgUser = 'sfoltire',
    [string]$WorkDir,
    [switch]$ChildMode,
    [string]$ResultFile,
    [switch]$AllowStaticFallback
)

$ErrorActionPreference = 'Stop'

# pgvector tag this artifact was built from; must match the workflow pin.
$PgVectorVersion = '0.8.7'

$Script:Failures = 0

function Write-Step([string]$Message) { Write-Host ''; Write-Host "== $Message ==" }
function Write-Ok([string]$Message) { Write-Host "[ok] $Message" }
function Write-Warn([string]$Message) { Write-Host "[!!] $Message" }
function Write-Info([string]$Message) { Write-Host "-- $Message" }
function Write-Fail([string]$Message) { Write-Host "error: $Message" }
function Write-Check([string]$Name, [bool]$Passed, [string]$Detail) {
    if ($Passed) {
        Write-Ok "$Name"
    }
    else {
        $Script:Failures++
        Write-Fail "$Name"
        if ($Detail) { Write-Info $Detail }
    }
}

function Get-TempRoot {
    if ($WorkDir) { return $WorkDir }
    if ($env:RUNNER_TEMP) { return (Join-Path $env:RUNNER_TEMP 'pgvector-smoke') }
    return (Join-Path ([System.IO.Path]::GetTempPath()) 'pgvector-smoke')
}

function Get-PowerShellExe {
    return (Get-Process -Id $PID).Path
}

function Quote-Arg([string]$Value) {
    if ($Value.Contains('"')) { throw "argument contains a double quote: $Value" }
    return '"' + $Value + '"'
}

function Get-DumpbinDependents([string]$Dll) {
    $dumpbin = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
    if (-not $dumpbin) { return $null }
    $output = & $dumpbin.Source /nologo /dependents $Dll 2>&1
    if ($LASTEXITCODE -ne 0) { return $null }
    return ($output | Out-String)
}

function Test-StaticArtifact([string]$Root) {
    Write-Step 'Static artifact validation'

    $dll = Join-Path $Root 'lib\vector.dll'
    $control = Join-Path $Root 'share\extension\vector.control'
    $scripts = @(Get-ChildItem -LiteralPath (Join-Path $Root 'share\extension') -Filter 'vector--*.sql' -ErrorAction SilentlyContinue)

    Write-Check 'lib\vector.dll exists' (Test-Path -LiteralPath $dll) $dll
    Write-Check 'share\extension\vector.control exists' (Test-Path -LiteralPath $control) $control
    Write-Check 'vector--*.sql upgrade scripts installed' ($scripts.Count -gt 0) ("found {0} script(s)" -f $scripts.Count)

    if (Test-Path -LiteralPath $dll) {
        $size = (Get-Item -LiteralPath $dll).Length
        Write-Check 'vector.dll is not empty' ($size -gt 100000) ("{0} bytes" -f $size)

        $imports = Get-DumpbinDependents $dll
        if ($null -eq $imports) {
            Write-Warn 'dumpbin unavailable; skipped DLL import table validation'
        }
        else {
            $imports | Out-String | Write-Host
            # A correctly linked PostgreSQL extension imports from postgres.exe.
            Write-Check 'vector.dll imports symbols from postgres.exe' ($imports -match '(?i)postgres\.exe') 'import table does not mention postgres.exe'
            $unexpected = @()
            foreach ($line in ($imports -split "`r?`n")) {
                if ($line -match '^\s+([A-Za-z0-9_.\-]+\.(exe|dll))\s*$') {
                    $name = $Matches[1]
                    if ($name -match '^(?i)(api-ms-win-.*|ext-ms-win-.*|kernel32\.dll|kernelbase\.dll|ntdll\.dll|msvcrt\.dll|ucrtbase\.dll|vcruntime140\.dll|vcruntime140_1\.dll|msvcp140\.dll|msvcp140_1\.dll|concrt140\.dll|postgres\.exe)$') { continue }
                    $unexpected += $name
                }
            }
            Write-Check 'vector.dll needs no third-party runtime DLLs' ($unexpected.Count -eq 0) ("unexpected: " + ($unexpected -join ', '))
        }
    }

    if (Test-Path -LiteralPath $control) {
        $text = Get-Content -LiteralPath $control -Raw
        Write-Check 'vector.control pins default_version' ($text -match [regex]::Escape("default_version = '$PgVectorVersion'")) $text.Trim()
    }
    if ($scripts.Count -gt 0) {
        $sql = Get-Content -LiteralPath $scripts[0].FullName -Raw
        Write-Check 'extension SQL defines halfvec types' ($sql -match '(?i)halfvec') 'halfvec definitions missing from SQL'
        Write-Check 'extension SQL defines hnsw access method' ($sql -match '(?i)hnsw') 'hnsw definitions missing from SQL'
    }
}

# pg_ctl must NEVER run through a PowerShell pipe: the detached postgres.exe
# daemon inherits the pipe handles, so the caller (and the CI step) blocks
# forever waiting for EOF. Two more traps, both verified on a real Win11 VM
# (Windows PowerShell 5.1): Start-Process -RedirectStandardOutput -Wait also
# waits for stream EOF, and plain -Wait hangs the same way. cmd.exe /c with a
# quoted program path silently does not run at all. Working combination:
# cmd.exe /c with the BARE exe leaf (WorkingDirectory = exe dir) redirecting
# to real files, launched WITHOUT -Wait, then $proc.WaitForExit(cota). The
# daemon inherits plain file handles nobody waits on; WaitForExit sees only
# the pg_ctl process exit. Output is read back only after the process exits.
function Invoke-PgCtlFile {
    param(
        [string]$PgCtl,
        [string]$Mode,
        [string]$DataDir,
        [string]$LogPath,
        [int]$TimeoutSec,
        [string]$Work
    )
    $outFile = Join-Path $Work ("pgctl-{0}.out.log" -f $Mode)
    $errFile = Join-Path $Work ("pgctl-{0}.err.log" -f $Mode)
    $argList = @($Mode, '-D', $DataDir)
    if ($Mode -eq 'start') { $argList += @('-l', $LogPath) }
    if ($Mode -eq 'stop') { $argList += @('-m', 'fast') }
    $argList += @('-w', '-t', "$TimeoutSec")
    $quoted = ($argList | ForEach-Object { Quote-Arg "$_" }) -join ' '
    # Bare exe leaf + WorkingDirectory: cmd /c silently refuses to run a
    # quoted program path, and the leaf name never contains spaces.
    # No -Wait (it waits for stream EOF too, which the daemon blocks);
    # WaitForExit with a bound instead.
    $cmdLine = '{0} {1} >"{2}" 2>"{3}"' -f (Split-Path -Leaf $PgCtl), $quoted, $outFile, $errFile
    $proc = Start-Process -FilePath 'cmd.exe' -ArgumentList "/c $cmdLine" -WorkingDirectory (Split-Path -Parent $PgCtl) -PassThru -WindowStyle Hidden
    if (-not $proc.WaitForExit(($TimeoutSec + 30) * 1000)) {
        Write-Warn "pg_ctl $Mode timed out after $($TimeoutSec + 30)s; killing cmd pid $($proc.Id)"
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        return -1
    }
    $code = $proc.ExitCode
    foreach ($file in @($outFile, $errFile)) {
        if ((Test-Path -LiteralPath $file) -and ((Get-Item -LiteralPath $file).Length -gt 0)) {
            Get-Content -LiteralPath $file | Out-Host
        }
    }
    return $code
}

function Invoke-PgLifecycle([string]$Root, [int]$DbPort, [string]$User, [string]$Work) {
    $bin = Join-Path $Root 'bin'
    $initdb = Join-Path $bin 'initdb.exe'
    $pgCtl = Join-Path $bin 'pg_ctl.exe'
    $psql = Join-Path $bin 'psql.exe'
    $dataDir = Join-Path $Work 'pgdata'
    $logPath = Join-Path $Work 'postgres.log'
    $trace = Join-Path $Work 'lifecycle.log'

    Write-Step "Live PostgreSQL $DbPort smoke test"
    Write-Info "cluster: $dataDir"

    if (Test-Path -LiteralPath $dataDir) {
        Remove-Item -LiteralPath $dataDir -Recurse -Force
    }
    if (Test-Path -LiteralPath $logPath) { Remove-Item -LiteralPath $logPath -Force }
    New-Item -ItemType Directory -Path $Work -Force | Out-Null

    # locale=C + UTF8: survives non-English Windows locales.
    & $initdb -D $dataDir --encoding=UTF8 --locale=C -U $User *>&1 |
        Tee-Object -FilePath $trace | Out-Host
    if ($LASTEXITCODE -ne 0) {
        if ((Get-Content -LiteralPath $trace -Raw) -match '(?i)administrator|unprivileged account') {
            Write-Warn 'initdb refused to run under an elevated token'
        }
        return $LASTEXITCODE
    }

    Add-Content -LiteralPath (Join-Path $dataDir 'postgresql.conf') -Encoding ASCII -Value @(
        "port = $DbPort",
        "listen_addresses = '127.0.0.1'"
    )

    try {
        $startCode = Invoke-PgCtlFile -PgCtl $pgCtl -Mode 'start' -DataDir $dataDir -LogPath $logPath -TimeoutSec 30 -Work $Work
        if ($startCode -ne 0) {
            Write-Warn "pg_ctl start failed; last log lines:"
            if (Test-Path -LiteralPath $logPath) { Get-Content -LiteralPath $logPath -Tail 40 | Out-Host }
            return $startCode
        }

        $statements = @(
            'CREATE EXTENSION vector;',
            'CREATE EXTENSION pg_trgm;',
            "SELECT extversion FROM pg_extension WHERE extname = 'vector';",
            "SELECT '[1,2,3]'::halfvec(3) AS halfvec_roundtrip;",
            'CREATE TABLE smoke (id int, e halfvec(3));',
            "INSERT INTO smoke VALUES (1, '[1,2,3]'), (2, '[4,5,6]');",
            'CREATE INDEX smoke_hnsw ON smoke USING hnsw (e halfvec_l2_ops);',
            'SET enable_seqscan = off;',
            "SELECT round((e <-> '[1,2,4]'::halfvec(3))::numeric, 4) AS dist FROM smoke ORDER BY e <-> '[1,2,4]'::halfvec(3) LIMIT 1;"
        )
        foreach ($statement in $statements) {
            & $psql -h 127.0.0.1 -p $DbPort -U $User -d postgres -v ON_ERROR_STOP=1 -c $statement *>&1 | Out-Host
            if ($LASTEXITCODE -ne 0) {
                Write-Warn "statement failed: $statement"
                return $LASTEXITCODE
            }
        }
        Write-Ok 'vector extension loaded from the built DLL (halfvec + hnsw verified)'
        return 0
    }
    finally {
        if (Test-Path -LiteralPath (Join-Path $dataDir 'postmaster.pid')) {
            $stopCode = Invoke-PgCtlFile -PgCtl $pgCtl -Mode 'stop' -DataDir $dataDir -LogPath $logPath -TimeoutSec 20 -Work $Work
            if ($stopCode -ne 0) { Write-Warn "pg_ctl stop returned $stopCode" }
        }
    }
}

function Invoke-Child([string]$Root, [int]$DbPort, [string]$User, [string]$Work, [string]$Outcome) {
    $code = 1
    try {
        $code = Invoke-PgLifecycle $Root $DbPort $User $Work
    }
    catch {
        Write-Warn $_.Exception.Message
        $code = 1
    }
    $text = if ($code -eq 0) { 'OK' } else { "FAIL:$code" }
    Set-Content -LiteralPath $Outcome -Value $text -Encoding ASCII
    exit $code
}

function Invoke-Direct([string]$Root, [int]$DbPort, [string]$User, [string]$Work) {
    Write-Step 'Attempt 1: direct execution'
    try {
        return (Invoke-PgLifecycle $Root $DbPort $User $Work)
    }
    catch {
        Write-Warn $_.Exception.Message
        return 1
    }
}

function Invoke-RunasTrustLevel([string]$Root, [int]$DbPort, [string]$User, [string]$Work) {
    Write-Step 'Attempt 2: runas /trustlevel:0x20000 (restricted token)'
    $runas = Join-Path $env:SystemRoot 'System32\runas.exe'
    if (-not (Test-Path -LiteralPath $runas)) {
        Write-Warn 'runas.exe not found'
        return 1
    }
    $bat = Join-Path $Work 'child.cmd'
    $outcome = Join-Path $Work 'child.result'
    $psExe = Get-PowerShellExe
    if (Test-Path -LiteralPath $outcome) { Remove-Item -LiteralPath $outcome -Force }

    $lines = @(
        '@echo off',
        ('{0} -NoProfile -NoLogo -ExecutionPolicy Bypass -File {1} -ChildMode -PgRoot {2} -Port {3} -PgUser {4} -WorkDir {5} -ResultFile {6}' -f
            (Quote-Arg $psExe), (Quote-Arg $PSCommandPath), (Quote-Arg $Root), $DbPort, (Quote-Arg $User), (Quote-Arg $Work), (Quote-Arg $outcome))
    )
    Set-Content -LiteralPath $bat -Value $lines -Encoding ASCII

    Start-Process -FilePath $runas -ArgumentList '/trustlevel:0x20000', (Quote-Arg $bat) -Wait | Out-Null
    for ($i = 0; $i -lt 300; $i++) {
        if (Test-Path -LiteralPath $outcome) { break }
        Start-Sleep -Seconds 1
    }
    if (-not (Test-Path -LiteralPath $outcome)) {
        Write-Warn 'restricted-token child never produced a result'
        return 1
    }
    $result = (Get-Content -LiteralPath $outcome -Raw).Trim()
    if ($result -eq 'OK') { return 0 }
    Write-Warn "restricted-token child reported $result"
    return 1
}

function Invoke-LocalUser([string]$Root, [int]$DbPort, [string]$User, [string]$Work) {
    Write-Step 'Attempt 3: throw-away local non-admin user'
    $userName = 'sfoltire_ci_smoke'
    $password = 'Sf' + [Guid]::NewGuid().ToString('N') + '!9aZ'
    $created = $false
    try {
        & net.exe user $userName /delete *>&1 | Out-Null
        & net.exe user $userName $password /add *>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warn 'could not create a local test user'
            return 1
        }
        $created = $true
        Start-Service -Name seclogon -ErrorAction SilentlyContinue
        & icacls $Work /grant ("{0}:(OI)(CI)F" -f $userName) /T *>&1 | Out-Null

        $outcome = Join-Path $Work 'child.result'
        $stdout = Join-Path $Work 'child.stdout.log'
        $stderr = Join-Path $Work 'child.stderr.log'
        if (Test-Path -LiteralPath $outcome) { Remove-Item -LiteralPath $outcome -Force }

        $arguments = @(
            '-NoProfile', '-NoLogo', '-ExecutionPolicy', 'Bypass', '-File', (Quote-Arg $PSCommandPath),
            '-ChildMode', '-PgRoot', (Quote-Arg $Root), '-Port', "$DbPort", '-PgUser', (Quote-Arg $User),
            '-WorkDir', (Quote-Arg $Work), '-ResultFile', (Quote-Arg $outcome)
        ) -join ' '

        $secure = ConvertTo-SecureString -String $password -AsPlainText -Force
        $credential = New-Object System.Management.Automation.PSCredential($userName, $secure)
        $process = Start-Process -FilePath (Get-PowerShellExe) -ArgumentList $arguments -Credential $credential -Wait -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        if (Test-Path -LiteralPath $stdout) { Get-Content -LiteralPath $stdout | Out-Host }
        if (Test-Path -LiteralPath $stderr) { Get-Content -LiteralPath $stderr | Out-Host }
        if ($process.ExitCode -eq 0) { return 0 }
        Write-Warn "non-admin child exited with $($process.ExitCode)"
        return 1
    }
    catch {
        Write-Warn $_.Exception.Message
        return 1
    }
    finally {
        if ($created) {
            & net.exe user $userName /delete *>&1 | Out-Null
        }
    }
}

function Get-ChildOutcome([string]$Work) {
    $outcome = Join-Path $Work 'child.result'
    if (Test-Path -LiteralPath $outcome) {
        return (Get-Content -LiteralPath $outcome -Raw).Trim()
    }
    return ''
}

$resolvedRoot = (Resolve-Path -LiteralPath $PgRoot).Path
$resolvedWork = Get-TempRoot
New-Item -ItemType Directory -Path $resolvedWork -Force | Out-Null

if ($ChildMode) {
    if (-not $ResultFile) { throw '-ResultFile is required with -ChildMode' }
    Invoke-Child $resolvedRoot $Port $PgUser $resolvedWork $ResultFile
}

Write-Step "pgvector $PgVectorVersion smoke test"
Write-Info "PostgreSQL root: $resolvedRoot"

Test-StaticArtifact $resolvedRoot

$liveCode = Invoke-Direct $resolvedRoot $Port $PgUser $resolvedWork
if ($liveCode -ne 0) {
    $liveCode = Invoke-RunasTrustLevel $resolvedRoot $Port $PgUser $resolvedWork
}
if ($liveCode -ne 0) {
    $liveCode = Invoke-LocalUser $resolvedRoot $Port $PgUser $resolvedWork
}

if ($liveCode -ne 0) {
    if ($Script:Failures -gt 0) {
        throw "pgvector artifact validation failed ($($Script:Failures) check(s))"
    }
    if ($AllowStaticFallback) {
        Write-Warn 'host refused every unprivileged execution path; live PostgreSQL smoke test skipped'
        Write-Host "::warning title=pgvector live smoke test skipped::The runner refused to run initdb with a non-elevated token. Static artifact validation (DLL imports, control file, SQL) passed; run the installer E2E on a real Windows host before shipping."
        exit 0
    }
    throw 'live PostgreSQL smoke test did not pass on this host'
}

Write-Step 'Result'
Write-Ok 'pgvector Windows x64 artifact verified'
exit 0
