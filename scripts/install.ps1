#Requires -Version 5.1
<#
.SYNOPSIS
  sfoltire installer for Windows 10, Windows 11 and Windows 10 LTSC.

.DESCRIPTION
  One line (inspect first if you prefer):
    irm https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.ps1 | iex

  Local run:
    powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1

  The native binary path installs under %LOCALAPPDATA%\Programs\sfoltire and
  needs no Administrator rights. Only option [4] (WSL2/Docker on LTSC) elevates.

.PARAMETER NonInteractive
  Never prompt; print the detection header and exit.
#>
[CmdletBinding()]
param(
    [switch]$NonInteractive
)

$ErrorActionPreference = 'Stop'
# Invoke-WebRequest is dramatically faster on PowerShell 5.1 without the bar.
$ProgressPreference = 'SilentlyContinue'
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
} catch {
    Write-Verbose "TLS 1.2 is not available on this .NET build: $_"
}

$Repo = 'jonidimo/sfoltire'
$RawBase = "https://raw.githubusercontent.com/$Repo/main"
$ApiLatest = "https://api.github.com/repos/$Repo/releases/latest"
$InstallDir = Join-Path $env:LOCALAPPDATA 'Programs\sfoltire'
$DataDir = Join-Path $env:LOCALAPPDATA 'sfoltire'
$GatewayExe = Join-Path $InstallDir 'sfoltire.exe'
$TrayExe = Join-Path $InstallDir 'sfoltire-tray.exe'
$WebUi = 'http://127.0.0.1:8083'

# --- output ----------------------------------------------------------------
function Write-Step { param([string]$Text) Write-Host ""
    Write-Host "== $Text ==" -ForegroundColor Cyan }
function Write-Ok { param([string]$Text) Write-Host "  [ok] $Text" -ForegroundColor Green }
function Write-Warn { param([string]$Text) Write-Host "  [!!] $Text" -ForegroundColor Yellow }
function Write-Info { param([string]$Text) Write-Host "  --  $Text" -ForegroundColor DarkGray }
function Write-Fail { param([string]$Text) Write-Host "error: $Text" -ForegroundColor Red }

function Have {
    param([string]$Name)
    return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
}

function Test-Port {
    param([string]$ComputerName = '127.0.0.1', [int]$Port)
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $async = $client.BeginConnect($ComputerName, $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne(400)) {
            $client.Close()
            return $false
        }
        $client.EndConnect($async)
        $client.Close()
        return $true
    } catch {
        return $false
    }
}

# --- input -----------------------------------------------------------------
function Read-Choice {
    param([string]$Prompt, [string]$Default = '0')
    if ($NonInteractive -or [Console]::IsInputRedirected) {
        return $Default
    }
    try {
        $value = Read-Host $Prompt
        if ([string]::IsNullOrWhiteSpace($value)) { return $Default }
        return $value.Trim()
    } catch {
        return $Default
    }
}

function Confirm-Choice {
    param([string]$Prompt)
    $answer = Read-Choice -Prompt "$Prompt [y/N]" -Default 'n'
    return $answer -match '^(y|yes)$'
}

function Wait-Menu {
    if ($NonInteractive -or [Console]::IsInputRedirected) { return $false }
    $answer = Read-Choice -Prompt 'press Enter to continue (q to quit)' -Default ''
    return ($answer -match '^(q|quit)$')
}

# --- downloads / verification ----------------------------------------------
function Get-File {
    param([string]$Url, [string]$Out)
    Invoke-WebRequest -Uri $Url -OutFile $Out -UseBasicParsing
}

function Get-FileWithBackup {
    param([string]$Url, [string]$Out)
    if (Test-Path $Out) {
        if (-not (Test-Path "$Out.bak")) { Copy-Item -Path $Out -Destination "$Out.bak" -Force }
        Write-Warn "updating $Out (backup: $Out.bak)"
    }
    Get-File -Url $Url -Out $Out
}

function Set-EnvValue {
    param([string]$Path, [string]$Key, [string]$Value)
    if (-not (Test-Path $Path)) { return $false }
    if (-not (Test-Path "$Path.bak")) { Copy-Item -Path $Path -Destination "$Path.bak" -Force }
    $lines = @(Get-Content -Path $Path)
    $matched = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match "^$([regex]::Escape($Key))=") {
            $lines[$i] = "$Key=$Value"
            $matched = $true
        }
    }
    if (-not $matched) { $lines = @($lines) + "$Key=$Value" }
    [System.IO.File]::WriteAllLines($Path, [string[]]$lines)
    return $true
}

# Run a native command with stderr discarded without tripping
# $ErrorActionPreference = 'Stop' (Windows PowerShell 5.1 turns redirected native
# stderr into terminating NativeCommandError records). Returns the exit code.
function Invoke-NativeQuiet {
    param([scriptblock]$Command)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Command *> $null
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -Path $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Assert-Sha256 {
    param([string]$File, [string]$Sums)
    $name = Split-Path -Leaf $File
    $pattern = "\s+$([regex]::Escape($name))$"
    $line = Get-Content -Path $Sums | Where-Object { $_ -match $pattern } | Select-Object -First 1
    if (-not $line) { throw "no checksum for $name in SHA256SUMS.txt" }
    $expected = ($line -split '\s+')[0].ToLowerInvariant()
    $actual = Get-Sha256 -Path $File
    if ($expected -ne $actual) {
        throw "SHA-256 mismatch for $name (expected $expected, got $actual)"
    }
    Write-Ok "SHA-256 verified: $name"
}

function Get-LatestTag {
    $headers = @{ 'User-Agent' = 'sfoltire-installer' }
    $release = Invoke-RestMethod -Uri $ApiLatest -Headers $headers -UseBasicParsing
    return $release.tag_name
}

# --- detection -------------------------------------------------------------
function Get-WindowsBuild {
    try {
        $key = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
        return [int](Get-ItemProperty -Path $key).CurrentBuildNumber
    } catch {
        return [int][Environment]::OSVersion.Version.Build
    }
}

function Get-WindowsName {
    try {
        $key = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
        $item = Get-ItemProperty -Path $key
        $name = [string]$item.ProductName
        $version = [string]$item.DisplayVersion
        if ($version) { return "$name $version" }
        return $name
    } catch {
        return 'Windows'
    }
}

function Get-LlmPort {
    $found = @()
    foreach ($port in @(8080, 1234, 11434, 5000)) {
        if (Test-Port -Port $port) { $found += $port }
    }
    return $found
}

function Get-Harness {
    $found = @()
    $homeDir = $env:USERPROFILE
    if ((Test-Path (Join-Path $homeDir '.config\opencode\opencode.json')) -or
        (Test-Path (Join-Path $homeDir '.config\opencode\opencode.jsonc')) -or
        (Have 'opencode')) {
        $found += 'opencode'
    }
    if ((Test-Path (Join-Path $homeDir '.claude.json')) -or
        (Test-Path (Join-Path $homeDir '.claude')) -or
        (Have 'claude')) {
        $found += 'claude'
    }
    if ((Test-Path (Join-Path $homeDir '.pi\agent')) -or (Have 'pi')) { $found += 'pi' }
    if (Test-Path (Join-Path $homeDir '.hermes\config.yaml')) { $found += 'hermes' }
    if ((Test-Path (Join-Path $homeDir '.cursor\mcp.json')) -or
        (Test-Path (Join-Path $homeDir '.cursor'))) {
        $found += 'cursor'
    }
    if (Test-Path (Join-Path $homeDir '.gemini\antigravity')) { $found += 'antigravity' }
    return $found
}

$WindowsBuild = Get-WindowsBuild
$IsLtsc = $WindowsBuild -lt 19045

function Show-Header {
    Write-Host 'sfoltire installer'
    $tag = ''
    if ($IsLtsc) { $tag = ' (LTSC / older Windows 10)' }
    Write-Host "  windows: $(Get-WindowsName) build $WindowsBuild$tag"
    if (Have 'docker') {
        $previous = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $dockerVersion = (& docker --version 2>$null | Select-Object -First 1)
        } finally {
            $ErrorActionPreference = $previous
        }
        Write-Ok "docker: $dockerVersion"
    } else {
        Write-Info 'docker: not found'
    }
    if (Have 'wsl') { Write-Ok 'wsl: available' } else { Write-Info 'wsl: not found' }
    $pg = @()
    foreach ($port in @(5432, 5433)) {
        if (Test-Port -Port $port) { $pg += ":$port" }
    }
    if ($pg.Count -gt 0) { Write-Info ("postgres: listening on " + ($pg -join ' ')) }
    else { Write-Info 'postgres: not listening on :5432/:5433' }
    $llm = Get-LlmPort
    if ($llm.Count -gt 0) {
        $names = @()
        foreach ($port in $llm) {
            $label = switch ($port) {
                1234 { 'LM Studio' }
                8080 { 'llama.cpp' }
                11434 { 'Ollama' }
                5000 { 'TabbyAPI' }
                default { 'LLM' }
            }
            $names += "$label :$port"
        }
        Write-Info ("local LLM: " + ($names -join ', '))
    } else {
        Write-Info 'local LLM: none of :8080 :1234 :11434 :5000'
    }
    $harnesses = Get-Harness
    if ($harnesses.Count -gt 0) { Write-Info ("harnesses: " + ($harnesses -join ' ')) }
    else { Write-Info 'harnesses: none detected' }
}

# --- shared steps ----------------------------------------------------------
function Add-UserPath {
    param([string]$Dir)
    $current = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not $current) { $current = '' }
    $parts = @($current -split ';' | Where-Object { $_ -and $_.Trim() })
    if ($parts -contains $Dir) {
        Write-Info "$Dir is already on the user PATH"
        return
    }
    $updated = (@($parts) + $Dir) -join ';'
    [Environment]::SetEnvironmentVariable('Path', $updated, 'User')
    $env:Path = "$env:Path;$Dir"
    Write-Ok "added $Dir to the user PATH (new terminals pick it up)"
}

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Open-WebUi {
    Start-Process $WebUi
}

function Start-Tray {
    if (Test-Path $TrayExe) {
        Start-Process -FilePath $TrayExe
        Write-Ok 'sfoltire tray started (status icon in the notification area)'
    } else {
        Write-Info 'sfoltire-tray.exe is not installed yet; run option [1] first'
    }
}

function Install-Shortcuts {
    if (-not (Test-Path $TrayExe)) {
        Write-Warn 'sfoltire-tray.exe not found; skipping Start Menu shortcuts'
        return
    }
    Write-Info 'installing Start Menu shortcuts (a confirmation box may appear)'
    & $TrayExe --install-shortcuts
    if ($LASTEXITCODE -ne 0) {
        Write-Warn "tray shortcut install exited with $LASTEXITCODE"
    } else {
        Write-Ok 'Start Menu shortcuts installed'
    }
}

function Invoke-Init {
    if (-not (Test-Path $GatewayExe)) {
        Write-Warn 'sfoltire.exe is not installed; run option [1] first'
        return
    }
    if ($NonInteractive -or [Console]::IsInputRedirected) {
        Write-Info "no terminal: run `"$GatewayExe init`" later"
        return
    }
    Push-Location $InstallDir
    try {
        & $GatewayExe init
    } finally {
        Pop-Location
    }
}

function Invoke-Integrate {
    if (-not (Test-Path $GatewayExe)) {
        $cmd = Get-Command 'sfoltire.exe' -ErrorAction SilentlyContinue
        if ($cmd) {
            $exe = $cmd.Source
            & $exe integrate
            return
        }
        Write-Warn 'sfoltire is not installed; run option [1] first'
        return
    }
    & $GatewayExe integrate
}

# --- [1] native binary + tray ----------------------------------------------
function Install-Binary {
    Write-Step 'Native binary + system tray'
    $tag = Get-LatestTag
    if (-not $tag) { throw 'GitHub returned no release tag' }
    Write-Ok "latest release: $tag"
    $asset = 'sfoltire-windows-x86_64.zip'
    $tmp = Join-Path $env:TEMP ("sfoltire-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp -Force | Out-Null
    try {
        $base = "https://github.com/$Repo/releases/download/$tag"
        Get-File -Url "$base/$asset" -Out (Join-Path $tmp $asset)
        Get-File -Url "$base/SHA256SUMS.txt" -Out (Join-Path $tmp 'SHA256SUMS.txt')
        Assert-Sha256 -File (Join-Path $tmp $asset) -Sums (Join-Path $tmp 'SHA256SUMS.txt')
        Expand-Archive -Path (Join-Path $tmp $asset) -DestinationPath $tmp -Force
        New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
        foreach ($name in @('sfoltire.exe', 'sfoltire-tray.exe', '.env.example', 'README.md')) {
            $source = Join-Path $tmp $name
            if (Test-Path $source) {
                Copy-Item -Path $source -Destination (Join-Path $InstallDir $name) -Force
            }
        }
    } finally {
        Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
    if (-not (Test-Path $GatewayExe)) {
        Write-Fail "$GatewayExe was not extracted from $asset"
        return
    }
    Write-Ok "installed $InstallDir"
    Add-UserPath -Dir $InstallDir
    Install-Shortcuts
    Invoke-Init
    if (Confirm-Choice 'connect detected coding harnesses (MCP + Agent Skill) now?') {
        Invoke-Integrate
    }
    if (Confirm-Choice 'start the tray and open the Web UI?') {
        Start-Tray
        Open-WebUi
    }
}

# --- [2] Docker Compose stack ----------------------------------------------
function Install-DockerStack {
    Write-Step 'Docker Compose stack'
    if (-not (Have 'docker')) {
        Write-Warn 'docker is not installed'
        if ($IsLtsc) {
            Write-Info 'on LTSC use option [4] first (WSL2 + Ubuntu + Docker Engine)'
        } else {
            Write-Info 'install Docker Desktop: https://www.docker.com/products/docker-desktop/'
        }
        return
    }
    $composeCode = Invoke-NativeQuiet { & docker compose version }
    if ($composeCode -ne 0) {
        Write-Warn 'the Docker Compose plugin is missing (docker compose version failed)'
        if ($IsLtsc) { Write-Info 'on LTSC use option [4] and install docker-compose inside WSL2' }
        return
    }
    New-Item -ItemType Directory -Path $DataDir -Force | Out-Null
    Get-FileWithBackup -Url "$RawBase/docker-compose.yml" -Out (Join-Path $DataDir 'docker-compose.yml')
    New-Item -ItemType Directory -Path (Join-Path $DataDir 'docker') -Force | Out-Null
    Get-FileWithBackup -Url "$RawBase/docker/init.sql" -Out (Join-Path $DataDir 'docker\init.sql')
    Write-Ok "saved $(Join-Path $DataDir 'docker-compose.yml') (+ docker\init.sql)"
    $envFile = Join-Path $DataDir '.env'
    if (Test-Path $envFile) {
        Write-Warn "$envFile already exists; keeping it"
    } else {
        Get-File -Url "$RawBase/.env.example" -Out $envFile
        Write-Ok "saved $envFile"
    }
    $llm = Get-LlmPort
    $suggestion = 'http://host.docker.internal:8080/v1'
    if ($llm.Count -gt 0) {
        $suggestion = "http://host.docker.internal:$($llm[0])/v1"
    }
    Write-Info 'use host.docker.internal for a local LLM, or http://<LAN-IP>:<port>/v1 for a LAN host'
    $upstream = Read-Choice -Prompt "SFOLTIRE_UPSTREAM [$suggestion]" -Default $suggestion
    if (Set-EnvValue -Path $envFile -Key 'SFOLTIRE_UPSTREAM' -Value $upstream) {
        Write-Ok "SFOLTIRE_UPSTREAM=$upstream (backup: .env.bak)"
    } else {
        Write-Warn "could not update $envFile"
    }
    Write-Info 'pulling images; the first boot downloads ~2.3 GB of bge-m3 weights'
    Push-Location $DataDir
    try {
        & docker compose up -d
        if ($LASTEXITCODE -ne 0) {
            Write-Warn 'docker compose up failed; check Docker Desktop / Engine'
            return
        }
    } finally {
        Pop-Location
    }
    Write-Ok "stack is up: $WebUi"
    if (Confirm-Choice 'start the tray in External Monitor mode?') {
        Start-Tray
    }
    Open-WebUi
}

# --- [4] LTSC: WSL2 + Ubuntu + Docker Engine -------------------------------
function Enable-Wsl2Stack {
    Write-Step 'Windows 10 LTSC helper: WSL2 + Ubuntu + Docker Engine'
    if (-not (Test-IsAdmin)) {
        Write-Warn 'this option needs Administrator'
        Write-Info 'right-click PowerShell, choose "Run as administrator", then run the installer again'
        return
    }

    Write-Info 'enabling Microsoft-Windows-Subsystem-Linux and VirtualMachinePlatform'
    & dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 3010) {
        Write-Warn "dism failed with exit code $LASTEXITCODE"
        return
    }
    & dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 3010) {
        Write-Warn "dism failed with exit code $LASTEXITCODE"
        return
    }
    if (Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending') {
        Write-Warn 'a reboot is required to finish enabling WSL2'
        Write-Info 'reboot, then run the installer again and pick option [4]'
        return
    }

    $msi = Join-Path $env:TEMP 'wsl_update_x64.msi'
    Write-Info 'downloading the WSL2 kernel update'
    Get-File -Url 'https://wslstorestorage.blob.core.windows.net/wslblob/wsl_update_x64.msi' -Out $msi
    $msiProcess = Start-Process msiexec.exe -ArgumentList "/i `"$msi`" /quiet /norestart" -Wait -PassThru
    if ($msiProcess.ExitCode -ne 0 -and $msiProcess.ExitCode -ne 3010) {
        Write-Warn "the WSL2 kernel MSI failed with exit code $($msiProcess.ExitCode)"
        return
    }
    Write-Ok 'WSL2 kernel installed'

    & wsl.exe --set-default-version 2
    if ($LASTEXITCODE -ne 0) {
        Write-Warn 'could not set the WSL default version to 2'
        return
    }
    $rootfs = Join-Path $env:TEMP 'ubuntu-noble-wsl-amd64.rootfs.tar.gz'
    if (-not (Test-Path $rootfs)) {
        Write-Info 'downloading the Ubuntu 24.04 (noble) WSL rootfs (~300 MB)'
        Get-File -Url 'https://cloud-images.ubuntu.com/wsl/noble/current/ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz' -Out $rootfs
    }
    $distroDir = Join-Path $env:LOCALAPPDATA 'WSL\Ubuntu-24.04'
    New-Item -ItemType Directory -Path $distroDir -Force | Out-Null
    & wsl.exe --import Ubuntu-24.04 $distroDir $rootfs --version 2
    if ($LASTEXITCODE -ne 0) {
        Write-Warn 'wsl --import failed; you can retry manually with the same command'
        return
    }
    Write-Ok 'Ubuntu 24.04 imported into WSL2'

    Write-Info 'installing Docker Engine inside Ubuntu (docker.io + iptables-legacy)'
    & wsl.exe -d Ubuntu-24.04 -u root -- bash -c "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io iptables"
    if ($LASTEXITCODE -ne 0) {
        Write-Warn 'installing docker.io inside Ubuntu failed; open it with: wsl -d Ubuntu-24.04'
        return
    }
    & wsl.exe -d Ubuntu-24.04 -u root -- update-alternatives --set iptables /usr/sbin/iptables-legacy
    if ($LASTEXITCODE -ne 0) { Write-Warn 'iptables-legacy is not available; Docker networking may need it' }
    & wsl.exe -d Ubuntu-24.04 -u root -- update-alternatives --set ip6tables /usr/sbin/ip6tables-legacy
    & wsl.exe -d Ubuntu-24.04 -u root -- service docker start
    if ($LASTEXITCODE -ne 0) { Write-Warn 'could not start the Docker service inside Ubuntu' }
    Write-Ok 'Docker Engine ready inside Ubuntu-24.04'
    Write-Info 'open it with: wsl -d Ubuntu-24.04'
    Write-Info 'then run the Docker stack option from inside the distro'
}

# --- menu ------------------------------------------------------------------
function Show-Menu {
    while ($true) {
        Write-Host ''
        Write-Host '  1) Install & configure the native binary + system tray (recommended, no admin)'
        Write-Host '  2) Full Docker stack (PostgreSQL 17 + pgvector + bge-m3 embedder + sfoltire)'
        Write-Host '  3) Connect / integrate coding harnesses only (MCP + Agent Skill)'
        Write-Host '  4) Windows 10 LTSC helper: enable WSL2 + Ubuntu + Docker Engine (needs admin)'
        Write-Host '  0) Exit'
        $choice = Read-Choice -Prompt 'choose [0-4]' -Default '0'
        switch ($choice) {
            '1' { try { Install-Binary } catch { Write-Fail $_.Exception.Message } }
            '2' { try { Install-DockerStack } catch { Write-Fail $_.Exception.Message } }
            '3' { try { Invoke-Integrate } catch { Write-Fail $_.Exception.Message } }
            '4' { try { Enable-Wsl2Stack } catch { Write-Fail $_.Exception.Message } }
            '0' { return }
            default { Write-Warn 'choose 0-4' }
        }
        if (Wait-Menu) { return }
        if ($NonInteractive -or [Console]::IsInputRedirected) { return }
    }
}

Show-Header
if ($NonInteractive -or [Console]::IsInputRedirected) {
    Write-Info 'non-interactive input: nothing to ask. Re-run in a console for the menu.'
    return
}
Show-Menu
