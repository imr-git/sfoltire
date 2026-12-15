#Requires -Version 5.1
<#
.SYNOPSIS
  sfoltire installer for Windows 10, Windows 11 and Windows 10/11 LTSC.

.DESCRIPTION
  One line (inspect first if you prefer):
    irm https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.ps1 | iex

  Local run:
    powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1

  The native binary path installs under %LOCALAPPDATA%\Programs\sfoltire and
  needs no Administrator rights. Docker Desktop / WSL2 Engine and the LTSC
  helper say when they need elevation; the installer never elevates silently.

  Every menu and prompt accepts `b` (back) and the main menu accepts `q` (quit).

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
$DockerDesktopUrl = 'https://www.docker.com/products/docker-desktop/'
$LlamaCppUrl = 'https://github.com/ggml-org/llama.cpp/releases'
$ComposeUrl = 'https://docs.docker.com/compose/install/'

# --- output ----------------------------------------------------------------
function Write-Step {
    param([string]$Text)
    Write-Host ""
    Write-Host "== $Text ==" -ForegroundColor Cyan
}
function Write-Ok {
    param([string]$Text)
    Write-Host "  [ok] $Text" -ForegroundColor Green
}
function Write-Warn {
    param([string]$Text)
    Write-Host "  [!!] $Text" -ForegroundColor Yellow
}
function Write-Info {
    param([string]$Text)
    Write-Host "  --  $Text" -ForegroundColor DarkGray
}
function Write-Fail {
    param([string]$Text)
    Write-Host "error: $Text" -ForegroundColor Red
}

function Test-InteractiveHost {
    if ($NonInteractive) { return $false }
    return -not [Console]::IsInputRedirected
}

function Test-Command {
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
    param([string]$Prompt, [string]$Default = '')
    if (-not (Test-InteractiveHost)) {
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

function Read-Confirm {
    param([string]$Prompt, [string]$Default = 'n')
    return Read-Choice -Prompt "$Prompt [y/N, b=back]" -Default $Default
}

function Wait-Menu {
    if (-not (Test-InteractiveHost)) { return 'quit' }
    $answer = Read-Choice -Prompt 'press Enter to continue (b = back to the menu, q = quit)' -Default ''
    if ($answer -match '^(q|quit)$') { return 'quit' }
    return 'continue'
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

function Test-Sha256 {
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

function Test-Sha256Value {
    param([string]$File, [string]$ChecksumFile)
    $line = Get-Content -Path $ChecksumFile | Where-Object { $_.Trim() } | Select-Object -First 1
    if (-not $line) { throw "empty checksum file for $(Split-Path -Leaf $File)" }
    $expected = ($line -split '\s+')[0].ToLowerInvariant()
    $actual = Get-Sha256 -Path $File
    if ($expected -ne $actual) {
        throw "SHA-256 mismatch for $(Split-Path -Leaf $File) (expected $expected, got $actual)"
    }
    Write-Ok "SHA-256 verified: $(Split-Path -Leaf $File)"
}

function Get-LatestTag {
    $headers = @{ 'User-Agent' = 'sfoltire-installer' }
    $release = Invoke-RestMethod -Uri $ApiLatest -Headers $headers -UseBasicParsing
    return $release.tag_name
}

# --- detection -------------------------------------------------------------
# Pure classification so the build/edition mapping can be tested without a
# Windows registry. Two independent axes:
#   IsLtsc          - it IS an LTSC edition, by EditionId/ProductName only
#                     (EnterpriseS / "LTSC"): true for Windows 10 LTSC
#                     2016/2019/2021 and Windows 11 LTSC 2024, false for a
#                     consumer 21H2 (build 19044) or any Pro/Home SKU.
#   NeedsWsl2Helper - Docker Desktop cannot install here: it requires
#                     Windows 10 22H2 (build 19045+) or Windows 11 23H2
#                     (build 22631+). Windows 11 LTSC 2024 (26100) runs
#                     Docker Desktop fine, so it needs no helper.
# Display name: build >= 22000 is Windows 11 (the registry ProductName of
# Windows 11 installs often still says Windows 10).
function Resolve-WindowsInfo {
    param(
        [int]$Build,
        [string]$ProductName,
        [string]$DisplayVersion,
        [string]$EditionId
    )
    if (-not $ProductName) { $ProductName = 'Windows' }
    if ($Build -ge 22000) {
        $ProductName = $ProductName -replace 'Windows 10', 'Windows 11'
    }
    $edition = ($ProductName + ' ' + $EditionId).ToUpperInvariant()
    $isLtsc = $edition.Contains('LTSC') -or $edition.Contains('ENTERPRISES')
    $needsWsl2Helper = ($Build -lt 19045) -or
        (($Build -ge 22000) -and ($Build -lt 22631))
    return [pscustomobject]@{
        Build = $Build
        ProductName = $ProductName
        DisplayVersion = $DisplayVersion
        EditionId = $EditionId
        IsLtsc = [bool]$isLtsc
        NeedsWsl2Helper = [bool]$needsWsl2Helper
    }
}

function Get-WindowsInfo {
    $build = 0
    $product = 'Windows'
    $display = ''
    $edition = ''
    try {
        $key = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
        $item = Get-ItemProperty -Path $key
        if ($item.CurrentBuildNumber) { $build = [int]$item.CurrentBuildNumber }
        if ($item.ProductName) { $product = [string]$item.ProductName }
        if ($item.DisplayVersion) { $display = [string]$item.DisplayVersion }
        if ($item.EditionID) { $edition = [string]$item.EditionID }
    } catch {
        $build = 0
    }
    if ($build -eq 0) {
        $build = [int][Environment]::OSVersion.Version.Build
    }
    return Resolve-WindowsInfo -Build $build -ProductName $product -DisplayVersion $display -EditionId $edition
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
        (Test-Command 'opencode')) {
        $found += 'opencode'
    }
    if ((Test-Path (Join-Path $homeDir '.claude.json')) -or
        (Test-Path (Join-Path $homeDir '.claude')) -or
        (Test-Command 'claude')) {
        $found += 'claude'
    }
    if ((Test-Path (Join-Path $homeDir '.pi\agent')) -or (Test-Command 'pi')) { $found += 'pi' }
    if (Test-Path (Join-Path $homeDir '.hermes\config.yaml')) { $found += 'hermes' }
    if ((Test-Path (Join-Path $homeDir '.cursor\mcp.json')) -or
        (Test-Path (Join-Path $homeDir '.cursor'))) {
        $found += 'cursor'
    }
    if (Test-Path (Join-Path $homeDir '.gemini\antigravity')) { $found += 'antigravity' }
    return $found
}

$Windows = Get-WindowsInfo
$IsLtsc = $Windows.IsLtsc
$NeedsWsl2Helper = $Windows.NeedsWsl2Helper

function Show-Header {
    Write-Host 'sfoltire installer'
    $name = $Windows.ProductName
    if ($Windows.DisplayVersion -and -not $name.Contains($Windows.DisplayVersion)) {
        $name = "$name $($Windows.DisplayVersion)"
    }
    $tag = ''
    if ($IsLtsc) { $tag = ' [Windows 10/11 LTSC]' }
    Write-Host "  windows: $name build $($Windows.Build)$tag"
    if (Test-Command 'docker') {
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
    if (Test-Command 'wsl') { Write-Ok 'wsl: available' } else { Write-Info 'wsl: not found' }
    $pg = @()
    foreach ($port in @(5432, 5433)) {
        if (Test-Port -Port $port) { $pg += ":$port" }
    }
    if ($pg.Count -gt 0) { Write-Info ("postgres: listening on " + ($pg -join ' ')) }
    else { Write-Info 'postgres: not listening on :5432/:5433' }
    if (Test-Port -Port 8082) { Write-Ok 'embedder: listening on :8082' }
    else { Write-Info 'embedder: not listening on :8082' }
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
    if (-not (Test-Path $TrayExe)) {
        Write-Info 'sfoltire-tray.exe is not installed yet; run the native binary option first'
        return $false
    }
    try {
        $process = Start-Process -FilePath $TrayExe -PassThru
        # The tray is a long-running GUI process: it must not exit right away.
        Start-Sleep -Milliseconds 700
        if ($process.HasExited) {
            Write-Warn "sfoltire tray exited right away (exit code $($process.ExitCode))"
            return $false
        }
        Write-Ok 'sfoltire tray started (status icon in the notification area)'
        return $true
    } catch {
        Write-Warn "could not start the tray: $($_.Exception.Message)"
        return $false
    }
}

# sfoltire-tray.exe is a GUI-subsystem binary: `&` returns immediately and
# leaves $LASTEXITCODE null. Start-Process -Wait -PassThru gives the real code.
function Install-Shortcuts {
    if (-not (Test-Path $TrayExe)) {
        Write-Warn 'sfoltire-tray.exe not found; skipping Start Menu shortcuts'
        return
    }
    Write-Info 'installing Start Menu shortcuts (a confirmation box may appear)'
    try {
        $process = Start-Process -FilePath $TrayExe -ArgumentList '--install-shortcuts' -Wait -PassThru
    } catch {
        Write-Warn "could not run the tray shortcut helper: $($_.Exception.Message)"
        return
    }
    if ($null -eq $process.ExitCode) {
        Write-Warn 'tray shortcut install did not report an exit code'
    } elseif ($process.ExitCode -ne 0) {
        Write-Warn "tray shortcut install exited with $($process.ExitCode)"
    } else {
        Write-Ok 'Start Menu shortcuts installed'
    }
}

function Invoke-Init {
    if (-not (Test-Path $GatewayExe)) {
        Write-Warn 'sfoltire.exe is not installed; run the native binary option first'
        return $false
    }
    if (-not (Test-InteractiveHost)) {
        Write-Info "no terminal: run `"$GatewayExe init`" later"
        return $false
    }
    # `sfoltire init` exits 0 also when the user cancels with q, so detect a
    # completed wizard by whether .env was (re)written during the run.
    # (.NET IO, not Get-Item: Get-Item skips dotfiles on Unix hosts.)
    $envPath = Join-Path $InstallDir '.env'
    $before = $null
    if ([System.IO.File]::Exists($envPath)) {
        $before = [System.IO.File]::GetLastWriteTimeUtc($envPath)
    }
    Push-Location $InstallDir
    try {
        & $GatewayExe init
    } finally {
        Pop-Location
    }
    if ([System.IO.File]::Exists($envPath)) {
        $after = [System.IO.File]::GetLastWriteTimeUtc($envPath)
        return ($null -eq $before -or $after -ne $before)
    }
    return $false
}

function Invoke-Integrate {
    if (-not (Test-Path $GatewayExe)) {
        $cmd = Get-Command 'sfoltire.exe' -ErrorAction SilentlyContinue
        if ($cmd) {
            $exe = $cmd.Source
            & $exe integrate
            return
        }
        Write-Warn 'sfoltire is not installed; run the native binary option first'
        return
    }
    & $GatewayExe integrate
}

# `sfoltire doctor` returns 2 only when DATABASE_URL is unreachable or auth
# fails; 1 means warnings (embedder/upstream) and 0 means ready.
function Test-DatabaseReady {
    if (-not (Test-Path $GatewayExe)) { return $true }
    Push-Location $InstallDir
    try {
        $code = Invoke-NativeQuiet { & $GatewayExe doctor }
    } finally {
        Pop-Location
    }
    return ($code -ne 2)
}

# --- winget / dependencies -------------------------------------------------
function Update-SessionPath {
    try {
        $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
        $user = [Environment]::GetEnvironmentVariable('Path', 'User')
        $parts = @()
        if ($machine) { $parts += $machine }
        if ($user) { $parts += $user }
        if ($parts.Count -gt 0) { $env:Path = ($parts -join ';') }
    } catch {
        Write-Verbose "could not refresh PATH: $_"
    }
}

function Install-WingetPackage {
    param([string]$Id, [string]$Name, [string]$Url)
    if (-not (Test-Command 'winget')) {
        Write-Warn 'winget is not available on this system'
        Write-Info "official download: $Url"
        return $false
    }
    Write-Info "running: winget install -e --id $Id --silent"
    $wingetArgs = @(
        'install', '-e', '--id', $Id,
        '--silent',
        '--accept-source-agreements',
        '--accept-package-agreements'
    )
    try {
        $process = Start-Process -FilePath 'winget' -ArgumentList $wingetArgs -Wait -PassThru -NoNewWindow
    } catch {
        Write-Warn "could not start winget: $($_.Exception.Message)"
        Write-Info "official download: $Url"
        return $false
    }
    if ($process.ExitCode -eq 0) {
        Update-SessionPath
        Write-Ok "$Name installed"
        return $true
    }
    Write-Warn "winget exited with code $($process.ExitCode)"
    Write-Info "official download: $Url"
    return $false
}

function Install-DockerDesktop {
    Write-Info 'Docker Desktop needs Windows 10 22H2+ or Windows 11; LTSC uses the WSL2 engine instead.'
    $installed = Install-WingetPackage -Id 'Docker.DockerDesktop' -Name 'Docker Desktop' -Url $DockerDesktopUrl
    if ($installed) {
        Write-Info 'start Docker Desktop once from the Start menu; the engine and Compose are bundled'
        Write-Info "official page: $DockerDesktopUrl"
    }
    return $installed
}

function Install-UbuntuRootfs {
    $rootfs = Join-Path $env:TEMP 'ubuntu-noble-wsl-amd64.rootfs.tar.gz'
    if (-not (Test-Path $rootfs)) {
        Write-Info 'downloading the Ubuntu 24.04 (noble) WSL rootfs (~300 MB)'
        Get-File -Url 'https://cloud-images.ubuntu.com/wsl/noble/current/ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz' -Out $rootfs
    }
    $distroDir = Join-Path $env:LOCALAPPDATA 'WSL\Ubuntu-24.04'
    New-Item -ItemType Directory -Path $distroDir -Force | Out-Null
    $code = Invoke-NativeQuiet { & wsl.exe --import Ubuntu-24.04 $distroDir $rootfs --version 2 }
    if ($code -ne 0) {
        Write-Warn "wsl --import exited with code $code"
        return $false
    }
    Write-Ok 'Ubuntu 24.04 imported into WSL2'
    return $true
}

function Install-DockerEngineInWsl {
    Write-Info 'installing Docker Engine inside Ubuntu-24.04'
    $code = Invoke-NativeQuiet {
        & wsl.exe -d Ubuntu-24.04 -u root -- bash -c "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io iptables"
    }
    if ($code -ne 0) {
        Write-Warn "installing docker.io inside Ubuntu failed (exit $code)"
        Write-Info 'open it with: wsl -d Ubuntu-24.04'
        return $false
    }
    $null = Invoke-NativeQuiet { & wsl.exe -d Ubuntu-24.04 -u root -- update-alternatives --set iptables /usr/sbin/iptables-legacy }
    $null = Invoke-NativeQuiet { & wsl.exe -d Ubuntu-24.04 -u root -- update-alternatives --set ip6tables /usr/sbin/ip6tables-legacy }
    $service = Invoke-NativeQuiet { & wsl.exe -d Ubuntu-24.04 -u root -- service docker start }
    if ($service -ne 0) {
        Write-Warn 'could not start the Docker service inside Ubuntu'
        Write-Info 'start it later with: wsl -d Ubuntu-24.04 (service docker start)'
        return $false
    }
    Write-Ok 'Docker Engine ready inside Ubuntu-24.04'
    Write-Info 'run the stack from inside the distro: wsl -d Ubuntu-24.04'
    return $true
}

function Install-Wsl2DockerEngine {
    Write-Step 'Docker Engine in WSL2'
    if (-not (Test-Command 'wsl')) {
        Write-Warn 'wsl.exe was not found'
        Write-Info 'install WSL2: https://learn.microsoft.com/windows/wsl/install'
        return $false
    }
    if (-not (Test-IsAdmin)) {
        Write-Warn 'enabling WSL2 needs Administrator'
        Write-Info 'right-click PowerShell, choose "Run as administrator", then choose this option again'
        return $false
    }
    $distroReady = (Invoke-NativeQuiet { & wsl.exe -d Ubuntu-24.04 -- true }) -eq 0
    if (-not $distroReady) {
        Write-Info 'installing Ubuntu-24.04 through wsl --install'
        $install = Invoke-NativeQuiet { & wsl.exe --install -d Ubuntu-24.04 --no-launch }
        if ($install -ne 0) {
            Write-Warn "wsl --install exited with code $install; trying the Ubuntu rootfs import"
            if (-not (Install-UbuntuRootfs)) { return $false }
        } else {
            Write-Ok 'Ubuntu-24.04 installed in WSL2'
        }
        $distroReady = (Invoke-NativeQuiet { & wsl.exe -d Ubuntu-24.04 -- true }) -eq 0
        if (-not $distroReady) {
            Write-Warn 'the distro is not ready yet; a reboot may be required'
            return $false
        }
    } else {
        Write-Ok 'Ubuntu-24.04 is already available in WSL2'
    }
    return (Install-DockerEngineInWsl)
}

function Install-DockerComposePlugin {
    Write-Step 'Docker Compose plugin'
    $dir = Join-Path $env:USERPROFILE '.docker\cli-plugins'
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $exe = Join-Path $dir 'docker-compose.exe'
    $tmp = Join-Path $env:TEMP ("docker-compose-" + [guid]::NewGuid().ToString('N') + '.exe')
    $sha = "$tmp.sha256"
    try {
        Get-File -Url 'https://github.com/docker/compose/releases/latest/download/docker-compose-windows-x86_64.exe' -Out $tmp
        Get-File -Url 'https://github.com/docker/compose/releases/latest/download/docker-compose-windows-x86_64.exe.sha256' -Out $sha
        Test-Sha256Value -File $tmp -ChecksumFile $sha
        Copy-Item -Path $tmp -Destination $exe -Force
        Write-Ok "installed $exe"
        return $true
    } catch {
        Write-Warn "could not install the Compose plugin: $($_.Exception.Message)"
        Write-Info "official download: $ComposeUrl"
        return $false
    } finally {
        Remove-Item -Path $tmp, $sha -Force -ErrorAction SilentlyContinue
    }
}

# --- native binary + tray ----------------------------------------------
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
        Test-Sha256 -File (Join-Path $tmp $asset) -Sums (Join-Path $tmp 'SHA256SUMS.txt')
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
    if (-not (Invoke-Init)) {
        Write-Warn 'init was canceled or did not finish; returning to the menu'
        return
    }

    $step = 0
    while ($true) {
        if ($step -eq 0) {
            $answer = Read-Confirm 'connect detected coding harnesses (MCP + Agent Skill) now?'
            if ($answer -match '^(b|back)$') { return }
            if ($answer -match '^(y|yes)$') { Invoke-Integrate }
            $step = 1
            continue
        }

        if ($step -eq 1) {
            if (-not (Test-Port -Port 8082)) {
                $answer = Read-Confirm 'no embedder is listening on :8082: set one up now?'
                if ($answer -match '^(b|back)$') { $step = 0; continue }
                if ($answer -match '^(y|yes)$') { Install-Embedder }
            }
            $step = 2
            continue
        }

        $dbReady = Test-DatabaseReady
        if (-not $dbReady) {
            Write-Warn 'PostgreSQL is not reachable with the current DATABASE_URL'
            Write-Info "the tray will stay red until the database is up (check $InstallDir\.env)"
            Write-Host '  1) launch the Docker stack now (brings PostgreSQL 17 + pgvector; installs Docker Desktop first if needed)'
            Write-Host '  2) start the tray anyway (it will stay red until the DB is up)'
            Write-Host '  b) back'
            $choice = Read-Choice -Prompt 'choose [1-2, b]' -Default 'b'
            if ($choice -match '^(b|back)$') { $step = 1; continue }
            if ($choice -eq '1') {
                Install-DockerStack
                return
            }
            if ($choice -eq '2') {
                Start-Tray | Out-Null
                Open-WebUi
                return
            }
            Write-Warn 'choose 1, 2 or b'
            continue
        }

        $answer = Read-Confirm 'start the tray and open the Web UI?'
        if ($answer -match '^(b|back)$') { $step = 1; continue }
        if ($answer -match '^(y|yes)$') {
            Start-Tray | Out-Null
            Open-WebUi
        }
        return
    }
}

# --- Docker Compose stack ----------------------------------------------
function Install-DockerStack {
    Write-Step 'Docker Compose stack'
    while (-not (Test-Command 'docker')) {
        Write-Warn 'docker is not installed'
        if ($NeedsWsl2Helper) {
            Write-Host '  1) install Docker Engine in WSL2 (no Docker Desktop)'
            Write-Host '  b) back'
            $choice = Read-Choice -Prompt 'choose [1, b]' -Default 'b'
            if ($choice -match '^(b|back)$') { return }
            if ($choice -eq '1') {
                Install-Wsl2DockerEngine | Out-Null
            } else {
                Write-Warn 'choose 1 or b'
            }
        } else {
            Write-Host '  1) install Docker Desktop now (recommended)'
            Write-Host "     official page: $DockerDesktopUrl"
            Write-Host '  2) install Docker Engine in WSL2 (no Docker Desktop)'
            Write-Host '  b) back'
            $choice = Read-Choice -Prompt 'choose [1-2, b]' -Default 'b'
            if ($choice -match '^(b|back)$') { return }
            switch ($choice) {
                '1' { Install-DockerDesktop | Out-Null }
                '2' { Install-Wsl2DockerEngine | Out-Null }
                default { Write-Warn 'choose 1, 2 or b' }
            }
        }
        if (-not (Test-Command 'docker')) {
            Write-Info 'docker is still not on PATH; start Docker Desktop (or open a new terminal) and re-run the Docker stack option'
            return
        }
    }

    $composeCode = Invoke-NativeQuiet { & docker compose version }
    if ($composeCode -ne 0) {
        Write-Warn 'the Docker Compose plugin is missing (docker compose version failed)'
        $answer = Read-Confirm 'install the Compose plugin into the user profile now?'
        if ($answer -match '^(b|back)$') { return }
        if ($answer -match '^(y|yes)$') {
            Install-DockerComposePlugin | Out-Null
        }
        if ((Invoke-NativeQuiet { & docker compose version }) -ne 0) {
            Write-Warn 'docker compose is still unavailable'
            return
        }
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

    $step = 0
    while ($true) {
        if ($step -eq 0) {
            $upstream = Read-Choice -Prompt "SFOLTIRE_UPSTREAM [$suggestion]" -Default $suggestion
            if ($upstream -match '^(b|back)$') { return }
            if (Set-EnvValue -Path $envFile -Key 'SFOLTIRE_UPSTREAM' -Value $upstream) {
                Write-Ok "SFOLTIRE_UPSTREAM=$upstream (backup: .env.bak)"
            } else {
                Write-Warn "could not update $envFile"
            }
            $step = 1
            continue
        }
        $answer = Read-Confirm 'start the tray in External Monitor mode?'
        if ($answer -match '^(b|back)$') { $step = 0; continue }
        if ($answer -match '^(y|yes)$') { Start-Tray | Out-Null }
        break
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
    Open-WebUi
}

# --- [6] WSL2 helper: WSL2 + Ubuntu + Docker Engine -------------------------
function Enable-Wsl2Stack {
    $helperName = if ($IsLtsc) { 'Windows 10/11 LTSC helper' } else { 'WSL2 + Docker Engine helper' }
    Write-Step "$helperName`: WSL2 + Ubuntu + Docker Engine"
    if (-not $NeedsWsl2Helper) {
        Write-Warn 'this helper is only offered on builds that cannot run Docker Desktop (before Windows 10 22H2 / Windows 11 23H2)'
        return
    }
    if (-not (Test-IsAdmin)) {
        Write-Warn 'this option needs Administrator'
        Write-Info 'right-click PowerShell, choose "Run as administrator", then run the installer again'
        return
    }

    if ($Windows.Build -lt 22000) {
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
            Write-Info 'reboot, then run the installer again and pick the WSL2 helper'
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

        $wslVersion = Invoke-NativeQuiet { & wsl.exe --set-default-version 2 }
        if ($wslVersion -ne 0) {
            Write-Warn 'could not set the WSL default version to 2'
            return
        }
    } else {
        # Windows 11 LTSC already ships the newer wsl.exe; do not touch DISM.
        $install = Invoke-NativeQuiet { & wsl.exe --install --no-distribution }
        if ($install -ne 0) {
            Write-Warn "wsl --install --no-distribution exited with code $install"
            Write-Info 'enable the "Windows Subsystem for Linux" optional feature and retry'
            return
        }
        $null = Invoke-NativeQuiet { & wsl.exe --set-default-version 2 }
    }

    if (-not (Install-UbuntuRootfs)) { return }
    Install-DockerEngineInWsl | Out-Null
}

# --- [4] local embedder ----------------------------------------------------
function Get-LlamaServer {
    foreach ($name in @('llama-server', 'llama-server.exe')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    $roots = @(
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'),
        (Join-Path $env:LOCALAPPDATA 'Programs')
    )
    foreach ($root in $roots) {
        if (-not (Test-Path $root)) { continue }
        $hit = Get-ChildItem -Path $root -Filter 'llama-server.exe' -Recurse -Depth 6 -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

function Install-LlamaCpp {
    $existing = Get-LlamaServer
    if ($existing) {
        Write-Ok "llama.cpp already installed: $existing"
        return $true
    }
    $answer = Read-Confirm 'llama.cpp is missing: install it with winget now?'
    if ($answer -match '^(b|back)$') { return $null }
    if ($answer -match '^(y|yes)$') {
        $ok = Install-WingetPackage -Id 'ggml.llamacpp' -Name 'llama.cpp' -Url $LlamaCppUrl
        if ($ok) {
            $existing = Get-LlamaServer
            if ($existing) { return $true }
            Write-Warn 'llama.cpp was installed but llama-server.exe is not visible yet'
            Write-Info 'open a new terminal or re-run this option after the PATH refreshes'
            return $false
        }
    } else {
        Write-Info "official release: $LlamaCppUrl"
    }
    return $false
}

function ConvertFrom-HfModel {
    param([string]$Text)
    $value = $Text.Trim()
    if (-not $value) { return $null }
    $repo = ''
    $quant = 'Q8_0'
    if ($value -match '^https?://(www\.)?huggingface\.co/(.+)$') {
        $path = $Matches[2]
        $path = ($path -split '[?#]')[0].Trim('/')
        $parts = $path -split '/'
        if ($parts.Count -lt 2) { return $null }
        $second = $parts[1]
        if ($second -match '^([^:]+):([^:]+)$') {
            $repo = "$($parts[0])/$($Matches[1])"
            $quant = $Matches[2]
        } else {
            $repo = "$($parts[0])/$second"
        }
    } elseif ($value -match '^([^:\s]+/[^:\s]+):([^:\s]+)$') {
        $repo = $Matches[1]
        $quant = $Matches[2]
    } elseif ($value -match '^[^/\s]+/[^/\s]+$') {
        $repo = $value
    } else {
        return $null
    }
    return [pscustomobject]@{ Repo = $repo; Quant = $quant }
}

function Select-EmbeddingModel {
    :model while ($true) {
        Write-Host ''
        Write-Host '  Embedding models (all 1024d, compatible with halfvec(1024)):'
        Write-Host '  1) microsoft/harrier-oss-v1-0.6b  (recommended)'
        Write-Host '     1024d, fast multilingual - Q8_0 ~604 MB / Q4_K_M ~373 MB - pooling last'
        Write-Host '     https://huggingface.co/microsoft/harrier-oss-v1-0.6b'
        Write-Host '  2) Qwen/Qwen3-Embedding-0.6B'
        Write-Host '     1024d, 100+ languages - Q8_0 ~639 MB - pooling last'
        Write-Host '     https://huggingface.co/Qwen/Qwen3-Embedding-0.6B'
        Write-Host '  3) BAAI/bge-m3'
        Write-Host '     1024d, 100+ languages - Q8_0 ~610 MB - pooling cls'
        Write-Host '     https://huggingface.co/BAAI/bge-m3'
        Write-Host '  4) custom Hugging Face URL or org/repo:quant'
        Write-Host '  b) back'
        $choice = Read-Choice -Prompt 'choose [1-4, b]' -Default '1'
        if ($choice -match '^(b|back)$') { return $null }
        switch ($choice) {
            '1' {
                $quant = Read-Choice -Prompt 'quant [Q8_0] (Q4_K_M is smaller)' -Default 'Q8_0'
                if ($quant -match '^(b|back)$') { continue model }
                if ($quant -notmatch '^(Q8_0|Q4_K_M)$') {
                    Write-Warn 'choose Q8_0 or Q4_K_M'
                    continue model
                }
                return [pscustomobject]@{
                    Label = 'harrier-oss-v1-0.6b'
                    Repo = 'SuperPauly/harrier-oss-v1-0.6b-gguf'
                    Quant = $quant
                    Pooling = 'last'
                    Url = 'https://huggingface.co/microsoft/harrier-oss-v1-0.6b'
                }
            }
            '2' {
                return [pscustomobject]@{
                    Label = 'Qwen3-Embedding-0.6B'
                    Repo = 'Qwen/Qwen3-Embedding-0.6B-GGUF'
                    Quant = 'Q8_0'
                    Pooling = 'last'
                    Url = 'https://huggingface.co/Qwen/Qwen3-Embedding-0.6B'
                }
            }
            '3' {
                return [pscustomobject]@{
                    Label = 'bge-m3'
                    Repo = 'cstr/bge-m3-GGUF'
                    Quant = 'Q8_0'
                    Pooling = 'cls'
                    Url = 'https://huggingface.co/BAAI/bge-m3'
                }
            }
            '4' {
                $custom = Read-Choice -Prompt 'HF URL or org/repo:quant' -Default ''
                if ($custom -match '^(b|back)$') { continue model }
                $parsed = ConvertFrom-HfModel -Text $custom
                if (-not $parsed) {
                    Write-Warn 'unrecognized reference; use https://huggingface.co/org/repo or org/repo:quant'
                    continue model
                }
                $pooling = Read-Choice -Prompt 'pooling [last] (last/cls/mean)' -Default 'last'
                if ($pooling -match '^(b|back)$') { continue model }
                if ($pooling -notmatch '^(last|cls|mean)$') {
                    Write-Warn 'choose last, cls or mean'
                    continue model
                }
                return [pscustomobject]@{
                    Label = $parsed.Repo
                    Repo = $parsed.Repo
                    Quant = $parsed.Quant
                    Pooling = $pooling
                    Url = "https://huggingface.co/$($parsed.Repo)"
                }
            }
            default { Write-Warn 'choose 1-4 or b' }
        }
    }
}

function Write-EmbedderLauncher {
    param(
        [string]$Directory,
        [string]$LlamaExe,
        [string]$Repo,
        [string]$Quant,
        [string]$Pooling,
        [string]$Label
    )
    New-Item -ItemType Directory -Path $Directory -Force | Out-Null
    $path = Join-Path $Directory 'start-embedder.cmd'
    $llama = if ($LlamaExe) { $LlamaExe } else { 'llama-server' }
    $content = @"
@echo off
setlocal
rem sfoltire local embedder: $Label (${Repo}:${Quant}, pooling $Pooling)
set "LLAMA=$llama"
if not exist "%LLAMA%" (
  where llama-server >nul 2>&1
  if errorlevel 1 (
    echo llama-server was not found. Install llama.cpp first:
    echo   winget install -e --id ggml.llamacpp
    exit /b 1
  )
  set "LLAMA=llama-server"
)
"%LLAMA%" -hf ${Repo}:${Quant} --embedding --pooling $Pooling --port 8082 --host 127.0.0.1
"@
    Set-Content -Path $path -Value $content -Encoding ASCII
    Write-Ok "wrote $path"
    return $path
}

function Get-PrimaryEnvPath {
    $native = Join-Path $InstallDir '.env'
    $docker = Join-Path $DataDir '.env'
    if (Test-Path $native) { return $native }
    if (Test-Path $docker) { return $docker }
    if (Test-Path $GatewayExe) { return $native }
    return $docker
}

function Set-EmbedderEnv {
    param([string]$Path, [string]$Url)
    if (-not (Test-Path $Path)) {
        New-Item -ItemType File -Path $Path -Force | Out-Null
    }
    Set-EnvValue -Path $Path -Key 'SFOLTIRE_EMBED_URL' -Value $Url | Out-Null
    Set-EnvValue -Path $Path -Key 'SFOLTIRE_EMBED_MODEL' -Value 'auto' | Out-Null
    Set-EnvValue -Path $Path -Key 'SFOLTIRE_EMBED_DIM' -Value '1024' | Out-Null
    Write-Ok "updated $Path (SFOLTIRE_EMBED_URL=$Url, SFOLTIRE_EMBED_MODEL=auto)"
}

function Install-Embedder {
    Write-Step 'Local embedder (llama.cpp)'
    $llama = Get-LlamaServer
    if (-not $llama) {
        while (-not $llama) {
            Write-Warn 'llama-server (llama.cpp) was not found on PATH'
            Write-Host '  1) install llama.cpp now (winget)'
            Write-Host '  2) show the official release page'
            Write-Host '  b) back'
            $choice = Read-Choice -Prompt 'choose [1-2, b]' -Default '1'
            if ($choice -match '^(b|back)$') { return }
            switch ($choice) {
                '1' {
                    $installed = Install-LlamaCpp
                    if ($null -eq $installed) { return }
                    if ($installed) { $llama = Get-LlamaServer }
                }
                '2' { Start-Process $LlamaCppUrl | Out-Null }
                default { Write-Warn 'choose 1, 2 or b' }
            }
        }
    } else {
        Write-Ok "llama-server: $llama"
    }

    $model = Select-EmbeddingModel
    if ($null -eq $model) { return }

    $envPath = Get-PrimaryEnvPath
    $envDir = Split-Path -Parent $envPath
    $launcher = Write-EmbedderLauncher -Directory $envDir -LlamaExe $llama -Repo $model.Repo -Quant $model.Quant -Pooling $model.Pooling -Label $model.Label

    $url = 'http://127.0.0.1:8082'
    if ($envDir -eq $DataDir) {
        $url = 'http://host.docker.internal:8082'
        Write-Info 'Docker stack environment detected: using host.docker.internal:8082'
    }
    Set-EmbedderEnv -Path $envPath -Url $url
    Write-Info "model page: $($model.Url)"

    $answer = Read-Confirm 'start the embedder now? (the first run downloads the model)'
    if ($answer -match '^(b|back)$') { return }
    if ($answer -match '^(y|yes)$') {
        try {
            Start-Process -FilePath 'cmd.exe' -ArgumentList @('/c', "`"$launcher`"") -WindowStyle Minimized | Out-Null
            Write-Ok 'embedder starting (first run downloads the model)'
        } catch {
            Write-Warn "could not start the embedder: $($_.Exception.Message)"
            Write-Info "start it later: $launcher"
        }
    } else {
        Write-Info "start it later: $launcher"
    }
}

# --- [5] install missing tools ---------------------------------------------
function Test-Postgresql17 {
    if (-not (Test-Command 'psql')) { return $false }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $version = (& psql --version 2>$null | Select-Object -First 1)
    } finally {
        $ErrorActionPreference = $previous
    }
    return [bool]($version -match 'PostgreSQL\)\s*17\.')
}

function Get-ToolCatalog {
    return @(
        [pscustomobject]@{
            Name = 'Docker Desktop'
            Id = 'Docker.DockerDesktop'
            Url = $DockerDesktopUrl
            Present = { (Test-Command 'docker') }
        },
        [pscustomobject]@{
            Name = 'llama.cpp'
            Id = 'ggml.llamacpp'
            Url = $LlamaCppUrl
            Present = { [bool](Get-LlamaServer) }
        },
        [pscustomobject]@{
            Name = 'FFmpeg'
            Id = 'Gyan.FFmpeg'
            Url = 'https://ffmpeg.org/download.html'
            Present = { (Test-Command 'ffmpeg') }
        },
        [pscustomobject]@{
            Name = 'Ollama'
            Id = 'Ollama.Ollama'
            Url = 'https://ollama.com/download'
            Present = { (Test-Command 'ollama') }
        },
        [pscustomobject]@{
            Name = 'LM Studio'
            Id = 'ElementLabs.LMStudio'
            Url = 'https://lmstudio.ai/'
            Present = {
                (Test-Command 'lms') -or
                (Test-Path (Join-Path $env:LOCALAPPDATA 'LM-Studio')) -or
                (Test-Path (Join-Path $env:LOCALAPPDATA 'Programs\LM Studio'))
            }
        },
        [pscustomobject]@{
            Name = 'PostgreSQL 17'
            Id = 'PostgreSQL.PostgreSQL.17'
            Url = 'https://www.postgresql.org/download/windows/'
            Present = { (Test-Postgresql17) }
        }
    )
}

function Install-MissingTools {
    Write-Step 'Install missing tools'
    $catalog = Get-ToolCatalog
    $installedNow = @{}
    while ($true) {
        $missing = @()
        foreach ($tool in $catalog) {
            if ($installedNow.ContainsKey($tool.Name)) { continue }
            if (-not (& $tool.Present)) { $missing += $tool }
        }
        if ($missing.Count -eq 0) {
            Write-Ok 'all catalogued tools are installed'
            return
        }
        Write-Info 'missing tools:'
        $index = 1
        foreach ($tool in $missing) {
            Write-Host ("  {0}) {1}  ({2})" -f $index, $tool.Name, $tool.Id)
            $index++
        }
        Write-Host '  a) install all missing'
        Write-Host '  b) back'
        $choice = Read-Choice -Prompt "choose [1-$($missing.Count), a, b]" -Default 'b'
        if ($choice -match '^(b|back)$') { return }
        if ($choice -match '^(a|all)$') {
            foreach ($tool in $missing) {
                if (Install-WingetPackage -Id $tool.Id -Name $tool.Name -Url $tool.Url) {
                    $installedNow[$tool.Name] = $true
                }
            }
            continue
        }
        $number = 0
        if (-not [int]::TryParse($choice, [ref]$number)) {
            Write-Warn "choose 1-$($missing.Count), a or b"
            continue
        }
        if ($number -lt 1 -or $number -gt $missing.Count) {
            Write-Warn "choose 1-$($missing.Count), a or b"
            continue
        }
        $tool = $missing[$number - 1]
        if (Install-WingetPackage -Id $tool.Id -Name $tool.Name -Url $tool.Url) {
            $installedNow[$tool.Name] = $true
        }
    }
}

# --- menu ------------------------------------------------------------------
function Show-Menu {
    while ($true) {
        Write-Host ''
        if ($NeedsWsl2Helper) {
            Write-Host '  1) Install & configure the native binary + system tray (no admin; requires existing local or LAN PostgreSQL 17 + pgvector)'
            Write-Host '  2) Full Docker stack (PostgreSQL 17 + pgvector + embedder + sfoltire)'
        } else {
            Write-Host '  1) Full Docker stack (recommended - includes PostgreSQL 17 + pgvector + embedder + tray monitor)'
            Write-Host '  2) Native binary + tray only (requires existing local or LAN PostgreSQL 17 + pgvector)'
        }
        Write-Host '  3) Connect / integrate coding harnesses only (MCP + Agent Skill)'
        Write-Host '  4) Local embedder (llama.cpp + embedding model picker)'
        Write-Host '  5) Install missing tools (Docker, llama.cpp, FFmpeg, Ollama, LM Studio, PostgreSQL)'
        if ($NeedsWsl2Helper) {
            $helperName = if ($IsLtsc) { 'Windows 10/11 LTSC helper' } else { 'WSL2 + Docker Engine helper' }
            Write-Host "  6) $helperName`: enable WSL2 + Ubuntu + Docker Engine (needs admin)"
        }
        Write-Host '  0) Exit'
        $max = if ($NeedsWsl2Helper) { 6 } else { 5 }
        $choice = Read-Choice -Prompt "choose [0-$max]" -Default '0'
        if ($choice -match '^(b|back)$') {
            Write-Info 'already at the main menu'
            continue
        }
        switch ($choice) {
            '1' {
                if ($NeedsWsl2Helper) {
                    try { Install-Binary } catch { Write-Fail $_.Exception.Message }
                } else {
                    try { Install-DockerStack } catch { Write-Fail $_.Exception.Message }
                }
            }
            '2' {
                if ($NeedsWsl2Helper) {
                    try { Install-DockerStack } catch { Write-Fail $_.Exception.Message }
                } else {
                    try { Install-Binary } catch { Write-Fail $_.Exception.Message }
                }
            }
            '3' { try { Invoke-Integrate } catch { Write-Fail $_.Exception.Message } }
            '4' { try { Install-Embedder } catch { Write-Fail $_.Exception.Message } }
            '5' { try { Install-MissingTools } catch { Write-Fail $_.Exception.Message } }
            '6' {
                if ($NeedsWsl2Helper) {
                    try { Enable-Wsl2Stack } catch { Write-Fail $_.Exception.Message }
                } else {
                    Write-Warn "choose 0-$max"
                }
            }
            '0' { return }
            default { Write-Warn "choose 0-$max" }
        }
        if ((Wait-Menu) -eq 'quit') { return }
        if (-not (Test-InteractiveHost)) { return }
    }
}

Show-Header
if (-not (Test-InteractiveHost)) {
    Write-Info 'non-interactive input: nothing to ask. Re-run in a console for the menu.'
    return
}
Show-Menu
