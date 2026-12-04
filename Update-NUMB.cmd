@echo off
setlocal
set "NUMB_UPDATE_SCRIPT=%~f0"
set "NUMB_UPDATE_ROOT=%~dp0"
powershell.exe -NoProfile -Command "$lines=Get-Content -LiteralPath $env:NUMB_UPDATE_SCRIPT; $marker=[Array]::IndexOf($lines, ':NUMB_POWERSHELL'); & ([scriptblock]::Create(($lines[($marker+1)..($lines.Length-1)] -join [Environment]::NewLine)))"
set "NUMB_UPDATE_EXIT=%ERRORLEVEL%"
pause
exit /b %NUMB_UPDATE_EXIT%
:NUMB_POWERSHELL
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$root = [IO.Path]::GetFullPath($env:NUMB_UPDATE_ROOT)
if (!(Test-Path -LiteralPath (Join-Path $root 'start.py')) -or
    !(Test-Path -LiteralPath (Join-Path $root 'notai\server.py'))) {
    Write-Host 'Put Update-NUMB.cmd beside Start-NUMB.cmd inside an extracted NUMB installation.'
    exit 1
}
$temp = Join-Path ([IO.Path]::GetTempPath()) ('numb-update-' + [guid]::NewGuid().ToString('N'))
$backup = Join-Path $temp 'backup'
$applied = New-Object 'System.Collections.Generic.List[object]'
$markers = Join-Path $root '.numb-update-sha256'
$committed = $false
try {
    if ((Test-Path -LiteralPath $markers) -and
        ((Get-Item -Force -LiteralPath $markers).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'The local update marker is a file link.'
    }
    Write-Host 'Checking GitHub for the newest NUMB release...'
    $release = Invoke-RestMethod -Uri 'https://api.github.com/repos/NoobieGD/NUMB/releases/latest' -TimeoutSec 30
    $assets = @($release.assets | Where-Object { $_.name -match '^NUMB-[0-9]+\.[0-9]+(?:\.[0-9]+)?\.zip$' })
    if ($assets.Count -ne 1) { throw 'The latest release has no standard update ZIP.' }
    $asset = $assets[0]
    if ($asset.digest -notmatch '^sha256:[0-9a-f]{64}$' -or
        $asset.browser_download_url -notmatch '^https://github\.com/NoobieGD/NUMB/releases/download/[^/]+/NUMB-[0-9.]+\.zip$') {
        throw 'GitHub did not provide a valid NUMB download and checksum.'
    }
    if ((Test-Path -LiteralPath $markers) -and (Get-Content -LiteralPath $markers -Raw).Trim() -eq $asset.digest) {
        Write-Host "NUMB is already up to date ($($release.tag_name))."
        exit 0
    }
    New-Item -ItemType Directory -Path $backup -Force | Out-Null
    $archive = Join-Path $temp 'update.zip'
    Write-Host "Downloading app files for $($release.tag_name)..."
    Invoke-WebRequest -UseBasicParsing -Uri $asset.browser_download_url -OutFile $archive -TimeoutSec 180
    if ('sha256:' + (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $asset.digest) {
        throw 'Checksum mismatch. The current installation was not changed.'
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($archive)
    $files = @()
    try {
        $names = @{}
        foreach ($entry in $zip.Entries) {
            if (!$entry.Name) { continue }
            if ($entry.FullName -notmatch '^NUMB/([A-Za-z0-9._/-]+)$') { throw 'Unexpected archive path.' }
            $relative = $Matches[1]
            if ($relative -split '/' -contains '..' -or $relative -split '/' -contains '.') { throw 'Unsafe archive path.' }
            # Keep all personal and runtime state. An existing updater can install later releases.
            if ($relative -notmatch '^(?:notai/|presets/|bundled/starter-neural/|(?:start|gpu_launch)\.py$|README\.md$|(?:Start|Host|Install)-NUMB(?:-[A-Za-z]+)?\.cmd$)') { continue }
            if ($names.ContainsKey($relative)) { throw 'Duplicate archive path.' }
            $names[$relative] = $true
            $files += [pscustomobject]@{ Entry=$entry; Name=$relative }
        }
        if (!$names.ContainsKey('start.py') -or !$names.ContainsKey('notai/server.py')) { throw 'The update is incomplete.' }
        foreach ($file in $files) {
            $target = Join-Path $root $file.Name
            $parent = Split-Path -Parent $target
            $check = $target
            while ($check.TrimEnd('\') -ne $root.TrimEnd('\')) {
                if ((Test-Path -LiteralPath $check) -and ((Get-Item -Force -LiteralPath $check).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    throw "A linked app file or folder prevents updating: $($file.Name)"
                }
                $check = Split-Path -Parent $check
            }
            $saved = Join-Path $backup $file.Name
            $existing = Test-Path -LiteralPath $target -PathType Leaf
            if ($existing) {
                New-Item -ItemType Directory -Path (Split-Path -Parent $saved) -Force | Out-Null
                Copy-Item -LiteralPath $target -Destination $saved
            }
            New-Item -ItemType Directory -Path $parent -Force | Out-Null
            $applied.Add(@{Target=$target; Saved=$saved; Existing=$existing})
            [IO.Compression.ZipFileExtensions]::ExtractToFile($file.Entry, $target, $true)
        }
    } finally { $zip.Dispose() }
    Set-Content -LiteralPath $markers -Value $asset.digest -Encoding Ascii
    $committed = $true
    Write-Host "NUMB $($release.tag_name) is installed. Restart NUMB and refresh the browser."
} catch {
    Write-Host "Update failed: $($_.Exception.Message)"
    $restored = $true
    for ($i = $applied.Count - 1; $i -ge 0; $i--) {
        $file = $applied[$i]
        try {
            if ($file.Existing) { Copy-Item -LiteralPath $file.Saved -Destination $file.Target -Force }
            elseif (Test-Path -LiteralPath $file.Target) { Remove-Item -LiteralPath $file.Target -Force }
        } catch { $restored = $false }
    }
    if (!$restored) {
        Write-Host "Some files could not be restored. Backup kept at $backup"
        exit 1
    }
    exit 1
} finally {
    if (Test-Path -LiteralPath $temp) {
        if ($committed -or $restored -ne $false) {
            [IO.Directory]::Delete($temp, $true)
        }
    }
}
