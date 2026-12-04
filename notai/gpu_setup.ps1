param([switch]$DetectOnly)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
try { $adapters = @(Get-CimInstance Win32_VideoController -ErrorAction Stop) }
catch { $adapters = @() }
$pci = ($adapters | ForEach-Object { $_.PNPDeviceID }) -join ' '
$drivers = [ordered]@{}
if ($pci -match 'VEN_10DE') { $drivers.NVIDIA = 'https://www.nvidia.com/drivers/' }
if ($pci -match 'VEN_8086') { $drivers.Intel = 'https://www.intel.com/content/www/us/en/support/detect.html' }
if ($pci -match 'VEN_1002') { $drivers.AMD = 'https://www.amd.com/en/support/download/drivers.html' }

Write-Host 'NUMB GPU setup'
foreach ($adapter in $adapters) { Write-Host "  $($adapter.Name) - installed driver $($adapter.DriverVersion)" }
if (!$adapters.Count) { Write-Host 'Windows did not report a graphics adapter.' }
foreach ($key in $drivers.Keys) { Write-Host "  $key driver downloads: $($drivers[$key])" }
if ($DetectOnly) { return }

Write-Host '  1  DirectML (compatible Intel, AMD, NVIDIA, and other DirectX 12 GPUs)'
Write-Host '  2  CUDA 12.8 (supported NVIDIA GPUs)'
Write-Host '  3  CUDA 12.6 (NVIDIA, for a CUDA 12.6 driver setup)'
Write-Host '  4  Intel XPU (supported Intel GPUs)'
Write-Host '  5  Open the detected vendor driver pages'
Write-Host '  6  Open Windows Update'
Write-Host '  7  Test the installed GPU backends'
$pick = Read-Host 'Choose an option (Enter to exit)'
switch ($pick) {
    '1' { $envName = '.directml'; $package = 'torch-directml==0.2.5.dev240914'; $index = 'https://pypi.org/simple' }
    '2' { $envName = '.numb-cuda128'; $package = 'torch==2.8.0'; $index = 'https://download.pytorch.org/whl/cu128' }
    '3' { $envName = '.numb-cuda126'; $package = 'torch==2.8.0'; $index = 'https://download.pytorch.org/whl/cu126' }
    '4' { $envName = '.numb-xpu'; $package = 'torch==2.8.0'; $index = 'https://download.pytorch.org/whl/xpu' }
    '5' {
        if (!$drivers.Count) { Write-Host 'Use Windows Update or your PC manufacturer support site.' }
        foreach ($link in $drivers.Values) { Start-Process $link }
        return
    }
    '6' { Start-Process 'ms-settings:windowsupdate'; return }
    '7' { & cmd.exe /d /c Start-NUMB-GPU.cmd --check; exit $LASTEXITCODE }
    default { return }
}

$python = Join-Path $root "$envName\Scripts\python.exe"
if (!(Test-Path -LiteralPath $python)) {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if (!$launcher) {
        Write-Host 'Install 64-bit Python 3.12 from python.org with the Windows Python launcher enabled, then run setup again.'
        exit 1
    }
    & $launcher.Source -3.12 -m venv (Join-Path $root $envName)
    if ($LASTEXITCODE) { exit 1 }
}
& $python -m pip --isolated install --index-url $index $package
if ($LASTEXITCODE) { exit 1 }
& $python -B gpu_launch.py --check
exit $LASTEXITCODE
