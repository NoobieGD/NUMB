"""Windows installer for optional GPU backends and official driver links."""

import json
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DRIVERS = {
    "10DE": ("NVIDIA", "https://www.nvidia.com/drivers/"),
    "8086": ("Intel", "https://www.intel.com/content/www/us/en/support/detect.html"),
    "1002": ("AMD", "https://www.amd.com/en/support/download/drivers.html"),
}
BACKENDS = {
    "1": ("DirectML", ".directml", "torch-directml==0.2.5.dev240914", "https://pypi.org/simple"),
    "2": ("CUDA 12.8", ".numb-cuda128", "torch==2.8.0", "https://download.pytorch.org/whl/cu128"),
    "3": ("CUDA 12.6", ".numb-cuda126", "torch==2.8.0", "https://download.pytorch.org/whl/cu126"),
    "4": ("Intel XPU", ".numb-xpu", "torch==2.8.0", "https://download.pytorch.org/whl/xpu"),
}


def adapters():
    command = ("Get-CimInstance Win32_VideoController | "
               "Select-Object Name,DriverVersion,PNPDeviceID | ConvertTo-Json -Compress")
    try:
        result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], check=True,
                                capture_output=True, text=True, timeout=15)
        detected = json.loads(result.stdout)
        return detected if isinstance(detected, list) else [detected]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def main():
    graphics = adapters()
    identifiers = " ".join(str(adapter.get("PNPDeviceID", "")) for adapter in graphics).upper()
    vendors = [(name, url) for vendor, (name, url) in DRIVERS.items() if f"VEN_{vendor}" in identifiers]
    print("NUMB GPU setup")
    for adapter in graphics:
        print(f"  {adapter['Name']} · installed driver {adapter.get('DriverVersion') or 'unknown'}")
    for name, url in vendors:
        print(f"  {name} driver downloads: {url}")
    if "--detect-only" in sys.argv[1:]:
        return 0
    for key, (label, _, _, _) in BACKENDS.items():
        print(f"  {key}  Install {label}")
    print("  5  Open official driver downloads")
    print("  6  Open Windows Update")
    print("  7  Test the installed GPU backends")
    choice = input("Choose an option (Enter to exit): ").strip()
    if choice == "5":
        for _, url in vendors:
            webbrowser.open(url)
        if not vendors:
            print("Use Windows Update or your PC manufacturer's support site.")
        return 0
    if choice == "6":
        import os
        os.startfile("ms-settings:windowsupdate")
        return 0
    if choice == "7":
        return subprocess.call([sys.executable, "-B", "gpu_launch.py", "--check"], cwd=ROOT)
    if choice not in BACKENDS:
        return 0
    _, folder, package, index = BACKENDS[choice]
    python = ROOT / folder / "Scripts" / "python.exe"
    if not python.is_file():
        launcher = shutil.which("py.exe")
        if not launcher:
            print("Install 64-bit Python 3.12 from python.org with the Python launcher enabled.")
            return 1
        if subprocess.call([launcher, "-3.12", "-m", "venv", str(ROOT / folder)], cwd=ROOT):
            return 1
    status = subprocess.call([str(python), "-m", "pip", "--isolated", "install", "--index-url", index, package])
    return status or subprocess.call([str(python), "-B", "gpu_launch.py", "--check"], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
