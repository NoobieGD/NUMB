"""Find a Python environment that can actually run GPU training."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BACKENDS = ("cuda", "xpu", "directml")
PROBE = """
import json
import torch
from notai.transformer import choose_device, device_label
devices = []
for name in ("cuda", "xpu", "directml"):
    try:
        device = choose_device(name)
        tensor = torch.ones((8, 8), device=device, requires_grad=True)
        (tensor @ tensor).sum().backward()
        if tensor.grad.cpu().sum().item() == 1024:
            devices.append((name, device_label(device)))
    except Exception:
        continue
print(json.dumps(devices))
"""


def main():
    if sys.argv[1:] in (["--help"], ["-h"]):
        print("Start-NUMB-GPU probes installed CUDA, Intel XPU, and DirectML environments.")
        return 0
    paths = [ROOT / location for location in (".venv/Scripts/python.exe", "runtime/python/python.exe",
                                              ".directml/Scripts/python.exe")]
    paths.append(Path(sys.executable))
    system = shutil.which("python")
    if system and "WindowsApps" not in system:
        paths.append(Path(system))
    candidates = []
    env = {**os.environ}
    env.pop("NUMB_AUTO_DEVICE", None)
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        try:
            probe = subprocess.run([str(path), "-B", "-c", PROBE], cwd=ROOT, env=env, encoding="utf-8",
                                   capture_output=True, timeout=30, check=True)
            for name, label in json.loads(probe.stdout.strip().splitlines()[-1]):
                candidates.append((BACKENDS.index(name), path, name, label))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            continue
    if not candidates:
        print("No installed GPU backend passed a training check. See README.md for CUDA, XPU, or DirectML setup.")
        return 1
    _, python, backend, label = min(candidates, key=lambda item: item[0])
    print(f"Using {label} for Auto training in this session.", flush=True)
    env["NUMB_AUTO_DEVICE"] = backend
    return subprocess.call([str(python), "-B", "start.py", "serve", "--port", "8766", *sys.argv[1:]], cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
