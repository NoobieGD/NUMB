"""Temporary public HTTPS links for the isolated guest server."""

import os
import platform
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .assistant import download


VERSION = "2026.11.2"
WINDOWS_SHA = "555b46c85582461d189cac30d14ad05480d612613801be9f110b8ce08c5b2113"
PUBLIC_URL = re.compile(r"https://[a-z0-9][a-z0-9-]*\.trycloudflare\.com\b")


def executable(home):
    installed = shutil.which("cloudflared")
    if installed:
        return installed
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise ValueError("Install cloudflared from Cloudflare and make it available on PATH.")
    folder = Path(home) / "tunnel"
    target = folder / f"cloudflared-{VERSION}.exe"
    if not target.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        print("Downloading the official Cloudflare tunnel client…", flush=True)
        url = f"https://github.com/cloudflare/cloudflared/releases/download/{VERSION}/cloudflared-windows-amd64.exe"
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            staging = Path(temp) / "cloudflared.exe"
            download(url, staging, WINDOWS_SHA)
            staging.replace(target)
    return str(target)


class InternetTunnel:
    def __init__(self, binary, port, protocol="http2"):
        self.binary = binary
        self.port = port
        self.protocol = protocol
        self.process = None
        self.directory = None
        self.url = None

    def __enter__(self):
        self.directory = tempfile.TemporaryDirectory(prefix="numb-tunnel-")
        # Quick Tunnel does not use a local named-tunnel config. Avoid touching
        # any existing cloudflared configuration in the user's home folder.
        config = Path(self.directory.name) / "quick.yml"
        config.write_text("{}\n", encoding="utf-8")
        events = queue.Queue()
        try:
            self.process = subprocess.Popen(
                [self.binary, "tunnel", "--config", str(config), "--no-autoupdate",
                 "--protocol", self.protocol, "--url", f"http://127.0.0.1:{self.port}"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            threading.Thread(target=self.read_output, args=(events,), daemon=True).start()
            deadline = time.monotonic() + 50
            connected = False
            while time.monotonic() < deadline:
                try:
                    line = events.get(timeout=max(.01, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if line is None:
                    break
                match = PUBLIC_URL.search(line)
                if match is not None:
                    self.url = match.group()
                if "Registered tunnel connection" in line:
                    connected = True
                if self.url and connected:
                    return self
            raise RuntimeError("The Internet tunnel could not connect. Check outbound port 7844 or try "
                               "starting again with --tunnel-protocol quic.")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def read_output(self, events):
        with self.process.stdout:
            for line in self.process.stdout:
                if PUBLIC_URL.search(line) or "Registered tunnel connection" in line:
                    events.put(line)
        events.put(None)

    def __exit__(self, *_):
        try:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            if self.directory is not None:
                self.directory.cleanup()
