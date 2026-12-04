"""Opt-in discovery. Announcements expire and never include passwords or paths."""

import getpass
import hmac
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


LEASE = 35


def valid_url(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 400 or any(ord(c) < 33 for c in value) or "\\" in value:
        raise ValueError("Enter a server URL such as http://127.0.0.1:8770.")
    parts = urlsplit(value)
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password
            or parts.query or parts.fragment or parts.path not in ("", "/")):
        raise ValueError("Enter a server origin without a path, password, or query.")
    parts.port  # Validate the port.
    return value.rstrip("/")


def card(data):
    url = valid_url(data["url"])
    name = str(data["name"]).strip()[:70] or "NOTAI server"
    return {"url": url, "name": name, "description": str(data.get("description", ""))[:220],
            "password": bool(data.get("password")), "room": bool(data.get("room")), "downloads": bool(data.get("downloads")),
            "models": max(1, min(5, int(data.get("models", 1))))}


def local_servers(home):
    cards = []
    for path in (Path(home) / "shared-servers").glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["expires"] > time.time():
                cards.append(card(data))
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return sorted(cards, key=lambda value: value["name"].casefold())


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def announce(home, value, directory="", token=""):
    folder = Path(home) / "shared-servers"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (secrets.token_hex(12) + ".json")
    staging = path.with_suffix(".tmp")
    done = threading.Event()
    opener = build_opener(NoRedirect())

    def heartbeat():
        online = None
        while not done.is_set():
            try:
                staging.write_text(json.dumps({**value, "expires": time.time() + LEASE}), encoding="utf-8")
                staging.replace(path)
            except OSError:
                pass
            if directory:
                try:
                    request = Request(directory + "/servers", data=json.dumps(value).encode(), method="POST",
                                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + token})
                    with opener.open(request, timeout=4):
                        pass
                    if online is not True:
                        print("Listed in the selected directory.", flush=True)
                    online = True
                except OSError:
                    if online is not False:
                        print("The directory rejected or could not receive the announcement. Retrying.", flush=True)
                    online = False
            done.wait(8)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()

    def close():
        done.set()
        thread.join()
        path.unlink(missing_ok=True)
        staging.unlink(missing_ok=True)
    return close


class Directory(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 12

    def __init__(self, address, key):
        super().__init__(address, DirectoryHandler)
        self.key = key
        self.entries = {}
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(12)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(4)
        return connection, address

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, *args):
        try:
            super().process_request_thread(*args)
        finally:
            self.slots.release()

    def handle_error(self, *_):
        pass

    def active(self, entry=None):
        now = time.monotonic()
        with self.lock:
            self.entries = {url: data for url, data in self.entries.items() if data[1] > now}
            if entry is not None:
                if len(self.entries) >= 100 and entry["url"] not in self.entries:
                    raise ValueError("Directory is full.")
                self.entries[entry["url"]] = (entry, now + LEASE)
            return [value for value, _ in self.entries.values()]


class DirectoryHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def output(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response_only(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/servers":
            self.output(200, self.server.active())
        else:
            self.output(404, {"error": "Use /servers."})

    def do_POST(self):
        if self.path != "/servers":
            self.output(404, {"error": "Use /servers."})
            return
        expected = ("Bearer " + self.server.key).encode("utf-8")
        supplied = self.headers.get("Authorization", "").encode("latin-1")
        if not hmac.compare_digest(supplied, expected):
            self.output(403, {"error": "Invalid directory publishing key."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2048 or self.headers.get_content_type() != "application/json":
                raise ValueError
            entry = card(json.loads(self.rfile.read(length)))
            self.server.active(entry)
        except (TypeError, ValueError, KeyError, OverflowError):
            self.output(400, {"error": "Invalid announcement or directory full."})
            return
        self.output(200, {"ok": True})


def serve_directory(args):
    key = getpass.getpass("Publishing key (Enter to generate one): ")
    if not key:
        key = secrets.token_urlsafe(24)
        print(f"Publishing key for trusted hosts: {key}")
    if not key.isascii() or not 12 <= len(key) <= 128 or any(c.isspace() for c in key):
        raise ValueError("Use 12 to 128 ASCII characters without spaces for the publishing key.")
    with Directory(("0.0.0.0" if args.lan else "127.0.0.1", args.port), key) as server:
        print(f"Directory at http://127.0.0.1:{server.server_port}. It lists only current announcements.", flush=True)
        server.serve_forever()
    return 0
