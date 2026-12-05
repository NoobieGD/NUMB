"""Inference-only server. It never opens the workspace database or corpus index."""

import getpass
import hmac
import ipaddress
import json
import mimetypes
import re
import secrets
import shutil
import socket
import ssl
import tempfile
import threading
import time
import warnings
import zipfile
from collections import deque
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .config import BASE_STYLE, CPU_THREADS, NEURAL_STARTER_ID, STARTER_BUNDLE
from .conversation import prompt_context
from .decoding import clean_reply, reply_words
from .fluency import complete_draft, draft_fluency
from .directory import announce, valid_url
from .lexical import draft_score
from .workshop import MODEL_ID, checkpoint_format, chat_options


ASSETS = {"/": "host.html", "/host.js": "host.js", "/style.css": "style.css"}
CONTACT = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://[^\s<>]+|"
    r"(?<!\w)(?:\d{1,3}\.){3}\d{1,3}(?!\w)|"
    r"(?<!\w)(?:\+?\d[ .()-]*){9,}(?!\w)|"
    r"[A-Za-z]:[\\/][^\s<>]+", re.I
)
CONSOLE_PRIVATE = re.compile(
    r"(?<!\w)([0-9a-f]{0,4}:){2,}[0-9a-f:.%]+|"
    r"(?<!\w)/(?:Users|home)/[^\s]+|"
    r"\b(?:ghp_|github_pat_|sk-)[\w-]+|"
    r"(?<!\w)@[\w.-]+", re.I
)


def safe_console(text):
    cleaned = CONTACT.sub("[redacted]", CONSOLE_PRIVATE.sub("[redacted]", text))
    return " ".join("".join(c if c.isprintable() else " " for c in cleaned).split())


class SharedModel:
    def __init__(self, path, device, dialogue):
        import torch

        from .transformer import choose_device, load_for_chat

        torch.set_num_threads(min(CPU_THREADS, 4))
        record = torch.load(path, map_location="cpu", weights_only=True)
        self.instruction = record.get("instruction_revision") in {11, 111}
        self.modern = checkpoint_format(record) != "legacy"
        if self.modern:
            from .neural import load

            self.loaded = load(path, choose_device(device), record)
        else:
            self.loaded = load_for_chat(path, device, record)
        self.dialogue = dialogue

    def reply(self, prompt, history, force_reply=False):
        options = chat_options({"max_tokens": 96, "temperature": .35})
        system = "" if self.dialogue or self.instruction else BASE_STYLE
        if self.modern:
            from .neural import decode, prompt_preferences

            query, notes = prompt_context(prompt) if self.instruction else (prompt, "")
            guard = getattr(self.loaded[1], "fluency_guard", {})
            drafts = decode(self.loaded, query, history, system, notes, options, 2,
                            dialogue=self.dialogue, stable=bool(guard))
            if force_reply and not any(reply_words(text) for text, _ in drafts):
                drafts = decode(self.loaded, query, history, system, notes, options, 2,
                                dialogue=self.dialogue, constrain_words=False)
            drafts = [(complete_draft(guard, text), count) for text, count in drafts]
            candidates = [text for text, _ in drafts]
            if guard and not force_reply:
                candidates = [text for text in candidates if (score := draft_fluency(guard, text)) is None
                              or score >= guard["threshold"]]
            preferences = prompt_preferences(self.loaded, query, history, system, drafts) if self.instruction and not notes else {}
        else:
            from .transformer import generate

            candidates = [clean_reply(s) for s in generate(self.loaded, prompt, history, system, [], options, 2)]
            preferences = {}
        candidates = [s for s in candidates if reply_words(s)]
        if not candidates:
            if force_reply:
                return "Could you try asking that a different way?"
            return "This model couldn’t generate a reply. Try a shorter prompt."
        return CONTACT.sub("[redacted]", max(candidates, key=lambda s: draft_score(s, prompt) +
                           3 * preferences.get(s, (0, 0))[1]))[:4000]


class ShareServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 12

    def __init__(self, address, models, device, name, description, room, password, hosts, public_origin=None, context=None,
                 log_content=True, downloads=None):
        self.models = models
        self.device = device
        self.loaded = None
        self.loaded_id = None
        self.name = name
        self.description = description
        self.room = deque(maxlen=50) if room else None
        self.room_lock = threading.Lock()
        self.log_content = log_content
        self.downloads = downloads or {}
        self.tickets = {}
        self.sessions = {}
        self.session_lock = threading.Lock()
        self.password = password.encode("utf-8")
        self.key = secrets.token_urlsafe(32)
        self.inference = threading.BoundedSemaphore(1)
        self.requests = threading.BoundedSemaphore(12)
        self.login_lock = threading.Lock()
        self.recent_failures = {}
        self.context = context
        self.tunnel = None
        super().__init__(address, GuestHandler)
        scheme = "https" if context else "http"
        self.origins = {f"{host}:{self.server_port}": f"{scheme}://{host}:{self.server_port}" for host in hosts}
        if public_origin:
            self.origins[urlsplit(public_origin).netloc] = public_origin

    def service_actions(self):
        if self.tunnel and self.tunnel.process.poll() is not None:
            raise RuntimeError("The Internet tunnel stopped. Restart hosting to create a new link.")

    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(8)
        return conn, address

    def process_request(self, request, address):
        if not self.requests.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.requests.release()
            raise

    def process_request_thread(self, request, address):
        try:
            if self.context:
                try:
                    request = self.context.wrap_socket(request, server_side=True)
                except (OSError, ssl.SSLError):
                    self.shutdown_request(request)
                    return
            super().process_request_thread(request, address)
        finally:
            self.requests.release()

    def login(self, password, address):
        if not self.password:
            return 200
        now = time.monotonic()
        with self.login_lock:
            self.recent_failures = {ip: (n, until) for ip, (n, until) in self.recent_failures.items() if until > now}
            count, until = self.recent_failures.get(address, (0, now + 30))
            if count >= 5 or len(self.recent_failures) >= 512 and address not in self.recent_failures:
                return 429
            if hmac.compare_digest(self.password, password.encode("utf-8")):
                self.recent_failures.pop(address, None)
                return 200
            self.recent_failures[address] = (count + 1, until)
            return 401

    def new_session(self):
        with self.session_lock:
            now = time.monotonic()
            self.sessions = {key: value for key, value in self.sessions.items() if value[1] > now}
            if len(self.sessions) >= 128:
                self.sessions.pop(next(iter(self.sessions)))
            token = secrets.token_urlsafe(32)
            self.sessions[token] = ("Guest " + secrets.token_hex(3).upper(), now + 3600)
            return token

    def guest(self, authorization):
        token = authorization.removeprefix("Bearer ")
        with self.session_lock:
            session = self.sessions.get(token)
            if session and session[1] > time.monotonic() and authorization.startswith("Bearer "):
                return session[0]
        return None

    def ticket(self, selection):
        with self.session_lock:
            now = time.monotonic()
            self.tickets = {token: item for token, item in self.tickets.items() if item[1] > now}
            if len(self.tickets) >= 128:
                self.tickets.pop(next(iter(self.tickets)))
            token = secrets.token_urlsafe(24)
            self.tickets[token] = (selection, now + 30)
            return token

    def take_ticket(self, token):
        with self.session_lock:
            item = self.tickets.pop(token, None)
            return self.downloads[item[0]] if item and item[1] > time.monotonic() else None

    def reply(self, selection, prompt, history, force_reply=False):
        if self.loaded_id != selection:
            self.loaded = None
            self.loaded_id = None
            path, _, dialogue = self.models[selection]
            self.event(f"Loading model slot {selection}")
            self.loaded = SharedModel(path, self.device, dialogue)
            self.loaded_id = selection
        return self.loaded.reply(prompt, history, force_reply)

    def event(self, summary, content=None):
        display = f" · {safe_console(content)}" if self.log_content and content else ""
        print(f"[{time.strftime('%H:%M:%S')}] {summary}{display}", flush=True)

    def handle_error(self, *_):
        # A disconnected guest should not cause HTTP request details to be printed.
        pass


class GuestHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def login_address(self):
        source = self.client_address[0]
        tunnel = self.server.tunnel
        if source == "127.0.0.1" and tunnel and self.headers.get("Host") == urlsplit(tunnel.url).netloc:
            try:
                # The tunnel overwrites this header. Never use it for LAN or
                # direct access, and keep it out of application logging.
                return str(ipaddress.ip_address(self.headers.get("CF-Connecting-IP", "")))
            except ValueError:
                pass
        return source

    def send_data(self, status, data, mime):
        self.send_response_only(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_data(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if self.headers.get("Host") not in self.server.origins:
            self.send_json(403, {"error": "Open the share URL given by the host."})
            return
        filename = ASSETS.get(urlsplit(self.path).path)
        if self.path.startswith("/download/"):
            file = self.server.take_ticket(self.path.removeprefix("/download/"))
            if not file:
                self.send_json(404, {"error": "Download expired. Request a new download."})
                return
            with file.open("rb") as stream:
                self.send_response_only(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(file.stat().st_size))
                self.send_header("Content-Disposition", f'attachment; filename="{file.name}"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile, length=256 * 1024)
            self.server.event("Model download completed")
            return
        if self.path == "/info":
            self.send_json(200, {"name": self.server.name, "description": self.server.description,
                                 "password": bool(self.server.password), "room": self.server.room is not None,
                                 "logs_content": self.server.log_content, "downloads": bool(self.server.downloads)})
            return
        if not filename:
            self.send_json(404, {"error": "Page not found."})
            return
        data = (Path(__file__).with_name("ui") / filename).read_bytes()
        if filename == "host.html":
            data = data.replace(b"NOTAI_SHARE_KEY", self.server.key.encode("ascii"))
        self.send_data(200, data, mimetypes.guess_type(filename)[0] + "; charset=utf-8")

    def do_POST(self):
        origin = self.server.origins.get(self.headers.get("Host"))
        if not origin or self.headers.get("Origin") != origin or not self.matches("X-NOTAI-Share", self.server.key):
            self.send_json(403, {"error": "Open the share URL given by the host."})
            return
        path = urlsplit(self.path).path
        if path not in {"/join", "/reply", "/room", "/download-ticket"}:
            self.send_json(404, {"error": "Page not found."})
            return
        guest = self.server.guest(self.headers.get("Authorization", ""))
        if path != "/join" and not guest:
            self.send_json(401, {"error": "Connect to the host first."})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 32_000 or self.headers.get_content_type() != "application/json":
                raise ValueError
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError
            if path == "/join":
                password = data.get("password", "")
                if not isinstance(password, str) or len(password) > 256:
                    raise ValueError
                status = self.server.login(password, self.login_address())
                if status == 200:
                    token = self.server.new_session()
                    alias = self.server.guest("Bearer " + token)
                    self.server.event(f"{alias} joined")
                    self.send_json(200, {"token": token, "guest": alias,
                                         "models": [{"id": idx, "name": item[1],
                                                     "bytes": self.server.downloads[idx].stat().st_size
                                                     if idx in self.server.downloads else None}
                                                    for idx, item in self.server.models.items()],
                                         "archive_bytes": (self.server.downloads["all"].stat().st_size
                                                           if "all" in self.server.downloads else None)})
                else:
                    self.server.event("Join rate limited" if status == 429 else "Guest password check failed")
                    self.send_json(status, {"error": "Incorrect password." if status == 401
                                            else "Too many attempts. Try again in 30 seconds."})
                return
            if path == "/download-ticket":
                selection = data.get("model")
                if not isinstance(selection, str) or selection not in self.server.downloads:
                    self.send_json(404, {"error": "The host hasn’t enabled this download."})
                    return
                self.server.event(f"{guest} requested a model download")
                self.send_json(200, {"url": "/download/" + self.server.ticket(selection)})
                return
            if path == "/room":
                if self.server.room is None:
                    self.send_json(404, {"error": "The host hasn’t enabled a guest room."})
                    return
                message = data.get("text", "")
                if not isinstance(message, str) or len(message) > 500:
                    raise ValueError
                with self.server.room_lock:
                    if message.strip():
                        self.server.room.append({"guest": guest, "text": CONTACT.sub("[redacted]", message.strip())})
                    messages = list(self.server.room)
                if message.strip():
                    self.server.event(f"{guest} wrote to the guest room", message)
                self.send_json(200, {"messages": messages})
                return
            prompt = data.get("prompt", "")
            selection = data.get("model")
            if not isinstance(selection, str) or selection not in self.server.models:
                raise ValueError
            history = data.get("history", [])
            if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 2000:
                raise ValueError
            if not isinstance(history, list) or len(history) > 6 or any(
                not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant")
                or not isinstance(turn.get("text"), str) or len(turn["text"]) > 1200 for turn in history
            ):
                raise ValueError
        except (ValueError, TypeError, UnicodeError):
            self.send_json(400, {"error": "Send a message of up to 2,000 characters."})
            return
        if not self.server.inference.acquire(blocking=False):
            self.server.event(f"{guest}'s request was delayed because the model is busy")
            self.send_json(429, {"error": "The model is replying to another guest. Try again shortly."})
            return
        try:
            started = time.monotonic()
            self.server.event(f"{guest} prompted model slot {selection}", prompt)
            reply = self.server.reply(selection, prompt.strip(), history, data.get("force_reply") is True)
        except Exception:
            self.server.event(f"Model slot {selection} failed to generate a reply")
            self.send_json(500, {"error": "The host model could not finish this reply."})
        else:
            self.server.event(f"Model slot {selection} replied in {time.monotonic() - started:.2f} s", reply)
            self.send_json(200, {"text": reply})
        finally:
            self.server.inference.release()

    def matches(self, header, value):
        return hmac.compare_digest(self.headers.get(header, "").encode("latin-1"), value.encode("ascii"))


def shareable_model(root, identifier, allow_custom, index):
    if not MODEL_ID.fullmatch(identifier):
        raise ValueError("Use the model folder ID shown on the Models tab.")
    folder = (root / identifier).resolve()
    if folder.parent != root:
        raise ValueError("Choose a model folder inside this workspace.")
    if identifier == NEURAL_STARTER_ID and not (folder / "latest.pt").is_file():
        folder = STARTER_BUNDLE
    manifest = folder / "model.json"
    if not manifest.is_file():
        raise ValueError("Model folder not found.")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record.get("engine") != "transformer":
        raise ValueError("Hosting requires a Transformer checkpoint.")
    if identifier != NEURAL_STARTER_ID and not allow_custom:
        print("A custom checkpoint can repeat private details learned during training.")
        if input(f"Type SHARE to confirm that {identifier} was trained on shareable data: ").strip() != "SHARE":
            raise ValueError("Sharing cancelled.")
    title = "NUMB Starter" if identifier == NEURAL_STARTER_ID else f"Shared {record.get('size', 'NUMB')} {index}"
    dialogue = bool(record.get("corpus", {}).get("discord_pairs"))
    checkpoint = folder / ("best.pt" if record.get("best_epoch") and (folder / "best.pt").is_file() else "latest.pt")
    if not checkpoint.is_file() or checkpoint.resolve().parent != folder:
        raise ValueError("The chosen folder does not contain a usable checkpoint.")
    return checkpoint, title, dialogue


def answer_yes(question):
    return input(question + " [y/N]: ").strip().lower() in {"y", "yes"}


def build_downloads(models, folder):
    from .weights import export_weights

    files = {}
    for slot, (path, _, dialogue) in models.items():
        target = folder / f"numb-model-{slot}.pt"
        export_weights(path, target, dialogue)
        files[slot] = target
    if len(files) > 1:
        archive = folder / "numb-models.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            for path in files.values():
                bundle.write(path, path.name)
        files["all"] = archive
    return files


def share(args):
    warnings.filterwarnings("ignore", module=r"torch(?:\.|$)")
    home = Path(args.home).expanduser().resolve()
    root = (home / "models").resolve()
    if args.setup or not args.model:
        ids = sorted({NEURAL_STARTER_ID, *(p.parent.name for p in root.glob("*/latest.pt")
                                          if MODEL_ID.fullmatch(p.parent.name))})
        print("Available model folders: " + ", ".join(ids))
        args.model = input(f"Model folder IDs (comma-separated, Enter for {NEURAL_STARTER_ID}): ").strip()
    if args.setup:
        args.name = input("Server name (Enter for NUMB server): ").strip()
        args.description = input("Server description (optional): ").strip()
        args.listed = answer_yes("List this server publicly in Servers?")
        args.room = answer_yes("Enable a shared guest chat room?")
        args.downloads = answer_yes("Let guests download the inference weights?")
        args.quiet_content = input("Show redacted prompts and replies in this console? [Y/n]: ").strip().lower() in {"n", "no"}
        args.internet = answer_yes("Create an Internet link for guests on other networks?")
        if args.internet:
            args.no_password = answer_yes("Allow anyone with that link to join without a password?")
        else:
            args.lan = answer_yes("Allow devices on your local network?")
            args.public_origin = input("HTTPS reverse proxy URL (optional): ").strip()
        if args.lan:
            args.cert = input("TLS certificate path (optional, required for LAN passwords): ").strip()
            if args.cert:
                args.key = input("TLS private key path: ").strip()
        if args.listed:
            args.directory = input("Shared directory URL (optional, Enter for this workspace only): ").strip()
        port = input("Port (Enter for 8770): ").strip()
        if port:
            args.port = int(port)
    if not 0 <= args.port <= 65535:
        raise ValueError("Use a port between 0 and 65535.")
    if args.internet and any((args.lan, args.cert, args.key, args.public_origin)):
        raise ValueError("Internet link mode uses its own HTTPS tunnel. Enable it without LAN, TLS, or proxy flags.")
    identifiers = list(dict.fromkeys(item.strip() for item in (args.model or NEURAL_STARTER_ID).split(",") if item.strip()))
    if not 1 <= len(identifiers) <= 5:
        raise ValueError("Share between one and five model folders.")
    models = {}
    for index, identifier in enumerate(identifiers, 1):
        entry = shareable_model(root, identifier, args.allow_custom, index)
        if args.setup:
            label = input(f"Guest display name for {identifier} (Enter for {entry[1]}): ").strip()
            if label:
                entry = entry[0], CONTACT.sub("[redacted]", label)[:70], entry[2]
        models[str(index)] = entry
    generated = False
    password = "" if args.no_password else getpass.getpass(
        "Guest password (Enter to generate one): " if args.internet else "Guest password (Enter for open access): "
    )
    if args.internet and not args.no_password and not password:
        password = secrets.token_urlsafe(15)
        generated = True
    if len(password) > 256:
        raise ValueError("Use a password of up to 256 characters.")
    context = None
    if args.cert or args.key:
        if not args.cert or not args.key:
            raise ValueError("Provide both --cert and --key for HTTPS.")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.cert, args.key)
    public = args.public_origin
    if public:
        parsed = urlsplit(public)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or any(
            (parsed.path, parsed.query, parsed.fragment)
        ):
            raise ValueError("Use an HTTPS origin without a trailing slash, e.g. https://chat.example.com.")
    if args.lan and password and context is None:
        raise ValueError("LAN passwords require HTTPS (--cert and --key). Use the loopback defaults for this PC.")
    hosts = {"localhost", "127.0.0.1"}
    if args.lan:
        hosts.update(socket.gethostbyname_ex(socket.gethostname())[2])
    from .transformer import choose_device

    choose_device(args.device)
    directory = valid_url(args.directory) if args.directory else ""
    if directory and not args.listed:
        raise ValueError("Select public listing to use a shared directory.")
    if directory and urlsplit(directory).scheme != "https" and urlsplit(directory).hostname not in ("localhost", "127.0.0.1"):
        raise ValueError("A remote directory needs an HTTPS reverse proxy to protect its publishing key.")
    if directory and not public and not args.lan and not args.internet and urlsplit(directory).hostname not in ("localhost", "127.0.0.1"):
        raise ValueError("Set an HTTPS guest link before listing this server in a remote directory.")
    directory_key = getpass.getpass("Directory publishing key: ") if directory else ""
    name = CONTACT.sub("[redacted]", (args.name or "NUMB server").strip())[:70] or "NUMB server"
    description = CONTACT.sub("[redacted]", (args.description or "").strip())[:220]
    with ExitStack() as stack:
        downloads = None
        if args.downloads:
            print("Preparing downloadable weights. Share only models trained on shareable data.", flush=True)
            downloads = build_downloads(models, Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="numb-share-"))))
        server = stack.enter_context(ShareServer(("0.0.0.0" if args.lan else "127.0.0.1", args.port),
                     models, args.device, name, description, args.room, password, hosts, public, context,
                     log_content=not args.quiet_content, downloads=downloads))
        if args.internet:
            from .tunnel import InternetTunnel, executable

            print("Opening the Internet tunnel…", flush=True)
            server.tunnel = stack.enter_context(InternetTunnel(executable(home), server.server_port, args.tunnel_protocol))
            public = server.tunnel.url
            server.origins[urlsplit(public).netloc] = public
            print(f"Internet guest link: {public}", flush=True)
            if generated:
                print(f"Guest password: {password}", flush=True)
        else:
            for url in sorted(set(server.origins.values())):
                print(f"Guest link: {url}", flush=True)
        print(f"{len(models)} model(s) · {'listed' if args.listed else 'unlisted'} · "
              f"{'password required' if password else 'open access'} · {'room enabled' if args.room else 'room off'} · "
              f"{'downloads enabled' if downloads else 'downloads off'}")
        print("Press Ctrl+C to stop accepting guests.", flush=True)
        stop = None
        if args.listed:
            url = public or next((url for host, url in server.origins.items() if not host.startswith(("localhost", "127."))),
                                 server.origins[f"127.0.0.1:{server.server_port}"])
            stop = announce(home, {"name": name, "description": description, "url": url, "password": bool(password),
                                   "room": args.room, "models": len(models), "downloads": bool(downloads)}, directory, directory_key)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if stop:
                stop()
    return 0
