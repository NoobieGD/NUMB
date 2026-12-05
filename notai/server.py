import argparse
import json
import mimetypes
import os
import secrets
import socket
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import APP_VERSION

from .assistant import install_assistant
from .config import ROOT, STARTER_ID
from .directory import local_servers
from .workshop import Workshop, training_options


UI = Path(__file__).with_name("ui")


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, port, workshop):
        super().__init__(("127.0.0.1", port), Handler)
        self.workshop = workshop
        self.key = secrets.token_urlsafe(34)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}"


class Handler(BaseHTTPRequestHandler):
    server_version = "NOTAI/1.0"

    def log_message(self, *_):
        pass

    def _send(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                         "connect-src 'self' https: http://localhost:* http://127.0.0.1:*; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def json(self, value, status=200):
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def permitted(self, api):
        if self.headers.get("Host") != self.server.host:
            self.json({"error": "Use the localhost URL printed by NOTAI."}, 403)
            return False
        if api and (self.headers.get("X-NOTAI-Key") != self.server.key or
                    self.headers.get("Origin") not in {None, self.server.url}):
            self.json({"error": "Refresh the NOTAI window."}, 403)
            return False
        return True

    def do_GET(self):
        parsed = urlsplit(self.path)
        path = parsed.path
        if not self.permitted(path.startswith("/api/")):
            return
        try:
            app = self.server.workshop
            api = {
                "/api/info": app.info, "/api/hardware": app.hardware, "/api/models": app.models,
                "/api/job": app.status, "/api/chats": app.chats, "/api/profiles": app.profiles,
                "/api/chat": lambda: app.chat(parse_qs(parsed.query).get("id", [""])[0]),
                "/api/servers": lambda: local_servers(app.home),
            }
            if path in api:
                self.json(api[path]())
                return
            filename = {"/": "index.html", "/style.css": "style.css", "/app.js": "app.js"}.get(path)
            if not filename:
                self.json({"error": "Page not found."}, 404)
                return
            data = (UI / filename).read_bytes()
            if filename == "index.html":
                data = data.replace(b"NOTAI_SESSION_KEY", self.server.key.encode("ascii"))
            self._send(200, data, mimetypes.guess_type(filename)[0] + "; charset=utf-8")
        except (ValueError, KeyError) as exc:
            self.json({"error": str(exc)}, 400)
        except Exception as exc:
            self.json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self):
        if not self.permitted(True):
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 250_000 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a JSON request smaller than 250 KB.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object.")
            app = self.server.workshop
            path = urlsplit(self.path).path
            if path == "/api/inspect":
                result = app.inspect(body)
            elif path == "/api/import-model":
                from .import_model import import_model
                result = {"id": import_model(app, body.get("folder", ""))}
            elif path == "/api/train":
                result = app.start(body, resume=body.get("resume"))
            elif path == "/api/stop":
                result = app.stop()
            elif path == "/api/respond":
                result = app.respond(body.get("chat_id"), body.get("model_id") or app.default_model(),
                                     body.get("prompt", ""), body.get("options", {}))
            elif path == "/api/respond-stream":
                self.stream_reply(app, body)
                return
            elif path == "/api/delete-chat":
                app.delete_chat(body.get("id"))
                result = {"ok": True}
            elif path == "/api/profile":
                result = app.profile(body.get("name", ""), body.get("system"))
            elif path == "/api/pick":
                process = subprocess.run([sys.executable, "-B", str(ROOT / "start.py"), "pick",
                                          str(body.get("initial", ""))], capture_output=True, encoding="utf-8",
                                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                if process.returncode:
                    raise ValueError("The native folder picker is unavailable. Paste a folder path into the field.")
                result = {"folder": process.stdout.strip()}
            else:
                self.json({"error": "Endpoint not found."}, 404)
                return
            self.json(result)
        except (ValueError, TypeError, KeyError) as exc:
            self.json({"error": str(exc)}, 400)
        except Exception as exc:
            self.json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def stream_reply(self, app, body):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        connected = True

        def emit(kind, value):
            nonlocal connected
            if connected:
                try:
                    self.wfile.write((json.dumps({"kind": kind, "value": value}, ensure_ascii=False) + "\n").encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    connected = False

        try:
            emit("status", "Reading your message…")
            chat = app.respond(body.get("chat_id"), body.get("model_id") or app.default_model(),
                               body.get("prompt", ""), body.get("options", {}), emit)
        except Exception as exc:
            emit("error", str(exc))
        else:
            emit("done", chat)


def pick(initial):
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        start = Path(initial).expanduser()
        print(filedialog.askdirectory(initialdir=str(start if start.is_dir() else ROOT / "my-data"), parent=root))
    finally:
        root.destroy()


def argument_parser():
    parser = argparse.ArgumentParser(description=f"NUMB {APP_VERSION} local language model workshop")
    parser.add_argument("--home", default=os.environ.get("NOTAI_HOME", str(ROOT / ".notai")), help="model and chat storage folder")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765, help="use 0 for an available port")
    serve.add_argument("--no-browser", action="store_true")
    host = commands.add_parser("host", help="share saved Transformers with guests")
    host.add_argument("--models", "--model", dest="model", help="comma-separated model folder IDs")
    host.add_argument("--port", type=int, default=8770)
    host.add_argument("--name")
    host.add_argument("--description")
    host.add_argument("--lan", action="store_true")
    host.add_argument("--internet", action="store_true", help="create a temporary public HTTPS guest link")
    host.add_argument("--tunnel-protocol", choices=["http2", "quic"], default="http2")
    host.add_argument("--listed", action="store_true")
    host.add_argument("--room", action="store_true")
    host.add_argument("--setup", action="store_true", help="ask for the server settings interactively")
    host.add_argument("--public-origin")
    host.add_argument("--directory", help="announce a listed server to this directory URL")
    host.add_argument("--cert")
    host.add_argument("--key")
    host.add_argument("--no-password", action="store_true")
    host.add_argument("--quiet-content", action="store_true", help="log activity without guest messages or model replies")
    host.add_argument("--downloads", action="store_true", help="allow authenticated guests to download inference weights")
    host.add_argument("--allow-custom", action="store_true")
    host.add_argument("--device", choices=["cpu", "cuda", "mps", "xpu", "directml"], default="cpu")
    directory = commands.add_parser("directory", help="run a shared server directory")
    directory.add_argument("--port", type=int, default=8771)
    directory.add_argument("--lan", action="store_true")
    for name in ("scan", "train"):
        command = commands.add_parser(name)
        command.add_argument("--preset", choices=["starter", "workshop", "custom", "mixed"], default="starter")
        command.add_argument("--data-format", choices=["auto", "text", "discord"])
        command.add_argument("--folder", action="append", help="training folder, repeat for more folders")
        command.add_argument("--validation-folder", action="append", help="held-out folder, repeat for more folders")
        command.add_argument("--streaming", action="store_true", help="stream large .txt corpora in bounded batches")
        command.add_argument("--train-mib", type=int, default=0, help="streamed training limit, 0 for all")
        command.add_argument("--validation-mib", type=int, default=0, help="streamed validation limit, 0 for all")
        command.add_argument("--max-mib", type=int, default=8)
    train = commands.choices["train"]
    train.add_argument("--size", choices=["Tiny", "Small", "Oeuvre", "Ode", "Parable"], default="Small")
    train.add_argument("--engine", choices=["statistical", "transformer"], default="statistical")
    train.add_argument("--name", default="")
    train.add_argument("--device", choices=["auto", "cpu", "cuda", "mps", "xpu", "directml"], default="auto")
    train.add_argument("--device-index", type=int, default=-1)
    train.add_argument("--architecture", choices=["transformer", "gru", "lstm", "wavenet", "ssm"], default="transformer")
    for field in ("width", "layers", "context", "vocab", "heads", "kernel", "state-size"):
        train.add_argument("--" + field, type=int)
    train.add_argument("--dropout", type=float)
    train.add_argument("--untied", dest="tied", action="store_false")
    train.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    train.add_argument("--warmup", type=int, default=0)
    train.add_argument("--tf32", action="store_true", help="allow TF32 matrix math on supported CUDA GPUs")
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--lr", type=float, default=.0008)
    train.add_argument("--batch", type=int, default=0)
    train.add_argument("--validation", type=int, default=10)
    train.add_argument("--steps", type=int, default=0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--resume")
    train.add_argument("--initialization", choices=["scratch", "starter"], default="scratch")
    train.add_argument("--no-index-passages", dest="index_passages", action="store_false")
    train.add_argument("--validate-every", type=int, default=1)
    train.add_argument("--validation-batches", type=int, default=0)
    train.add_argument("--checkpoint-every", type=int, default=1)
    train.add_argument("--patience", type=int, default=0)
    train.add_argument("--weight-decay", type=float, default=.04)
    train.add_argument("--clip-norm", type=float, default=1)
    train.add_argument("--optimizer", choices=["auto", "standard", "fused"], default="auto")
    chat = commands.add_parser("chat")
    chat.add_argument("prompt")
    chat.add_argument("--model")
    chat.add_argument("--device", choices=["auto", "cpu", "cuda", "mps", "xpu", "directml"], default="auto")
    chat.add_argument("--device-index", type=int, default=-1)
    chat.add_argument("--threads", type=int, default=4)
    chat.add_argument("--cpu-fallback", action="store_true")
    chat.add_argument("--chat-id")
    chat.add_argument("--system")
    chat.add_argument("--effort", choices=["Low", "Medium", "High", "Max"], default="Medium")
    chat.add_argument("--mode", choices=["Grounded", "Hybrid", "Guided", "Generate"], default="Generate")
    chat.add_argument("--chat-engine", choices=["assistant", "trained", "smart", "statistical"], default="trained")
    chat.add_argument("--alteration", type=int, help="maximum percentage of word changes in editor mode")
    chat.add_argument("--max-tokens", type=int, default=160)
    chat.add_argument("--seed", type=int)
    commands.add_parser("models")
    commands.add_parser("hardware")
    importer = commands.add_parser("import-weights", help="import downloaded inference weights")
    importer.add_argument("file", type=Path)
    importer.add_argument("--name", default="Downloaded model")
    legacy = commands.add_parser("import-model", help="copy an older saved NOTAI or NUMB model folder")
    legacy.add_argument("folder", type=Path)
    commands.add_parser("init")
    commands.add_parser("install-assistant", help="download and verify the optional local chat model")
    picker = commands.add_parser("pick", help="open the native folder picker")
    picker.add_argument("initial", nargs="?", default="")
    return parser


def main():
    args = argument_parser().parse_args()
    if args.command == "pick":
        pick(args.initial)
        return 0
    if args.command in {"host", "directory"}:
        try:
            if args.command == "host":
                from .hosting import share
                return share(args)
            from .directory import serve_directory
            return serve_directory(args)
        except (ValueError, OSError, RuntimeError, EOFError, ImportError) as exc:
            if args.command == "host":
                from .hosting import safe_console
                print("NUMB: " + safe_console(str(exc)), file=sys.stderr)
            else:
                print(f"NUMB: {exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 0
    app = Workshop(args.home)
    options = {key: value for key, value in vars(args).items() if value is not None}
    for key in ("folder", "validation_folder"):
        if key in options:
            options[key] = "\n".join(options[key])
    if args.command == "scan" and (options.get("validation_folder") or options.get("streaming")
                                    or options.get("data_format") in {"auto", "discord"}):
        options["engine"] = "transformer"
    try:
        if args.command in (None, "serve"):
            if not (app.models_dir / STARTER_ID / "model.json").is_file():
                print("Building the NOTAI Starter model from the bundled training examples…", flush=True)
            app.bootstrap()
            try:
                server = LocalServer(getattr(args, "port", 8765), app)
            except OSError:
                server = LocalServer(0, app)
            with server:
                print(f"NUMB {APP_VERSION} is ready at {server.url}", flush=True)
                print("Keep this window open. Press Ctrl+C to exit.", flush=True)
                if not getattr(args, "no_browser", False):
                    threading.Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    app.finish_stopping()
                finally:
                    app.assistant.close()
            return 0
        if args.command == "install-assistant":
            install_assistant(app.assistant.directory)
            return 0
        if args.command == "import-weights":
            from .weights import import_weights
            print("Imported model " + import_weights(app, args.file, args.name))
            return 0
        if args.command == "import-model":
            from .import_model import import_model
            print("Imported model " + import_model(app, args.folder))
            return 0
        if args.command == "train":
            app.start(training_options(options), resume=args.resume)
            previous = ""
            while True:
                state = app.status()
                if state["message"] != previous:
                    print(state["message"], flush=True)
                    previous = state["message"]
                if state["status"] not in {"running", "stopping"}:
                    print(f"{state['status']} · model ID {state['id']}")
                    return 0 if state["status"] == "finished" else 1
                try:
                    app.cancel.wait(.15)
                except KeyboardInterrupt:
                    app.stop()
        if args.command in {"models", "init", "chat"}:
            app.bootstrap()
        if args.command == "init":
            print(f"Starter Library is ready in {app.home}")
            return 0
        if args.command == "chat":
            result = app.respond(args.chat_id, args.model or app.default_model(), args.prompt, options)
            reply = result["messages"][-1]
            print(f"{reply['details']['model']}\n\n{reply['text']}\n\nChat ID: {result['id']}")
            for source in reply["details"]["sources"]:
                print(f"- {source['path']} · {source['title']}")
            return 0
        result = {"scan": lambda: app.inspect(options), "hardware": app.hardware, "models": app.models}
        print(json.dumps(result[args.command](), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"NOTAI: {exc}", file=sys.stderr)
        return 1
