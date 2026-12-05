import contextlib
import copy
import hashlib
import importlib.util
import json
import re
import random
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from . import VERSION
from .assistant import MODEL_NAME, LocalAssistant, clip
from .config import (ARCHITECTURES, BASE_STYLE, CPU_THREADS, DEFAULT_ALTERATION, EFFORTS, NEURAL_FORMAT, NEURAL_SIZES,
                     BUNDLED_STARTER_IDS, NEURAL_STARTER_ID, ROOT, SIZES, STARTER_BUNDLE,
                     STARTER_ID, model_name, network_config, parameter_budget)
from .conversation import arithmetic_answer, missing_material, prompt_context, prompt_keywords, relevant_passages
from .corpus import Corpus, scan, source_roots
from .decoding import alteration_percent, clean_reply, edit_words, reply_shape, reply_words
from .fluency import complete_draft, draft_fluency
from .stream_data import stream_splits
from .lexical import (apply_prefix, build_index, draft_score, format_draft, lexical_drafts, open_index,
                      preferences, rank_passages, terms)
from .native import focus, grounded_reply, key_terms, nearby_context, reason_about_order, remembered_fact, search, sentences, summarize


MODEL_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
TORCH_GATE = threading.Lock()


def checkpoint_format(record):
    if "merges" in record and record.get("format") in (None, NEURAL_FORMAT):
        return NEURAL_FORMAT
    if "pieces" in record and not record.get("format"):
        return "legacy"
    raise ValueError("This checkpoint has an unsupported tokenizer. Choose NOTAI Neural Starter or another saved model.")


def bounded(values, key, default, low, high, cast=int):
    try:
        value = cast(values.get(key, default))
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{key} must be a number from {low} to {high}.") from None
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}.")
    return value


def choice(values, key, default, allowed):
    value = str(values.get(key, default))
    if value not in allowed:
        raise ValueError(f"Unknown {key}: {value}")
    return value


def training_options(values):
    size = choice(values, "size", "Small", SIZES)
    network = values.get("network")
    if "network" not in values:
        network = {name: values[name] for name in ("architecture", "width", "layers", "context", "vocab",
                   "dropout", "heads", "kernel", "state_size", "tied") if name in values}
    return {
        "size": size,
        "network": network_config(size, network),
        "engine": choice(values, "engine", "statistical", {"statistical", "transformer"}),
        "preset": choice(values, "preset", "starter", {"starter", "workshop", "custom", "mixed"}),
        "data_format": choice(values, "data_format", "auto", {"auto", "text", "discord"}),
        "folder": str(values.get("folder", "")).strip(),
        "validation_folder": str(values.get("validation_folder", "")).strip(),
        "streaming": bool(values.get("streaming", False)),
        "train_mib": bounded(values, "train_mib", 0, 0, 10**9),
        "validation_mib": bounded(values, "validation_mib", 0, 0, 10**9),
        "name": str(values.get("name", "")).strip()[:70],
        "device": choice(values, "device", "auto", {"auto", "cpu", "cuda", "mps", "xpu", "directml"}),
        "device_index": bounded(values, "device_index", -1, -1, 63),
        "tf32": values.get("tf32") is True,
        "workers": bounded(values, "workers", min(CPU_THREADS, 4), 1, 64),
        "epochs": bounded(values, "epochs", 8, 1, 100000),
        "lr": bounded(values, "lr", .0008, .000001, .1, float),
        "batch": bounded(values, "batch", 0, 0, 1024),
        "schedule": choice(values, "schedule", "constant", {"constant", "cosine"}),
        "warmup": bounded(values, "warmup", 0, 0, 1000000),
        "validation": bounded(values, "validation", 10, 0, 50),
        "steps": bounded(values, "steps", 0, 0, 10000000),
        "seed": bounded(values, "seed", 42, 0, 2**32 - 1),
        "max_mib": bounded(values, "max_mib", 8, 1, 256),
        "mixed_precision": bool(values.get("mixed_precision", True)),
        "initialization": choice(values, "initialization", "scratch", {"scratch", "starter"}),
        "index_passages": bool(values.get("index_passages", True)),
        "validate_every": bounded(values, "validate_every", 1, 1, 1000),
        "validation_batches": bounded(values, "validation_batches", 0, 0, 1000000),
        "checkpoint_every": bounded(values, "checkpoint_every", 1, 1, 1000),
        "patience": bounded(values, "patience", 0, 0, 1000),
        "weight_decay": bounded(values, "weight_decay", .04, 0, 1, float),
        "clip_norm": bounded(values, "clip_norm", 1, .01, 100, float),
        "optimizer": choice(values, "optimizer", "auto", {"auto", "standard", "fused"}),
    }


def chat_options(values):
    seed = values.get("seed")
    system = str(values.get("system", BASE_STYLE))[:8000]
    if system == "Use clear, conversational language. Include examples when helpful.":
        system = BASE_STYLE
    return {
        "context_match": choice(values, "context_match", "auto", {"auto", "closest"}),
        "system": system,
        "effort": choice(values, "effort", "Medium", EFFORTS),
        "mode": choice(values, "mode", "Generate", {"Hybrid", "Grounded", "Guided", "Generate"}),
        "chat_engine": choice(values, "chat_engine", "trained", {"auto", "smart", "assistant", "trained", "statistical"}),
        "alteration": bounded(values, "alteration", DEFAULT_ALTERATION, 0, 100),
        "editor_follow_prompt": bool(values.get("editor_follow_prompt", True)),
        "history": bool(values.get("history", True)),
        "force_reply": values.get("force_reply") is True,
        "temperature": bounded(values, "temperature", .25, 0, 2, float),
        "top_k": bounded(values, "top_k", 32, 1, 256),
        "max_tokens": bounded(values, "max_tokens", 160, 12, 768),
        "seed": secrets.randbits(32) if seed in ("", None) else bounded(values, "seed", 42, 0, 2**32 - 1),
        "device": choice(values, "device", "auto", {"auto", "cpu", "cuda", "mps", "xpu", "directml"}),
        "device_index": bounded(values, "device_index", -1, -1, 63),
        "threads": bounded(values, "threads", min(CPU_THREADS, 4), 1, 64),
        "cpu_fallback": values.get("cpu_fallback") is True,
    }


def write_json(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    staging.replace(path)


def split_passages(passages, percent, seed):
    shuffled = list(passages)
    rng = random.Random(seed)
    if not percent or len(shuffled) < 5:
        rng.shuffle(shuffled)
        return shuffled, []
    wanted = min(len(shuffled) - 1, max(1, round(len(shuffled) * percent / 100)))
    if not any(item.dialogue_block is not None or item.conversation_group is not None for item in shuffled):
        rng.shuffle(shuffled)
        return shuffled[wanted:], shuffled[:wanted]
    blocks = {}
    for index, item in enumerate(shuffled):
        if item.conversation_group is not None:
            key = (item.source, "messages", item.conversation_group)
        elif item.dialogue_block is not None:
            key = (item.source, "discord", item.dialogue_block)
        else:
            key = index
        blocks.setdefault(key, []).append(item)
    groups = list(blocks.values())
    rng.shuffle(groups)
    split = 0
    valid = []
    while len(valid) < wanted and split < len(groups) - 1:
        valid.extend(groups[split])
        split += 1
    return [item for group in groups[split:] for item in group], valid


class Workshop:
    def __init__(self, home):
        self.home = Path(home).expanduser().resolve()
        self.models_dir = self.home / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.home / "workshop.sqlite3"
        self.assistant = LocalAssistant(self.home / "assistant")
        self.guard = threading.RLock()
        self.chat_gate = threading.Lock()
        self.cancel = threading.Event()
        self.job = {"status": "idle", "logs": [], "metrics": []}
        self.worker = None
        self.loaded = None
        self._hardware = None
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY, title TEXT NOT NULL, updated REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, chat_id TEXT REFERENCES chats(id) ON DELETE CASCADE,
                                                    role TEXT NOT NULL, text TEXT NOT NULL, details TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id, id);
                CREATE TABLE IF NOT EXISTS profiles(name TEXT PRIMARY KEY, system TEXT NOT NULL);
            """)

    @contextlib.contextmanager
    def db(self):
        with contextlib.closing(sqlite3.connect(self.db_path, timeout=15)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db

    def hardware(self):
        with self.guard:
            if self._hardware is not None:
                return self._hardware
        result = {"threads": CPU_THREADS, "torch": "", "cuda": "", "mps": False}
        if importlib.util.find_spec("torch"):
            try:
                from .transformer import hardware
                result.update(hardware())
            except (ImportError, OSError, RuntimeError) as exc:
                result["torch_error"] = str(exc)
        with self.guard:
            self._hardware = result
        return result

    def bootstrap(self):
        path = self.models_dir / STARTER_ID
        if not (path / "corpus.sqlite3").is_file() or not (path / "model.json").is_file():
            options = training_options({"size": "Small", "name": "NOTAI Starter", "workers": min(CPU_THREADS, 4)})
            self.start(options, identifier=path.name, background=False)
            state = self.status()
            if state["status"] != "finished":
                raise RuntimeError(state.get("message", "The starter model could not be initialized."))
        files = ("corpus.sqlite3", "latest.pt", "model.json")
        installed = self.path(NEURAL_STARTER_ID)
        bundle = STARTER_BUNDLE
        if not all((installed / filename).is_file() for filename in files) and all(
                (bundle / filename).is_file() for filename in files):
            manifest = json.loads((bundle / "model.json").read_text(encoding="utf-8"))
            if manifest.get("id") != NEURAL_STARTER_ID:
                identifier = manifest.get("id")
                if identifier not in BUNDLED_STARTER_IDS:
                    return
                installed = self.path(identifier)
                if all((installed / filename).is_file() for filename in files):
                    return
            installed.mkdir(exist_ok=True)
            for filename in files:
                target = installed / filename
                staging = target.with_suffix(target.suffix + ".copying")
                shutil.copyfile(bundle / filename, staging)
                staging.replace(target)

    def neural_ready(self):
        return importlib.util.find_spec("torch") is not None and self.neural_starter() is not None

    def neural_starter(self):
        return next((identifier for identifier in BUNDLED_STARTER_IDS
                     if (self.path(identifier) / "latest.pt").is_file()
                     and (self.path(identifier) / "model.json").is_file()), None)

    def default_model(self):
        return self.neural_starter() if self.neural_ready() else STARTER_ID

    def info(self):
        starter = self.manifest(self.neural_starter()) if self.neural_ready() else None
        return {"version": VERSION, "architectures": ARCHITECTURES,
                "starter_network": network_config(starter["size"], starter.get("network") or
                                                   starter.get("options", {}).get("network")) if starter else None,
                "sizes": {size: {**spec, "params": parameter_budget(spec)}
                                              for size, spec in NEURAL_SIZES.items()},
                "efforts": EFFORTS, "base_system": BASE_STYLE, "default_alteration": DEFAULT_ALTERATION,
                "data_folder": str(ROOT / "my-data"),
                "threads": CPU_THREADS, "torch_found": importlib.util.find_spec("torch") is not None,
                "assistant": {"available": self.assistant.available, "model": MODEL_NAME},
                "default_model": self.default_model(), "neural_ready": self.neural_ready()}

    def path(self, identifier):
        identifier = str(identifier)
        if not MODEL_ID.fullmatch(identifier):
            raise ValueError("Invalid model ID.")
        return self.models_dir / identifier

    def manifest(self, identifier):
        path = self.path(identifier) / "model.json"
        if not path.is_file():
            raise ValueError("No matching model was found.")
        return json.loads(path.read_text(encoding="utf-8"))

    def models(self):
        records = []
        for path in self.models_dir.glob("*/model.json"):
            try:
                record = self.manifest(path.parent.name)
                file = path.parent / ("latest.pt" if record["engine"] == "transformer" else "corpus.sqlite3")
                if (path.parent / "corpus.sqlite3").is_file() and file.is_file():
                    records.append({**record, "disk_bytes": file.stat().st_size})
            except (ValueError, OSError, KeyError):
                continue
        default = self.default_model()
        return sorted(records, key=lambda x: (x["id"] != default, -x["updated"]))

    def inspect(self, values):
        opts = training_options(values)
        if opts["streaming"]:
            train, val = stream_splits(opts, lambda: False)
            return {**train.summary(), "validation": val.summary() if val else None}
        value, validation = self.scan_splits(opts)
        return {**value.summary(), "validation": validation.summary() if validation else None,
                "preview": [{"source": p.source, "text": p.text[:480], "question": p.question}
                            for p in value.passages[:4]]}

    def scan_splits(self, options, cancelled=lambda: False, report=lambda **_: None):
        separate = options["validation_folder"]
        if separate:
            if options["engine"] != "transformer":
                raise ValueError("Choose the Transformer engine to measure validation loss.")
            for _, train in source_roots(options["preset"], options["folder"]):
                for _, held_out in source_roots("custom", separate):
                    if train == held_out or train in held_out.parents or held_out in train.parents:
                        raise ValueError("Training and validation folders must be separate, with neither inside the other.")
        prompt_format = options["data_format"] if options["engine"] == "transformer" else "text"
        corpus = scan(options["preset"], options["folder"], options["max_mib"], cancelled,
                      lambda count: report(message=f"Read {count:,} training files"), data_format=prompt_format)
        if not separate:
            return corpus, None
        report(message="Scanning validation folders")
        validation = scan("custom", separate, options["max_mib"], cancelled,
                          lambda count: report(message=f"Read {count:,} validation files"), data_format=prompt_format)

        def passage_key(p):
            return " ".join(p.text.casefold().split())

        train_text = {passage_key(p) for p in corpus.passages}
        held_out = []
        for p in validation.passages:
            if cancelled():
                raise InterruptedError("Scan stopped.")
            if passage_key(p) not in train_text:
                held_out.append(p)
        duplicates = len(validation.passages) - len(held_out)
        validation.passages = held_out
        if duplicates:
            validation.skipped.append({"path": "Validation", "reason": f"Removed {duplicates:,} passages also in training"})
        if not held_out:
            raise ValueError("The validation folders need readable text that is separate from the training text.")
        return corpus, validation

    def status(self):
        with self.guard:
            return copy.deepcopy(self.job)

    def update(self, message=None, metric=None, **fields):
        with self.guard:
            if fields.get("total") and not self.job.get("total"):
                fields["steps_started"] = time.time()
            self.job.update(fields)
            if metric:
                self.job["metrics"].append(metric)
            if message and message != self.job.get("message"):
                self.job["message"] = message
                self.job["logs"] = [*self.job["logs"], message][-80:]

    def start(self, options, resume=None, identifier=None, background=True):
        options = training_options(options)
        with self.guard:
            if self.job["status"] in {"running", "stopping"}:
                raise ValueError("A training run is already active.")
            if resume:
                if resume in BUNDLED_STARTER_IDS:
                    raise ValueError("Fine-tune a new copy of the bundled decoder from the Train view.")
                old = self.manifest(resume)
                if old.get("inference_only"):
                    raise ValueError("Downloaded inference weights do not include optimizer state for resuming training.")
                if old["engine"] != "transformer" or not (self.path(resume) / "latest.pt").is_file():
                    raise ValueError("Resume requires a saved neural checkpoint.")
                original = old["options"]
                for key in ("preset", "folder", "max_mib", "engine", "size", "name", "validation"):
                    options[key] = original[key]
                options["split_seed"] = original.get("split_seed", original["seed"])
                options["validation_folder"] = original.get("validation_folder", "")
                for key in ("streaming", "train_mib", "validation_mib"):
                    options[key] = original.get(key, options[key] if key != "streaming" else False)
                options["initialization"] = original.get("initialization", "scratch")
                options["data_format"] = original.get("data_format", "text")
                options["index_passages"] = original.get("index_passages", True)
                options["network"] = network_config(original["size"], old.get("network") or original.get("network"))
                identifier = resume
            if options["streaming"] and options["data_format"] == "discord":
                raise ValueError("Turn off streaming to train on Discord reply pairs.")
            if options["data_format"] == "discord" and options["engine"] != "transformer":
                raise ValueError("Select the neural engine for Discord reply training.")
            if options["engine"] == "transformer" and not importlib.util.find_spec("torch"):
                raise ValueError("Install PyTorch to use the neural engine. See README.md.")
            if options["engine"] == "transformer" and options["initialization"] == "starter" and not resume:
                if options["size"] != "Small" or not self.neural_ready():
                    raise ValueError("The bundled Starter is a Small model. Choose Small to fine-tune it.")
                starter = self.manifest(self.neural_starter())
                original_shape = network_config(starter["size"], starter.get("network") or
                                                starter.get("options", {}).get("network"))
                if options["network"] != original_shape:
                    raise ValueError("Starting weights must match the Starter architecture. Use random weights for a different shape.")
            identifier = identifier or f"{options['size'].lower()}-{uuid.uuid4().hex[:8]}"
            self.cancel.clear()
            self.job = {"status": "running", "id": identifier, "started": time.time(), "done": 0, "total": 0,
                        "message": "Preparing training run", "logs": [], "metrics": []}
        args = (identifier, options, bool(resume))
        if background:
            self.worker = threading.Thread(target=self._train, args=args, name="notai-train", daemon=True)
            self.worker.start()
        else:
            self._train(*args)
        return self.status()

    def stop(self):
        with self.guard:
            if self.job["status"] == "running":
                self.cancel.set()
                self.update(message="Stopping at the next safe point", status="stopping")
            return self.status()

    def finish_stopping(self):
        state = self.stop()
        if state["status"] == "stopping" and self.worker:
            self.worker.join()

    def _train(self, identifier, options, resumed):
        model_dir = self.path(identifier)
        index = model_dir / "corpus.sqlite3"
        staging = model_dir / "corpus.building"
        checkpoint = model_dir / "latest.pt"
        cancelled = self.cancel.is_set
        try:
            self.update(message="Scanning training folders")
            streams = None
            if options["streaming"]:
                streams = stream_splits(options, cancelled)
                fingerprint = hashlib.sha256(":".join(item.fingerprint for item in streams if item).encode()).hexdigest()
                corpus = streams[0].references() if not resumed else Corpus([], [], [], fingerprint)
                corpus.fingerprint = fingerprint
                validation_corpus = None
                summary = streams[0].summary()
                summary["reference_passages"] = len(corpus.passages)
                if streams[1]:
                    summary["validation"] = streams[1].summary()
            else:
                corpus, validation_corpus = self.scan_splits(options, cancelled, self.update)
                summary = corpus.summary()
            if validation_corpus is not None:
                summary["validation"] = validation_corpus.summary()
            if options["data_format"] == "discord" and not summary.get("discord_pairs"):
                raise ValueError("No Discord reply pairs found. Use an export with [DD/MM/YYYY HH:MM] name: message.")
            if not streams and not corpus.passages:
                raise ValueError("The selected corpus has no readable text.")
            model_dir.mkdir(exist_ok=True)
            neural = options["engine"] == "transformer"
            record = self.manifest(identifier) if resumed else {
                "id": identifier, "name": options["name"] or model_name(options["size"]),
                "model": model_name(options["size"]), "options": options, "size": options["size"],
                "engine": options["engine"], "corpus": summary, "metrics": [], "created": time.time()}
            if not resumed:
                staging.unlink(missing_ok=True)
                indexed = corpus if not neural or options["index_passages"] else Corpus([], [], [], corpus.fingerprint)
                self.update(message=f"Building search index for {len(indexed.passages):,} passages", corpus=summary)
                order = 0 if neural else SIZES[options["size"]]["order"]
                if not neural:
                    self.update(device_used=f"CPU · up to {options['workers']} workers")
                record["transitions"] = build_index(staging, indexed, order, options["workers"], cancelled, self.update)
                if cancelled():
                    raise InterruptedError("Training stopped.")
                staging.replace(index)

            def save(metric=None):
                if metric:
                    record["metrics"].append(metric)
                record["options"] = options
                record["updated"] = time.time()
                state = self.status()
                for key in ("device_used", "params", "vocab", "precision", "validation_passages", "train_sequences", "batch_used",
                            "architecture", "network", "best_epoch", "best_val_loss"):
                    if key in state:
                        record[key] = state[key]
                write_json(model_dir / "model.json", record)

            if neural:
                self.update(message="Preparing Transformer and tokenizer")
                while not TORCH_GATE.acquire(timeout=.2):
                    if cancelled():
                        raise InterruptedError("Training stopped.")
                restore_precision = None
                try:
                    self.loaded = None
                    import torch
                    from .transformer import choose_device

                    selected = choose_device(options["device"], options["device_index"])
                    if selected.type == "cuda":
                        restore_precision = torch.get_float32_matmul_precision()
                        torch.set_float32_matmul_precision("high" if options["tf32"] else "highest")

                    saved_format = checkpoint_format(torch.load(checkpoint, map_location="cpu", weights_only=True)) if resumed else NEURAL_FORMAT
                    if saved_format != NEURAL_FORMAT:
                        from .transformer import train

                        train(checkpoint, corpus, options, self.update, cancelled, save, checkpoint)
                    else:
                        from .neural import examples, fit
                        split = options.setdefault("split_seed", options["seed"])
                        passages, held_out = split_passages(
                            corpus.passages, options["validation"] if validation_corpus is None else 0, split)
                        training = list(examples(passages, split))
                        validation = list(examples(validation_corpus.passages if validation_corpus is not None
                                                   else held_out, split))
                        fingerprint = corpus.fingerprint
                        if validation_corpus is not None:
                            fingerprint = hashlib.sha256(f"{fingerprint}:{validation_corpus.fingerprint}".encode()).hexdigest()
                        warm = (self.path(self.neural_starter()) / "latest.pt"
                                if options["initialization"] == "starter" and not resumed else None)
                        fit(checkpoint, training, validation, options, self.update, cancelled, save, fingerprint,
                            checkpoint if resumed else None, warm, streams=streams,
                            dialogue=bool(summary.get("discord_pairs")))
                finally:
                    if restore_precision is not None:
                        torch.set_float32_matmul_precision(restore_precision)
                    TORCH_GATE.release()
            else:
                save()
            final_status, final_message = "finished", f"Saved {record['name']}"
        except InterruptedError as exc:
            final_status, final_message = "cancelled", str(exc)
        except Exception as exc:
            final_status, final_message = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            try:
                staging.unlink(missing_ok=True)
                if model_dir.exists() and not (model_dir / "model.json").exists():
                    for artifact in (index, checkpoint, model_dir / "best.pt"):
                        artifact.unlink(missing_ok=True)
                    model_dir.rmdir()
            except OSError as exc:
                final_message += f" · Temporary file cleanup: {exc}"
            self.update(message=final_message, status=final_status, finished=time.time())

    def chats(self):
        with self.db() as db:
            return list(map(dict, db.execute("SELECT id, title, updated FROM chats ORDER BY updated DESC")))

    def chat(self, identifier):
        with self.db() as db:
            row = db.execute("SELECT id, title FROM chats WHERE id=?", (identifier,)).fetchone()
            if not row:
                raise ValueError("Chat was not found.")
            messages = [{**dict(msg), "details": json.loads(msg["details"])} for msg in db.execute(
                "SELECT role, text, details FROM messages WHERE chat_id=? ORDER BY id", (identifier,))]
            return {**dict(row), "messages": messages}

    def delete_chat(self, identifier):
        with self.chat_gate, self.db() as db:
            db.execute("DELETE FROM chats WHERE id=?", (identifier,))

    def profiles(self):
        with self.db() as db:
            return list(map(dict, db.execute("SELECT name, system FROM profiles ORDER BY name COLLATE NOCASE")))

    def profile(self, name, system=None):
        name = str(name).strip()[:55]
        if not name:
            raise ValueError("Enter a profile name.")
        with self.db() as db:
            if system is None:
                db.execute("DELETE FROM profiles WHERE name=?", (name,))
            else:
                db.execute("INSERT INTO profiles VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET system=excluded.system",
                           (name, str(system)[:8000]))
        return self.profiles()

    def respond(self, identifier, model_id, prompt, raw_options, emit=None):
        prompt = str(prompt).strip()
        if not prompt or len(prompt) > 16000:
            raise ValueError("Enter a message between 1 and 16,000 characters.")
        opts = chat_options(raw_options)
        record = self.manifest(model_id)
        with self.chat_gate:
            history = self.chat(identifier)["messages"] if identifier else []
            if opts["mode"] == "Generate" or opts["chat_engine"] == "smart" and opts["mode"] != "Grounded":
                # Older chats may contain pasted corpus passages or failed drafts.
                # Keep those visible in the chat without feeding them back to the model.
                history = [turn for turn in history if turn["role"] == "user" or (
                    not turn["details"].get("needs_context")
                    and not turn["details"].get("sources")
                    and not turn["details"].get("context_sources")
                    and (opts["chat_engine"] == "assistant"
                         or turn["details"].get("generator_id") == record["id"]
                         and turn["details"].get("decoding") in {"checked", "edited"})
                )]
            started = time.monotonic()
            reply = self.make_reply(record, prompt, history[-8:] if opts["history"] else [], opts, emit)
            named = (self.manifest(reply["generator_id"]) if reply.get("generator_id") and
                     reply["generator_id"] != record["id"] else record)
            label = (f"NUMB Local Assistant [{opts['effort']}]" if reply.get("assistant_model")
                     else f"{named.get('model') or model_name(named['size'])} [{opts['effort']}]")
            display_name = named.get("name")
            if reply.get("assistant_model") and opts["chat_engine"] == "assistant":
                display_name = None
            reply.update(model=label, model_id=named["id"], model_display_name=display_name,
                         seed=opts["seed"], mode=opts["mode"],
                         seconds=round(time.monotonic() - started, 3))
            new_id = identifier or uuid.uuid4().hex
            now = time.time()
            with self.db() as db:
                if not identifier:
                    title = " ".join(prompt.split())
                    db.execute("INSERT INTO chats VALUES (?, ?, ?)", (new_id, title[:56] + ("…" if len(title) > 56 else ""), now))
                else:
                    db.execute("UPDATE chats SET updated=? WHERE id=?", (now, new_id))
                db.executemany("INSERT INTO messages(chat_id, role, text, details) VALUES (?, ?, ?, ?)", (
                    (new_id, "user", prompt, "{}"),
                    (new_id, "assistant", reply["text"], json.dumps({key: value for key, value in reply.items()
                                                                    if key != "text"}, ensure_ascii=False))))
            return self.chat(new_id)

    def make_reply(self, record, prompt, history, opts, emit=None):
        if opts["chat_engine"] == "smart" and opts["mode"] != "Grounded":
            if record["engine"] != "transformer":
                raise ValueError("Select a NOTAI Transformer checkpoint for draft editing.")
            draft = self.neural_reply(record, record, prompt, history, {**opts, "mode": "Generate"},
                                      emit, keep_draft=True)
            return self.edit_reply(record, prompt, history, draft, opts, emit)
        forced = None
        # Generate means prompt + conversation + learned weights only. Never fetch
        # passages (including the bundled Starter corpus) or substitute a quote.
        if opts["context_match"] == "closest" and opts["mode"] != "Generate":
            forced = self.closest_reference(record, prompt, history, opts)
            if forced[0] and (opts["mode"] == "Grounded" or opts["chat_engine"] == "statistical"):
                return self.closest_answer(forced)
            if not forced[0]:
                forced = None
        if opts["mode"] != "Grounded" and opts["chat_engine"] in {"trained", "auto"}:
            if record["engine"] == "transformer":
                generator = record
            elif self.neural_ready():
                generator = self.manifest(self.neural_starter())
            else:
                generator = None
            if generator:
                return self.neural_reply(record, generator, prompt, history, opts, emit, forced)
            raise ValueError("Generative chat needs PyTorch and a trained NOTAI Transformer. See README.md.")
        if opts["mode"] != "Grounded" and opts["chat_engine"] == "statistical" and record["engine"] != "statistical":
            raise ValueError("Choose a statistical checkpoint to use the Statistical engine.")
        use_assistant = opts["mode"] != "Grounded" and opts["chat_engine"] == "assistant"
        if use_assistant and opts["mode"] == "Generate":
            return self.assistant_reply(prompt, history, [], opts, emit)
        if not forced and missing_material(prompt, history):
            return {"text": "Yes. Paste the questions here and I’ll answer them one at a time.",
                    "sources": [], "looked_at": 0, "drafts": 0, "method": "Clarification"}
        if not forced and opts["mode"] == "Hybrid" and (computed := arithmetic_answer(prompt)):
            return {"text": computed, "sources": [], "looked_at": 0, "drafts": 0, "method": "Exact arithmetic"}
        if not use_assistant and opts["mode"] == "Hybrid":
            ordering = reason_about_order(prompt, history)
            if ordering:
                return {"text": ordering, "sources": [], "looked_at": 0, "drafts": 0, "method": "Comparison reasoning"}
            fact = remembered_fact(prompt, history)
            if fact:
                return {"text": fact, "sources": [], "looked_at": 0, "drafts": 0, "method": "Conversation memory"}
            summary = summarize(prompt, history, opts["effort"])
            if summary:
                return {"text": summary, "sources": [], "looked_at": 0, "drafts": 0, "method": "Native summary"}
        path = self.path(record["id"])
        prior = " ".join(item["text"][:650] for item in history if item["role"] == "user")
        # Add history for referential follow-ups. A full query should lead with its own topics.
        use_history = len(terms(prompt)) < 4 or bool(re.search(r"\b(it|that|those|them|earlier|above|previous)\b", prompt, re.I))
        with contextlib.ExitStack() as stack:
            db = stack.enter_context(contextlib.closing(open_index(path / "corpus.sqlite3")))
            query = "hello" if re.fullmatch(r"(?:hi|hey|hello|greetings)[!,. ]*", prompt, re.I) else prompt
            if not use_assistant and opts["mode"] in {"Hybrid", "Grounded"}:
                text, sources, checked = grounded_reply(db, None, query, history, opts)
                if text or opts["mode"] == "Grounded" or record["engine"] == "statistical":
                    return {"text": text or "I don’t have a close match in the training text. "
                            "Add a little more context or train NOTAI on a file covering the topic.",
                            "sources": sources, "looked_at": checked, "drafts": 0,
                            "method": "NOTAI corpus answer" if text else "Needs more context"}
            context = prior if use_history else ""
            if forced:
                ranked, looked_at = forced
            elif use_assistant and opts["context_match"] == "closest":
                ranked, looked_at = search(db, query, context, opts["effort"], closest=True)
                ranked = ranked[:1]
            else:
                ranked, looked_at = rank_passages(db, query, context, opts["effort"])
                ranked = relevant_passages(ranked, query, context)
            if use_assistant:
                refs = ranked[:{"Low": 1, "Medium": 2, "High": 3, "Max": 4}[opts["effort"]]]
                if opts["mode"] == "Guided" and not refs:
                    return {"text": "I couldn't find a matching passage in the selected model's corpus. "
                            "Try the wording from your files or use Hybrid for a general answer.",
                            "sources": [], "looked_at": looked_at, "drafts": 0, "method": "Corpus search"}
                return self.assistant_reply(prompt, history, refs, opts, emit, looked_at)
            references = ranked[:2] if opts["mode"] == "Guided" else []
            if record["engine"] == "statistical":
                seeds = references if opts["mode"] == "Guided" else ranked
                samples = lexical_drafts(db, prompt, seeds, SIZES[record["size"]]["order"], opts["effort"], opts)
                method = "Statistical generation"
            else:
                if not TORCH_GATE.acquire(blocking=False):
                    raise ValueError("A neural model is training. Grounded mode is available while it runs.")
                try:
                    from .transformer import generate, load_for_chat
                    checkpoint = path / "latest.pt"
                    version = (checkpoint, checkpoint.stat().st_mtime_ns, opts["device"], opts["device_index"])
                    if self.loaded is None or self.loaded[0] != version:
                        self.loaded = None
                        import torch
                        from .transformer import choose_device
                        self.loaded = (version, load_for_chat(checkpoint, choose_device(opts["device"], opts["device_index"])))
                    import torch
                    torch.set_num_threads(opts["threads"])
                    grounding = [row["body"] for row in references]
                    samples = generate(self.loaded[1], prompt, history, opts["system"], grounding, opts, EFFORTS[opts["effort"]][2])
                finally:
                    TORCH_GATE.release()
                method = "Transformer generation"
        ordered = sorted(dict.fromkeys(sample for sample in samples if sample),
                         key=lambda value: draft_score(value, prompt), reverse=True)
        text = ordered[0] if ordered else ""
        style = preferences(f"{opts['system']}\n{prompt}")
        if record["engine"] == "statistical":
            text = format_draft(text, style)
        text = apply_prefix(text, style["prefix"])
        if opts["mode"] == "Hybrid" and not set(terms(prompt)) & set(terms(text)):
            text = "I couldn't make a relevant draft from this model's training. Try asking about a topic in the corpus, " \
                   "or add a few examples of the kind of reply you want and train again."
        context_sources = self.reference_list(references)
        return {"text": text or "This checkpoint did not produce text for that prompt. Try a higher token budget or additional training.",
                "sources": [], "looked_at": looked_at, "drafts": len(samples), "method": method,
                "alternatives": [sample[:1200] for sample in ordered[1:4]], "context_sources": context_sources}

    @staticmethod
    def reference_list(references):
        return [{"path": row["source"], "title": row["title"], "excerpt": row["body"][:950],
                 "weak_match": bool(row.get("weak_match"))} for row in references]

    def assistant_reply(self, prompt, history, refs, opts, emit, looked_at=0):
        if emit:
            emit("status", "Local Assistant is preparing a reply…")
        text, tokens, finish = self.assistant.answer(prompt, history, refs, opts, emit)
        return {"text": text, "sources": [], "context_sources": self.reference_list(refs),
                "looked_at": looked_at, "drafts": 1, "method": "Local neural answer",
                "assistant_model": MODEL_NAME, "completion_tokens": tokens, "finish_reason": finish}

    def editor_references(self, record, prompt, history, opts):
        path = self.path(record["id"]) / "corpus.sqlite3"
        if not path.is_file():
            return [], 0
        closest = opts["context_match"] == "closest"
        with contextlib.closing(open_index(path)) as db:
            ranked, checked = search(db, prompt, nearby_context(prompt, history), opts["effort"], closest=closest)
            if not ranked:
                # With no topical match, a sample can convey tone without lending facts.
                sample = db.execute("SELECT source, title, body FROM passages ORDER BY id LIMIT 1").fetchone()
                if sample:
                    return [dict(sample, weak_match=True)], checked + 1
        count = {"Low": 1, "Medium": 2, "High": 3, "Max": 3}[opts["effort"]]
        return ranked[:count], checked

    def edit_reply(self, record, prompt, history, draft, opts, emit):
        limit = opts["alteration"]
        details = {"model": MODEL_NAME, "limit": limit, "changed": 0}
        if not draft.get("generator_id"):
            return {**draft, "editor": {**details, "status": "No NOTAI draft to edit."}}
        original = draft["text"]
        details["original"] = original
        if not limit:
            return {**draft, "editor": {**details, "status": "Editing is off for this model."}}
        if not self.assistant.available:
            return {**draft, "editor": {**details, "status": "Local Assistant is unavailable. Showing the NOTAI draft."}}

        if emit:
            emit("status", "Finding training context for the edit…")
        refs, count = self.editor_references(record, prompt, history, opts)
        for ref in refs:
            body = ref["body"].strip()
            cleaned = clean_reply(body)
            if cleaned and cleaned != body:
                # Transcript speakers provide a writing sample, not the model's opinion.
                body = cleaned
                ref["weak_match"] = True
            ref["body"] = clip(body, 540)
        result = {**draft, "editor_sources": self.reference_list(refs), "looked_at": draft["looked_at"] + count}
        if emit:
            emit("status", "Local Assistant is editing the NOTAI draft…")
        reference_words = [edit_words(ref["body"]) for ref in refs]
        for retry in (False, True):
            try:
                text, tokens, finish = self.assistant.rewrite(prompt, history, original, refs, opts, retry=retry)
            except RuntimeError:
                return {**result, "editor": {**details, "status": "Local Assistant could not finish the edit. "
                                                              "Showing the NOTAI draft."}}
            text = re.sub(r"^(?:revised (?:draft|reply)|edited reply):\s*", "", text, flags=re.I)
            changed = alteration_percent(original, text)
            words = edit_words(text)
            wording = " " + " ".join(words) + " "
            is_excerpt = len(words) >= 6 and any(wording in (" " + " ".join(ref) + " ") or (
                len(ref) >= 8 and (" " + " ".join(ref) + " ") in wording) for ref in reference_words)
            is_packet = bool(re.search(r"^\s*(?:>\s*)?(?:original request|notai draft|relevant training excerpt|"
                                       r"style sample|recent chat):|^\s*\"(?:native_draft|training_excerpts)\"\s*:",
                                       text, re.I | re.M))
            if not words or finish == "length" or is_packet:
                reason = "The editor did not return a complete revision."
            elif is_excerpt:
                reason = "The revision copied a training excerpt."
            elif changed > limit:
                reason = f"The revision changed {changed}% of the wording, above your {limit}% limit."
            elif text == original or text.lstrip("> ").strip() == original:
                reason = "The editor returned the original draft."
                if not draft.get("needs_context"):
                    break
            elif not changed and draft.get("needs_context"):
                reason = "The editor could not repair the draft with formatting changes alone."
            else:
                return {**result, "text": text, "method": "NOTAI draft · Local Assistant edit",
                        "needs_context": False, "decoding": "edited", "finish_reason": finish,
                        "editor": {**details, "changed": changed, "tokens": tokens}}
        return {**result, "editor": {**details, "status": reason + " Showing the NOTAI draft."}}

    def closest_reference(self, record, prompt, history, opts):
        query = "hello" if re.fullmatch(r"(?:hi|hey|hello|greetings)[!,. ]*", prompt, re.I) else prompt
        path = self.path(record["id"]) / "corpus.sqlite3"
        if not path.is_file():
            return [], 0
        with contextlib.closing(open_index(path)) as db:
            ranked, checked = search(db, query, nearby_context(query, history), opts["effort"], closest=True)
        return ranked[:1], checked

    def closest_answer(self, result, drafts=0):
        refs, checked = result
        return {"text": refs[0]["body"], "sources": self.reference_list(refs),
                "looked_at": checked, "drafts": drafts, "method": "Closest reference passage"}

    def neural_reply(self, corpus, generator, prompt, history, opts, emit=None, forced=None, keep_draft=False):
        refs, looked_at = [], 0
        query = prompt
        notes = ""
        dialogue = bool(generator.get("corpus", {}).get("discord_pairs"))
        transcript = (generator["id"] != NEURAL_STARTER_ID and not dialogue and
                      any(re.search(r"discord|chat[-_ ]?(?:export|log)", Path(file["path"]).name, re.I)
                          for file in generator.get("corpus", {}).get("files", ())))
        preferences = {}
        keyword_confidence = {}
        keyword_sources = {}
        instruction = generator.get("instruction_revision") in {11, 111}
        guard = {}
        fluency = {}
        request_topics = set()
        all_keywords = set()
        if opts["mode"] == "Generate" and instruction:
            query, notes = prompt_context(prompt)
        clarification = opts["mode"] != "Generate" and missing_material(prompt, history)
        wellbeing = bool(re.fullmatch(r"(?:(?:hi|hey|hello)[, !]+)?how (?:are (?:you|u)(?: doing)?|"
                                      r"are things|is it going)[?.! ]*", prompt, re.I))
        social = bool(re.fullmatch(r"(?:hi|hello|hey|greetings|thanks|thank you|how are you|who are you|"
                                   r"hi[, ]+who are you|hello[, ]+who are you)[?.! ]*", prompt, re.I))
        if clarification:
            query = "Can you answer my questions?"
            history = []
        if forced:
            refs, looked_at = forced
            notes = refs[0]["body"]
        elif opts["mode"] != "Generate":
            written_notes = re.match(r"\s*(?:notes|reference|context|passage):\s*(.*?)\s*\n\s*"
                                     r"(?:question|request|prompt):\s*(.+)", prompt, re.I | re.S)
            if written_notes:
                notes, query = written_notes.groups()
            elif not clarification:
                query, foreword = focus(prompt)
                calculation = arithmetic_answer(prompt)
                order = reason_about_order(prompt, history)
                fact = remembered_fact(prompt, history)
                if calculation and " = " in calculation:
                    notes = "Calculation result: " + calculation.rsplit(" = ", 1)[-1] + "."
                elif order:
                    notes = "Comparison result: " + order
                elif fact:
                    subject = re.search(r"\bmy ([\w -]+?)(?: is| called| named|['’]s|[?.!]|$)", prompt, re.I)
                    label = subject[1].strip() if subject else "pet"
                    notes = f"Conversation note: My {label} is named {fact}."
                elif foreword and len(terms(foreword)) >= 3:
                    notes = foreword
                if not calculation and not order and not fact and not social and not wellbeing:
                    with contextlib.closing(open_index(self.path(corpus["id"]) / "corpus.sqlite3")) as db:
                        ranked, count = search(db, query, nearby_context(query, history), opts["effort"])
                        looked_at += count
                    if ranked:
                        found = ranked[0]
                        refs.append(found)
                        if notes:
                            notes += "\n"
                        notes += found["body"]
        if notes:
            query, notes = self.focus_decoder_context(query, notes, instruction)
        suggestion = bool(re.search(r"\b(?:do with|reuse|ideas|ways.{0,30}use)\b", query, re.I))
        query_words = set(key_terms(query))
        topic_words = query_words | set(key_terms(notes))

        query_sequence = reply_words(query)
        reference_words = {tuple(reply_words(clean_reply(ref["body"]))) for ref in refs}
        yes_no = bool(re.match(r"^(?:do|did|can|could|will|would|is|are|have)\b", query, re.I))

        def acceptable(text):
            seq = reply_words(text)
            if not reply_shape(text) or (seq == query_sequence and not social):
                return False
            if text in fluency and fluency[text] < guard["threshold"]:
                return False
            if any(tuple(seq) == ref or len(seq) >= 4 and " ".join(seq) in " ".join(ref)
                   for ref in reference_words):
                return False
            words = key_terms(text)
            anchors = keyword_sources.get(text)
            normalized = set(prompt_keywords(text))
            contextual_pronoun = (suggestion and bool(anchors) and keyword_confidence.get(text, -10) > -.12 and
                                  bool(re.match(r"^(?:\S+\s+){1,2}(?:it|them)\b", text, re.I)))
            if anchors and not anchors.intersection(normalized) and not contextual_pronoun:
                return False
            if clarification:
                return "question" in words and bool({"send", "paste", "share", "tell"} & set(words))
            if wellbeing:
                return bool(set(seq) & {"well", "fine", "okay", "good", "great", "alright",
                                        "tired", "busy", "better", "bad", "chilling", "hanging", "ready"})
            if social:
                return bool({"hello", "notai", "help", "welcome", "thank", "hi", "hey"} & set(terms(text)) or
                            re.match(r"(?:hi|hey|hello|you.re welcome)\b", text, re.I))
            if request_topics and not request_topics.intersection(normalized) and not contextual_pronoun:
                return False
            if guard and not notes and len(all_keywords) >= 3 and not all_keywords.intersection(normalized) and not contextual_pronoun:
                return False
            if contextual_pronoun or (guard and anchors and anchors.intersection(normalized) and
                                     keyword_confidence.get(text, -10) > -.38):
                return True
            if dialogue and yes_no and seq[0] in {"yes", "no", "sure", "yeah", "nah", "maybe", "yep", "nope"}:
                return True
            if instruction and len(seq) == 1 and set(seq) & (topic_words | set(reply_words(notes))):
                return True
            if len(seq) < 3 and not (notes and words):
                return bool(re.match(r"^(?:(?:yes|no|sure|yeah|nah)\b)[.! ]*$", text, re.I)
                            and yes_no)
            if not words:
                return False
            overlap = set(words) & topic_words
            target = set(words) & query_words
            if instruction and preferences.get(text, (0, 0))[1] >= .08 and len(seq) >= 3:
                return preferences[text][0] >= -.85 or keyword_confidence.get(text, -10) >= -.65
            return (bool(overlap) and (len(overlap) >= 2 or bool(target) or len(words) <= 2)
                    and (bool(notes) or bool(target))
                    and len(overlap) / len(set(words)) >= (.40 if notes else .22))

        def unsupported(count=0):
            text = ("I couldn’t form a clear answer to that. Could you rephrase it or add a little context?"
                    if instruction else "This checkpoint didn’t generate a usable reply for that prompt.")
            return {"text": text, "needs_context": True, "sources": [], "context_sources": self.reference_list(refs),
                    "looked_at": looked_at, "drafts": count, "method": "No usable model reply"}
        if emit:
            emit("status", "NOTAI is generating and checking a draft…")
        if not TORCH_GATE.acquire(blocking=False):
            raise ValueError("A neural model is training. Grounded mode is available while it runs.")
        try:
            import torch
            from .transformer import choose_device, device_label

            checkpoint = self.path(generator["id"]) / "latest.pt"
            best = checkpoint.with_name("best.pt")
            if generator.get("best_epoch") and best.is_file():
                checkpoint = best
            torch.set_num_threads(opts["threads"])
            fallback = False
            try:
                device = choose_device(opts["device"], opts["device_index"])
            except ValueError:
                if not opts["cpu_fallback"]:
                    raise
                device = torch.device("cpu")
                fallback = True
            number = EFFORTS[opts["effort"]][2] + (2 if transcript or dialogue else 0)
            if not opts["temperature"]:
                number = 1

            def sample_on(target):
                nonlocal guard
                version = (checkpoint, checkpoint.stat().st_mtime_ns, target)
                if self.loaded is None or self.loaded[0] != version:
                    self.loaded = None
                    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    modern = checkpoint_format(weights) == NEURAL_FORMAT
                    if modern:
                        from .neural import load
                        loaded = load(checkpoint, target, weights)
                    else:
                        from .transformer import load_for_chat
                        loaded = load_for_chat(checkpoint, target, weights)
                    self.loaded = (version, loaded, modern)
                if not self.loaded[2]:
                    from .transformer import generate
                    return [(clean_reply(text), None) for text in generate(self.loaded[1], query, history,
                             opts["system"], [notes] if notes else [], opts, number) if text]
                from .neural import choose_keyword_views, decode, prompt_preferences
                guard = getattr(self.loaded[1][1], "fluency_guard", {})
                if guard and not notes:
                    priority = self.loaded[1][1].topic_priority
                    all_keywords.update(prompt_keywords(query))
                    identified = all_keywords & priority.keys()
                    if identified:
                        high = max(priority[word] for word in identified)
                        request_topics.update(word for word in identified if priority[word] >= high * .85)
                system = "" if (dialogue or instruction) and opts["system"] == BASE_STYLE else opts["system"]
                result = decode(self.loaded[1], query, history, system, notes, opts, number,
                                transcript=transcript, dialogue=dialogue, stable=bool(guard))
                result = [(complete_draft(guard, text), count) for text, count in result]
                follow_up = history and re.search(r"\b(?:that|those|them|earlier|above|same|again)\b", query, re.I)
                if (instruction and not notes and not follow_up and opts["system"] in {"", BASE_STYLE}
                        and not re.search(r"\b(?:don't|not|never|without|only|exactly|pretend|write|draft)\b", query, re.I)):
                    words = prompt_keywords(query)
                    views = [(view, view) for view in choose_keyword_views(self.loaded[1], words, min(2, number))]
                    if guard and suggestion:
                        candidates = [left + " " + right for left, right in zip(words, words[1:])
                                      if left in request_topics and right in request_topics]
                        choices = list(dict.fromkeys(reversed(candidates)))[:min(2, number)]
                        if not choices and views:
                            choices.append(views[0][0])
                        for topic in choices:
                            article = "an" if topic[0] in "aeiou" else "a"
                            views.append((topic, f"What can I do with {article} {topic}?"))
                    for view, phrasing in views:
                        if phrasing == query.casefold():
                            continue
                        alternatives = decode(self.loaded[1], phrasing, (), "", "", {**opts, "temperature": 0}, 1)
                        alternatives = [(complete_draft(guard, text), count) for text, count in alternatives]
                        for text, score in prompt_preferences(self.loaded[1], phrasing, (), "", alternatives).items():
                            keyword_confidence[text] = max(score[0], keyword_confidence.get(text, -10))
                            keyword_sources.setdefault(text, set()).update(view.split())
                        result.extend(alternatives)
                if opts["force_reply"] and not any(edit_words(text) for text, _ in result):
                    retry = {**opts, "temperature": max(.3, opts["temperature"])}
                    result = decode(self.loaded[1], query, history, system, notes, retry, 2,
                                    transcript=transcript, dialogue=dialogue, constrain_words=False, stable=bool(guard))
                if instruction and not notes:
                    preferences.update(prompt_preferences(self.loaded[1], query, history, system, result))
                for text, _ in result:
                    score = draft_fluency(guard, text)
                    if score is not None:
                        fluency[text] = score
                return result

            if not fallback:
                try:
                    samples = sample_on(device)
                except (RuntimeError, NotImplementedError):
                    if device.type == "cpu" or not opts["cpu_fallback"]:
                        raise
                    self.loaded = None
                    device = torch.device("cpu")
                    fallback = True
            if fallback:
                if emit:
                    emit("status", "GPU unavailable for this reply. Using CPU…")
                samples = sample_on(device)
            actual_compute = {"device_used": device_label(device), "cpu_fallback": fallback}
        finally:
            TORCH_GATE.release()
        accepted = [sample for sample in samples if acceptable(sample[0])]
        candidates = accepted or ([sample for sample in samples if edit_words(sample[0])]
                                  if keep_draft or opts["force_reply"] else [])
        if not candidates:
            if opts["force_reply"]:
                return {"text": "Could you try asking that a different way?", "sources": [], "context_sources": [],
                        "needs_context": True, "looked_at": looked_at, "drafts": number, "method": "Clarification", **actual_compute}
            return {**unsupported(number), **actual_compute}
        text, produced = max(candidates, key=lambda sample: (
            max(-1, draft_score(sample[0], query)) + len(set(key_terms(sample[0])) & topic_words) * .5 +
            sum(value * weight for value, weight in zip(preferences.get(sample[0], (0, 0)), (1.3, .45))) +
            max(0, 1 + keyword_confidence.get(sample[0], -10)) * 3 + fluency.get(sample[0], 0) * 2 +
            (2 if guard and suggestion and request_topics.intersection(prompt_keywords(sample[0])) else 0)))
        return {"text": text, "completion_tokens": produced, "generator_size": generator["size"],
                "generator_id": generator["id"], "sources": [], "context_sources": self.reference_list(refs),
                "looked_at": looked_at, "drafts": number, "decoding": "checked" if accepted else "draft",
                "needs_context": not accepted,
                "method": (f"NUMB {ARCHITECTURES.get(generator.get('network', {}).get('architecture'), 'Transformer')} generation"
                           if accepted else "Unverified model draft"), **actual_compute}

    @staticmethod
    def focus_decoder_context(query, notes, instruction=False):
        asking_for_fact = re.match(r"\s*(?:what (?:time|colou?r)|when|where|how many)\b", query, re.I)
        simple_fact = instruction and re.match(r"^\s*(?:who|is|was|are|does|did)\b", query, re.I)
        compound = r"\b(?:and|or)\b" if instruction else r"\band (?:when|where|what|who|how)\b"
        if (not asking_for_fact and not simple_fact) or re.search(compound, query, re.I):
            return query, notes
        topics = set(key_terms(query))
        parts = sentences(notes)
        if len(parts) < 2:
            return query, notes
        subject = re.match(r"^\s*(?:is|was|are|does|did)\s+(?:the\s+)?([^\W\d_]+)", query, re.I) if instruction else None
        anchor = subject[1].casefold() if subject else None
        ranked = sorted(((len(topics & set(key_terms(part))) +
                          2 * bool(anchor and anchor in reply_words(part)), index, part)
                         for index, part in enumerate(parts)),
                        key=lambda item: (-item[0], item[1]))
        if ranked[0][0] >= (1 if instruction else 2) and ranked[0][0] > ranked[1][0]:
            notes = ranked[0][2]
        opening = re.fullmatch(r"\s*What time does (.+?) open\s*[?!.]*\s*", query, re.I)
        if opening:
            query = f"When does {opening[1]} open?"
        return query, notes
