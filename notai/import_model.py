"""Import a saved model folder from an earlier local installation."""

import json
import pickle
import shutil
import sqlite3
import tempfile
import time
import uuid
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from .config import SIZES, model_name, network_config
from .lexical import terms
from .workshop import checkpoint_format, write_json


def import_model(app, folder):
    source = Path(folder).expanduser().resolve()
    metadata = source / "model.json"
    database = source / "corpus.sqlite3"
    if not metadata.is_file() or not database.is_file():
        raise ValueError("Select one saved model folder containing model.json and corpus.sqlite3.")
    if metadata.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("The model manifest is too large.")
    record = json.loads(metadata.read_text(encoding="utf-8-sig"))
    if not isinstance(record, dict) or record.get("engine") not in {"transformer", "statistical"} or record.get("size") not in SIZES:
        raise ValueError("This folder does not contain a supported NOTAI or NUMB model.")
    identifier = "imported-" + uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory(prefix=".import-", dir=app.models_dir) as temporary:
        stage = Path(temporary) / "model"
        stage.mkdir()
        if record["engine"] == "transformer":
            copy_checkpoints(source, stage, record)
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as original:
                tables = {row[0] for row in original.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if not {"passages", "search", "transitions"} <= tables:
                    raise ValueError("The corpus index uses an unsupported format.")
                with closing(sqlite3.connect(stage / "corpus.sqlite3")) as target:
                    original.backup(target)
                    upgrade_index(target, tables)
        except sqlite3.Error:
            raise ValueError("The saved corpus database could not be read.") from None
        record.update(id=identifier, updated=time.time())
        record.setdefault("name", model_name(record["size"]))
        record.setdefault("model", model_name(record["size"]))
        record.setdefault("metrics", [])
        write_json(stage / "model.json", record)
        stage.rename(app.path(identifier))
    return identifier


def upgrade_index(db, tables):
    columns = {row[1] for row in db.execute("PRAGMA table_info(passages)")}
    if "aliases" not in columns:
        db.execute("ALTER TABLE passages ADD COLUMN aliases TEXT NOT NULL DEFAULT ''")
    if "vocabulary" not in tables:
        counts = Counter()
        for title, question, body in db.execute("SELECT title, question, body FROM passages"):
            counts.update(terms(f"{title} {question} {body}"))
        db.execute("CREATE TABLE vocabulary(term TEXT PRIMARY KEY, documents INTEGER) WITHOUT ROWID")
        db.executemany("INSERT INTO vocabulary VALUES (?, ?)", counts.items())
    db.commit()


def copy_checkpoints(source, destination, manifest):
    import torch
    from .neural import load
    from .transformer import load_for_chat

    for filename in ("latest.pt", "best.pt"):
        checkpoint = source / filename
        if not checkpoint.is_file():
            if filename == "latest.pt":
                raise ValueError("This Transformer folder is missing latest.pt.")
            manifest.pop("best_epoch", None)
            manifest.pop("best_val_loss", None)
            continue
        target = destination / filename
        shutil.copyfile(checkpoint, target)
        if not zipfile.is_zipfile(target):
            raise ValueError(f"{filename} uses an older serialization format. Re-save it in a trusted installation before importing.")
        try:
            weights = torch.load(target, map_location="cpu", weights_only=True)
            if weights["size"] != manifest["size"]:
                raise ValueError("The checkpoint and manifest have different model sizes.")
            if checkpoint_format(weights) == "legacy":
                load_for_chat(target, "cpu", weights)
            else:
                load(target, torch.device("cpu"), weights)
                network = network_config(weights["size"], weights.get("network"))
                if filename == "latest.pt":
                    manifest.update(network=network, architecture=network["architecture"])
                    if isinstance(manifest.get("options"), dict):
                        manifest["options"]["network"] = network
                elif manifest.get("network") and manifest["network"] != network:
                    raise ValueError("The best checkpoint uses a different decoder shape.")
        except (RuntimeError, ValueError, KeyError, TypeError, IndexError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f"{filename} could not be loaded as a supported weights-only checkpoint. "
                             "If it was saved by an older GPU backend, re-save it in your original installation first.") from exc
        if filename == "latest.pt" and not all(key in weights for key in ("optimizer", "fingerprint", "epoch")):
            manifest["inference_only"] = True
