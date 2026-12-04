import codecs
from contextlib import closing
import gzip
import hashlib
import json
import os
from pathlib import Path
from itertools import islice

from .corpus import Corpus, Passage, pieces, source_roots


class TextStream:
    def __init__(self, folders, mib, cancelled):
        self.files = []
        self.limit = mib * 1024 * 1024
        self.cancelled = cancelled
        self.roots = [root for _, root in source_roots("custom", folders)]
        self.identities = set()
        for root in self.roots:
            if not root.is_dir():
                raise ValueError(f"Folder does not exist: {root}")
            for directory, dirs, names in os.walk(root, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for name in sorted(names):
                    if cancelled():
                        raise InterruptedError("Scan stopped.")
                    if name.startswith(".") or not name.lower().endswith((".txt", ".txt.gz")):
                        continue
                    path = (Path(directory) / name).resolve()
                    if root not in path.parents or not path.is_file():
                        continue
                    stat = path.stat()
                    identity = (stat.st_dev, stat.st_ino)
                    if identity in self.identities:
                        continue
                    self.identities.add(identity)
                    self.files.append((path, stat.st_size, stat.st_mtime_ns))
        if not self.files:
            raise ValueError("Streaming needs at least one .txt or .txt.gz file in each selected split.")
        self.fingerprint = hashlib.sha256(json.dumps(
            [mib, [(str(path), size, changed) for path, size, changed in self.files]]
        ).encode()).hexdigest()

    def chunks(self, report=None, with_source=False):
        remaining = self.limit or None
        for path, size, changed in self.files:
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (size, changed):
                raise ValueError("A corpus file changed. Restart the run with stable inputs.")
            if report:
                report(message=f"Reading {path.name}")
            opener = gzip.open if path.suffix.casefold() == ".gz" else open
            with opener(path, "rb") as stream:
                decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="replace")
                while remaining is None or remaining > 0:
                    if self.cancelled():
                        raise InterruptedError("Training stopped before the epoch was saved.")
                    raw = stream.read(16384 if remaining is None else min(16384, remaining))
                    if not raw:
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            yield (path, tail) if with_source else tail
                        break
                    text = decoder.decode(raw)
                    yield (path, text) if with_source else text
                    if remaining is not None:
                        remaining -= len(raw)
            if remaining == 0:
                return

    def summary(self):
        return {"files": [{"path": str(path), "bytes": size} for path, size, _ in self.files],
                "streaming": True, "limit_mib": self.limit // (1024 * 1024),
                "disk_bytes": sum(size for _, size, _ in self.files), "passages": 0, "examples": 0}

    def references(self):
        passages = []
        with closing(self.chunks(with_source=True)) as chunks:
            for path, text in islice(chunks, 32):
                passages.extend(Passage(path.name, path.stem, piece)
                                for piece in pieces(text.strip()) if piece)
        return Corpus(passages, [], [], self.fingerprint)


def stream_splits(options, cancelled):
    if options["engine"] != "transformer" or options["preset"] != "custom":
        raise ValueError("Streaming uses the Transformer engine and your own text folders.")
    train = TextStream(options["folder"], options["train_mib"], cancelled)
    heldout = TextStream(options["validation_folder"], options["validation_mib"], cancelled) if options["validation_folder"] else None
    if heldout and (train.identities & heldout.identities or any(
        a == b or a in b.parents or b in a.parents for a in train.roots for b in heldout.roots
    )):
        raise ValueError("Training and validation folders must be separate, with no shared files.")
    return train, heldout
