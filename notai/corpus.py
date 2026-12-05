import gzip
import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

from .config import ROOT


TEXT_EXTENSIONS = set("txt md markdown rst csv tsv json jsonl xml html htm yaml yml toml ini log "
                      "py js ts jsx tsx css sh bat ps1 c h cpp cs java rs go lua rb php sql r cfg "
                      "srt vtt tex adoc org".split())
BINARY_EXTENSIONS = set("pt pth bin sqlite sqlite3 db pdf docx xlsx pptx zip gz tar rar 7z png jpg jpeg "
                        "gif webp ico mp4 mov wav mp3 dll exe pyd pyc woff woff2".split())
SKIP_DIRS = {"__pycache__", "node_modules", "models", ".git", ".venv", ".notai"}
ROLE = re.compile(r"^(User|Assistant|System|Q|A)\s*:\s*", re.I | re.M)
HEAD = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
TOKENS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|_|[^\w\s]", re.UNICODE)
TERM = re.compile(r"[^\W_]{2,}", re.UNICODE)
DISCORD_LINE = re.compile(r"^\[(\d{1,2}/\d{1,2}/\d{4})[ \t]+(\d{1,2}:\d{2}(?::\d{2})?)\]"
                          r"[ \t]+([^:\r\n]{1,80}):[ \t]*(.*)$")
DISCORD_EVENT = re.compile(r"^(?:(?:added|removed) .+ (?:to|from) the group[.!]?|"
                           r".+ (?:joined|left) the (?:group|server)[.!]?|<attachment:.*>)$", re.I)
LINK = re.compile(r"https?://\S+|<[@#:][^>]+>")


@dataclass(frozen=True)
class Passage:
    source: str
    title: str
    text: str
    question: str = ""
    system: str = ""
    aliases: tuple = ()
    dialogue_block: int | None = None
    history: tuple = ()
    conversation_group: int | None = None


@dataclass
class Corpus:
    passages: list
    files: list
    skipped: list
    fingerprint: str

    def summary(self):
        return {
            "files": self.files,
            "passages": len(self.passages),
            "examples": sum(bool(p.question) for p in self.passages),
            "discord_pairs": sum(p.dialogue_block is not None for p in self.passages),
            "conversation_turns": sum(p.conversation_group is not None for p in self.passages),
            "words": sum(f["words"] for f in self.files),
            "skipped": self.skipped[:30],
            "skipped_total": len(self.skipped),
            "fingerprint": self.fingerprint,
        }


class VisibleHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "template", "noscript"}:
            self.hidden += 1
        if tag in {"p", "section", "li", "h1", "h2", "h3", "br", "pre", "div", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "template", "noscript"} and self.hidden:
            self.hidden -= 1
        elif tag in {"p", "section", "h1", "h2", "h3", "pre", "div", "tr"}:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def decode_text(raw, suffix):
    if not raw:
        raise ValueError("Empty file")
    if raw.startswith((b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00")):
        encoding = "utf-32"
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    elif len(raw) >= 8 and raw[:4096].count(0) > min(len(raw), 4096) * .27:
        encoding = "utf-16-le" if raw[1:4096:2].count(0) > raw[:4096:2].count(0) else "utf-16-be"
    else:
        encoding = "utf-8-sig"
    try:
        text = raw.decode(encoding)
    except UnicodeError:
        if suffix not in TEXT_EXTENSIONS:
            raise ValueError("Unknown encoding") from None
        text = raw.decode("cp1252", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    controls = sum(unicodedata.category(char) == "Cc" and char not in "\n\t" for char in text)
    if not text.strip() or controls or text.count("\ufffd") > len(text) * .025:
        raise ValueError("Empty or binary content")
    return unicodedata.normalize("NFC", text)


def pieces(text, limit=1350):
    while len(text) > limit:
        cuts = [text.rfind(marker, limit // 2, limit) for marker in (". ", "! ", "? ", "\n", " ")]
        boundary = max(cuts[:4])
        if boundary < 0:
            boundary = cuts[-1]
        boundary = boundary + 1 if boundary >= 0 else limit
        yield text[:boundary].strip()
        text = text[boundary:].strip()
    if text:
        yield text


def plain_passages(text, source, title):
    current = []
    for line in text.split("\n") + [""]:
        heading = HEAD.match(line)
        if heading or not line.strip():
            if current:
                body = "\n".join(current).strip()
                yield from (Passage(source, title, part) for part in pieces(body))
                current.clear()
            if heading:
                title = heading.group(1).strip()
        else:
            current.append(line)


def parse(text, source, title):
    roles = list(ROLE.finditer(text))
    system = ""
    question = ""
    if not roles:
        yield from plain_passages(text, source, title)
        return
    yield from plain_passages(text[:roles[0].start()], source, title)
    parsed = []
    for index, role in enumerate(roles):
        end = roles[index + 1].start() if index + 1 < len(roles) else len(text)
        body = text[role.end():end].strip()
        name = role.group(1).lower()
        if name == "system":
            system = body
            question = ""
        elif name in {"user", "q"}:
            question = body
        elif question and body:
            parsed.extend(Passage(source, title, part, question, system) for part in pieces(body))
            question = ""
    yield from parsed if parsed else plain_passages(text[roles[0].start():], source, title)


def discord_passages(text, source, title, cancelled):
    turns = []
    current = None
    for index, line in enumerate(text.splitlines()):
        if index % 1024 == 0 and cancelled():
            raise InterruptedError("Reading Discord messages stopped.")
        if match := DISCORD_LINE.match(line):
            date, hour, speaker, message = match.groups()
            day, month, year = map(int, date.split("/"))
            hours, rest = hour.split(":", 1)
            try:
                stamp = datetime.fromisoformat(f"{year:04d}-{month:02d}-{day:02d}T{int(hours):02d}:{rest}")
            except ValueError:
                current = None
                continue
            current = (stamp, speaker.strip().casefold(), [message])
            turns.append(current)
        elif current and line.strip() and not DISCORD_EVENT.fullmatch(line.strip()):
            current[2].append(line.strip())

    ascending = sum(a[0] < b[0] for a, b in zip(turns, turns[1:]))
    descending = sum(a[0] > b[0] for a, b in zip(turns, turns[1:]))
    if descending > ascending:
        turns.reverse()
    previous = None
    block = pair_count = 0
    for stamp, speaker, lines in turns:
        message = " ".join(line.strip() for line in lines if line.strip() and not DISCORD_EVENT.fullmatch(line.strip()))
        message = " ".join(LINK.sub("", message).split())
        if not message or not re.search(r"[^\W\d_]", message):
            continue
        message = next(pieces(message, 600), "")
        if previous is not None:
            last_stamp, last_speaker, last_text = previous
            gap = (stamp - last_stamp).total_seconds()
            if gap < 0 or gap > 20 * 60 or pair_count == 48:
                block += 1
                pair_count = 0
            elif speaker == last_speaker and gap <= 120 and len(last_text) + len(message) < 400:
                previous = (stamp, speaker, last_text + " " + message)
                continue
            elif speaker != last_speaker and len(TERM.findall(message)) >= 2:
                yield Passage(source, title, message, question=last_text, dialogue_block=block)
                pair_count += 1
        previous = (stamp, speaker, message)


def message_examples(messages, source, title, group):
    history = []
    system = ""
    for turn in messages if isinstance(messages, list) else ():
        if not isinstance(turn, dict) or not isinstance(turn.get("content"), str):
            continue
        role, body = turn.get("role"), turn["content"].strip()
        if not body:
            continue
        if role == "system":
            system = body[:8000]
        elif role == "user":
            history.append((role, body[:16000]))
        elif role == "assistant":
            if history and history[-1][0] == "user":
                prompt = history[-1][1]
                for part in pieces(body):
                    yield Passage(source, title, part, prompt, system,
                                  history=tuple(history[-7:-1]), conversation_group=group)
            history.append((role, body[:16000]))


def parse_training_text(text, source, title, suffix, data_format="text", cancelled=lambda: False):
    if data_format == "discord" or (data_format == "auto" and suffix in {".txt", ".log", ""}
                                    and sum(bool(DISCORD_LINE.match(line)) for line in text[:32768].splitlines()) >= 3):
        pairs = list(discord_passages(text, source, title, cancelled))
        if pairs:
            yield from pairs
            return
        if data_format == "discord":
            raise ValueError("No Discord reply pairs found. Expected [DD/MM/YYYY HH:MM] name: message.")
    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if cancelled():
                raise InterruptedError("Training data scan stopped.")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            if not isinstance(row, dict):
                break
            if "messages" in row:
                rows.extend(message_examples(row["messages"], source, title, line_number))
                continue
            prompt = row.get("instruction", row.get("prompt"))
            answer = row.get("response", row.get("answer"))
            if not isinstance(prompt, str) or not isinstance(answer, str) or not prompt.strip() or not answer.strip():
                break
            raw_aliases = row.get("aliases", [])
            aliases = tuple(value.strip()[:400] for value in raw_aliases[:12] if isinstance(value, str) and value.strip()
                            ) if isinstance(raw_aliases, list) else ()
            context = row.get("context", "")
            question = prompt.strip()
            if isinstance(context, str) and context.strip():
                question += "\n\n" + context.strip()
            label = row.get("title", title)
            if not isinstance(label, str):
                label = title
            rows.extend(Passage(source, label, part, question, aliases=aliases) for part in pieces(answer.strip()))
        else:
            if rows:
                yield from rows
                return
    yield from parse(text, source, title)


def source_roots(preset, folder):
    roots = []
    if preset in {"starter", "mixed"}:
        roots.append(("starter/", ROOT / "presets" / "starter"))
    if preset == "workshop":
        roots.append(("workshop/", ROOT / "presets" / "workshop"))
    if preset in {"custom", "mixed"}:
        folders = list(dict.fromkeys(Path(line.strip().strip('"')).expanduser().resolve()
                                     for line in (folder or "").splitlines() if line.strip().strip('"')))
        if not folders:
            raise ValueError("Select a folder with training text.")
        roots.extend((f"{index + 1}-{root.name}/" if len(folders) > 1 else "", root)
                     for index, root in enumerate(folders))
    if not roots:
        raise ValueError("Choose a corpus preset.")
    return roots


def scan(preset, folder, max_mib=8, cancelled=lambda: False, progress=lambda _: None, data_format="text"):
    files, skipped, passages = [], [], []
    seen_files, seen_passages = set(), set()
    fingerprint = hashlib.sha256()
    remaining = 64 * 1024 * 1024
    sources = source_roots(preset, folder)
    for index, (prefix, root) in enumerate(sources):
        root_budget = remaining // (len(sources) - index)
        if not root.is_dir():
            raise ValueError(f"Folder does not exist: {root}")
        def walk_error(exc):
            skipped.append({"path": str(exc.filename), "reason": exc.strerror})

        for directory, dirs, names in os.walk(root, onerror=walk_error):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS
                             and not (Path(directory) / d).is_symlink())
            for name in sorted(names):
                if cancelled():
                    raise InterruptedError("Scan stopped.")
                path = Path(directory) / name
                if name.startswith(".") or path.is_symlink() or not path.is_file():
                    continue
                source = prefix + path.relative_to(root).as_posix()
                compressed = path.suffix.lower() == ".gz"
                text_path = path.with_suffix("") if compressed else path
                suffix = text_path.suffix.lower()
                try:
                    if root_budget <= 0:
                        raise ValueError("Reached this folder’s share of the 64 MiB split limit")
                    if suffix.lstrip(".") in BINARY_EXTENSIONS:
                        raise ValueError("Binary format")
                    if compressed and suffix not in {".txt", ".md", ".jsonl", ".ndjson", ".log"}:
                        raise ValueError("Use a supported text extension before .gz")
                    limit = min(root_budget, max_mib * 1024 * 1024)
                    with (gzip.open(path, "rb") if compressed else path.open("rb")) as stream:
                        raw = stream.read(limit + 1)
                    sampled = len(raw) > limit
                    if sampled:
                        raw = raw[:limit]
                        boundary = raw.rfind(b"\n")
                        if boundary > limit // 2 and b"\x00" not in raw[:1024]:
                            raw = raw[:boundary + 1]
                        elif b"\x00" not in raw[:1024]:
                            try:
                                raw.decode("utf-8")
                            except UnicodeDecodeError as exc:
                                if exc.end == len(raw) and exc.reason == "unexpected end of data":
                                    raw = raw[:exc.start]
                    remaining -= len(raw)
                    root_budget -= len(raw)
                    text = decode_text(raw, suffix.lstrip("."))
                    if suffix in {".html", ".htm"}:
                        parser = VisibleHTML()
                        parser.feed(text)
                        text = "".join(parser.parts)
                    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if digest in seen_files:
                        raise ValueError("Duplicate file")
                    items = list(parse_training_text(text, source, text_path.stem.replace("_", " ").replace("-", " "),
                                                     suffix, data_format, cancelled))
                    accepted = 0
                    for item in items:
                        key = (item.question.casefold(), " ".join(item.text.casefold().split()), item.history)
                        if not key[1] or key in seen_passages:
                            continue
                        seen_passages.add(key)
                        passages.append(item)
                        accepted += 1
                    if not accepted:
                        raise ValueError("No unique text")
                except (ValueError, OSError, EOFError) as exc:
                    skipped.append({"path": source, "reason": str(exc)})
                    continue
                seen_files.add(digest)
                if any(item.dialogue_block is not None for item in items):
                    fingerprint.update(b"discord-replies-v1\0")
                if any(item.conversation_group is not None for item in items):
                    fingerprint.update(b"conversation-messages-v1\0")
                fingerprint.update(json.dumps([source, digest], ensure_ascii=False).encode("utf-8"))
                files.append({"path": source, "words": len(text.split()), "passages": accepted, "bytes": len(raw),
                              "sampled": sampled})
                if len(files) % 10 == 0:
                    progress(len(files))
    return Corpus(passages, files, skipped, fingerprint.hexdigest())
