import collections
import concurrent.futures
import contextlib
import math
import random
import re
import sqlite3
from pathlib import Path

from .config import EFFORTS
from .corpus import TERM, TOKENS


START, END, SEP = "\x02", "\x03", "\x1f"
STOP = set(("a about also am an and are as at be been but by can could did do does for from get got "
            "had has have help how i if in into is it its just like make me my of on or our please "
            "should so some tell than that the their them then there these they thing this those to "
            "up use very want was we were what when where which who why will with would you your "
            "answer explain show simple need something thanks way things first much more really "
            "using should okay give bit instead actually still example know sure its only too").split())
SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])|\n+")
INFLECTIONS = {
    "children": "child", "people": "person", "ran": "run", "running": "run",
    "wrote": "write", "written": "write", "writing": "write", "writings": "write",
    "learned": "learn", "learning": "learn", "learns": "learn",
}


def term_key(word):
    if word in INFLECTIONS:
        return INFLECTIONS[word]
    return word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word


def terms(text):
    return list(dict.fromkeys(term_key(word) for word in TERM.findall(text.casefold()) if word not in STOP))


def training_counts(work):
    texts, order = work
    counts = collections.Counter()
    for text in texts:
        sequence = [START, *TOKENS.findall(text), END]
        for i in range(1, len(sequence)):
            for n in range(1, min(i, order) + 1):
                counts[SEP.join(sequence[i - n:i]), sequence[i]] += 1
    return counts


def build_index(path, corpus, order, workers, cancelled, report):
    with contextlib.closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=OFF")  # The staging database is replaceable until committed.
        db.executescript("""
            CREATE TABLE passages(id INTEGER PRIMARY KEY, source TEXT, title TEXT, body TEXT, question TEXT, aliases TEXT);
            CREATE VIRTUAL TABLE search USING fts5(title, question, body, keywords, tokenize='porter unicode61');
            CREATE TABLE vocabulary(term TEXT PRIMARY KEY, documents INTEGER) WITHOUT ROWID;
            CREATE TABLE transitions (context TEXT, token TEXT, weight INTEGER,
                                      PRIMARY KEY(context, token)) WITHOUT ROWID;
        """)
        document_counts = collections.Counter()
        for index, p in enumerate(corpus.passages, 1):
            if cancelled():
                raise InterruptedError("Indexing stopped.")
            if index % 500 == 0:
                report(message=f"Indexing passage {index:,} of {len(corpus.passages):,}")
            aliases = "\n".join(p.aliases)
            question_index = p.question + "\n" + aliases if aliases else p.question
            keywords = terms(f"{p.title} {question_index} {p.text}")
            document_counts.update(keywords)
            db.execute("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)",
                       (index, p.source, p.title, p.text, p.question, aliases))
            db.execute("INSERT INTO search(rowid, title, question, body, keywords) VALUES (?, ?, ?, ?, ?)",
                       (index, p.title, question_index, p.text, " ".join(keywords)))
        db.executemany("INSERT INTO vocabulary VALUES (?, ?)", document_counts.items())
        if not order:
            return 0
        texts = [p.text for p in corpus.passages]
        batches = [(texts[i:i + 32], order) for i in range(0, len(texts), 32)]
        query = """INSERT INTO transitions VALUES (?, ?, ?)
                   ON CONFLICT(context, token) DO UPDATE SET weight=weight+excluded.weight"""

        def merge(counts):
            db.executemany(query, ((ctx, word, count) for (ctx, word), count in counts.items()))

        workers = min(workers, len(batches))
        if workers <= 1:
            for i, batch in enumerate(batches, 1):
                if cancelled():
                    raise InterruptedError("Learning stopped.")
                merge(training_counts(batch))
                report(done=i, total=len(batches), message=f"Learned from {min(i * 32, len(texts)):,} passages")
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(batches), workers):
                    if cancelled():
                        raise InterruptedError("Learning stopped.")
                    group = batches[start:start + workers]
                    for i, counts in enumerate(pool.map(training_counts, group), start + 1):
                        if cancelled():
                            raise InterruptedError("Learning stopped.")
                        merge(counts)
                        report(done=i, total=len(batches), message=f"Learned from {min(i * 32, len(texts)):,} passages")
        return db.execute("SELECT COUNT(*) FROM transitions").fetchone()[0]


def open_index(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def rank_passages(db, prompt, context, effort):
    primary = terms(prompt)
    prior = terms(context)
    if not primary and not prior:
        return [], 0
    weights = {word: 0.30 for word in prior[-14:]}
    weights.update(dict.fromkeys(primary[:45], 1.0))
    query = " OR ".join(f'"{word}"' for word in weights)
    budget = EFFORTS[effort][0]
    rows = db.execute("""
        SELECT p.* FROM search JOIN passages p ON p.id=search.rowid
        WHERE search MATCH ? ORDER BY bm25(search, 2.0, 7.0, 1.2, 0.5) LIMIT ?
    """, (query, budget)).fetchall()
    ranked = []
    for row in rows:
        item = dict(row)
        question = set(terms(item["question"]))
        heading = set(terms(item["title"]))
        body = set(terms(item["body"]))
        matches = weights.keys() & (question | heading | body)
        focus_hits = set(primary) & matches
        question_hits = sum(weights[word] for word in question & weights.keys())
        score = (sum(weights[word] for word in matches)
                 + 2.7 * question_hits / max(1, math.sqrt(len(question)))
                 + .65 * sum(weights[word] for word in heading & weights.keys()))
        if not focus_hits and primary and len(primary) > 2:
            score *= .65
        if focus_hits and primary:
            score *= .7 + .3 * len(focus_hits) / min(8, len(primary))
        item.update(score=score, hits=sorted(focus_hits), exact=bool(question and set(primary) == question))
        if item["exact"]:
            item["score"] += 4
        if score >= .24 and (focus_hits or not primary or len(primary) <= 2):
            ranked.append(item)
    return sorted(ranked, key=lambda row: row["score"], reverse=True), len(rows)


def detokenize(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
    text = re.sub(r"([([{])\s+", r"\1", text)
    text = re.sub(r"\s+(['’])\s+", r"\1", text)
    text = re.sub(r"(?<=\w)\s+([-‑])\s+(?=\w)", r"\1", text)
    return text


def draft_score(text, query):
    words = TERM.findall(text.casefold())
    if len(words) < 4:
        return -10
    overlap = set(terms(text)) & set(terms(query))
    trigrams = list(zip(words, words[1:], words[2:]))
    repeated = 1 - len(set(trigrams)) / max(1, len(trigrams))
    finish = 1.1 if text.rstrip().endswith((".", "!", "?")) else 0
    return len(overlap) * .75 + finish + min(1.3, len(words) / 18) - 12 * repeated


def lexical_drafts(db, prompt, ranked, order, effort, options):
    count = EFFORTS[effort][1]
    rng = random.Random(options["seed"])
    cache = {}
    strong = [row for row in ranked[:5] if row["score"] >= ranked[0]["score"] * .66] if ranked else []
    source_starts = [TOKENS.findall(row["body"]) for row in strong]
    limit = min(180, options["max_tokens"])
    budget = min(limit, max(20, limit // 2))
    drafts = []
    for index in range(count):
        prefix = source_starts[index % len(source_starts)][:min(limit, rng.choice((5, 6, 8, 10)))] if source_starts else []
        if options["mode"] == "Generate" and not prefix:
            prompt_end = TOKENS.findall(prompt)[-order:]
            if any(db.execute("SELECT 1 FROM transitions WHERE context=? LIMIT 1", (SEP.join(prompt_end[-n:]),)).fetchone()
                   for n in range(1, len(prompt_end) + 1)):
                prefix = prompt_end[:limit]
        output = list(prefix)
        cursor = [START, *prefix]
        for _ in range(max(0, budget - len(output))):
            choices = []
            for n in range(min(order, len(cursor)), 0, -1):
                key = SEP.join(cursor[-n:])
                if key not in cache:
                    cache[key] = list(db.execute(
                        "SELECT token, weight FROM transitions WHERE context=? ORDER BY weight DESC, token LIMIT ?",
                        (key, options["top_k"])))
                if cache[key]:
                    choices = cache[key]
                    break
            if not choices:
                break
            temperature = options["temperature"]
            if temperature == 0:
                token = choices[0]["token"]
            else:
                strongest = choices[0]["weight"]
                weights = [(row["weight"] / strongest) ** (1 / temperature) /
                           (1 + .6 * output[-12:].count(row["token"])) for row in choices]
                token = rng.choices([row["token"] for row in choices], weights=weights, k=1)[0]
            if token == END:
                break
            output.append(token)
            cursor.append(token)
            if token in ".!?" and len(output) >= min(32, budget // 2):
                break
        value = detokenize(output).strip()
        if value:
            drafts.append(value[:1].upper() + value[1:])
    return drafts


def preferences(system):
    style = system.casefold()
    forced_prefix = re.search(
        r"""(?:start|begin|open)\s+(?:(?:each|every|your)\s+(?:answer|reply|response)\s+)?with\s+["“]([^"”]{1,100})["”]""",
        system, re.I)
    return {
        "short": bool(re.search(r"brief|concis|succinct|one[- ]sentence|short answer", style)),
        "detailed": bool(re.search(r"in depth|in detail|detailed|thorough|elaborat", style)),
        "bullet": bool(re.search(r"bullets?|bullet points?|numbered list", style)
                       and not re.search(r"(?:no|avoid|never use|without) (?:any )?(?:bullets?|lists?)", style)),
        "numbered": "numbered list" in style,
        "one": bool(re.search(r"(?:one|1|single)[- ]sentence", style)),
        "prefix": forced_prefix.group(1).strip() if forced_prefix else
                  ("Aye. " if re.search(r"\bpirate\b", style) else ""),
    }


def format_list(items, numbered):
    return "\n".join(f"{i}. {item}" if numbered else f"- {item}" for i, item in enumerate(items, 1))


def format_draft(text, style):
    if not text:
        return text
    parts = [part.strip() for part in SENTENCES.split(text) if part.strip()]
    if style["one"]:
        parts = parts[:1]
    elif style["short"] and not style["detailed"]:
        parts = parts[:2]
    return format_list(parts, style["numbered"]) if style["bullet"] else " ".join(parts)


def apply_prefix(text, prefix):
    if text and prefix and not text.casefold().startswith(prefix.strip().casefold()):
        return prefix.strip() + ("\n\n" if text.startswith(("- ", "1. ")) else " ") + text
    return text
