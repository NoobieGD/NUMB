import collections
import difflib
import math
import re

from .config import EFFORTS
from .lexical import SENTENCES, apply_prefix, format_list, preferences, terms


_FILLER = {
    "answer", "brief", "bullet", "correctly", "detail", "detailed", "english", "exactly",
    "example", "explain", "hi", "hey", "kind", "line", "paragraph", "plain", "please",
    "point", "question", "sentence", "short", "simple", "step", "sure", "thank", "word",
}
_GENERIC = {"best", "different", "easy", "good", "important", "long", "right", "thing", "time"}
_CLAUSE = re.compile(
    r"(?<=\?)\s+|\n(?=\s*(?:\d+[.)]\s|[-*]\s))|"
    r",?\s+(?:and\s+)?(?:also\s+|and\s+)(?=(?:can|could|does|how|is|what|when|where|which|who|why|would)\b)",
    re.I,
)
_REFERENCE = re.compile(r"\b(?:it|that|them|those|this|earlier|above|previous|more about|go on)\b", re.I)
_FACT = re.compile(
    r"\bmy\s+(?P<subject>[\w][\w -]{0,40}?)\s+(?:is named|is called|is|was)\s+"
    r"(?P<value>[^.!?\n]{1,72}?)(?=[.!?\n]|$|,\s*(?:and|please|can)\b)", re.I,
)
_FACT_QUERY = re.compile(
    r"\bwhat(?:['’]s| is| was)\s+my\s+(?P<subject>[\w][\w -]{0,40}?)"
    r"(?:\s+(?:called|named|again))?[?.!]*(?:\s*$|\s*\n)", re.I,
)
_SUMMARY = re.compile(r"\b(?:summa[rz]i[sz]e|summary of|sum up)\b[^:\n]{0,90}[:\n]\s*(.+)", re.I | re.S)
_ORDERS = {
    "age": ("older", "younger", "oldest", "youngest"),
    "height": ("taller", "shorter", "tallest", "shortest"),
    "weight": ("heavier", "lighter", "heaviest", "lightest"),
    "speed": ("faster", "slower", "fastest", "slowest"),
    "position": ("higher", "lower", "highest", "lowest"),
}
_COMPARISON = re.compile(
    r"\b([\w-]+)\s+(?:is|was)\s+(" + "|".join(word for values in _ORDERS.values() for word in values[:2])
    + r")\s+than\s+([\w-]+)\b", re.I,
)


def key_terms(text):
    return [word for word in terms(text) if word not in _FILLER]


def prompts(text):
    parts = [part.strip(" \t\r\n-,") for part in _CLAUSE.split(text)]
    meaningful = [part for part in parts if key_terms(part)]
    return meaningful[:4] or [text]


def nearby_context(prompt, history):
    if len(key_terms(prompt)) > 2 and not _REFERENCE.search(prompt):
        return ""
    for turn in reversed(history):
        if turn["role"] == "user" and len(key_terms(turn["text"])) > 1:
            return turn["text"][:620]
    return ""


def focus(text):
    match = re.search(
        r"(?<=[.!])\s+(?=(?:can|could|do|does|how|is|what|when|where|which|who|why|would)\b)[^?]+\?",
        text, re.I,
    )
    if not match:
        return text, ""
    return text[match.start():].strip(), text[:match.start()].strip()


def model_words(db, words):
    if not words or not db.execute("SELECT 1 FROM sqlite_master WHERE name='vocabulary'").fetchone():
        return {}, {}
    bindings = ",".join("?" for _ in words)
    counts = dict((row["term"], row["documents"]) for row in db.execute(
        f"SELECT term, documents FROM vocabulary WHERE term IN ({bindings})", words))
    corrections = {}
    for word in words:
        if word in counts or len(word) < 6 or not word.isalpha():
            continue
        prefix = word[:3]
        candidates = [row[0] for row in db.execute(
            "SELECT term FROM vocabulary WHERE term >= ? AND term < ? LIMIT 150", (prefix, prefix + "\U0010ffff"))]
        close = difflib.get_close_matches(word, candidates, n=1, cutoff=.85)
        if close:
            corrections[word] = close[0]
    return counts, corrections


def character_match(db, prompt):
    def grams(value):
        value = " ".join(re.findall(r"[^\W_]+", value.casefold()))
        return {value[i:i + 3] for i in range(len(value) - 2)}

    requested = grams(prompt)
    best, checked = None, 0
    for row in db.execute("SELECT * FROM passages ORDER BY id"):
        checked += 1
        features = grams(f"{row['question']} {row['title']} {row['body']}")
        score = len(requested & features) / max(1, len(requested | features))
        if best is None or score > best["score"]:
            best = dict(row, score=score, hits=[], exact=False, weak_match=True)
    return ([best] if best else []), checked


def search(db, prompt, context, effort, closest=False):
    primary = key_terms(prompt)[:22]
    previous = key_terms(context)[:10]
    keys = list(dict.fromkeys(primary + previous))
    if not keys:
        return character_match(db, prompt) if closest else ([], 0)
    counts, corrections = model_words(db, keys)
    size = int(db.execute("SELECT max(id) FROM passages").fetchone()[0] or 1)

    def weight(word):
        base = 1 + .34 * math.log((size + 1) / (counts.get(word, max(1, size // 6)) + 1))
        return base * (.62 if word in _GENERIC else 1)

    query = " OR ".join(f'"{word}"' for word in dict.fromkeys(keys + list(corrections.values())))
    limit = EFFORTS[effort][0] * 2
    rows = db.execute("""
        SELECT p.* FROM search JOIN passages p ON p.id=search.rowid
        WHERE search MATCH ? ORDER BY bm25(search, 2.2, 8.0, 1.0, 0.5) LIMIT ?
    """, (query, limit)).fetchall()
    if closest and not rows:
        return character_match(db, prompt)
    pool = set(primary or previous)
    total = sum(weight(word) for word in pool) or 1
    context_set = set(previous)

    def matching(words):
        return {word for word in pool if word in words or corrections.get(word) in words}

    def coverage(found):
        return sum(weight(word) * (.8 if word in corrections else 1) for word in found) / total

    results = []
    for row in rows:
        item = dict(row)
        title = set(key_terms(item["title"]))
        body = set(key_terms(item["body"]))
        variants = [item["question"], *(item.get("aliases") or "").splitlines()]
        question_terms = [set(key_terms(text)) for text in variants]
        question_match, question_size = max(
            ((matching(words), max(1, len(words))) for words in question_terms),
            key=lambda value: (coverage(value[0]), len(value[0]) / value[1]),
        )
        question_union = set().union(*question_terms)
        variants_match = matching(question_union)
        matched = variants_match | matching(title | body)
        exact = bool(question_match and any(pool == words for words in question_terms))
        align = coverage(question_match)
        evidence = coverage(matched)
        context_hit = len(context_set & (title | body | question_union))
        strong_terms = matched - _GENERIC
        candidate_is_pair = bool(item["question"])
        if candidate_is_pair:
            safe = exact or (align >= .40 and len(question_match) >= 2 and evidence >= .54)
            safe |= len(variants) > 1 and len(variants_match - _GENERIC) >= 3 and evidence >= .46
            safe |= len(pool) == 1 and bool(question_match) and (len(variants) > 1 or question_size <= 3)
            safe |= len(pool) <= 2 and bool(strong_terms) and evidence >= .85 and align >= .55
            safe |= bool(context_hit and context_set - pool and strong_terms and evidence >= .75)
        else:
            safe = (len(strong_terms) >= 2 and evidence >= .52) or (len(pool) <= 2 and bool(strong_terms) and evidence >= .85)
            safe |= len(pool) <= 3 and bool(matching(title) - _GENERIC) and evidence >= .52
            safe |= bool(context_hit and context_set - pool and strong_terms and evidence >= .75)
        if not safe and not closest:
            continue
        score = (4.1 * align + 1.6 * (len(question_match) / question_size) + 2.4 * evidence
                 + .75 * coverage(matching(title)) + min(1.0, .27 * context_hit) + (2.4 if exact else 0))
        if item["source"].startswith("starter/dolly-"):
            score -= .26
        item.update(score=score, hits=sorted(matched), exact=exact, weak_match=not safe)
        results.append(item)
    results.sort(key=lambda result: result["score"], reverse=True)
    return results, len(rows)


def sentences(text):
    return [piece.strip() for piece in SENTENCES.split(text.strip()) if piece.strip()]


def summarize(prompt, history, effort):
    match = _SUMMARY.search(prompt)
    source = match[1].strip() if match else ""
    if not source and re.search(r"\bsumma[rz]i[sz]e\b", prompt, re.I) and _REFERENCE.search(prompt):
        source = next((turn["text"] for turn in reversed(history) if turn["role"] == "user"
                       and len(turn["text"].split()) >= 28), "")
    parts = sentences(source)
    if len(parts) < 2:
        return ""
    requested = re.search(r"\b([1-6]|one|two|three|four|five|six)\s+(?:bullets?|sentences?|points?)\b",
                          prompt, re.I)
    amount = {"Low": 2, "Medium": 3, "High": 4, "Max": 5}[effort]
    if requested:
        values = {word: index for index, word in enumerate(("one", "two", "three", "four", "five", "six"), 1)}
        value = requested[1].casefold()
        amount = values[value] if value in values else int(value)
    frequency = collections.Counter(word for part in parts for word in set(key_terms(part)))
    scores = []
    for index, part in enumerate(parts):
        words = key_terms(part)
        coherence = sum(math.log1p(frequency[word]) for word in words) / max(1, len(words) ** .68)
        scores.append((coherence + .45 / (1 + index), index))
    indices = sorted(index for _, index in sorted(scores, reverse=True)[:amount])
    picked = [parts[index] for index in indices]
    return format_list(picked, False) if re.search(r"\bbullets?\b", prompt, re.I) else " ".join(picked)


def remembered_fact(prompt, history):
    question = prompt.split("?", 1)[0].strip()
    ask = _FACT_QUERY.search(question)
    if not ask:
        return ""
    requested = re.sub(r"\s+(?:called|named|again)$", "", ask["subject"].casefold()).strip()
    for turn in reversed(history):
        if turn["role"] != "user":
            continue
        for match in _FACT.finditer(turn["text"]):
            subject = match["subject"].casefold().strip()
            if requested in {subject, f"{subject}'s name", f"{subject}’s name"}:
                return match["value"].strip(" \"“”")
    return ""


def reason_about_order(prompt, history):
    question = re.search(
        r"\b(?:who|which(?: \w+)?)\s+(?:is|was)\s+(?:the\s+)?("
        + "|".join(word for values in _ORDERS.values() for word in values[2:]) + r")\b", prompt, re.I,
    )
    if not question:
        return ""
    requested = question[1].casefold()
    higher, lower, maximum, _ = next(values for values in _ORDERS.values() if requested in values[2:])
    graph = collections.defaultdict(set)
    labels = {}
    examples = _COMPARISON.findall(prompt)
    if not examples:
        for turn in reversed(history):
            if turn["role"] == "user":
                examples = _COMPARISON.findall(turn["text"])
                if examples:
                    break
    for left, relation, right in examples:
        relation = relation.casefold()
        if relation not in {higher, lower}:
            continue
        labels.update({left.casefold(): left, right.casefold(): right})
        a, b = left.casefold(), right.casefold()
        if (relation == higher) != (requested == maximum):
            a, b = b, a
        graph[a].add(b)
    if len(labels) < 2:
        return ""
    winners = []
    for name in labels:
        seen, pending = set(), list(graph[name])
        while pending:
            item = pending.pop()
            if item not in seen:
                seen.add(item)
                pending.extend(graph[item] - seen)
        if name not in seen and len(seen) == len(labels) - 1:
            winners.append(name)
    return f"{labels[winners[0]]} is the {requested}." if len(winners) == 1 else ""


def cite(row):
    return {"path": row["source"], "title": row["title"], "excerpt": row["body"][:950]}


def select_segments(row, prompt, style, max_words):
    body = row["body"].strip()
    pieces = sentences(body)
    if not pieces:
        return ""
    wanted = set(key_terms(prompt))
    fact = bool(re.search(r"^\s*(?:when|where|who|how many|what time|which)\b", prompt, re.I))
    if fact and not row["question"] and len(pieces) > 1:
        candidates = sorted(range(len(pieces)), key=lambda index: (
            len(wanted & set(key_terms(pieces[index]))), -index), reverse=True)
        if candidates and wanted & set(key_terms(pieces[candidates[0]])):
            pieces = [pieces[candidates[0]], *[pieces[index] for index in sorted(candidates[1:2])
                                               if wanted & set(key_terms(pieces[index]))]]
    limit = 1 if style["one"] else 2 if style["short"] and not style["detailed"] else 12
    reply, used = [], 0
    for part in pieces[:limit]:
        words = part.split()
        if used + len(words) > max_words:
            if not reply:
                reply.append(" ".join(words[:max_words]).rstrip(",;:") + "…")
            break
        reply.append(part)
        used += len(words)
    if style["bullet"]:
        return format_list([re.sub(r"^(?:[-*+] |\d+\. )", "", piece) for piece in reply], style["numbered"])
    joiner = "\n" if re.search(r"(?m)^[ \t]*(?:[-*+] |\d+\. )", body) else " "
    return joiner.join(reply)


def grounded_reply(primary, fallback, prompt, history, options):
    style = preferences(f"{options['system']}\n{prompt}")
    parts = prompts(prompt)
    answers, sources = [], []
    looked_at = 0
    used = set()
    for index, part in enumerate(parts, 1):
        ask, context = focus(part)
        prior = " ".join((context, nearby_context(ask, history))).strip()
        ranked, count = search(primary, ask, prior, options["effort"])
        looked_at += count
        if fallback is not None and not ranked:
            ranked, count = search(fallback, ask, prior, options["effort"])
            looked_at += count
        if not ranked:
            if len(parts) > 1:
                answers.append(f"{index}. I don’t have enough training text to answer this part.")
            continue
        row = ranked[0]
        if row["body"] in used:
            continue
        chunk = select_segments(row, ask, style, max(15, options["max_tokens"] // len(parts)))
        if not chunk:
            continue
        used.add(row["body"])
        answers.append((f"{index}. " if len(parts) > 1 else "") + chunk)
        sources.append(cite(row))
    if not sources:
        return "", [], looked_at
    return apply_prefix("\n\n".join(answers), style["prefix"]), sources, looked_at
