"""Compact word-order check for the English Starter model's drafts."""

import array
import re
import zlib

from .decoding import reply_words


TABLE_SIZE = 1 << 19
_TOKENS = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+|[.!?]", re.UNICODE)


def tokens(value):
    return ["0" if token.isdigit() else token.replace("’", "'") for token in _TOKENS.findall(value.casefold())]


def slots(words, size=TABLE_SIZE):
    for width in (2, 3):
        yield [zlib.crc32("\x1f".join(words[i:i + width]).encode()) & (size - 1)
               for i in range(len(words) - width + 1)]


def train_table(texts):
    table = array.array("B", [0]) * TABLE_SIZE
    for text in texts:
        words = tokens(text)
        for indices in slots(words):
            for index in indices:
                table[index] = min(255, table[index] + 1)
    return bytes(table)


def fluency_score(table, words):
    scores = []
    for indices in slots(words, len(table)):
        scores.append(sum(.55 * (table[index] >= 1) + .25 * (table[index] >= 3) + .20 * (table[index] >= 8)
                          for index in indices) / max(1, len(indices)))
    return scores[0] * .7 + scores[1] * .3


def calibrated_guard(clean_texts, validation_texts):
    table = train_table(clean_texts)
    validation = [tokens(text) for text in validation_texts]
    samples = sorted(fluency_score(table, words) for words in validation if len(words) >= 8)
    # Keep a floor because shuffled text can still contain common short phrases.
    threshold = max(.60, min(.65, samples[len(samples) // 12])) if samples else .60
    return {"table": table, "threshold": threshold, "validation_samples": len(samples)}


def draft_fluency(guard, text):
    if not guard or len(reply_words(text)) < 8:
        return None
    table = guard.get("table", b"")
    if not isinstance(table, bytes) or len(table) != TABLE_SIZE:
        return None
    return fluency_score(table, tokens(text))


def complete_draft(guard, text):
    """Keep the useful sentence when a sampled continuation loses its way."""
    if not guard:
        return text
    boundary = 0
    for ending in re.finditer(r"""[.!?](?:["'”’])?(?=\s|$)""", text):
        phrase = text[boundary:ending.end()].strip()
        if boundary and len(reply_words(phrase)) >= 8:
            score = draft_fluency(guard, phrase)
            if score is not None and score < guard["threshold"]:
                return text[:boundary].strip()
        boundary = ending.end()
    if boundary and text[boundary:].strip():
        return text[:boundary].strip()
    return text
