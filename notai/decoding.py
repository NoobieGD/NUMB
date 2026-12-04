import re
import string
from collections import Counter

from .subword import BYTE, EOS


_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
_EDIT_WORD = re.compile(r"\w+(?:['’]\w+)*")
_NUMBER = re.compile(r"(?<!\w)\d+(?:(?:[:.,])\d+)*(?!\w)")
_ASCII_PUNCTUATION = string.punctuation.encode("ascii")
_UNICODE_PUNCTUATION = ("“", "”", "‘", "’", "—", "–", "…", "«", "»", "¿", "¡", "。", "，", "！", "？")
_LOG_HEADER = re.compile(r"\[\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\]"
                         r"\s*[^:\r\n]{1,60}:\s*")
_TURN_HEADER = re.compile(r"(?:user|assistant|notai):\s*", re.I)
_NEXT_TURN = re.compile(r"\n[ \t]*(?:user|assistant|notai):", re.I)
_PARTIAL_HEADER = re.compile(r"^\s*\[(?![^\]\n]+\]\()|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\s+\d{1,2}:\d{2}")


def clean_reply(text):
    """Keep the text of one reply when a decoder emits transcript markup."""
    text = text.strip()
    for header in (_LOG_HEADER, _TURN_HEADER):
        text = header.sub("", text, count=1) if header.match(text) else text
    end = min((header.start() for pattern in (_LOG_HEADER, _NEXT_TURN) if (header := pattern.search(text))),
              default=len(text))
    return text[:end].strip()


def reply_words(text):
    return _WORD.findall(text.casefold().replace("’", "'"))


def edit_words(text):
    return _EDIT_WORD.findall(text.casefold().replace("’", "'"))


def alteration_percent(original, edited):
    """Word edit distance as a percentage of the longer version, rounded up."""
    first, second = edit_words(original), edit_words(edited)
    if not first and not second:
        return 0 if original == edited else 100
    if first == second:
        return 0
    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for row, word in enumerate(first, 1):
        current = [row]
        for column, other in enumerate(second, 1):
            current.append(min(previous[column] + 1, current[-1] + 1,
                               previous[column - 1] + (word != other)))
        previous = current
    return (previous[-1] * 100 + len(first) - 1) // len(first)


def reply_shape(text):
    """Reject obvious token loops, incomplete headers, and malformed text."""
    words = reply_words(text)
    if not words or _PARTIAL_HEADER.search(text) or "\ufffd" in text:
        return False
    if re.search(r"[.!?][,;]|[,;][.!?]|\b([^\W\d_]+)\s+\1\b", text, re.I):
        return False
    pairs = list(zip(words, words[1:]))
    triples = list(zip(words, words[1:], words[2:]))
    if len(set(triples)) != len(triples):
        return False
    if len(pairs) > 4 and len(set(pairs)) < .83 * len(pairs):
        return False
    if len(words) >= 5 and Counter(words).most_common(1)[0][1] * 2 >= len(words):
        return False
    return words[-1] not in {"a", "an", "the", "of", "with", "and", "because"} or text.endswith(("?", "!", "…"))


def build_lexicon(texts):
    vocabulary = set()
    for text in texts:
        vocabulary.update(_WORD.findall(text))
    return sorted(vocabulary)


class WordDecoder:
    """Constrain neural subwords to complete words and numeric fields."""

    def __init__(self, tokenizer, prompt, evidence):
        lexical = set(getattr(tokenizer, "lexicon", ()))
        lexical.update(_WORD.findall(prompt))
        lexical.update(_WORD.findall(evidence))
        lexical.update(("a", "A", "I", "OK", "Not", "The", "It", "Yes", "No"))
        forms = lexical | {word.lower() for word in lexical} | {word[:1].upper() + word[1:] for word in lexical}
        self.words = {word.encode("utf-8") for word in forms}
        self.prefixes = {word[:index] for word in self.words for index in range(1, len(word) + 1)}
        self.numbers = {value.encode("ascii") for value in _NUMBER.findall(evidence) if value.isascii()}
        self.number_prefixes = {value[:index] for value in self.numbers for index in range(1, len(value) + 1)}
        self.symbols = tokenizer.symbols
        self.punctuation = {bytes([character]) for character in _ASCII_PUNCTUATION}
        self.punctuation.update(value.encode("utf-8") for value in _UNICODE_PUNCTUATION)

    def complete(self, state):
        if not state or state in self.words:
            return True
        if state[:1].isdigit():
            return state in self.numbers if self.numbers else state[-1:].isdigit()
        return False

    def advance(self, state, token):
        if token == EOS:
            return b"" if self.complete(state) else None
        if token < BYTE:
            return None
        symbol = self.symbols[token]
        trimmed = symbol.lstrip()
        if trimmed != symbol:
            if not self.complete(state):
                return None
            state = b""
            symbol = trimmed
        if not symbol:
            return b""
        combined = state + symbol
        if combined in self.prefixes or combined in self.number_prefixes:
            return combined
        if not self.numbers and re.fullmatch(rb"[0-9][0-9:.,]{0,13}", combined):
            return combined
        if symbol in self.punctuation and self.complete(state):
            if state[:1].isdigit() and symbol == b":" and self.numbers:
                return None
            return b""
        return None
