import heapq
from collections import Counter, defaultdict
from functools import lru_cache

from .tokenizer import PIECES


PAD, BOS, EOS, SYSTEM, USER, ASSISTANT, EVIDENCE, END_EVIDENCE = range(8)
BYTE = 8
FIRST_MERGE = BYTE + 256


def combine(ids, pair, replacement):
    output = []
    index = 0
    while index < len(ids):
        if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
            output.append(replacement)
            index += 2
        else:
            output.append(ids[index])
            index += 1
    return tuple(output)


class Subwords:
    """Train byte-pair merges on text pieces with exact UTF-8 round trips."""

    def __init__(self, merges):
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.symbols = [b""] * BYTE + [bytes([value]) for value in range(256)]
        for left, right in self.merges:
            self.symbols.append(self.symbols[left] + self.symbols[right])

    @classmethod
    def learn(cls, texts, capacity):
        counts = Counter()
        for text in texts:
            counts.update(PIECES.findall(text))
        words = [tuple(value + BYTE for value in piece.encode("utf-8")) for piece in counts]
        frequencies = list(counts.values())
        occurrences = defaultdict(set)
        weight = Counter()
        for index, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                occurrences[pair].add(index)
                weight[pair] += frequencies[index]
        heap = [(-votes, pair) for pair, votes in weight.items() if votes >= 2]
        heapq.heapify(heap)
        merges = []
        while heap and FIRST_MERGE + len(merges) < capacity:
            negative_count, pair = heapq.heappop(heap)
            if weight[pair] != -negative_count:
                continue
            changed = set()
            replacement = FIRST_MERGE + len(merges)
            merges.append(pair)
            for index in sorted(occurrences[pair]):
                old = words[index]
                new = words[index] = combine(old, pair, replacement)
                old_pairs = Counter(zip(old, old[1:]))
                new_pairs = Counter(zip(new, new[1:]))
                for updated in old_pairs.keys() | new_pairs.keys():
                    if not new_pairs[updated]:
                        occurrences[updated].discard(index)
                    else:
                        occurrences[updated].add(index)
                    weight[updated] += frequencies[index] * (new_pairs[updated] - old_pairs[updated])
                    changed.add(updated)
            for updated in changed:
                if weight[updated] >= 2:
                    heapq.heappush(heap, (-weight[updated], updated))
        return cls(merges)

    def __len__(self):
        return len(self.symbols)

    @lru_cache(maxsize=16384)
    def piece_ids(self, piece):
        ids = tuple(value + BYTE for value in piece.encode("utf-8"))
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda current: self.ranks.get(current, len(self.merges)))
            rank = self.ranks.get(pair)
            if rank is None:
                break
            ids = combine(ids, pair, FIRST_MERGE + rank)
        return ids

    def encode(self, text):
        return [token for piece in PIECES.findall(text) for token in self.piece_ids(piece)]

    def decode(self, tokens):
        return b"".join(self.symbols[token] for token in tokens).decode("utf-8", errors="replace")
