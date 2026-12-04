import re
from collections import Counter


PAD, BOS, EOS, SYSTEM, USER, ASSISTANT = range(6)
BYTE_OFFSET = 6
PIECE_OFFSET = BYTE_OFFSET + 256
PIECES = re.compile(r" ?[^\W_]+(?:['’][^\W_]+)*|_|[^\w\s]|\s+", re.UNICODE)


class Tokenizer:
    """Frequent text pieces backed by every UTF-8 byte."""

    def __init__(self, pieces):
        self.pieces = list(pieces)
        self.ids = {piece: PIECE_OFFSET + i for i, piece in enumerate(self.pieces)}

    @classmethod
    def learn(cls, passages, size):
        counts = Counter()
        for item in passages:
            for value in (item.text, item.question, item.system, *item.aliases):
                counts.update(piece for piece in PIECES.findall(value) if 1 < len(piece.encode("utf-8")) <= 52)
        ranked = sorted(counts, key=lambda piece: (-counts[piece] * (len(piece.encode("utf-8")) - 1), piece))
        return cls(ranked[:size - PIECE_OFFSET])

    def __len__(self):
        return PIECE_OFFSET + len(self.pieces)

    def encode(self, text):
        output = []
        for piece in PIECES.findall(text):
            token = self.ids.get(piece)
            if token is not None:
                output.append(token)
            else:
                output.extend(byte + BYTE_OFFSET for byte in piece.encode("utf-8"))
        return output

    def decode(self, tokens):
        output = bytearray()
        for token in tokens:
            if BYTE_OFFSET <= token < PIECE_OFFSET:
                output.append(token - BYTE_OFFSET)
            elif token >= PIECE_OFFSET:
                output.extend(self.pieces[token - PIECE_OFFSET].encode("utf-8"))
        return output.decode("utf-8", errors="replace")
