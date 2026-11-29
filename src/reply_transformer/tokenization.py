"""Spanish whole-word tokenizer with reversible UTF-8 byte fallback."""
from collections import Counter
import json
import re

BOS, EOS = 0, 1
BYTE_OFFSET = 2
WORD_OFFSET = BYTE_OFFSET + 256
PIECES = re.compile(r"\w+|[^\w]+", re.UNICODE)


class Hybrid:
    def __init__(self, docs, size):
        counts = Counter(p for doc in docs for p in PIECES.findall(doc["text"])
                         if p[0].isalnum() or p[0] == "_")
        self.words = [w for w, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:size-WORD_OFFSET]]
        self.ids = {w: i + WORD_OFFSET for i, w in enumerate(self.words)}
        assert len(self.words) == size-WORD_OFFSET

    @classmethod
    def load(cls, path):
        spec = json.loads(path.read_text())
        assert (spec['bos_id'], spec['eos_id'], spec['byte_offset'], spec['word_offset']) == (BOS, EOS, BYTE_OFFSET, WORD_OFFSET)
        self = cls.__new__(cls)
        self.words = spec['words']
        self.ids = {w: i + WORD_OFFSET for i, w in enumerate(self.words)}
        return self

    def encode(self, text):
        result = []
        for piece in PIECES.findall(text):
            if piece in self.ids:
                result.append(self.ids[piece])
            else:
                result.extend(b + BYTE_OFFSET for b in piece.encode("utf-8"))
        return result

    def decode(self, ids):
        return b"".join(bytes([i-BYTE_OFFSET]) if i < WORD_OFFSET else self.words[i-WORD_OFFSET].encode("utf-8")
                         for i in ids if i >= BYTE_OFFSET).decode("utf-8", errors="replace")

    def save(self, path):
        path.write_text(json.dumps(dict(bos_id=BOS, eos_id=EOS, byte_offset=BYTE_OFFSET,
                                       word_offset=WORD_OFFSET, words=self.words), ensure_ascii=False))


class ByteBPE:
    """Reversible byte-level BPE wrapper (v2) with BOS=0, EOS=1, native IDs shifted by +2."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer  # lazy import so Hybrid remains stdlib-only
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, text):
        return [i + 2 for i in self.tokenizer.encode(text).ids]

    def decode(self, ids):
        return self.tokenizer.decode([i - 2 for i in ids if i >= 2])

    def save(self, path):
        self.tokenizer.save(str(path))


def load_tokenizer(path):
    """Auto-detect and load either Hybrid (v1) or ByteBPE (v2) tokenizer JSON."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    if "words" in spec and "byte_offset" in spec:
        return Hybrid.load(path)
    return ByteBPE.load(path)
