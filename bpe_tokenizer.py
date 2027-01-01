"""Deterministic, dependency-free UTF-8 byte-pair encoding.

All 256 bytes are represented, so unseen characters never require UNK.
Frequent adjacent pairs are merged within pre-token chunks. Whitespace,
case, punctuation and digits are losslessly retained.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import heapq
import re

SPECIAL = ["<BOS>", "<EOS>", "<UNK>"]
BASE = len(SPECIAL)
CHUNKS = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)


def merge_pair(seq, pair, new):
    out = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class ByteBPE:
    def __init__(self, merges=()):
        self.merges = [tuple(map(int, p)) for p in merges]
        self.pieces = [b""] * BASE + [bytes([i]) for i in range(256)]
        self.ranks = {}
        for pair in self.merges:
            if len(pair) != 2 or pair in self.ranks or any(i < BASE or i >= len(self.pieces) for i in pair):
                raise ValueError("Invalid BPE merge table")
            self.ranks[pair] = len(self.pieces)
            self.pieces.append(self.pieces[pair[0]] + self.pieces[pair[1]])

    @property
    def vocab_size(self):
        return len(self.pieces)

    @property
    def vocab(self):
        # Unique, JSON-safe token labels, even for incomplete UTF-8 fragments.
        return SPECIAL + [f"bpe:{i}:{piece.hex()}" for i, piece in enumerate(self.pieces[BASE:], BASE)]

    @classmethod
    def fit(cls, texts, vocab_size=2048, min_frequency=2, cancel=None):
        if vocab_size < BASE + 256 or min_frequency < 1:
            raise ValueError("BPE vocabulary must be >=259; min_frequency must be positive")
        frequencies = Counter()
        for text in texts:
            if cancel and cancel():
                raise InterruptedError("BPE training cancelled")
            frequencies.update(CHUNKS.findall(text))
        sequences = [tuple(BASE+b for b in chunk.encode("utf-8")) for chunk in frequencies]
        weights = list(frequencies.values())
        counts = Counter()
        postings = defaultdict(set)
        for i, seq in enumerate(sequences):
            for pair, n in Counter(zip(seq, seq[1:])).items():
                counts[pair] += weights[i]*n
                postings[pair].add(i)
        heap = [(-n, pair) for pair, n in counts.items() if n >= min_frequency]
        heapq.heapify(heap)
        merges = []
        while heap and BASE+256+len(merges) < vocab_size:
            if cancel and cancel():
                raise InterruptedError("BPE training cancelled")
            neg, pair = heapq.heappop(heap)
            if counts[pair] != -neg:
                continue
            if -neg < min_frequency:
                break
            new = BASE+256+len(merges)
            affected = list(postings[pair])
            changed = set()
            for i in affected:
                before = sequences[i]
                after = merge_pair(before, pair, new)
                old_pairs = Counter(zip(before, before[1:]))
                new_pairs = Counter(zip(after, after[1:]))
                for p in old_pairs.keys() | new_pairs.keys():
                    delta = new_pairs[p]-old_pairs[p]
                    if delta:
                        counts[p] += weights[i]*delta
                        changed.add(p)
                    if new_pairs[p]:
                        postings[p].add(i)
                    else:
                        postings[p].discard(i)
                sequences[i] = after
            merges.append(pair)
            for p in changed:
                if counts[p] >= min_frequency:
                    heapq.heappush(heap, (-counts[p], p))
        return cls(merges)

    @lru_cache(maxsize=32768)
    def _encode_chunk(self, chunk):
        seq = tuple(BASE+b for b in chunk.encode("utf-8"))
        while len(seq)>1:
            pair = min(zip(seq, seq[1:]), key=lambda p:self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            seq = merge_pair(seq, pair, self.ranks[pair])
        return seq

    def encode(self, text):
        return [i for chunk in CHUNKS.findall(text) for i in self._encode_chunk(chunk)]

    def decode(self, ids, errors="strict"):
        return b"".join(self.pieces[i] for i in ids if i>=BASE).decode("utf-8", errors=errors)

    def record(self):
        return {"algorithm":"utf8_byte_pair_encoding_v1", "merges":[list(p) for p in self.merges]}

    @classmethod
    def restore(cls, record):
        if record.get("algorithm") != "utf8_byte_pair_encoding_v1":
            raise ValueError("Not a BPE tokenizer checkpoint")
        return cls(record["merges"])
