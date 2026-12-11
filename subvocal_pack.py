#!/usr/bin/env python3
"""
subvocal_pack.py  --  BPE n-gram codec + instruction retrieval + Validity Gate,
                      with the ten exclusion principles of "The Subvocalisation Paradox"
                      as named, individually switchable methods.

Pipeline:
  BPE -> sort by freq -> delta+varint position index -> n-gram / retrieval / generation
      -> ten principles shape every next-token distribution -> Validity Gate

Principles (each is a method on InstructGenerator and a boolean switch):
    p01 phonological    consonant-skeleton pathway (pk(w[i-2]), pk(w[i-1])) -> w[i]
    p02 representation  keep original surface form (case); off = lossy lowercase output
    p03 articulatory    back off n-gram order -> ... -> unigram; off = no back-off, fail silently
    p04 temporal        skip-gram pathway w[i-2] -> w[i]
    p05 recursive       penalise tokens / bigrams already repeated        (uses --rep)
    p06 lexical         map unknown prompt words to the nearest known word
    p07 attentional     bias toward the prompt's content tokens           (uses --gamma)
    p08 modal           document-level channel: retrieved examples' vocabulary  (uses --bias)
    p09 evolutionary    pre-lexical token-shape substrate (punct / short / content)
    p10 ontological     latent topic state grown from the output, never emitted
                        (acts through p08, so it needs p08 on)

Corpus format:
  <|user|>\n{instruction}\n<|assistant|>\n{response}\n<|end|>\n

Usage:
  pip install numpy datasets          # datasets only needed for --hf
  python subvocal_pack.py --demo --report                      # ablation table, tiny built-in corpus
  python subvocal_pack.py alpaca_gpt4_data.json --report       # ablation table, local file
  python subvocal_pack.py alpaca_gpt4_data.json --chat         # interactive
  python subvocal_pack.py alpaca_gpt4_data.json --off p05 p07 --ask "Explain how vaccines work"
  python subvocal_pack.py --hf WizardLM/WizardLM_evol_instruct_V2_196k --max-examples 20000 \
      --vocab 4096 --order 6 --save wiz.pack --ask "Write a haiku about autumn"
  python subvocal_pack.py --load wiz.pack --chat

Coherence controls (new): --order/--min-order set how long a context must match before the model is
allowed to continue from it; --pathway-order stops the skip-gram / phonetic pathways (p04, p01) from adding
noise when the main n-gram match is weak; generation stops at <|end|>, <|user|> or <|assistant|>.

In chat: /on p05  /off p05  /principles  plus the original /gate /maxgate /temp /bias /copy /rep /obey /len /ctx /clear /quit
"""
import os

os.environ.setdefault("MULTIPROCESSING_START_METHOD", "spawn")

import re
import math
import json
import gzip
import time
import struct
import random
import argparse
from itertools import combinations
from collections import Counter, defaultdict
from dataclasses import dataclass, fields, replace
from difflib import get_close_matches
from functools import cached_property, lru_cache

import numpy as np

U, A, END_TAG = "<|user|>\n", "<|assistant|>\n", "<|end|>"
T0 = time.time()

LEAD_GAIN = 25.0  # strength of that steering; it only applies during the opening tokens
LEAD_STEPS = 16   # how many opening tokens follow the retrieved responses (principle 08)
STOP_RE = re.compile(r"<\|(?:end|user|assistant)\|>")
PARTIAL_STOP_RE = re.compile(r"<\|?[a-z]*\|?$")

PRETOK = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+"""
)


def log(*msg):
    print(f"[{time.time() - T0:5.1f}s]", *msg, flush=True)


def disable_broken_resource_tracker():
    try:
        import multiprocess.resource_tracker as resource_tracker
        resource_tracker.ResourceTracker.__del__ = lambda self: None
    except Exception:
        pass


# ============================================================ data
DEMO_ROWS = [
    {"instruction": "Explain how photosynthesis works.", "input": "",
     "output": "Photosynthesis is the process plants use to convert sunlight, water and carbon dioxide into glucose and oxygen. It takes place in the chloroplasts, where chlorophyll captures light energy."},
    {"instruction": "Describe the water cycle.", "input": "",
     "output": "The water cycle describes how water evaporates from oceans, condenses into clouds, falls as rain and returns to the sea through rivers. Sunlight drives the evaporation of water."},
    {"instruction": "Explain how a computer stores data.", "input": "",
     "output": "A computer stores data as binary digits in memory and on disk. Programs read the data, process it in the processor and write the results back to storage."},
    {"instruction": "What is the role of the heart?", "input": "",
     "output": "The heart pumps blood around the body. Blood carries oxygen to the muscles and brain and returns carbon dioxide to the lungs."},
    {"instruction": "Explain how vaccines work.", "input": "",
     "output": "Vaccines train the immune system to recognise a pathogen. The body produces antibodies and memory cells, so a later infection is fought off quickly."},
    {"instruction": "Describe how a bill becomes a law.", "input": "",
     "output": "A bill is proposed, debated in committee and voted on in each chamber. If both chambers agree, the leader signs the bill and it becomes a law."},
    {"instruction": "Explain how reading works in the brain.", "input": "",
     "output": "Reading recruits the visual system, language areas and memory. The eyes recognise letters, the brain links them to sounds and meaning, and understanding follows."},
    {"instruction": "What causes the seasons?", "input": "",
     "output": "The seasons are caused by the tilt of the Earth as it orbits the Sun. When a hemisphere tilts toward the Sun it receives more light and the weather is warmer."},
    {"instruction": "Describe how a car engine works.", "input": "",
     "output": "A car engine burns fuel and air inside cylinders. The explosions push pistons, which turn a crankshaft and drive the wheels."},
    {"instruction": "Explain how the internet works.", "input": "",
     "output": "The internet is a network of networks. Data is split into packets, routed across many computers and reassembled at the destination so a page can be displayed."},
    {"instruction": "Describe the process of digestion.", "input": "",
     "output": "Digestion breaks food into nutrients. The stomach mixes food with acid, the intestines absorb the nutrients and the body uses them for energy."},
    {"instruction": "Explain how a battery works.", "input": "",
     "output": "A battery converts chemical energy into electrical energy. Electrons flow from one terminal to the other through a circuit and power the device."},
]


def demo_pairs():
    return [(r["instruction"], r["output"]) for r in DEMO_ROWS]


def pairs_to_text(pairs):
    return "".join(f"{U}{i}\n{A}{o}\n{END_TAG}\n" for i, o in pairs)


def case_share(pairs):
    """What principle 02 protects: share of letters that are upper-case in the corpus."""
    letters = upper = 0
    for i, o in pairs:
        for ch in f"{i}{o}":
            if ch.isalpha():
                letters += 1
                upper += ch.isupper()
    return upper / letters if letters else 0.0


def format_example(row):
    if "conversations" in row and row["conversations"]:
        parts = []
        for turn in row["conversations"]:
            role = turn.get("from", turn.get("role", ""))
            val = (turn.get("value", turn.get("content", "")) or "").strip()
            if not val:
                continue
            if role in ("human", "user"):
                parts.append(f"{U}{val}\n")
            else:
                parts.append(f"{A}{val}\n{END_TAG}\n")
        return "".join(parts)

    ins = (row.get("instruction") or row.get("prompt") or "").strip()
    inp = (row.get("input") or "").strip()
    out = (row.get("output") or row.get("response") or "").strip()

    if not ins or not out:
        return ""
    if inp:
        ins = f"{ins}\n\n{inp}"

    return f"{U}{ins}\n{A}{out}\n{END_TAG}\n"


def extract_pairs_from_text(text):
    pairs = []
    for block in text.split(END_TAG):
        if U not in block or A not in block:
            continue
        _, after_u = block.split(U, 1)
        ins_part, resp_part = after_u.split(A, 1)
        ins = ins_part.strip()
        resp = resp_part.strip()
        if ins and resp:
            pairs.append((ins, resp))
    return pairs


def _iter_json_array(f):
    dec, st = json.JSONDecoder(), {"buf": "", "i": 0, "eof": False}

    def fill():
        more = f.read(1 << 22)
        if not more:
            st["eof"] = True
            return
        st["buf"] = st["buf"][st["i"]:] + more
        st["i"] = 0

    fill()
    k = st["buf"].find("[")
    if k < 0:
        return
    st["i"] = k + 1
    while True:
        while True:
            buf, i = st["buf"], st["i"]
            while i < len(buf) and buf[i] in " \t\r\n,":
                i += 1
            st["i"] = i
            if i < len(buf) or st["eof"]:
                break
            fill()
        buf, i = st["buf"], st["i"]
        if i >= len(buf) or buf[i] == "]":
            return
        try:
            obj, j = dec.raw_decode(buf, i)
        except json.JSONDecodeError:
            if st["eof"]:
                return
            fill()
            continue
        st["i"] = j
        yield obj


def iter_local_pairs(paths):
    """Alpaca-style rows (instruction/input/output), prompt/response, question/answer, chat lists."""
    for p in paths:
        if os.path.isdir(p):
            files = sorted(
                os.path.join(p, n)
                for n in os.listdir(p)
                if n.endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz", ".txt"))
            )
            yield from iter_local_pairs(files)
            continue
        if p.endswith(".txt"):
            with open(p, encoding="utf-8", errors="ignore") as f:
                yield from extract_pairs_from_text(f.read())
            continue
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8-sig", errors="ignore") as f:
            head = f.read(4096).lstrip()
        kind = "array" if head.startswith("[") else "lines"
        with op(p, "rt", encoding="utf-8-sig", errors="ignore") as f:
            objs = _iter_json_array(f) if kind == "array" else (
                json.loads(line) for line in f if line.strip()
            )
            for d in objs:
                if not isinstance(d, dict):
                    continue
                ins = (d.get("instruction") or d.get("prompt") or d.get("question") or "").strip()
                out = (d.get("output") or d.get("response") or d.get("answer") or "").strip()
                inp = (d.get("input") or d.get("context") or "").strip()
                if ins and out:
                    yield (f"{ins}\n\n{inp}" if inp else ins), out
                    continue
                msgs = d.get("conversations") or d.get("messages") or d.get("conversation") or []
                if isinstance(msgs, list):
                    u = a = None
                    for m in msgs:
                        if not isinstance(m, dict):
                            continue
                        role = str(m.get("from") or m.get("role") or "").lower()
                        val = str(m.get("value") if m.get("value") is not None else m.get("content") or "").strip()
                        if not val:
                            continue
                        if u is None and role in ("human", "user"):
                            u = val
                        elif u is not None and role in ("gpt", "assistant", "bot", "model"):
                            a = val
                            break
                    if u and a:
                        yield u, a


def load_hf_pairs(name, split="train", max_examples=20000):
    from datasets import load_dataset
    disable_broken_resource_tracker()
    ds = load_dataset(name, split=split)
    if max_examples and len(ds) > max_examples:
        ds = ds.shuffle(seed=0).select(range(max_examples))
    texts = [format_example(r) for r in ds]
    pairs = []
    for txt in texts:
        pairs.extend(extract_pairs_from_text(txt))
    return "".join(texts), pairs


# ============================================================ UTF-8-safe byte-level BPE
def merge_word(w, a, b, new):
    out, i, n = [], 0, len(w)
    while i < n:
        if i < n - 1 and w[i] == a and w[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(w[i])
            i += 1
    return out


def is_valid_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def utf8_merge_is_safe(left: bytes, right: bytes) -> bool:
    if is_valid_utf8(left) and is_valid_utf8(right):
        return True
    return is_valid_utf8(left + right)


class BPE:
    def __init__(self, merges):
        self.merges = [tuple(int(x) for x in m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}

        self.tok_bytes = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.tok_bytes.append(self.tok_bytes[a] + self.tok_bytes[b])

        self.cache = {}

    @property
    def size(self):
        return len(self.tok_bytes)

    @staticmethod
    def train(text, n_merges):
        if len(text) > 8_000_000:
            step = len(text) // 8
            text = "".join(text[i * step:i * step + 1_000_000] for i in range(8))

        counts = Counter(PRETOK.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]
        freq = list(counts.values())

        pair_counts = defaultdict(int)
        pair_locations = defaultdict(set)

        for word_index, word in enumerate(words):
            word_frequency = freq[word_index]
            for pair in zip(word, word[1:]):
                pair_counts[pair] += word_frequency
                pair_locations[pair].add(word_index)

        merges = []
        for merge_number in range(n_merges):
            if not pair_counts:
                break

            best = None
            best_count = 0
            for pair, count in pair_counts.items():
                if count <= best_count:
                    continue
                left = BPE._bytes_for_token(pair[0], merges)
                right = BPE._bytes_for_token(pair[1], merges)
                if not utf8_merge_is_safe(left, right):
                    continue
                best = pair
                best_count = count

            if best is None or best_count < 2:
                break

            new_token = 256 + merge_number
            merges.append(best)

            touched = set()
            for word_index in list(pair_locations.pop(best, ())):
                word = words[word_index]
                frequency = freq[word_index]

                old_pairs = list(zip(word, word[1:]))
                for pair in old_pairs:
                    pair_counts[pair] -= frequency
                touched.update(old_pairs)

                word = merge_word(word, best[0], best[1], new_token)
                words[word_index] = word

                for pair in zip(word, word[1:]):
                    pair_counts[pair] += frequency
                    pair_locations[pair].add(word_index)
                    touched.add(pair)

            for pair in touched:
                if pair_counts.get(pair, 0) <= 0:
                    pair_counts.pop(pair, None)

        return BPE(merges)

    @staticmethod
    def _bytes_for_token(token_id, merges):
        if token_id < 256:
            return bytes([token_id])
        a, b = merges[token_id - 256]
        return BPE._bytes_for_token(a, merges) + BPE._bytes_for_token(b, merges)

    def _encode_chunk(self, chunk):
        cached = self.cache.get(chunk)
        if cached is not None:
            return cached

        tokens = list(chunk.encode("utf-8"))
        while len(tokens) > 1:
            best_rank = 1 << 30
            best_pair = None
            for pair in zip(tokens, tokens[1:]):
                rank = self.rank.get(pair, 1 << 30)
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            tokens = merge_word(tokens, best_pair[0], best_pair[1], 256 + best_rank)

        result = tuple(tokens)
        if len(self.cache) > 400_000:
            self.cache.clear()
        self.cache[chunk] = result
        return result

    def encode(self, text):
        ids = []
        for chunk in PRETOK.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids, errors="strict"):
        data = b"".join(self.tok_bytes[token_id] for token_id in ids)
        try:
            return data.decode("utf-8", errors=errors)
        except UnicodeDecodeError as exc:
            raise ValueError(
                "BPE decode produced invalid UTF-8. "
                "This indicates a merge crossed a UTF-8 character boundary."
            ) from exc


# ============================================================ delta gaps + varint
def encode_positions(positions):
    output = bytearray()
    previous = 0
    for position in positions:
        delta = position - previous
        previous = position
        while delta >= 0x80:
            output.append((delta & 0x7F) | 0x80)
            delta >>= 7
        output.append(delta)
    return bytes(output)


def decode_positions(blob):
    positions = []
    current = 0
    shift = 0
    accumulated = 0
    for byte in blob:
        current |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
        else:
            accumulated += current
            positions.append(accumulated)
            current = 0
            shift = 0
    return positions


MAGIC = b"VPK4"


class PackedIndex:
    def __init__(self, bpe, vocab, blobs, n_tokens, pairs=None):
        self.bpe = bpe
        self.vocab = vocab
        self.blobs = blobs
        self.n_tokens = n_tokens
        self.lookup = {token: index for index, token in enumerate(vocab)}
        self.pairs = pairs or []

    @classmethod
    def build(cls, text, vocab_size=2048, pairs=None):
        bpe = BPE.train(text, max(0, vocab_size - 256))
        ids = bpe.encode(text)

        positions = {}
        for position, token in enumerate(ids):
            positions.setdefault(token, []).append(position)

        vocab = sorted(positions, key=lambda token: (-len(positions[token]), token))
        parsed_pairs = pairs if pairs is not None else extract_pairs_from_text(text)

        return cls(
            bpe,
            vocab,
            [encode_positions(positions[token]) for token in vocab],
            len(ids),
            pairs=parsed_pairs,
        )

    def reconstruct_ids(self):
        sequence = [-1] * self.n_tokens
        for vocab_index, blob in enumerate(self.blobs):
            for position in decode_positions(blob):
                sequence[position] = vocab_index
        return sequence

    def reconstruct_tokens(self):
        return [self.vocab[index] for index in self.reconstruct_ids()]

    def reconstruct_text(self):
        return self.bpe.decode(self.reconstruct_tokens())

    def save(self, path):
        pairs_bytes = json.dumps(self.pairs, ensure_ascii=False).encode("utf-8")
        with open(path, "wb") as file:
            file.write(
                MAGIC
                + struct.pack(
                    ">IIII",
                    self.n_tokens,
                    len(self.bpe.merges),
                    len(self.vocab),
                    len(pairs_bytes),
                )
            )
            for a, b in self.bpe.merges:
                file.write(struct.pack(">II", a, b))
            for token, blob in zip(self.vocab, self.blobs):
                file.write(struct.pack(">II", token, len(blob)) + blob)
            file.write(pairs_bytes)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as file:
            if file.read(4) != MAGIC:
                raise ValueError("not a VPK4 vocabpack file")
            n_tokens, n_merges, n_vocab, pairs_len = struct.unpack(">IIII", file.read(16))
            merges = [struct.unpack(">II", file.read(8)) for _ in range(n_merges)]
            vocab = []
            blobs = []
            for _ in range(n_vocab):
                token, blob_length = struct.unpack(">II", file.read(8))
                vocab.append(token)
                blobs.append(file.read(blob_length))
            pairs = json.loads(file.read(pairs_len).decode("utf-8")) if pairs_len > 0 else []
        return cls(BPE(merges), vocab, blobs, n_tokens, pairs=pairs)

    def packed_size(self):
        return sum(len(blob) for blob in self.blobs)


# ============================================================ principles: switches + helpers
@dataclass(frozen=True)
class Principles:
    p01: bool = True   # phonological
    p02: bool = True   # representational
    p03: bool = True   # articulatory
    p04: bool = True   # temporal
    p05: bool = True   # recursive
    p06: bool = True   # lexical
    p07: bool = True   # attentional
    p08: bool = True   # modal
    p09: bool = True   # evolutionary
    p10: bool = True   # ontological (acts through p08)


PRINCIPLE_NAMES = [f.name for f in fields(Principles)]


@lru_cache(maxsize=None)
def phonetic_key(word: str) -> str:
    """Crude consonant skeleton: first letter, then consonants, repeats collapsed."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return word
    skeleton = w[0] + re.sub(r"[aeiouyhw]", "", w[1:])
    return re.sub(r"(.)\1+", r"\1", skeleton)


def token_shape(text: str) -> int:
    """Pre-lexical class of a token: 0 punctuation/space, 1 short function-like, 2 content-like."""
    s = text.strip()
    if not s or not s[0].isalnum():
        return 0
    return 1 if len(s) <= 3 else 2


class CountTable:
    """Sparse (context -> next) counts held as sorted numpy arrays; no Python loop to build."""

    def __init__(self, ctx, nxt, n_next):
        key = np.asarray(ctx, dtype=np.int64) * n_next + np.asarray(nxt, dtype=np.int64)
        uk, cnt = np.unique(key, return_counts=True)
        self.ctx = uk // n_next
        self.nxt = (uk % n_next).astype(np.int64)
        self.cnt = cnt.astype(np.float64)

    def get(self, c):
        lo = np.searchsorted(self.ctx, c, "left")
        hi = np.searchsorted(self.ctx, c, "right")
        if hi <= lo:
            return None
        return self.nxt[lo:hi], self.cnt[lo:hi]


_QUOTE_SPLIT = re.compile(r'("[^"\n]{1,40}"|\u201c[^\u201d\n]{1,40}\u201d|`[^`\n]{1,40}`)')
_WORD = re.compile(r"\b[A-Za-z]{4,}\b(?!')")


# ============================================================ content mask + retriever + keywords
def build_content_mask(bpe, vocab, blobs, n_common=40):
    freq_order = sorted(range(len(vocab)), key=lambda idx: -len(blobs[idx]))
    common_vidx = set(freq_order[:n_common])
    mask = np.zeros(len(vocab), bool)
    for vidx, tok_id in enumerate(vocab):
        if vidx in common_vidx:
            continue
        s = bpe.tok_bytes[tok_id].decode("utf-8", "ignore").strip()
        if len(s) >= 3 and s.isalpha():
            mask[vidx] = True
    return mask


def _inverted(vid_lists, V):
    """token -> examples containing it, as (example array sorted by token, starts[V+1])."""
    ex_parts, tok_parts = [], []
    for i, a in enumerate(vid_lists):
        if len(a) == 0:
            continue
        u = np.unique(a)
        tok_parts.append(u.astype(np.int64))
        ex_parts.append(np.full(len(u), i, dtype=np.int32))
    if not tok_parts:
        return np.zeros(0, dtype=np.int32), np.zeros(V + 1, dtype=np.int64)
    toks = np.concatenate(tok_parts)
    exs = np.concatenate(ex_parts)
    order = np.argsort(toks, kind="stable")
    return exs[order], np.searchsorted(toks[order], np.arange(V + 1))


class InstructRetriever:
    """Indexes training instruction/response pairs in vocab-index space for grounding & gate checks."""

    def __init__(self, index, content_mask):
        self.index = index
        self.content = content_mask
        self.V = len(index.vocab)
        self.N = len(index.pairs)

        ins_vids, resp_vids = [], []
        for ins_txt, resp_txt in index.pairs:
            iv = [index.lookup[t] for t in index.bpe.encode(" " + ins_txt) if t in index.lookup]
            rv = [index.lookup[t] for t in index.bpe.encode(" " + resp_txt) if t in index.lookup]
            ins_vids.append(np.array(iv, dtype=np.int32))
            resp_vids.append(np.array(rv, dtype=np.int32))

        self.ins_vids = ins_vids
        self.resp_vids = resp_vids
        self.ilen = np.array([len(a) for a in ins_vids], dtype=np.float64)

        if self.N > 0:
            self.ex, self.starts = _inverted(ins_vids, self.V)
            df = np.diff(self.starts).astype(np.float64)
            self.idf = np.log((self.N + 1.0) / (df + 1.0))
        else:
            self.ex = np.zeros(0, dtype=np.int32)
            self.starts = np.zeros(self.V + 1, dtype=np.int64)
            self.idf = np.ones(self.V, dtype=np.float64)

        self._rex = None  # response-side inverted index, built on first use (principle 10)

    def _ensure_resp_index(self):
        if self._rex is None:
            self._rex, self._rstarts = _inverted(self.resp_vids, self.V)
            rdf = np.diff(self._rstarts).astype(np.float64)
            self.ridf = np.log((self.N + 1.0) / (rdf + 1.0))
            self.ridf_max = float(self.ridf.max()) if self.V else 1.0

    def resp_examples(self, vidx):
        self._ensure_resp_index()
        return self._rex[self._rstarts[vidx]:self._rstarts[vidx + 1]]

    def top(self, q_vids, k=8):
        if self.N == 0:
            return []
        q = [w for w in set(int(t) for t in q_vids) if self.content[w] and self.idf[w] > 1.1]
        if not q:
            q = [int(t) for t in q_vids if 0 <= int(t) < self.V]
        if not q:
            return []
        sc = np.zeros(self.N, dtype=np.float64)
        for w in q:
            sc[self.ex[self.starts[w]:self.starts[w + 1]]] += self.idf[w] ** 1.2
        sc /= np.sqrt(self.ilen + 4.0)
        k = min(k, self.N)
        idx = np.argpartition(-sc, k - 1)[:k]
        idx = idx[np.argsort(-sc[idx])]
        return [(int(i), float(sc[i])) for i in idx if sc[i] > 0]

    def boost(self, scored_idxs):
        if not scored_idxs or self.N == 0:
            return np.zeros(self.V, dtype=np.float64)
        c = np.zeros(self.V, dtype=np.float64)
        for idx, score in scored_idxs:
            for tok_v in self.resp_vids[idx]:
                c[tok_v] += score
        b = c * np.maximum(self.idf, 0.0)
        b[~self.content] = 0.0
        mx = b.max()
        return b / (mx + 1e-9) if mx > 0 else b


_LEAD = re.compile(r"^(?:the|a|an|some|these|those|following|words?|terms?|keywords?|phrases?)\s+", re.I)
_DIRECTIVE = re.compile(
    r"(?:\binclud(?:e|ing)|\bmention(?:ing)?|\bcontain(?:ing|s)?|\buse the (?:words?|terms?|keywords?|phrases?)"
    r"|\bkeywords?|\bthe words?)\s*:?\s+([^.?!;\n]+)",
    re.I,
)
_QUOTED = re.compile(r'"([^"\n]{1,40})"|\u201c([^\u201d\n]{1,40})\u201d|`([^`\n]{1,40})`')


def extract_keywords(index, content_mask, idf, text, max_soft=5):
    def to_vids(word):
        toks = index.bpe._encode_chunk(" " + word)
        return tuple(index.lookup[t] for t in toks if t in index.lookup)

    kws, seen = [], set()

    def add(word, hard):
        w = word.strip().lower()
        if not w or w in seen:
            return
        vids = to_vids(w)
        if not vids:
            return
        seen.add(w)
        kws.append((vids, w, hard))

    for m in _QUOTED.finditer(text):
        add(next(g for g in m.groups() if g), True)
    for m in _DIRECTIVE.finditer(text):
        for part in re.split(r",|\band\b|\bor\b|/", m.group(1)):
            part = _LEAD.sub("", part.strip().strip("\"'`"))
            part = re.sub(r"\s+(?:in|into|to|for|when|while|that|which|so|because|about)\b.*$", "", part, flags=re.I)
            if 0 < len(part) <= 40 and len(part.split()) <= 3:
                add(part, True)

    soft = []
    for chunk in PRETOK.findall(text):
        w = chunk.strip().lower()
        if len(w) < 4 or not w.isalpha() or w in seen:
            continue
        vids = to_vids(w)
        if not any(content_mask[v] for v in vids):
            continue
        soft.append((sum(float(idf[v]) for v in vids if content_mask[v]), w, vids))
    soft.sort(key=lambda z: -z[0])
    for _, w, vids in soft[:max_soft]:
        if w not in seen:
            seen.add(w)
            kws.append((vids, w, False))
    return kws


def build_window(turns, prompt_len, n_gen, budget):
    if budget <= 0 or not turns:
        return [], 0
    room = max(0, budget - prompt_len - n_gen)
    kept, used = [], 0
    for u_vids, b_vids in reversed(turns):
        t = list(u_vids) + list(b_vids)
        if used + len(t) > room:
            break
        kept.append(t)
        used += len(t)
    kept.reverse()
    return [x for t in kept for x in t], len(kept)


class LatentTopic:
    """Principle 10: a topic state over training examples that grows from emitted tokens.
    It is only ever read through the principle-08 retrieval boost; it is never printed."""

    def __init__(self, gen, near, step, every=8, k=8):
        self.gen, self.step, self.every, self.k = gen, step, every, k
        self.state = np.zeros(gen.retr.N, dtype=np.float64)
        top = max(s for _, s in near)
        for i, s in near:
            self.state[i] = s / top
        self.boost = gen.retr.boost(near)
        self.seen = 0

    def observe(self, vidx):
        retr = self.gen.retr
        ex = retr.resp_examples(vidx)
        if ex.size == 0:
            return
        self.state[ex] += self.step * retr.ridf[vidx] / max(retr.ridf_max, 1e-9)
        self.seen += 1
        if self.seen % self.every == 0:
            k = min(self.k, retr.N)
            idx = np.argpartition(-self.state, k - 1)[:k]
            self.boost = retr.boost([(int(i), float(self.state[i])) for i in idx if self.state[i] > 0])


# ============================================================ generator with the ten principles
class InstructGenerator:
    def __init__(self, index, order=6, principles=None, smoothing=0.02,
                 shape_gain=2.0, latent_step=0.3, skip_gain=0.15, phon_gain=0.1,
                 min_order=2, pathway_min_order=3):
        self.index = index
        self.order = max(1, order)
        self.min_order = max(1, min(min_order, self.order))      # back-off floor for p03
        self.pathway_min_order = min(max(1, pathway_min_order), self.order)
        self.p = principles or Principles()
        self.smoothing = smoothing      # flattens the blended distribution over seen candidates only
        self.shape_gain = shape_gain
        self.latent_step = latent_step
        self.skip_gain = skip_gain
        self.phon_gain = phon_gain

        self.sequence = index.reconstruct_ids()
        self.seq = np.asarray(self.sequence, dtype=np.int64)
        self.L = len(self.seq)
        self.V = len(index.vocab)
        self.content = build_content_mask(index.bpe, index.vocab, index.blobs)
        self.retr = InstructRetriever(index, self.content)
        self._position_cache = {}
        self.unigram = (np.bincount(self.seq, minlength=self.V).astype(np.float64)
                        if self.L else np.ones(self.V))

        texts = [index.bpe.tok_bytes[t].decode("utf-8", "ignore") for t in index.vocab]
        self.punct_vids = {
            vidx for vidx, tok_id in enumerate(index.vocab)
            if index.bpe.tok_bytes[tok_id].strip(b" ")
            and set(index.bpe.tok_bytes[tok_id].strip(b" ")) <= set(b".,;:!?")
        }
        self.punct_mask = np.zeros(self.V, bool)
        for v in self.punct_vids:
            self.punct_mask[v] = True

        keys: dict[str, int] = {}
        self.phon_class = np.array([keys.setdefault(phonetic_key(t.strip()), len(keys)) for t in texts],
                                   dtype=np.int64)
        self.n_phon = max(len(keys), 1)
        self.shape_of = np.array([token_shape(t) for t in texts], dtype=np.int64)
        self._lead_cache: dict[int, list[int]] = {}
        self._build_word_vocab()

    # ---- lazily built pathway tables (numpy, whole corpus)
    @cached_property
    def skip_table(self):
        return CountTable(self.seq[:-2], self.seq[2:], self.V)

    @cached_property
    def phon_table(self):
        pc = self.phon_class
        return CountTable(pc[self.seq[:-2]] * self.n_phon + pc[self.seq[1:-1]], self.seq[2:], self.V)

    @cached_property
    def shape_table(self):
        sh = self.shape_of
        return CountTable(sh[self.seq[:-2]] * 3 + sh[self.seq[1:-1]], sh[self.seq[2:]], 3)

    @cached_property
    def tri_table(self):  # evaluation only
        return CountTable(self.seq[:-2] * self.V + self.seq[1:-1], self.seq[2:], self.V)

    # ---- n-gram lookup
    def _positions(self, vocab_index):
        if vocab_index not in self._position_cache:
            if len(self._position_cache) > 2000:
                self._position_cache.clear()
            self._position_cache[vocab_index] = np.asarray(
                decode_positions(self.index.blobs[vocab_index]), dtype=np.int64)
        return self._position_cache[vocab_index]

    def _ngram(self, tail):
        order = len(tail)
        anchor = min(range(order), key=lambda i: len(self.index.blobs[tail[i]]))
        starts = self._positions(tail[anchor]) - anchor
        starts = starts[(starts >= 0) & (starts + order < self.L)]
        for j, t in enumerate(tail):
            if not starts.size:
                return None
            starts = starts[self.seq[starts + j] == t]
        if not starts.size:
            return None
        nx, cn = np.unique(self.seq[starts + order], return_counts=True)
        return nx, cn.astype(np.float64)

    # ================= the ten principles =================

    def _p01_phonological(self, context, dist):
        """P=0 does not mean C=0: a route keyed on the consonant skeleton of the last two tokens."""
        if self.p.p01 and len(context) >= 2:
            pc = self.phon_class
            self._blend(dist, self.phon_table.get(pc[context[-2]] * self.n_phon + pc[context[-1]]),
                        self.phon_gain)

    def _p02_representational(self, text: str) -> str:
        """R(x) != x: the lossless surface form (case) is kept; off, only the lowercase token is shown."""
        return text if self.p.p02 else text.lower()

    def _p03_articulatory(self, context):
        """Failure of articulation is not failure of thought: back off instead of going silent."""
        top = min(self.order, len(context))
        floor = min(self.min_order, top)
        orders = range(top, floor - 1, -1) if self.p.p03 else [top]
        for o in orders:
            if o < 1:
                break
            r = self._ngram(context[-o:])
            if r is not None:
                return r, o
        return None, 0

    def _p04_temporal(self, context, dist):
        """T(S) != T(P): a non-sequential route that skips the previous token."""
        if self.p.p04 and len(context) >= 2:
            self._blend(dist, self.skip_table.get(context[-2]), self.skip_gain)

    def _p05_recursive(self, last_v, recent, seen_next, rep):
        """R^n(x) need not add meaning: repeated content tokens and repeated bigrams add little."""
        f = np.ones(self.V)
        if not self.p.p05 or rep <= 1.0:
            return f
        if recent:
            cnt = np.bincount(recent, minlength=self.V)
            m = self.content & (cnt > 0)
            f[m] = rep ** (-cnt[m].astype(np.float64))
        nxt = seen_next.get(last_v)
        if nxt:
            f[list(nxt)] /= rep ** 1.5
        return f

    def _p06_lexical(self, word: str) -> str:
        """x not in L does not mean no concept: map an unknown word to the nearest known one."""
        lw = word.lower()
        if not self.word_set or lw in self.word_set:
            return word
        fixed = self._fix_cache.get(lw)
        if fixed is None:
            close = get_close_matches(lw, self.word_list, n=1, cutoff=0.75)
            if close:
                fixed = close[0]
            else:
                k = phonetic_key(lw)
                fixed = self._phon_word.get(k) if len(k) >= 3 else None
            fixed = fixed or lw
            self._fix_cache[lw] = fixed
        if fixed == lw:
            return word
        return fixed.capitalize() if word[0].isupper() else fixed

    def _p07_attentional(self, copy_mask, used, gamma):
        """A(conscious) is a subset of A(total): focus on the prompt's content tokens, fading with use."""
        f = np.ones(self.V)
        if self.p.p07 and gamma > 0:
            f[copy_mask] = 1.0 + gamma / (1.0 + used[copy_mask])
        return f

    def _p08_modal(self, boost, bias):
        """No single modality monopolises: an example-level semantic channel beside the token sequence."""
        if self.p.p08 and bias > 0:
            return 1.0 + bias * boost
        return np.ones(self.V)

    def _lead(self, idx):
        """Corpus-faithful token ids of the first LEAD_STEPS tokens of example idx's response."""
        if idx not in self._lead_cache:
            resp = self.index.pairs[idx][1][:160]
            ids = [self.index.lookup[t] for t in self.index.bpe.encode(resp) if t in self.index.lookup]
            self._lead_cache[idx] = ids[:LEAD_STEPS]
        return self._lead_cache[idx]

    def _p08_lead(self, alive, j, bias, w):
        """Part of p08: the prompt ends in generic '<|assistant|>' boilerplate, so the first tokens are
        otherwise chosen with no topical steering. Follow the best-matching retrieved responses for the
        opening tokens (only examples whose prefix still agrees with what was emitted)."""
        f = np.ones(self.V)
        if not self.p.p08 or bias <= 0 or not alive:
            return f
        start = np.zeros(self.V)
        for idx, score in alive:
            lead = self._lead(idx)
            if j < len(lead):
                start[lead[j]] += score
        mx = start.max()
        if mx > 0 and (w[start > 0] > 0).any():
            # near-hard steer, but only when a retrieved opening token is a valid n-gram continuation
            f = np.where(start > 0, 1.0 + LEAD_GAIN * start / mx, 0.01)
        return f

    def _p09_evolutionary(self, context):
        """Cognition predates literacy: a pre-lexical substrate predicting the next token's shape."""
        f = np.ones(self.V)
        if not self.p.p09 or len(context) < 2:
            return f
        sh = self.shape_of
        r = self.shape_table.get(sh[context[-2]] * 3 + sh[context[-1]])
        if r is None:
            return f
        nx, cn = r
        sd = np.zeros(3)
        sd[nx] = cn / cn.sum()
        return 1.0 + self.shape_gain * sd[sh]

    def _p10_ontological(self, near):
        """Thought can exist without being verbalised: a latent topic state, never emitted.
        It acts only through p08's boost, so it is created only when both are on."""
        if self.p.p10 and self.p.p08 and near:
            return LatentTopic(self, near, self.latent_step)
        return None

    # ---- shared helpers
    @staticmethod
    def _blend(dist, r, gain):
        if r is None:
            return
        nx, cn = r
        dist[nx] += gain * cn / cn.sum()

    def _dist(self, context):
        dist = np.zeros(self.V)
        r, matched = self._p03_articulatory(context)
        self._blend(dist, r, 1.0)
        if matched >= self.pathway_min_order:
            # Side pathways only RE-WEIGHT tokens the n-gram already supports. If they could add new
            # candidates, the retrieval/copy boosts would favour them over plain subword continuations
            # and the text would derail.
            support = dist > 0
            self._p04_temporal(context, dist)
            self._p01_phonological(context, dist)
            dist[~support] = 0.0
        if not dist.any():
            if not self.p.p03:
                return None          # articulation failure shows up as silence, not noise
            dist = self.unigram / max(self.unigram.sum(), 1.0)   # last resort
        return dist

    def _build_word_vocab(self):
        counts = Counter()
        for ins, resp in self.index.pairs:
            counts.update(re.findall(r"[a-z]{4,}", f"{ins} {resp}".lower()))
        words = {w for w, c in counts.items() if c >= 2} or set(counts)
        self.word_set = set(counts)          # anything seen at all counts as known (never "fix" it)
        self.word_list = sorted(words)
        best: dict[str, str] = {}
        for w in self.word_list:
            k = phonetic_key(w)
            if k not in best or counts[w] > counts[best[k]]:
                best[k] = w
        self._phon_word = best
        self._fix_cache: dict[str, str] = {}

    def prepare_prompt(self, text: str) -> str:
        """Principle 06 applied to a prompt. Quoted/backticked words are left exactly as typed."""
        if not self.p.p06:
            return text
        parts = _QUOTE_SPLIT.split(text)
        for i in range(0, len(parts), 2):
            parts[i] = _WORD.sub(lambda m: self._p06_lexical(m.group(0)), parts[i])
        return "".join(parts)

    # ================= generation =================

    def respond_with_meta(
        self,
        instruction,
        n=300,
        temperature=0.8,
        seed=None,
        bias=2.0,
        gamma=0.0,
        rep=1.15,
        obey=1.0,
        context_vids=None,
    ):
        n = max(1, int(n))
        rng = random.Random(seed)
        V = self.V
        prompt = f"{U}{instruction.strip()}\n{A}"
        prompt_ids = self.index.bpe.encode(prompt)
        prompt_vids = [
            self.index.lookup[t] for t in prompt_ids if t in self.index.lookup
        ]

        topic_vids = list(prompt_vids)
        if context_vids and sum(1 for v in prompt_vids if self.content[v]) < 3:
            topic_vids = list(context_vids[-48:]) + topic_vids

        near = self.retr.top(topic_vids, k=8)
        near_ids = [i for i, _ in near]
        static_boost = self.retr.boost(near)
        latent = self._p10_ontological(near)
        copy_mask = np.zeros(V, bool)
        for v in topic_vids:
            if self.content[v]:
                copy_mask[v] = True

        context = list(context_vids) if context_vids else []
        context.extend(prompt_vids)
        if not context and self.sequence:
            context = [rng.choice(self.sequence)]

        alive = list(near[:3]) if self.p.p08 else []
        kws = extract_keywords(self.index, self.content, self.retr.idf, instruction) if obey > 0 else []
        kw_done = [False] * len(kws)
        used = np.zeros(V, dtype=np.int64)
        seen_next = defaultdict(set)
        response_vids = []
        out_bytes = bytearray(b" ")
        queue = []

        def emit(vidx):
            j = len(response_vids)
            if alive:
                alive[:] = [(i, sc) for i, sc in alive
                            if j < len(self._lead(i)) and self._lead(i)[j] == vidx]
            if response_vids:
                seen_next[response_vids[-1]].add(vidx)
            used[vidx] += 1
            response_vids.append(vidx)
            context.append(vidx)
            tok_id = self.index.vocab[vidx]
            out_bytes.extend(self.index.bpe.tok_bytes[tok_id].lower())
            if kws:
                tail = bytes(out_bytes[-200:])
                for i, (_k, txt, _h) in enumerate(kws):
                    if not kw_done[i] and (b" " + txt.encode("utf-8")) in tail:
                        kw_done[i] = True
            if latent is not None and self.content[vidx]:
                latent.observe(vidx)

        def pending_hard():
            return [i for i, (_k, _t, h) in enumerate(kws) if h and not kw_done[i]]

        inv_temp = 1.0 / max(temperature, 1e-3)

        for step_i in range(n):
            if queue:
                emit(queue.pop(0))
                continue

            remaining = n - step_i
            ph = pending_hard()
            if ph and remaining <= sum(len(kws[i][0]) for i in ph) + 1:
                for i in ph:
                    queue.extend(kws[i][0])
                emit(queue.pop(0))
                continue

            dist = self._dist(context)
            if dist is None:
                break

            last_v = response_vids[-1] if response_vids else None
            prog = step_i / max(n, 1)
            boost = latent.boost if latent is not None else static_boost

            w = (dist + self.smoothing * (dist > 0)) ** inv_temp
            if last_v in self.punct_vids:
                w[self.punct_mask] = 0.0
            w *= self._p08_modal(boost, bias)
            w *= self._p08_lead(alive, len(response_vids), bias, w)
            w *= self._p07_attentional(copy_mask, used, gamma)
            w *= self._p05_recursive(last_v, response_vids[-40:], seen_next, rep)
            w *= self._p09_evolutionary(context)

            for i, (k, _t, hard) in enumerate(kws):
                if len(k) > 1:
                    for j in range(min(len(k) - 1, len(response_vids)), 0, -1):
                        if response_vids[-j:] == list(k[:j]):
                            w[k[j]] *= 1.0 + (30.0 if hard else 8.0) * obey
                            break
                if not kw_done[i]:
                    w[k[0]] *= 1.0 + (6.0 if hard else 1.5) * obey * (0.5 + prog)

            cands = np.flatnonzero(w > 0)
            if cands.size == 0:
                break
            next_v = rng.choices(cands.tolist(), weights=w[cands].tolist(), k=1)[0]
            emit(next_v)

            recent_toks = [self.index.vocab[v] for v in response_vids[-16:]]
            recent_text = self.index.bpe.decode(recent_toks, errors="replace")
            if STOP_RE.search(recent_text):
                ph = pending_hard()
                if ph and remaining > 2:
                    # Trim the stop marker and emit missing hard keywords before closing.
                    self._trim_stop(response_vids)
                    for i in ph:
                        queue.extend(kws[i][0])
                    if queue:
                        emit(queue.pop(0))
                    continue
                self._trim_stop(response_vids)
                break

        raw_text = self.index.bpe.decode([self.index.vocab[v] for v in response_vids], errors="replace")
        clean_text = self._p02_representational(STOP_RE.split(raw_text)[0].strip())
        return clean_text, near_ids, response_vids, prompt_vids

    def _trim_stop(self, vids):
        """Drop a finished stop marker (<|end|>, <|user|>, <|assistant|>) and any half-written opener."""
        dec = lambda t: self.index.bpe.decode([self.index.vocab[v] for v in t], errors="replace")
        while vids and STOP_RE.search(dec(vids[-8:])):
            vids.pop()
        while vids and PARTIAL_STOP_RE.search(dec(vids[-4:])):
            vids.pop()

    def respond(self, instruction, n=300, temperature=0.8, seed=None, bias=2.0):
        text, _, _, _ = self.respond_with_meta(
            instruction=instruction, n=n, temperature=temperature, seed=seed, bias=bias
        )
        return text


# ============================================================ VALIDITY GATE
GATE_THR = dict(
    verifiable=0.50, relevant=0.50, sufficient=0.50, consistent=0.15,
    clear=0.50, coverage=0.25, follows=0.50, coherent=0.60,
)
Z_CERT = 1.64
# caps on gate repair: pushing retrieval bias / copying too hard drags in unrelated examples' vocabulary
BIAS_CAP, GAMMA_CAP, TEMP_FLOOR = 8.0, 4.0, 0.3
GATE_CELLS = {
    ("valid", "valid"): "REAL",
    ("valid", "invalid"): "NOISE (facts without a valid purpose)",
    ("invalid", "valid"): "HALLUCINATION (well-aimed, no valid evidence)",
    ("invalid", "invalid"): "PURE HALLUCINATION",
}
EVID_CRIT = ("verifiable", "relevant", "sufficient", "consistent")
PROP_CRIT = ("clear", "coverage", "follows", "coherent")
UNFIXABLE = {
    "relevant": "no training example is relevant to this prompt (no valid evidence exists in the data)",
    "clear": "the prompt has no content words, so no clear purpose can be stated: rephrase the question",
}


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def certify(margins, z_cert=Z_CERT):
    m = np.asarray(margins, dtype=float)
    mean = float(m.mean())
    se = float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else 0.0
    if se < 1e-9:
        z = 0.0 if abs(mean) < 1e-9 else math.copysign(1e9, mean)
    else:
        z = mean / se
    status = "valid" if z > z_cert else "invalid" if z < -z_cert else "ambiguous"
    return status, mean, se, phi(z)


def gate_verdict(es, ps):
    if "ambiguous" in (es, ps):
        return "UNCERTIFIED (inside measurement resolution: not known valid, NOT shown invalid)"
    return GATE_CELLS[(es, ps)]


def gate_evaluate(gen_engine, text, samples, n_src=5):
    retr = gen_engine.retr
    content = gen_engine.content
    q_vids = {
        gen_engine.index.lookup[t]
        for t in gen_engine.index.bpe.encode(" " + text)
        if t in gen_engine.index.lookup and content[gen_engine.index.lookup[t]]
    }
    near = samples[0][1] if samples else []
    sets = [{int(v) for v in g if content[int(v)]} for _, _, g in samples]

    q_wt = sum(float(retr.idf[w]) ** 1.2 for w in q_vids)
    covs = []
    for i in near:
        ins_set = {int(t) for t in retr.ins_vids[i]}
        hit_wt = sum(float(retr.idf[w]) ** 1.2 for w in (q_vids & ins_set))
        covs.append(hit_wt / (q_wt + 1e-9) if q_vids else 0.0)

    relevant = max(covs) if covs else 0.0
    n_good = sum(c >= 0.5 for c in covs)

    src = set()
    for i in near[:n_src]:
        src |= {int(t) for t in retr.resp_vids[i]}

    jac = [len(a & b) / (len(a | b) + 1e-9) for a, b in combinations(sets, 2)] or [0.0]
    consistent = float(np.mean(jac))

    E, P, det = [], [], []
    for (_, _, gen_vids), g in zip(samples, sets):
        n_c = len(g) or 1
        verifiable = len(g & src) / n_c if g else 0.0
        need = 1 + len(gen_vids) // 60
        sufficient = min(1.0, n_good / need)
        follows = 1.0 - len(g - src - q_vids) / n_c
        coverage = len(g & q_vids) / len(q_vids) if q_vids else 0.0
        bg = list(zip(gen_vids, gen_vids[1:]))
        coherent = len(set(bg)) / len(bg) if bg else 0.0
        clear = 1.0 if q_vids else 0.0

        e = dict(verifiable=verifiable, relevant=relevant, sufficient=sufficient, consistent=consistent)
        p = dict(clear=clear, coverage=coverage, follows=follows, coherent=coherent)
        E.append(min(e[k] - GATE_THR[k] for k in e))
        P.append(min(p[k] - GATE_THR[k] for k in p))
        det.append((e, p))

    return E, P, det, near[:n_src], n_good


def _judge(gen_engine, text, runs):
    samples = [(o, nr, g) for o, nr, g, _ in runs]
    E, P, det, src_ids, n_good = gate_evaluate(gen_engine, text, samples)
    es, em, ese, ec = certify(E)
    ps, pm, pse, pc = certify(P)
    crit = {}
    for e, p in det:
        for d in (e, p):
            for k_, v in d.items():
                crit.setdefault(k_, []).append(v - GATE_THR[k_])
    crit = {k_: float(np.mean(v)) for k_, v in crit.items()}
    best = int(np.argmax([min(a, b) for a, b in zip(E, P)]))
    return dict(
        runs=runs, E=E, P=P, det=det, src=[int(i) for i in src_ids], n_good=n_good,
        es=es, em=em, ese=ese, ec=ec, ps=ps, pm=pm, pse=pse, pc=pc,
        verdict=gate_verdict(es, ps), crit=crit, best=best, score=min(em, pm), over={},
    )


def diagnose(J, over, base):
    cur = lambda k: over.get(k, base[k])
    failing = {k_ for k_, v in J["crit"].items() if v <= 0}
    for status, side in ((J["es"], EVID_CRIT), (J["ps"], PROP_CRIT)):
        if status != "valid":
            failing.add(min(side, key=J["crit"].get))
    blocked = [UNFIXABLE[k_] for k_ in failing if k_ in UNFIXABLE]
    if blocked:
        return None, "; ".join(blocked)

    new, acts = dict(over), []
    for k_ in sorted(failing):
        if k_ in ("verifiable", "follows"):
            new["bias"] = min(BIAS_CAP, cur("bias") + 2.0)
            new["temperature"] = max(TEMP_FLOOR, cur("temperature") * 0.85)
            acts.append(f"{k_}: retrieval bias -> {new['bias']:.1f}, temp -> {new['temperature']:.2f}")
        elif k_ == "consistent":
            new["temperature"] = max(TEMP_FLOOR, cur("temperature") * 0.8)
            new["bias"] = min(BIAS_CAP, cur("bias") + 1.0)
            acts.append(f"consistent: temp -> {new['temperature']:.2f}, retrieval bias -> {new['bias']:.1f}")
        elif k_ == "coverage":
            new["gamma"] = min(GAMMA_CAP, cur("gamma") + 1.0)
            new["obey"] = min(3.0, max(cur("obey"), 1.0) + 0.5)
            acts.append(f"coverage: copy gamma -> {new['gamma']:.1f}, obey -> {new['obey']:.1f}")
        elif k_ == "coherent":
            new["rep"] = min(2.0, cur("rep") + 0.25)
            acts.append(f"coherent: rep -> {new['rep']:.2f}")
        elif k_ == "sufficient":
            if J["n_good"] < 1:
                return None, "no relevant example strong enough to support even a short claim"
            new["n"] = max(16, min(cur("n"), 60 * (2 * J["n_good"] - 1) - 1))
            acts.append(f"sufficient: claim length -> {new['n']} tokens (matched to {J['n_good']} example(s))")
    if new == over:
        return None, "repair knobs are exhausted"
    return new, acts


def gated_respond(gen_engine, text, sample_fn, k=5, strict=False, max_gate=False, rounds=2, base=None):
    base = base or dict(n=300, temperature=0.8, bias=2.0, gamma=0.0, rep=1.15, obey=1.0)
    trail, tries, over = [], [], {}
    for rnd in range(rounds + 1 if max_gate else 1):
        J = _judge(gen_engine, text, [sample_fn(**over) for _ in range(k)])
        J["over"] = dict(over)
        tries.append(J)
        trail.append(f"round {rnd}: {J['verdict']}")
        if J["verdict"] == "REAL" or not max_gate:
            break
        new, acts = diagnose(J, over, base)
        if new is None:
            trail.append(f"  stop: {acts}")
            break
        trail.append("  repair: " + "; ".join(acts))
        over = new

    final = next((t for t in tries if t["verdict"] == "REAL"), None)
    if final is None and max_gate:
        last = tries[-1]["runs"][0]
        if last[1]:
            top_idx = last[1][0]
            rv = [int(t) for t in gen_engine.retr.resp_vids[top_idx]][:base["n"]]
            quote_txt = gen_engine.index.bpe.decode(
                [gen_engine.index.vocab[v] for v in rv], errors="replace").strip()
            cand = [(quote_txt, last[1], rv, last[3])] * 2
            J = _judge(gen_engine, text, cand)
            J["extractive"], J["extract_id"] = True, int(top_idx)
            tries.append(J)
            trail.append(f"extractive fallback (verbatim quote of example #{J['extract_id']}): {J['verdict']}")
            if J["verdict"] == "REAL":
                final = J

    if final is None:
        final = max(tries, key=lambda t: t["score"])

    out, near, gen_vids, pids = final["runs"][final["best"]]
    v = final["verdict"]
    weakest = lambda side: min(side, key=final["crit"].get)
    rep = dict(
        verdict=v,
        evidence=(final["es"], final["em"], final["ese"], final["ec"]),
        proposition=(final["ps"], final["pm"], final["pse"], final["pc"]),
        sources=final["src"],
        weakest_evidence=weakest(EVID_CRIT),
        weakest_proposition=weakest(PROP_CRIT),
        trail=trail,
        extractive=bool(final.get("extractive")),
    )
    print(f"\n[gate] {v}")
    if max_gate:
        for t in trail:
            print(f"[gate]   {t}")
    print(
        f"[gate] evidence    {final['es']:<9} margin {final['em']:+.3f} +/- {final['ese']:.3f}  "
        f"confidence {final['ec']:.2f}  weakest: {rep['weakest_evidence']}"
    )
    print(
        f"[gate] proposition {final['ps']:<9} margin {final['pm']:+.3f} +/- {final['pse']:.3f}  "
        f"confidence {final['pc']:.2f}  weakest: {rep['weakest_proposition']}"
    )
    print(f"[gate] checkable sources (training example ids): {rep['sources']}")
    if rep["extractive"]:
        print(f"[gate] note: verbatim quote of training example #{final['extract_id']}")
    if strict and v != "REAL":
        out = (
            "[withheld: reply not certified as REAL under validity gate. "
            "Add specific keywords or rephrase so training evidence matches.]"
        )
    return out, near, gen_vids, pids, rep


# ============================================================ ablation report
DEFAULT_PROMPTS = [
    "explain how",
    "describe the water cycle",
    "explain how photosynthesis works",
    "explain the photosyntesis proces",  # misspellings: principle 06
]


def evaluate(gen, text, near_ids, prompt_vids, gen_vids):
    """
    fluency:    share of generated steps whose (t[i-2], t[i-1]) -> t[i] occurs in the training stream
    topicality: share of generated content tokens found in the top retrieved examples' responses
    distinct2:  unique token bigrams / bigrams (low = looping)
    cased:      share of output words carrying a capital letter (shows principle 02)
    High fluency with low topicality is the principle-10 case: language without comprehension.
    """
    V = gen.V
    full = list(prompt_vids) + list(gen_vids)
    seen = steps = 0
    for i in range(max(len(prompt_vids), 2), len(full)):
        steps += 1
        r = gen.tri_table.get(full[i - 2] * V + full[i - 1])
        seen += bool(r is not None and (r[0] == full[i]).any())
    src = set()
    for i in near_ids[:5]:
        src |= {int(t) for t in gen.retr.resp_vids[i]}
    content = [v for v in gen_vids if gen.content[v]]
    bigrams = list(zip(gen_vids, gen_vids[1:]))
    words = text.split()
    return {
        "fluency": seen / steps if steps else 0.0,
        "topicality": sum(v in src for v in content) / len(content) if content else 0.0,
        "distinct2": len(set(bigrams)) / len(bigrams) if bigrams else 1.0,
        "cased": sum(any(c.isupper() for c in w) for w in words) / len(words) if words else 0.0,
        "tokens": float(len(gen_vids)),
    }


def run_ablation(gen, base_cfg, prompts=DEFAULT_PROMPTS, seeds=range(8), n_tokens=60):
    base = Principles()
    variants = {"full": base, "all_off": Principles(*[False] * len(PRINCIPLE_NAMES))}
    for name in PRINCIPLE_NAMES:
        variants[f"-{name}"] = replace(base, **{name: False})

    cols = ["fluency", "topicality", "distinct2", "cased", "tokens"]
    print(f"\n{'variant':<10}" + "".join(f"{c:>12}" for c in cols))
    original = gen.p
    for vname, pr in variants.items():
        gen.p = pr
        acc: Counter = Counter()
        n = 0
        for prompt in prompts:
            prepared = gen.prepare_prompt(prompt)
            for s in seeds:
                text, near, gv, pv = gen.respond_with_meta(
                    prepared, n=n_tokens, temperature=base_cfg["temperature"], seed=s,
                    bias=base_cfg["bias"], gamma=base_cfg["gamma"],
                    rep=base_cfg["rep"], obey=base_cfg["obey"],
                )
                for k, v in evaluate(gen, text, near, pv, gv).items():
                    acc[k] += v
                n += 1
        print(f"{vname:<10}" + "".join(f"{acc[c] / n:>12.3f}" for c in cols))
    gen.p = original


# ============================================================ main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="*", help="optional local .json/.jsonl/.txt/.gz files or folders "
                                                   "(Alpaca-style rows, prompt/response, chat lists)")
    parser.add_argument("--demo", action="store_true", help="use the small built-in corpus")
    parser.add_argument("--hf", default="WizardLM/WizardLM_evol_instruct_V2_196k")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-examples", type=int, default=20000)
    parser.add_argument("--save")
    parser.add_argument("--load")
    parser.add_argument("--ask", default="")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--order", type=int, default=6, help="longest n-gram context (BPE tokens)")
    parser.add_argument("--min-order", type=int, default=2,
                        help="shortest context p03 may back off to (1 = single-token context, very noisy)")
    parser.add_argument("--pathway-order", type=int, default=3,
                        help="p04/p01 side pathways only run when the n-gram match is at least this long")
    parser.add_argument("--rep", type=float, default=1.15)
    parser.add_argument("--obey", type=float, default=1.0)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--temp", type=float, default=0.5)
    parser.add_argument("--bias", type=float, default=3.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-gate", action="store_true")
    parser.add_argument("--max-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gate-k", type=int, default=5)
    parser.add_argument("--gate-rounds", type=int, default=3)
    # principles
    parser.add_argument("--off", nargs="*", default=[], choices=PRINCIPLE_NAMES,
                        help="principles to switch off, e.g. --off p05 p07")
    parser.add_argument("--report", action="store_true", help="print the ablation table and exit")
    parser.add_argument("--prompts", nargs="*", default=None, help="prompts for --report")
    parser.add_argument("--report-tokens", type=int, default=60)
    parser.add_argument("--report-seeds", type=int, default=8)

    args = parser.parse_args()
    gate_on = args.gate or args.strict_gate   # --no-gate turns the whole gate off (max-gate only matters when it is on)

    if args.load:
        index = PackedIndex.load(args.load)
    else:
        if args.demo:
            pairs = demo_pairs()
            text = pairs_to_text(pairs)
        elif args.dataset:
            pairs = list(iter_local_pairs(args.dataset))
            if args.max_examples and len(pairs) > args.max_examples:
                random.Random(0).shuffle(pairs)
                pairs = pairs[:args.max_examples]
            text = pairs_to_text(pairs)
        else:
            text, pairs = load_hf_pairs(args.hf, args.split, args.max_examples)
        if not pairs:
            raise SystemExit("No usable (instruction, response) pairs were found in the data.")

        index = PackedIndex.build(text, args.vocab, pairs=pairs)
        roundtrip_ok = index.reconstruct_text() == text
        if args.save:
            index.save(args.save)

        log(
            f"{len(text):,} chars -> {index.n_tokens:,} BPE tokens "
            f"({len(text) / max(index.n_tokens, 1):.2f} chars/token), "
            f"{len(index.vocab)} used of {index.bpe.size}, {len(index.pairs):,} pairs"
        )
        log(
            f"packed positions = {index.packed_size():,} bytes "
            f"(vs {index.n_tokens * 4:,} as int32) | roundtrip={roundtrip_ok}"
        )
        log(f"upper-case share of letters (what principle 02 preserves): {case_share(pairs):.1%}")

    principles = replace(Principles(), **{name: False for name in args.off})
    generator = InstructGenerator(index, args.order, principles,
                                  min_order=args.min_order, pathway_min_order=args.pathway_order)
    base_cfg = dict(
        n=args.n,
        temperature=args.temp,
        bias=args.bias,
        gamma=args.gamma,
        rep=args.rep,
        obey=args.obey,
    )
    log(f"generator ready | principles off: {args.off or 'none'}")

    if args.report:
        run_ablation(generator, base_cfg, args.prompts or DEFAULT_PROMPTS,
                     range(args.report_seeds), args.report_tokens)
        print("\nRows are one principle switched off (-pNN). all_off disables all ten.")
        print("p10 only acts through p08, so -p08 also removes p10's effect.")
        print("High fluency with low topicality is the principle-10 case: language without comprehension.")
        return

    def announce(question):
        prepared = generator.prepare_prompt(question)
        if prepared != question:
            print(f"[p06] prompt read as: {prepared}")
        return prepared

    if args.ask:
        prepared = announce(args.ask)

        def ask_sampler(**over):
            s_idx = args.seed if args.seed is not None else random.randrange(1_000_000)
            return generator.respond_with_meta(
                prepared,
                n=over.get("n", base_cfg["n"]),
                temperature=over.get("temperature", base_cfg["temperature"]),
                seed=s_idx,
                bias=over.get("bias", base_cfg["bias"]),
                gamma=over.get("gamma", base_cfg["gamma"]),
                rep=over.get("rep", base_cfg["rep"]),
                obey=over.get("obey", base_cfg["obey"]),
            )

        if gate_on:
            out, _, _, _, _ = gated_respond(
                generator,
                prepared,
                ask_sampler,
                k=max(2, args.gate_k),
                strict=args.strict_gate,
                max_gate=args.max_gate,
                rounds=max(1, args.gate_rounds),
                base=base_cfg,
            )
            print(out)
        else:
            print(generator.respond(prepared, args.n, args.temp, args.seed, args.bias))

    if args.chat:
        st = dict(base_cfg, ctx=max(0, args.ctx), gate=gate_on)
        turns = []
        print("\nCommands: /gate /maxgate /temp /bias /copy /rep /obey /len /ctx /clear "
              "/on pNN /off pNN /principles /quit")
        while True:
            try:
                question = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                continue
            if question.startswith("/"):
                cmd, _, arg = question[1:].partition(" ")
                arg = arg.strip()
                if cmd in ("quit", "exit", "q"):
                    break
                if cmd == "gate":
                    st["gate"] = not st["gate"]
                    print(f"gate={st['gate']}")
                elif cmd == "maxgate":
                    args.max_gate = not args.max_gate
                    st["gate"] = st["gate"] or args.max_gate
                    print(f"max_gate={args.max_gate}")
                elif cmd == "clear":
                    turns.clear()
                    print("cleared turns")
                elif cmd in ("on", "off"):
                    if arg in PRINCIPLE_NAMES:
                        generator.p = replace(generator.p, **{arg: cmd == "on"})
                        print(f"{arg}={cmd == 'on'}")
                    else:
                        print(f"principle must be one of {PRINCIPLE_NAMES}")
                elif cmd == "principles":
                    print("  ".join(f"{k}={'on' if getattr(generator.p, k) else 'off'}"
                                    for k in PRINCIPLE_NAMES))
                elif cmd in ("temp", "bias", "rep", "obey"):
                    st[{"temp": "temperature"}.get(cmd, cmd)] = float(arg)
                elif cmd == "copy":
                    st["gamma"] = float(arg)
                elif cmd == "len":
                    st["n"] = max(1, int(arg))
                elif cmd == "ctx":
                    st["ctx"] = max(0, int(arg))
                else:
                    print("unknown command")
                continue

            prepared = announce(question)
            p_toks = [index.lookup[t] for t in index.bpe.encode(" " + prepared) if t in index.lookup]
            ctx_vids, _ = build_window(turns, len(p_toks), st["n"], st["ctx"])

            def chat_sampler(**over):
                return generator.respond_with_meta(
                    prepared,
                    n=over.get("n", st["n"]),
                    temperature=over.get("temperature", st["temperature"]),
                    seed=random.randrange(1_000_000),
                    bias=over.get("bias", st["bias"]),
                    gamma=over.get("gamma", st["gamma"]),
                    rep=over.get("rep", st["rep"]),
                    obey=over.get("obey", st["obey"]),
                    context_vids=ctx_vids,
                )

            if st["gate"]:
                reply, _, gen_vids, pids, _ = gated_respond(
                    generator,
                    prepared,
                    chat_sampler,
                    k=max(2, args.gate_k),
                    strict=args.strict_gate,
                    max_gate=args.max_gate,
                    rounds=max(1, args.gate_rounds),
                    base=st,
                )
            else:
                reply, _, gen_vids, pids = chat_sampler()

            if st["ctx"] > 0:
                turns.append((pids, gen_vids))
                del turns[:-200]
            print("bot>", reply)


if __name__ == "__main__":
    main()
