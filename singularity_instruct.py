#!/usr/bin/env python3
"""
vocabpack_instruct.py  (BPE n-gram codec + instruction data + boundary-aware Validity Gate)

Pipeline:
  rows -> (instruction, response, provenance) -> held-out split -> BPE -> sort by freq
       -> delta+varint position index -> n-gram / retrieval / generation -> Validity Gate

Design notes (from "Boundary-Limited Concepts and Cognitive Spillover"):
  * The packed index is a BOUNDED model M of the dataset F. Every projection F -> M is
    now recorded (BPE sampling, out-of-vocabulary drops, follow-up turns that lose context).
  * Every pair carries provenance (dataset, row, turn, conversation) and the pack header
    stores the build arguments, so gate "sources" resolve back to real dataset rows.
  * The gate no longer answers "REAL / HALLUCINATION". It places a request in a zone:
      IN-BOUNDARY      supported by retrieved training evidence
      AT-BOUNDARY      weak / partial / uncertified support
      BEYOND-BOUNDARY  the index cannot represent the request (neither valid nor invalid)
  * The gate reports how much of its own evidence was produced by the system's own
    retrieval/copy/obey boosts (ablation), and refuses to certify identical samples.
  * --eval-heldout checks the gate against held-out references the index never saw.

OFFLINE: this script never touches the network. Data comes only from local files or folders
(.json, .jsonl, .txt, and .gz of these). At startup it blocks every socket connection and DNS
lookup, so even an accidental import or library call cannot reach out. Download datasets
separately and pass the file paths.

Corpus format:
  <|user|>\n{instruction}\n<|assistant|>\n{response}\n<|end|>\n

Usage:
  pip install numpy                     # the only dependency; no network is ever used
  python vocabpack_instruct.py data/wizardlm.jsonl --max-examples 20000 \
      --vocab 4096 --order 6 --save wiz.pack --ask "Write a haiku about autumn"
  python vocabpack_instruct.py --load wiz.pack --chat
  python vocabpack_instruct.py --load wiz.pack --eval-heldout 40
"""
import os

for _v in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_v] = "1"  # in case any library is ever imported alongside this script

import re
import math
import json
import gzip
import time
import struct
import random
import argparse
import itertools
from itertools import combinations
from collections import Counter, defaultdict

import numpy as np
import socket


def _offline_guard():
    """Hard guarantee: any attempt to open a network connection or resolve a name fails."""
    def blocked(*_a, **_k):
        raise RuntimeError("network access is disabled: vocabpack_instruct.py runs fully offline")
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    socket.getaddrinfo = blocked
    socket.gethostbyname = blocked


_offline_guard()

U, A, END_TAG = "<|user|>\n", "<|assistant|>\n", "<|end|>"
T0 = time.time()

PRETOK = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+"""
)


def log(*msg):
    print(f"[{time.time() - T0:5.1f}s]", *msg, flush=True)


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



# ---- dataset -> (instruction, response, meta) triples --------------------------
# meta = dict(src=dataset/file, row=original row, turn=turn index, conv=conversation id)
# Both the HF path and the local path use the SAME row -> pairs function, and keep ALL
# turns, so the two paths build the same index from the same data.
def row_to_pairs(d):
    """One dataset row -> [(instruction, response, turn)]."""
    ins = (d.get("instruction") or d.get("prompt") or d.get("question") or "").strip()
    resp = (d.get("output") or d.get("response") or d.get("answer") or "").strip()
    inp = (d.get("input") or d.get("context") or "").strip()
    if ins and resp:
        return [(f"{ins}\n\n{inp}" if inp else ins, resp, 0)]

    out = []
    msgs = d.get("conversations") or d.get("messages") or []
    if isinstance(msgs, list):
        u, turn = None, 0
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("from") or m.get("role") or "").lower()
            raw = m.get("value") if m.get("value") is not None else m.get("content")
            val = str(raw or "").strip()
            if not val:
                continue
            if role in ("human", "user"):
                u = val
            elif u is not None and role in ("gpt", "assistant", "bot", "model"):
                out.append((u, val, turn))
                turn += 1
                u = None
    return out


def iter_local_pairs(paths):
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
                for k, (i, o) in enumerate(extract_pairs_from_text(f.read())):
                    yield i, o, dict(src=p, row=k, turn=0, conv=f"{p}#{k}")
            continue
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8", errors="ignore") as f:
            head = f.read(4096).lstrip()
        kind = "array" if head.startswith("[") else "lines"
        with op(p, "rt", encoding="utf-8", errors="ignore") as f:
            objs = _iter_json_array(f) if kind == "array" else (
                json.loads(line) for line in f if line.strip()
            )
            for row, d in enumerate(objs):
                if not isinstance(d, dict):
                    continue
                extra = {"idx": d["idx"]} if d.get("idx") is not None else {}
                for i, o, turn in row_to_pairs(d):
                    yield i, o, dict(src=p, row=row, turn=turn, conv=f"{p}#{row}", **extra)


def sample_conversations(triples_iter, max_examples, seed, first_turn_only=False):
    """Stream rows and keep a uniform random sample of `max_examples` WHOLE conversations
    (reservoir sampling). Memory is bounded by the sample, not by the file, so the ~0.5 GB
    WizardLM_evol_instruct_V2_143k.json never has to be held in RAM.
    Returns (triples, n_conversations_scanned, n_turns_scanned)."""
    rng = random.Random(seed)
    res, st = [], dict(conv=0, pairs=0)

    def take(group):
        st["pairs"] += len(group)
        if not max_examples or len(res) < max_examples:
            res.append((st["conv"], group))
        else:
            j = rng.randint(0, st["conv"])
            if j < max_examples:
                res[j] = (st["conv"], group)
        st["conv"] += 1
        if st["conv"] % 20000 == 0:
            log(f"scanned {st['conv']:,} conversations ...")

    cur, cur_conv = [], None
    for t in triples_iter:
        if first_turn_only and t[2].get("turn", 0) > 0:
            continue
        if cur and t[2]["conv"] != cur_conv:
            take(cur)
            cur = []
        cur_conv = t[2]["conv"]
        cur.append(t)
    if cur:
        take(cur)
    res.sort(key=lambda x: x[0])  # restore original file order
    return [t for _, g in res for t in g], st["conv"], st["pairs"]


def split_and_limit(triples, max_examples, holdout, seed, first_turn_only=False):
    """Limit by conversation, then hold out whole conversations (no turn leakage)."""
    if first_turn_only:
        triples = [t for t in triples if t[2].get("turn", 0) == 0]
    convs = {}
    for t in triples:
        convs.setdefault(t[2]["conv"], []).append(t)
    keys = list(convs)
    rng = random.Random(seed)
    if max_examples and len(keys) > max_examples:
        keep = set(rng.sample(keys, max_examples))
        keys = [c for c in keys if c in keep]
    held_keys = set()
    if holdout > 0 and len(keys) >= 20:
        held_keys = set(rng.sample(keys, max(1, int(len(keys) * holdout))))
    train = [t for c in keys if c not in held_keys for t in convs[c]]
    held = [t for c in keys if c in held_keys for t in convs[c]]
    return train, held


# ---- UTF-8-safe byte-level BPE -------------------------------------------------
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
        self.info = {}  # how this merge table was trained (sampling is recorded, not hidden)

    @property
    def size(self):
        return len(self.tok_bytes)

    @staticmethod
    def train(text, n_merges):
        info = dict(corpus_chars=len(text), trained_chars=len(text), truncated=False)
        if len(text) > 8_000_000:
            step = len(text) // 8
            text = "".join(text[i * step:i * step + 1_000_000] for i in range(8))
            info.update(trained_chars=len(text), truncated=True)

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

        bpe = BPE(merges)
        bpe.info = info
        return bpe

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


# ---- delta gaps + varint -------------------------------------------------------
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


MAGIC = b"VPK5"
MAGICS = (b"VPK4", b"VPK5")  # VPK4 packs load, but carry no provenance


class PackedIndex:
    def __init__(self, bpe, vocab, blobs, n_tokens, pairs=None, meta=None, info=None, heldout=None):
        self.bpe = bpe
        self.vocab = vocab
        self.blobs = blobs
        self.n_tokens = n_tokens
        self.lookup = {token: index for index, token in enumerate(vocab)}
        self.pairs = [tuple(p) for p in (pairs or [])]
        self.meta = list(meta) if meta else [
            dict(src="unknown", row=i, turn=0, conv=f"unknown#{i}") for i in range(len(self.pairs))
        ]
        self.info = dict(info or {})
        self.heldout = list(heldout or [])  # [(instruction, response, meta)] never indexed

    @classmethod
    def build(cls, text, vocab_size=2048, pairs=None, meta=None, info=None, heldout=None):
        bpe = BPE.train(text, max(0, vocab_size - 256))
        ids = bpe.encode(text)

        positions = {}
        for position, token in enumerate(ids):
            positions.setdefault(token, []).append(position)

        vocab = sorted(positions, key=lambda token: (-len(positions[token]), token))
        parsed_pairs = pairs if pairs is not None else extract_pairs_from_text(text)
        info = dict(info or {}, bpe=dict(bpe.info), n_tokens=len(ids), vocab_size=vocab_size)

        return cls(
            bpe,
            vocab,
            [encode_positions(positions[token]) for token in vocab],
            len(ids),
            pairs=parsed_pairs,
            meta=meta,
            info=info,
            heldout=heldout,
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
        payload = dict(pairs=self.pairs, meta=self.meta, info=self.info, heldout=self.heldout)
        pairs_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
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
            if file.read(4) not in MAGICS:
                raise ValueError("not a vocabpack file")
            n_tokens, n_merges, n_vocab, pairs_len = struct.unpack(">IIII", file.read(16))
            merges = [struct.unpack(">II", file.read(8)) for _ in range(n_merges)]
            vocab = []
            blobs = []
            for _ in range(n_vocab):
                token, blob_length = struct.unpack(">II", file.read(8))
                vocab.append(token)
                blobs.append(file.read(blob_length))
            obj = json.loads(file.read(pairs_len).decode("utf-8")) if pairs_len > 0 else {}
        if isinstance(obj, list):  # legacy VPK4: bare pairs
            obj = dict(pairs=obj, info=dict(legacy="VPK4 pack: no provenance, no held-out set"))
        bpe = BPE(merges)
        bpe.info = (obj.get("info") or {}).get("bpe") or {}
        return cls(
            bpe, vocab, blobs, n_tokens,
            pairs=obj.get("pairs"), meta=obj.get("meta"),
            info=obj.get("info"), heldout=obj.get("heldout"),
        )

    def packed_size(self):
        return sum(len(blob) for blob in self.blobs)


def encode_vids(index, text, lead=" "):
    """Encode text into vocab indices AND report what the packed vocab could not represent.

    Returns (vids, n_dropped, n_tokens). Tokens never seen in training have no vocab
    index; the old code dropped them silently. Callers now see the loss.
    """
    ids = index.bpe.encode(lead + text)
    vids = [index.lookup[t] for t in ids if t in index.lookup]
    return vids, len(ids) - len(vids), len(ids)


def heldout_coverage(index, limit=500):
    """Fraction of held-out tokens (instructions + responses) the packed vocab can represent."""
    tot = drop = 0
    for ins, resp, _m in index.heldout[:limit]:
        for t in (ins, resp):
            _, d, n = encode_vids(index, t)
            tot += n
            drop += d
    return (1.0 - drop / tot) if tot else None


def describe_source(index, i):
    m = index.meta[i] if 0 <= i < len(index.meta) else {}
    idx = f" idx {m['idx']}" if m.get("idx") is not None else ""
    s = f"#{i} ({m.get('src', '?')} row {m.get('row', '?')}{idx} turn {m.get('turn', '?')})"
    if m.get("turn", 0) > 0:
        s += " [follow-up turn: earlier context not stored]"
    return s


def log_provenance(index):
    n_conv = len({m.get("conv") for m in index.meta})
    n_follow = sum(1 for m in index.meta if m.get("turn", 0) > 0)
    log(f"provenance: {len(index.pairs):,} pairs from {n_conv:,} conversations; "
        f"{n_follow:,} follow-up turns whose earlier context is NOT part of their instruction")
    if index.info.get("legacy"):
        log(f"NOTE: {index.info['legacy']}")
    elif index.info.get("source"):
        log(f"source: {index.info['source']} (data_seed={index.info.get('data_seed')}, "
            f"max_examples={index.info.get('max_examples')}, holdout={index.info.get('holdout')}, "
            f"first_turn_only={index.info.get('first_turn_only')})")
    bi = index.info.get("bpe") or index.bpe.info or {}
    if bi.get("truncated"):
        log(f"WARNING: BPE merges were learned from {bi['trained_chars']:,} of {bi['corpus_chars']:,} chars "
            f"(8 sampled slices): the merge table is a projection of the corpus, not the whole of it")
    if index.heldout:
        cov = heldout_coverage(index)
        log(f"held-out: {len(index.heldout):,} pairs never indexed; "
            f"{cov:.1%} of their tokens are representable by the packed vocab"
            if cov is not None else f"held-out: {len(index.heldout):,} pairs")


# ---- content mask + retriever + keyword obedience ----------------------------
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


class InstructRetriever:
    """Indexes training instruction/response pairs in vocab-index space for grounding & gate checks."""

    def __init__(self, index, content_mask):
        self.index = index
        self.content = content_mask
        self.V = len(index.vocab)
        self.N = len(index.pairs)

        ins_vids, resp_vids = [], []
        for ins_txt, resp_txt in index.pairs:
            iv = encode_vids(index, ins_txt)[0]
            rv = encode_vids(index, resp_txt)[0]
            ins_vids.append(np.array(iv, dtype=np.int32))
            resp_vids.append(np.array(rv, dtype=np.int32))

        self.ins_vids = ins_vids
        self.resp_vids = resp_vids
        self.ilen = np.array([len(a) for a in ins_vids], dtype=np.float64)

        if self.N > 0:
            ex_list, tok_list = [], []
            for ex_i, iv in enumerate(ins_vids):
                for tok_v in set(int(x) for x in iv):
                    ex_list.append(ex_i)
                    tok_list.append(tok_v)
            if tok_list:
                order = np.argsort(tok_list)
                w_arr = np.array(tok_list, dtype=np.int64)[order]
                self.ex = np.array(ex_list, dtype=np.int32)[order]
                self.starts = np.searchsorted(w_arr, np.arange(self.V + 1))
            else:
                self.ex = np.zeros(0, dtype=np.int32)
                self.starts = np.zeros(self.V + 1, dtype=np.int64)
            df = np.diff(self.starts).astype(np.float64)
            self.idf = np.log((self.N + 1.0) / (df + 1.0))
        else:
            self.ex = np.zeros(0, dtype=np.int32)
            self.starts = np.zeros(self.V + 1, dtype=np.int64)
            self.idf = np.ones(self.V, dtype=np.float64)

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


# ---- n-gram generator with grounding, obedience, and gate hooks --------------
class InstructGenerator:
    def __init__(self, index, order=6):
        self.index = index
        self.order = max(1, order)
        self.sequence = index.reconstruct_ids()
        self.content = build_content_mask(index.bpe, index.vocab, index.blobs)
        self.retr = InstructRetriever(index, self.content)
        self._position_cache = {}
        self.punct_vids = {
            vidx for vidx, tok_id in enumerate(index.vocab)
            if index.bpe.tok_bytes[tok_id].strip(b" ")
            and set(index.bpe.tok_bytes[tok_id].strip(b" ")) <= set(b".,;:!?")
        }

    def _positions(self, vocab_index):
        if vocab_index not in self._position_cache:
            if len(self._position_cache) > 2000:
                self._position_cache.clear()
            self._position_cache[vocab_index] = decode_positions(
                self.index.blobs[vocab_index]
            )
        return self._position_cache[vocab_index]

    def _next_counts(self, context):
        sequence_length = len(self.sequence)
        for order in range(min(self.order, len(context)), 0, -1):
            tail = context[-order:]
            anchor = min(range(order), key=lambda i: len(self.index.blobs[tail[i]]))
            counts = Counter()
            for position in self._positions(tail[anchor]):
                start = position - anchor
                end = start + order
                if start >= 0 and end < sequence_length:
                    if self.sequence[start:end] == tail:
                        counts[self.sequence[end]] += 1
            if counts:
                return counts
        return Counter()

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
        retr_boost = self.retr.boost(near)
        copy_vids = sorted({v for v in topic_vids if self.content[v]})

        context = list(context_vids) if context_vids else []
        context.extend(prompt_vids)
        if not context and self.sequence:
            context = [rng.choice(self.sequence)]

        kws = extract_keywords(self.index, self.content, self.retr.idf, instruction) if obey > 0 else []
        kw_done = [False] * len(kws)
        used = Counter()
        seen_bigrams = set()
        response_vids = []
        out_bytes = bytearray(b" ")
        queue = []

        def emit(vidx):
            if len(response_vids) > 0:
                seen_bigrams.add((response_vids[-1], vidx))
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

            counts = self._next_counts(context)
            if not counts:
                if response_vids and len(response_vids) >= min(12, n // 2):
                    break
                context.append(rng.choice(self.sequence))
                continue

            candidates = list(counts.keys())
            weights = []
            last_v = response_vids[-1] if response_vids else None
            recent = response_vids[-40:]
            prog = step_i / max(n, 1)

            for cand in candidates:
                w = float(counts[cand]) ** inv_temp
                if last_v in self.punct_vids and cand in self.punct_vids:
                    w = 0.0
                if bias > 0 and retr_boost[cand] > 0:
                    w *= 1.0 + bias * retr_boost[cand]
                if gamma > 0 and cand in copy_vids:
                    w *= 1.0 + gamma / (1.0 + used[cand])
                if rep > 1.0:
                    if self.content[cand] and cand in recent:
                        w /= rep ** recent.count(cand)
                    if last_v is not None and (last_v, cand) in seen_bigrams:
                        w /= rep ** 1.5
                if kws:
                    for i, (k, _t, hard) in enumerate(kws):
                        if len(k) > 1:
                            for j in range(min(len(k) - 1, len(response_vids)), 0, -1):
                                if response_vids[-j:] == list(k[:j]) and k[j] == cand:
                                    w *= 1.0 + (30.0 if hard else 8.0) * obey
                                    break
                        if not kw_done[i] and k[0] == cand:
                            w *= 1.0 + (6.0 if hard else 1.5) * obey * (0.5 + prog)
                weights.append(max(0.0, w))

            total_w = sum(weights)
            if total_w <= 0.0:
                break

            next_v = rng.choices(candidates, weights=weights, k=1)[0]
            emit(next_v)

            recent_toks = [self.index.vocab[v] for v in response_vids[-16:]]
            recent_text = self.index.bpe.decode(recent_toks, errors="replace")
            if END_TAG in recent_text:
                ph = pending_hard()
                if ph and remaining > 2:
                    # Trim END_TAG tokens and emit missing hard keywords before closing.
                    while response_vids and END_TAG in self.index.bpe.decode(
                        [self.index.vocab[v] for v in response_vids[-8:]]
                    ):
                        response_vids.pop()
                    for i in ph:
                        queue.extend(kws[i][0])
                    if queue:
                        emit(queue.pop(0))
                    continue
                break

        raw_text = self.index.bpe.decode([self.index.vocab[v] for v in response_vids])
        clean_text = raw_text.split(END_TAG)[0].strip()
        return clean_text, near_ids, response_vids, prompt_vids

    def respond(self, instruction, n=300, temperature=0.8, seed=None, bias=2.0):
        text, _, _, _ = self.respond_with_meta(
            instruction=instruction, n=n, temperature=temperature, seed=seed, bias=bias
        )
        return text


# ============================================================ VALIDITY GATE
# What the gate can honestly say: where a request sits relative to the index's boundary.
ZONE_IN, ZONE_AT, ZONE_BEYOND = "IN-BOUNDARY", "AT-BOUNDARY", "BEYOND-BOUNDARY"

GATE_THR = dict(
    verifiable=0.50, relevant=0.50, sufficient=0.50, consistent=0.15, representable=0.80,
    clear=0.50, coverage=0.25, follows=0.50, coherent=0.60,
)
BEYOND_REL = 0.10   # best retrieved example covers < 10% of the prompt's content weight
BEYOND_REP = 0.50   # < 50% of the prompt's tokens exist in the packed vocab
Z_CERT = 1.64
SE_FLOOR = 0.005    # measurement resolution: zero variance is not infinite certainty
GATE_CELLS = {
    ("valid", "valid"): "supported by retrieved training evidence and a stated purpose",
    ("valid", "invalid"): "evidence found, but the reply does not serve the prompt (noise)",
    ("invalid", "valid"): "reply is aimed at the prompt, but retrieved evidence does not support it",
    ("invalid", "invalid"): "neither supported by the evidence nor aimed at the prompt",
}
EVID_CRIT = ("verifiable", "relevant", "sufficient", "consistent", "representable")
PROP_CRIT = ("clear", "coverage", "follows", "coherent")
UNFIXABLE = {
    "relevant": "no training example is relevant to this prompt: the index holds no evidence for it",
    "clear": "the prompt has no content words, so no clear purpose can be stated: rephrase the question",
    "representable": "too much of the prompt lies outside the packed vocabulary: the index cannot represent it",
}


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def certify(margins, z_cert=Z_CERT):
    m = np.asarray(margins, dtype=float)
    mean = float(m.mean())
    se = float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("inf")
    # a single sample, or identical samples, cannot certify more than the resolution allows
    z = mean / max(se, SE_FLOOR) if math.isfinite(se) else 0.0
    status = "valid" if z > z_cert else "invalid" if z < -z_cert else "ambiguous"
    return status, mean, se, phi(z)


def gate_zone(es, ps, beyond):
    if beyond:
        return ZONE_BEYOND, "the index cannot represent this request: not shown valid, NOT shown invalid"
    if "ambiguous" in (es, ps):
        return ZONE_AT, "inside measurement resolution: not known valid, NOT shown invalid"
    if (es, ps) == ("valid", "valid"):
        return ZONE_IN, GATE_CELLS[(es, ps)]
    return ZONE_AT, GATE_CELLS[(es, ps)]


def gate_evaluate(gen_engine, text, samples, n_src=5):
    retr = gen_engine.retr
    content = gen_engine.content
    q_all, n_drop, n_tok = encode_vids(gen_engine.index, text)
    q_vids = {v for v in q_all if content[v]}
    representable = 1.0 - n_drop / max(n_tok, 1)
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

        e = dict(verifiable=verifiable, relevant=relevant, sufficient=sufficient,
                 consistent=consistent, representable=representable)
        p = dict(clear=clear, coverage=coverage, follows=follows, coherent=coherent)
        E.append(min(e[k] - GATE_THR[k] for k in e))
        P.append(min(p[k] - GATE_THR[k] for k in p))
        det.append((e, p))

    extras = dict(representable=representable, n_dropped=n_drop, n_tok=n_tok, relevant=relevant)
    return E, P, det, near[:n_src], n_good, extras


def _judge(gen_engine, text, runs, extractive=False):
    samples = [(o, nr, g) for o, nr, g, _ in runs]
    E, P, det, src_ids, n_good, extras = gate_evaluate(gen_engine, text, samples)
    es, em, ese, ec = certify(E)
    ps, pm, pse, pc = certify(P)

    # identical samples carry no variance: that is one observation repeated, not evidence
    degenerate = (not extractive) and len(runs) > 1 and len({o for o, _, _, _ in runs}) == 1
    if degenerate:
        es = ps = "ambiguous"
        ec = pc = 0.5

    crit = {}
    for e, p in det:
        for d in (e, p):
            for k_, v in d.items():
                crit.setdefault(k_, []).append(v - GATE_THR[k_])
    crit = {k_: float(np.mean(v)) for k_, v in crit.items()}

    beyond = extras["representable"] < BEYOND_REP or extras["relevant"] < BEYOND_REL
    zone, detail = gate_zone(es, ps, beyond)
    if degenerate and not beyond:
        detail = "all samples identical: no variance to certify against (one observation, not evidence)"
    best = int(np.argmax([min(a, b) for a, b in zip(E, P)]))
    return dict(
        runs=runs, E=E, P=P, det=det, src=[int(i) for i in src_ids], n_good=n_good,
        es=es, em=em, ese=ese, ec=ec, ps=ps, pm=pm, pse=pse, pc=pc,
        zone=zone, detail=detail, verdict=f"{zone}: {detail}", extras=extras,
        degenerate=degenerate, crit=crit, best=best, score=min(em, pm), over={},
    )


def beyond_reasons(J):
    ex, why = J["extras"], []
    if ex["representable"] < BEYOND_REP:
        why.append(UNFIXABLE["representable"])
    if ex["relevant"] < BEYOND_REL:
        why.append(UNFIXABLE["relevant"])
    return why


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
            new["bias"] = min(20.0, cur("bias") + 4.0)
            new["temperature"] = max(0.2, cur("temperature") * 0.8)
            acts.append(f"{k_}: retrieval bias -> {new['bias']:.1f}, temp -> {new['temperature']:.2f}")
        elif k_ == "consistent":
            new["temperature"] = max(0.2, cur("temperature") * 0.7)
            new["bias"] = min(20.0, cur("bias") + 2.0)
            acts.append(f"consistent: temp -> {new['temperature']:.2f}, retrieval bias -> {new['bias']:.1f}")
        elif k_ == "coverage":
            # caps raised: the old caps (gamma 8, obey 3) could LOWER the defaults (13.5, 10)
            new["gamma"] = min(30.0, cur("gamma") + 2.0)
            new["obey"] = min(20.0, max(cur("obey"), 1.0) + 0.5)
            acts.append(f"coverage: copy gamma -> {new['gamma']:.1f}, obey -> {new['obey']:.1f} "
                        f"(copies more of the prompt's own words)")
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


def attribution(gen_engine, text, sample_fn, J, k, over):
    """Ablation: re-sample with retrieval-bias, prompt-copy and keyword-obey switched OFF.

    The gate's `verifiable` and `coverage` scores reward overlap that those three knobs
    create on purpose. `own` is the share of each score that disappears without them,
    i.e. how much of the 'evidence' the system manufactured itself.
    """
    off = dict(over, bias=0.0, gamma=0.0, obey=0.0)
    runs0 = [sample_fn(**off) for _ in range(k)]
    _, _, det0, _, _, _ = gate_evaluate(gen_engine, text, [(o, nr, g) for o, nr, g, _ in runs0])
    res = {}
    for crit, side in (("verifiable", 0), ("coverage", 1)):
        a = float(np.mean([d[side][crit] for d in J["det"]]))
        u = float(np.mean([d[side][crit] for d in det0]))
        res[crit] = dict(assisted=a, unassisted=u, own=max(0.0, (a - u) / a) if a > 1e-9 else 0.0)
    return res


def make_sampler(generator, prompt, cfg, seed=None, context_vids=None):
    """Sampler for the gate. With a fixed seed, each call uses seed+i, so the k samples
    differ (the old code reused one seed, giving k identical samples and zero variance)."""
    ctr = itertools.count()

    def sampler(**over):
        s = random.randrange(1_000_000) if seed is None else seed + next(ctr)
        return generator.respond_with_meta(
            prompt,
            n=over.get("n", cfg["n"]),
            temperature=over.get("temperature", cfg["temperature"]),
            seed=s,
            bias=over.get("bias", cfg["bias"]),
            gamma=over.get("gamma", cfg["gamma"]),
            rep=over.get("rep", cfg["rep"]),
            obey=over.get("obey", cfg["obey"]),
            context_vids=context_vids,
        )

    return sampler


def gated_respond(gen_engine, text, sample_fn, k=5, strict=False, max_gate=False, rounds=2,
                  base=None, ablate=True, verbose=True):
    base = base or dict(n=300, temperature=0.8, bias=2.0, gamma=0.0, rep=1.15, obey=1.0)
    trail, tries, over = [], [], {}
    for rnd in range(rounds + 1 if max_gate else 1):
        J = _judge(gen_engine, text, [sample_fn(**over) for _ in range(k)])
        J["over"] = dict(over)
        tries.append(J)
        trail.append(f"round {rnd}: {J['verdict']}")
        if J["zone"] == ZONE_IN or not max_gate:
            break
        if J["zone"] == ZONE_BEYOND:
            trail.append("  stop: beyond the boundary, tuning knobs cannot add what the index lacks: "
                         + "; ".join(beyond_reasons(J)))
            break
        new, acts = diagnose(J, over, base)
        if new is None:
            trail.append(f"  stop: {acts}")
            break
        trail.append("  repair: " + "; ".join(acts))
        over = new

    final = next((t for t in tries if t["zone"] == ZONE_IN), None)
    if final is None and max_gate and tries[-1]["zone"] != ZONE_BEYOND:
        last = tries[-1]["runs"][0]
        if last[1]:
            top_idx = last[1][0]
            rv = [int(t) for t in gen_engine.retr.resp_vids[top_idx]][:base["n"]]
            quote_txt = gen_engine.index.bpe.decode([gen_engine.index.vocab[v] for v in rv]).strip()
            cand = [(quote_txt, last[1], rv, last[3])] * 2
            J = _judge(gen_engine, text, cand, extractive=True)
            J["extractive"], J["extract_id"] = True, int(top_idx)
            tries.append(J)
            trail.append(f"extractive fallback (verbatim quote of example #{J['extract_id']}): {J['verdict']}")
            if J["zone"] == ZONE_IN:
                final = J

    if final is None:
        final = max(tries, key=lambda t: t["score"])

    out, near, gen_vids, pids = final["runs"][final["best"]]
    weakest = lambda side: min(side, key=final["crit"].get)
    attr = None
    if ablate and not final.get("extractive"):
        attr = attribution(gen_engine, text, sample_fn, final, k, final["over"])
    ex = final["extras"]
    rep = dict(
        zone=final["zone"],
        detail=final["detail"],
        verdict=final["verdict"],
        evidence=(final["es"], final["em"], final["ese"], final["ec"]),
        proposition=(final["ps"], final["pm"], final["pse"], final["pc"]),
        sources=final["src"],
        source_detail=[describe_source(gen_engine.index, i) for i in final["src"]],
        representable=ex["representable"],
        n_dropped=ex["n_dropped"],
        weakest_evidence=weakest(EVID_CRIT),
        weakest_proposition=weakest(PROP_CRIT),
        attribution=attr,
        trail=trail,
        extractive=bool(final.get("extractive")),
    )

    if verbose:
        print(f"\n[gate] {final['verdict']}")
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
        print(
            f"[gate] representable {ex['representable']:.2f} "
            f"({ex['n_dropped']}/{ex['n_tok']} prompt tokens fall outside the packed vocabulary and were ignored)"
        )
        if attr:
            for c in ("verifiable", "coverage"):
                a = attr[c]
                print(f"[gate] attribution {c:<10} {a['assisted']:.2f} with boosts vs {a['unassisted']:.2f} without "
                      f"({a['own']:.0%} produced by the system's own bias/copy/obey knobs)")
            if any(a["own"] > 0.5 for a in attr.values()):
                print("[gate] note: most of the overlap the gate rewarded was produced by the generator's own "
                      "boosts. Read the zone as 'stays near the training data', not 'answers the prompt'.")
        print("[gate] checkable sources:")
        for s in rep["source_detail"]:
            print(f"[gate]   {s}")
        if rep["extractive"]:
            print(f"[gate] note: verbatim quote of training example #{final['extract_id']} "
                  f"(retrieval, not generation)")
    if strict and final["zone"] != ZONE_IN:
        if final["zone"] == ZONE_BEYOND:
            out = ("[withheld: this request is beyond what the training index can represent. "
                   "That is a limit of the index, not evidence the request is invalid.]")
        else:
            out = ("[withheld: reply not certified IN-BOUNDARY under the validity gate. "
                   "Add specific keywords or rephrase so training evidence matches.]")
    return out, near, gen_vids, pids, rep


# ---- test the gate against references the index never saw ----------------------
def _f1(a, b):
    if not a or not b:
        return 0.0
    i = len(a & b)
    if i == 0:
        return 0.0
    p, r = i / len(a), i / len(b)
    return 2 * p * r / (p + r)


def evaluate_heldout(generator, base_cfg, n_eval=30, k=5, seed=0):
    """Does the gate's zone predict agreement with held-out reference responses?

    The reference never entered the index, so this overlap cannot be produced by the
    generator's retrieval/copy boosts. If IN-BOUNDARY replies do not agree with
    references more than out-of-boundary replies, the gate is mostly measuring itself.
    """
    index = generator.index
    held = [h for h in index.heldout if (h[2] or {}).get("turn", 0) == 0]
    if not held:
        print("[heldout] no held-out first-turn pairs in this pack (build with --holdout > 0)")
        return
    rng = random.Random(seed)
    items = rng.sample(held, min(n_eval, len(held)))
    pool_ids = rng.sample(range(len(index.pairs)), min(300, len(index.pairs)))
    pool = [{int(v) for v in generator.retr.resp_vids[i] if generator.content[int(v)]} for i in pool_ids]

    by_zone, nulls, drops = defaultdict(list), [], []
    for n_i, (ins, resp, _m) in enumerate(items):
        sampler = make_sampler(generator, ins, base_cfg, seed=seed * 1_000_003 + n_i * 101)
        _o, _n, gen_vids, _p, rep = gated_respond(
            generator, ins, sampler, k=k, strict=False, max_gate=False, rounds=1,
            base=base_cfg, ablate=False, verbose=False,
        )
        ref = {v for v in encode_vids(index, resp)[0] if generator.content[v]}
        gen = {int(v) for v in gen_vids if generator.content[int(v)]}
        by_zone[rep["zone"]].append(_f1(gen, ref))
        drops.append(1.0 - rep["representable"])
        if pool:
            nulls.append(_f1(rng.choice(pool), ref))

    tot = len(items)
    print(f"\n[heldout] {tot} held-out first-turn prompts the index never saw "
          f"(mean prompt tokens outside vocab: {np.mean(drops):.1%})")
    for z in (ZONE_IN, ZONE_AT, ZONE_BEYOND):
        v = by_zone.get(z, [])
        if v:
            print(f"[heldout]   {z:<16} n={len(v):<3} ({len(v) / tot:5.1%})  mean reference-F1 {np.mean(v):.3f}")
        else:
            print(f"[heldout]   {z:<16} n=0")
    if nulls:
        print(f"[heldout]   null baseline (random training response) reference-F1 {np.mean(nulls):.3f}")
    a = by_zone.get(ZONE_IN, [])
    b = by_zone.get(ZONE_AT, []) + by_zone.get(ZONE_BEYOND, [])
    if a and b:
        gap = float(np.mean(a) - np.mean(b))
        msg = ("IN-BOUNDARY replies agree more with held-out references"
               if gap > 0.02 else
               "no clear separation: the gate's verdicts mostly reflect the system's own boosts")
        print(f"[heldout]   IN minus out-of-boundary reference-F1 = {gap:+.3f} (informal 0.02 threshold): {msg}")
    else:
        print("[heldout]   cannot compare: need both IN-BOUNDARY and out-of-boundary prompts in the sample")
    print(f"[heldout]   IN-BOUNDARY rate on unseen prompts: {len(a) / tot:.1%}  <- the practical size of the boundary")


def note_dropped(index, text):
    _, n_drop, n_tok = encode_vids(index, text)
    if n_drop:
        print(f"[note] {n_drop}/{n_tok} prompt tokens are outside the packed vocabulary and were ignored")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="*", help="local .json/.jsonl/.txt/.gz files or folders (required unless --load)")
    parser.add_argument("--max-examples", type=int, default=20000, help="max conversations used")
    parser.add_argument("--holdout", type=float, default=0.05,
                        help="fraction of conversations held out of the index for --eval-heldout")
    parser.add_argument("--first-turn-only", action="store_true",
                        help="index only first turns (follow-up turns lose their earlier context)")
    parser.add_argument("--data-seed", type=int, default=0, help="seed for sampling and the held-out split")
    parser.add_argument("--save")
    parser.add_argument("--load")
    parser.add_argument("--ask", default="")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--eval-heldout", type=int, default=0, metavar="N",
                        help="gate N held-out prompts and compare zones with reference responses")
    parser.add_argument("--seed", type=int, help="generation seed (sample i uses seed+i)")
    parser.add_argument("--vocab", type=int, default=8000)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--rep", type=float, default=0.15)
    parser.add_argument("--obey", type=float, default=1.7)
    parser.add_argument("--ctx", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--bias", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=3.5)
    parser.add_argument("--gate", default=True, action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--strict-gate", default=False, action="store_true")
    parser.add_argument("--max-gate", default=True, action="store_true")
    parser.add_argument("--no-max-gate", action="store_true")
    parser.add_argument("--no-ablate", default=True, action="store_true",
                        help="skip the knobs-off ablation that attributes gate evidence")
    parser.add_argument("--gate-k", type=int, default=3)
    parser.add_argument("--gate-rounds", type=int, default=8)

    args = parser.parse_args()
    gate_on = not args.no_gate
    args.max_gate = args.max_gate and not args.no_max_gate
    ablate = not args.no_ablate

    if args.load:
        index = PackedIndex.load(args.load)
        log_provenance(index)
    else:
        if not args.dataset:
            parser.error("give local dataset files/folders to build from, or --load a .pack "
                         "(this script is offline and cannot download datasets)")
        missing = [d for d in args.dataset if not os.path.exists(d)]
        if missing:
            parser.error(f"not found: {', '.join(missing)}")
        triples, n_scanned, n_turns = sample_conversations(
            iter_local_pairs(args.dataset), args.max_examples, args.data_seed, args.first_turn_only
        )
        if not triples:
            parser.error("no (instruction, response) pairs found. Expected rows like "
                         '{"conversations":[{"from":"human","value":...},{"from":"gpt","value":...}]} '
                         'or {"instruction":...,"output":...} in .json (array), .jsonl or .txt files')
        log(f"scanned {n_scanned:,} conversations ({n_turns:,} turns); "
            f"kept a random sample of {len({t[2]['conv'] for t in triples}):,} whole conversations")
        src = "local:" + ",".join(args.dataset)

        train, held = split_and_limit(
            triples, args.max_examples, args.holdout, args.data_seed, args.first_turn_only
        )
        pairs = [(i, o) for i, o, _ in train]
        meta = [m for _, _, m in train]
        text = "".join(f"{U}{i}\n{A}{o}\n{END_TAG}\n" for i, o in pairs)
        info = dict(
            source=src, max_examples=args.max_examples, data_seed=args.data_seed,
            holdout=args.holdout, first_turn_only=args.first_turn_only,
            vocab=args.vocab, built=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

        index = PackedIndex.build(
            text, args.vocab, pairs=pairs, meta=meta, info=info,
            heldout=[[i, o, m] for i, o, m in held],
        )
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
        log_provenance(index)

    generator = InstructGenerator(index, args.order)
    base_cfg = dict(
        n=args.n,
        temperature=args.temp,
        bias=args.bias,
        gamma=args.gamma,
        rep=args.rep,
        obey=args.obey,
    )

    if args.ask:
        note_dropped(index, args.ask)
        sampler = make_sampler(generator, args.ask, base_cfg, seed=args.seed)
        if gate_on:
            out, _, _, _, _ = gated_respond(
                generator,
                args.ask,
                sampler,
                k=max(2, args.gate_k),
                strict=args.strict_gate,
                max_gate=args.max_gate,
                rounds=max(1, args.gate_rounds),
                base=base_cfg,
                ablate=ablate,
            )
            print(out)
        else:
            print(
                generator.respond(
                    args.ask, args.n, args.temp, args.seed, args.bias
                )
            )

    if args.eval_heldout:
        evaluate_heldout(
            generator, base_cfg, n_eval=args.eval_heldout,
            k=max(2, args.gate_k), seed=args.seed if args.seed is not None else 0,
        )

    if args.chat:
        st = dict(base_cfg, ctx=max(0, args.ctx), gate=gate_on)
        turns = []
        print("\nCommands: /gate /maxgate /temp /bias /copy /rep /obey /len /ctx /clear /quit")
        while True:
            try:
                question = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                continue
            if question.startswith("/"):
                cmd, _, arg = question[1:].partition(" ")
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

            p_toks, _, _ = encode_vids(index, question)
            if not st["gate"]:
                note_dropped(index, question)
            ctx_vids, _ = build_window(turns, len(p_toks), st["n"], st["ctx"])
            chat_sampler = make_sampler(generator, question, st, seed=None, context_vids=ctx_vids)

            if st["gate"]:
                reply, _, gen_vids, pids, _ = gated_respond(
                    generator,
                    question,
                    chat_sampler,
                    k=max(2, args.gate_k),
                    strict=args.strict_gate,
                    max_gate=args.max_gate,
                    rounds=max(1, args.gate_rounds),
                    base=st,
                    ablate=ablate,
                )
            else:
                reply, _, gen_vids, pids = chat_sampler()

            if st["ctx"] > 0:
                turns.append((pids, gen_vids))
                del turns[:-200]
            print("bot>", reply)


if __name__ == "__main__":
    main()
