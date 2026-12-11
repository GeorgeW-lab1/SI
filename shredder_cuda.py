#!/usr/bin/env python3
"""
shredder_neural.py  -- neural byte seam predictor;  shredded-paper reassembly on top of a shredder-aware byte-level BPE.

The model is a paper shredder plus a person on the floor taping strips back together:

  SHRED      every response page is cut into narrow vertical strips (byte width W).  Cuts are
             character-safe (never inside a UTF-8 sequence) but they DO fall inside words and
             inside BPE tokens, so each strip is tokenised alone and its edge tokens stay broken.
  COPIES     the page is shredded several times with different cut phases, so strips from
             different copies overlap.
  MARGINS    the strip holding the top of the page and the one holding the bottom are known.
  EDGES      two strips fit when their edges agree:
               * overlap seam : suffix of the page-so-far == prefix of the strip (exact byte match)
               * abut seam    : no overlap; a neural seam model scores the glued bytes plus the
                                multi-degree token-division structure of the seam (padded rows)
  HEALING    EVERY seam (overlap or abut) is healed by the BPE: tail(a)+head(b) is re-tokenised as one
             string (BPE.merge_seam), and the finished page is re-tokenised as one stream (BPE.heal_all)
             so no broken edge tokens survive.
  ASSEMBLE   (a) generation : pile = strips of the pages most relevant to the prompt; start at a
                              page-top strip, repeatedly tape on a compatible strip, stop at a
                              page-bottom strip.  Each strip is used once.
             (b) jigsaw test: shuffle a real page's strips and rebuild them by greedy-edge matching
                              (--shred-test) -- on held-out pages the seam model has never seen.

Usage:
  python shredder_neural.py --demo --shred-test
  python shredder_neural.py --demo --show-shred --ask "Explain how vaccines work"
  python shredder_neural.py alpaca_gpt4_data.json --ask "Explain how vaccines work"
  python shredder_neural.py alpaca_gpt4_data.json --chat --width 32 --copies 3
  python shredder_neural.py notes.txt other.txt --chat
  python shredder_neural.py --hf yahma/alpaca-cleaned --bpe-file a.bpe --shred-test
  python shredder_neural.py alpaca_gpt4_data.json --dof-correct --epochs 6 --shred-test
"""
from __future__ import annotations

import os
import re
import sys
import gzip
import json
import math
import time
import random
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

T0 = time.time()
PRETOK = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)
LOG_BO = math.log(0.4)  # stupid-backoff penalty
DIV_PAD = 2             # padding value in division rows (0 = inside a token, 1 = token ends here)
DEFAULT_DEGREES = (16, 64, 256, 1024)  # merge depths; the full vocabulary is always added as the last degree


def log(*msg):
    print(f"[{time.time() - T0:5.1f}s]", *msg, flush=True)


# ============================================================ inference (Student t, cluster-robust; no scipy needed)
def _betacf(a, b, x, iters=300, eps=3e-14):
    """Continued fraction for the regularised incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_sf(t, df):
    """P(T > t) for Student t with `df` degrees of freedom."""
    if math.isnan(t):
        return float("nan")
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return tail if t > 0 else 1.0 - tail


def t_ppf(q, df):
    """Quantile: the t with P(T <= t) = q (bisection on t_sf; q in (0.5, 1))."""
    lo, hi = 0.0, 1.0
    while t_sf(hi, df) > 1.0 - q:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if t_sf(mid, df) > 1.0 - q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cluster_mean(values, clusters):
    """Cluster-robust ratio mean of per-sample `values` grouped by `clusters` (page ids).
    Seams cut from the same page are correlated, so the effective sample size is the number of
    pages, not the number of seams: df = G - 1, with the CR1 small-sample factor G/(G-1).
    Returns (mean, se, df, G)."""
    values = np.asarray(values, dtype=np.float64)
    _, g = np.unique(np.asarray(clusters), return_inverse=True)
    G = int(g.max()) + 1 if len(g) else 0
    sums = np.bincount(g, weights=values, minlength=G)
    cnts = np.bincount(g, minlength=G).astype(np.float64)
    mean = sums.sum() / max(cnts.sum(), 1.0)
    if G < 2:
        return float(mean), float("inf"), max(G - 1, 0), G
    resid = sums - mean * cnts                     # linearised ratio-estimator residual per page
    var = G / (G - 1.0) * float((resid ** 2).sum()) / cnts.sum() ** 2
    return float(mean), math.sqrt(var), G - 1, G


def holm(pvals, alpha):
    """Holm step-down: which hypotheses are rejected at family-wise level alpha."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    reject = [False] * len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (len(pvals) - rank):
            reject[i] = True
        else:
            break
    return reject


# ============================================================ data
DEMO_ROWS = [
    ("Explain how photosynthesis works.",
     "Photosynthesis is the process plants use to convert sunlight, water and carbon dioxide into glucose and oxygen. It takes place in the chloroplasts, where chlorophyll captures light energy."),
    ("Describe the water cycle.",
     "The water cycle describes how water evaporates from oceans, condenses into clouds, falls as rain and returns to the sea through rivers. Sunlight drives the evaporation of water."),
    ("Explain how a computer stores data.",
     "A computer stores data as binary digits in memory and on disk. Programs read the data, process it in the processor and write the results back to storage."),
    ("What is the role of the heart?",
     "The heart pumps blood around the body. Blood carries oxygen to the muscles and brain and returns carbon dioxide to the lungs."),
    ("Explain how vaccines work.",
     "Vaccines train the immune system to recognise a pathogen. The body produces antibodies and memory cells, so a later infection is fought off quickly."),
    ("Describe how a bill becomes a law.",
     "A bill is proposed, debated in committee and voted on in each chamber. If both chambers agree, the leader signs the bill and it becomes a law."),
    ("Explain how reading works in the brain.",
     "Reading recruits the visual system, language areas and memory. The eyes recognise letters, the brain links them to sounds and meaning, and understanding follows."),
    ("What causes the seasons?",
     "The seasons are caused by the tilt of the Earth as it orbits the Sun. When a hemisphere tilts toward the Sun it receives more light and the weather is warmer."),
    ("Describe how a car engine works.",
     "A car engine burns fuel and air inside cylinders. The explosions push pistons, which turn a crankshaft and drive the wheels."),
    ("Explain how the internet works.",
     "The internet is a network of networks. Data is split into packets, routed across many computers and reassembled at the destination so a page can be displayed."),
    ("Describe the process of digestion.",
     "Digestion breaks food into nutrients. The stomach mixes food with acid, the intestines absorb the nutrients and the body uses them for energy."),
    ("Explain how a battery works.",
     "A battery converts chemical energy into electrical energy. Electrons flow from one terminal to the other through a circuit and power the device."),
]


def row_to_pair(d):
    if not isinstance(d, dict):
        return None
    ins = (d.get("instruction") or d.get("prompt") or d.get("question") or "").strip()
    out = (d.get("output") or d.get("response") or d.get("answer") or "").strip()
    inp = (d.get("input") or d.get("context") or "").strip()
    if ins and out:
        return (f"{ins}\n\n{inp}" if inp else ins), out
    msgs = d.get("conversations") or d.get("messages") or d.get("conversation") or []
    if isinstance(msgs, list):
        u = None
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
                return u, val
    return None


def iter_local_pairs(paths):
    for p in paths:
        if os.path.isdir(p):
            yield from iter_local_pairs(sorted(
                os.path.join(p, n) for n in os.listdir(p)
                if n.endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz", ".txt"))))
            continue
        if p.endswith(".txt"):  # a plain text file is one page; its name is its "instruction"
            with open(p, encoding="utf-8", errors="ignore") as f:
                body = f.read().strip()
            if body:
                title = re.sub(r"[_\-]+", " ", os.path.splitext(os.path.basename(p))[0])
                yield title, body
            continue
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8-sig", errors="ignore") as f:
            raw = f.read()
        if raw.lstrip().startswith("["):
            objs = json.loads(raw)
        else:
            objs = (json.loads(line) for line in raw.splitlines() if line.strip())
        for d in objs:
            pr = row_to_pair(d)
            if pr:
                yield pr


def load_hf_pairs(name, split, max_examples):
    from datasets import load_dataset
    from itertools import islice
    ds = load_dataset(name, split=split, streaming=True)
    if max_examples:
        ds = islice(ds, max_examples)
    return [pr for pr in (row_to_pair(r) for r in ds) if pr]


# ============================================================ the strip
@dataclass(frozen=True)
class Strip:
    doc: int            # which page it was cut from
    start: int          # byte offsets on that page
    end: int
    data: bytes
    left_margin: bool   # carries the top of the page
    right_margin: bool  # carries the bottom of the page
    phase: int          # cut phase of the shredded copy it belongs to


# ============================================================ BPE (shredder-aware)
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


def _is_cont(byte: int) -> bool:
    return (byte & 0xC0) == 0x80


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

    # ---------------- training (UTF-8-safe merges, token->bytes table instead of recursion)
    @staticmethod
    def train(text, n_merges):
        if len(text) > 8_000_000:
            step = len(text) // 8
            text = "".join(text[i * step:i * step + 1_000_000] for i in range(8))
        counts = Counter(PRETOK.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]
        freq = list(counts.values())
        tokb = [bytes([i]) for i in range(256)]
        pair_counts = defaultdict(int)
        pair_locations = defaultdict(set)
        for wi, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freq[wi]
                pair_locations[pair].add(wi)
        merges = []
        for m in range(n_merges):
            if not pair_counts:
                break
            best, best_count = None, 0
            for pair, count in pair_counts.items():
                if count <= best_count:
                    continue
                if not utf8_merge_is_safe(tokb[pair[0]], tokb[pair[1]]):
                    continue
                best, best_count = pair, count
            if best is None or best_count < 2:
                break
            new_token = 256 + m
            merges.append(best)
            tokb.append(tokb[best[0]] + tokb[best[1]])
            touched = set()
            for wi in list(pair_locations.pop(best, ())):
                word, f = words[wi], freq[wi]
                old = list(zip(word, word[1:]))
                for pair in old:
                    pair_counts[pair] -= f
                touched.update(old)
                word = merge_word(word, best[0], best[1], new_token)
                words[wi] = word
                for pair in zip(word, word[1:]):
                    pair_counts[pair] += f
                    pair_locations[pair].add(wi)
                    touched.add(pair)
            for pair in touched:
                if pair_counts.get(pair, 0) <= 0:
                    pair_counts.pop(pair, None)
        return BPE(merges)

    # ---------------- encode / decode
    def _encode_chunk(self, chunk, limit=None):
        """BPE of one pre-token. `limit` = degree: only merges with rank < limit are applied
        (None = all merges). Degree d is exactly the first d steps of the merge sequence."""
        key = chunk if limit is None else (chunk, limit)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        tokens = list(chunk.encode("utf-8"))
        while len(tokens) > 1:
            best_rank, best_pair = (1 << 30 if limit is None else limit), None
            for pair in zip(tokens, tokens[1:]):
                r = self.rank.get(pair, 1 << 30)
                if r < best_rank:
                    best_rank, best_pair = r, pair
            if best_pair is None:
                break
            tokens = merge_word(tokens, best_pair[0], best_pair[1], 256 + best_rank)
        result = tuple(tokens)
        if len(self.cache) > 400_000:
            self.cache.clear()
        self.cache[key] = result
        return result

    def encode(self, text):
        ids = []
        for chunk in PRETOK.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids, errors="strict"):
        data = b"".join(self.tok_bytes[t] for t in ids)
        try:
            return data.decode("utf-8", errors=errors)
        except UnicodeDecodeError as exc:
            raise ValueError("BPE decode produced invalid UTF-8 (a merge crossed a character boundary)") from exc

    # ================= shredder mechanics =================
    @staticmethod
    def cut_points(data: bytes, width: int, phase: int = 0,
                   min_width=None, max_width=None, seed=0):
        lo = width if min_width is None else min_width
        hi = width if max_width is None else max_width
        if not 1 <= lo <= hi:
            raise ValueError("Require 1 <= min_width <= max_width")
        rng = random.Random(f"{seed}:{phase}")
        pts, pos = [0], 0
        while pos < len(data):
            pos = min(len(data), pos + rng.randint(lo, hi))
            while pos < len(data) and _is_cont(data[pos]):
                pos += 1
            pts.append(pos)
        return pts

    def shred(self, text, width, phase=0, doc=0,
              min_width=None, max_width=None, seed=0):
        data = text.encode("utf-8")
        pts = self.cut_points(data, width, phase, min_width, max_width,
                              f"{seed}:{doc}")
        return [Strip(doc, a, b, data[a:b], a == 0, b == len(data), phase)
                for a, b in zip(pts, pts[1:]) if b > a]

    def encode_strip(self, data: bytes):
        """A strip is tokenised on its own, so tokens at its two edges stay broken."""
        return self.encode(data.decode("utf-8"))

    def edges(self, data: bytes, k=2):
        ids = self.encode_strip(data)
        return ids[:k], ids[-k:]

    @staticmethod
    def overlap(a: bytes, b: bytes, min_ov: int) -> int:
        """Longest exact suffix(a) == prefix(b) match (>= min_ov bytes), else 0."""
        for o in range(min(len(a), len(b)), min_ov - 1, -1):
            if a[-o:] == b[:o]:
                return o
        return 0

    @staticmethod
    def _tail(a: bytes, k: int) -> bytes:
        t = a[-k:]
        while t and _is_cont(t[0]):
            t = t[1:]
        for _ in range(3):  # a window cut mid-character: drop the broken end
            if is_valid_utf8(t):
                break
            t = t[:-1]
        return t

    @staticmethod
    def _head(b: bytes, k: int) -> bytes:
        while b and _is_cont(b[0]):  # a window starting mid-character: drop the broken start
            b = b[1:]
        e = min(k, len(b))
        while 0 < e < len(b) and _is_cont(b[e]):
            e -= 1
        h = b[:e]
        # a raw window (e.g. data[i:i+k]) can end in the middle of a character: drop the broken tail
        for _ in range(3):
            if is_valid_utf8(h):
                break
            h = h[:-1]
        return h

    # ---------------- seam healing
    def heal(self, a: bytes, b: bytes, k: int = 24):
        """Re-tokenise tail(a)+head(b) as ONE string. Returns (ids, first) where `first`
        is the index of the first token that crosses or follows the seam."""
        ta, hb = self._tail(a, k), self._head(b, k)
        ids = self.encode((ta + hb).decode("utf-8"))
        s, p, first = len(ta), 0, len(ids)
        for i, t in enumerate(ids):
            p += len(self.tok_bytes[t])
            if p > s:
                first = i
                break
        return ids, first

    def heal_changed(self, a: bytes, b: bytes, k: int = 24) -> bool:
        """Did gluing the strips change the tokenisation compared with concatenating their token lists?"""
        ta, hb = self._tail(a, k), self._head(b, k)
        naive = self.encode(ta.decode("utf-8")) + self.encode(hb.decode("utf-8"))
        return naive != self.encode((ta + hb).decode("utf-8"))

    def merge_seam(self, a: bytes, b: bytes, k: int = 24):
        """Run the BPE merges across ONE seam (any kind: overlap or abut).
        Returns (ids, first, changed): healed tokens of tail(a)+head(b), index of the first token
        touching the seam, and whether healing differs from the cut tokens."""
        ids, first = self.heal(a, b, k)
        ta, hb = self._tail(a, k), self._head(b, k)
        naive = self.encode(ta.decode("utf-8")) + self.encode(hb.decode("utf-8"))
        return ids, first, naive != ids

    def heal_all(self, pieces, k: int = 24):
        """Glue ordered strips (overlaps already removed) and heal EVERY seam with the BPE.
        Returns (ids, n_seams_healed, tokens_saved_vs_cut_tokens)."""
        pieces = [p for p in pieces if p]
        if not pieces:
            return [], 0, 0
        cut = sum(len(self.encode_strip(p)) for p in pieces)
        ids = self.encode(b"".join(pieces).decode("utf-8"))
        n_healed, glued = 0, pieces[0]
        for p in pieces[1:]:
            if self.merge_seam(glued, p, k)[2]:
                n_healed += 1
            glued = (glued + p)[-4 * k:]
        return ids, n_healed, cut - len(ids)

    # ---------------- next-token division structure (multiple degrees, padded)
    def degree_ids(self, text, degree=None):
        """Tokenise with only the first `degree` merges (degree 0 = raw bytes, None = full BPE)."""
        limit = None if degree is None else max(0, min(degree, len(self.merges)))
        ids = []
        for chunk in PRETOK.findall(text):
            ids.extend(self._encode_chunk(chunk, limit))
        return ids

    def boundaries(self, data: bytes, degree=None):
        """Per-byte division at one degree: 1 = a token ends after this byte, 0 = the token continues."""
        out = []
        for t in self.degree_ids(data.decode("utf-8"), degree):
            n = len(self.tok_bytes[t])
            out.extend([0] * (n - 1) + [1])
        return out

    def division(self, a: bytes, b: bytes, k: int = 32, degrees=DEFAULT_DEGREES, pad: int = DIV_PAD):
        """Structure of how the glued text tail(a)+head(b) divides into tokens, at several degrees
        (merge depths) plus the full BPE.  Returns len(degrees)+1 rows, each exactly 2k long:

            [ pad..pad | tail(a) boundaries ][ head(b) boundaries | pad..pad ]
                          ^ column k-1 is the seam: 1 = a token ends exactly at the seam (clean cut),
                            0 = a token straddles it (the seam cuts through a token at this degree)

        Low degrees show the seam at character level, high degrees at word level; the pattern across
        degrees tells whether the seam falls inside a word.  Missing bytes (short strips, the left
        edge of tail, the truncated right edge of head) are padded with `pad`."""
        ta, hb = self._tail(a, k), self._head(b, k)
        glued, rows = ta + hb, []
        for d in list(degrees) + [None]:
            bd = self.boundaries(glued, d) if glued else []
            left, right = bd[:len(ta)], bd[len(ta):]
            if right:
                right[-1] = pad  # end of the window is a truncation, not a real token end
            rows.append([pad] * (k - len(left)) + left + right + [pad] * (k - len(right)))
        return rows

    # ---------------- persistence
    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.merges, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


# ============================================================ seam model (n-gram, used by the greedy jigsaw test)
class SeamModel:
    """Trigram/bigram/unigram counts held as sorted numpy key arrays; stupid-backoff
    log-probabilities of the first tokens at the (healed) seam."""

    def __init__(self, bpe: BPE, texts, k=24, n_score=3):
        self.bpe, self.V, self.k, self.n_score = bpe, bpe.size, k, n_score
        V = self.V
        xs, k2, k3 = [], [], []
        for t in texts:
            x = np.asarray(bpe.encode(t), dtype=np.int64)
            if not len(x):
                continue
            xs.append(x)
            if len(x) > 1:
                k2.append(x[:-1] * V + x[1:])
            if len(x) > 2:
                k3.append((x[:-2] * V + x[1:-1]) * V + x[2:])
        allx = np.concatenate(xs) if xs else np.zeros(0, dtype=np.int64)
        self.uni = np.bincount(allx, minlength=V).astype(np.float64)
        self.total = float(self.uni.sum())
        self.k2, self.n2 = self._tab(k2)
        self.k3, self.n3 = self._tab(k3)
        self.cache = {}

    @staticmethod
    def _tab(parts):
        if not parts:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate(parts), return_counts=True)

    @staticmethod
    def _c(keys, counts, key):
        i = int(np.searchsorted(keys, key))
        return int(counts[i]) if i < len(keys) and keys[i] == key else 0

    def logp(self, w1, w2, w3):
        V = self.V
        if w1 >= 0 and w2 >= 0:
            c3 = self._c(self.k3, self.n3, (w1 * V + w2) * V + w3)
            if c3:
                c2 = self._c(self.k2, self.n2, w1 * V + w2)
                return math.log(c3 / max(c2, c3))
        if w2 >= 0:
            c = self._c(self.k2, self.n2, w2 * V + w3)
            if c:
                return LOG_BO + math.log(c / max(self.uni[w2], 1.0))
        return 2 * LOG_BO + math.log((self.uni[w3] + 1.0) / (self.total + V))

    def score(self, a: bytes, b: bytes) -> float:
        """Seam log-plausibility of putting strip b right after bytes a (higher is better)."""
        key = (a[-self.k:], b[:self.k])
        r = self.cache.get(key)
        if r is None:
            ids, first = self.bpe.heal(a, b, self.k)
            vals = []
            for i in range(first, min(first + self.n_score, len(ids))):
                w2 = ids[i - 1] if i >= 1 else -1
                w1 = ids[i - 2] if i >= 2 else -1
                vals.append(self.logp(w1, w2, ids[i]))
            r = (sum(vals) / len(vals)) * self.n_score if vals else -20.0
            if len(self.cache) > 1_000_000:
                self.cache.clear()
            self.cache[key] = r
        return r


# ============================================================ retrieval: which pages go in the pile
class Retriever:
    def __init__(self, bpe: BPE, pairs):
        self.bpe, self.N, V = bpe, len(pairs), bpe.size
        self.content = np.zeros(V, bool)
        for t in range(V):
            s = bpe.tok_bytes[t].decode("utf-8", "ignore").strip()
            self.content[t] = len(s) >= 3 and s.isalpha()
        toks, exs, lens = [], [], np.zeros(self.N)
        for i, (ins, _) in enumerate(pairs):
            u = np.unique(bpe.encode(" " + ins)).astype(np.int64)
            lens[i] = len(u)
            toks.append(u)
            exs.append(np.full(len(u), i, dtype=np.int64))
        self.lens = lens
        self.doc_toks = [set(u.tolist()) for u in toks]
        self.ins = [ins for ins, _ in pairs]
        self.responses = [out for _, out in pairs]
        if toks:
            T, E = np.concatenate(toks), np.concatenate(exs)
            order = np.argsort(T, kind="stable")
            self.ex, self.starts = E[order], np.searchsorted(T[order], np.arange(V + 1))
        else:
            self.ex, self.starts = np.zeros(0, dtype=np.int64), np.zeros(V + 1, dtype=np.int64)
        df = np.diff(self.starts).astype(np.float64)
        self.idf = np.log((self.N + 1.0) / (df + 1.0))

    def top(self, prompt, k=5):
        q = {t for t in self.bpe.encode(" " + prompt) if self.content[t] and self.idf[t] > 0.5}
        if not q:
            return []
        sc = np.zeros(self.N)
        for t in q:
            sc[self.ex[self.starts[t]:self.starts[t + 1]]] += self.idf[t] ** 1.2
        sc /= np.sqrt(self.lens + 4.0)
        k = min(k, self.N)
        idx = np.argpartition(-sc, k - 1)[:k]
        idx = idx[np.argsort(-sc[idx])]
        return [(int(i), float(sc[i])) for i in idx if sc[i] > 0]


    def _score(self, terms):
        sc = np.zeros(self.N)
        for t in terms:
            sc[self.ex[self.starts[t]:self.starts[t + 1]]] += self.idf[t] ** 1.2
        return sc / np.sqrt(self.lens + 4.0)

    def _word(self, t):
        return self.bpe.tok_bytes[t].decode("utf-8", "ignore").strip()

    def reason(self, prompt, k=25, max_steps=100, min_steps=10, seam=None):
        """Expand a grounded retrieval frontier; neural scores rank local byte continuity.
        Novelty is lexical, not a proof of semantic correctness.
        """
        def terms(text):
            return {t for t in self.bpe.encode(" " + text)
                    if self.content[t] and self.idf[t] > 0.5}

        root = terms(prompt)
        if not root:
            return [], ["step 0: no indexed informative prompt terms"]
        budget = min(max_steps, k, self.N)
        frontier, seen = set(root), set(root)
        chosen, trace = [], ["step 0: " + ", ".join(self._word(t) for t in sorted(root))]
        base = self._score(root)
        previous = None
        stale = 0
        with tqdm(total=budget, desc="Recursive reasoning", unit="step") as progress:
            for step in range(1, budget + 1):
                expansion = self._score(frontier) if frontier else np.zeros(self.N)
                scores = base + 0.6 * expansion
                scores[chosen] = 0.0
                eligible = np.flatnonzero(scores > 0)
                if not len(eligible):
                    trace.append("stop: no further grounded pages")
                    break
                candidates = sorted(eligible, key=lambda d: (-scores[d], int(d)))[:16]
                if seam is not None and previous is not None:
                    heads = [self.responses[d].encode("utf-8")[:128] for d in candidates]
                    logits = seam.score_many(previous, heads)
                    scale = max(float(scores[candidates[0]]), 1e-9)
                    d = int(max(zip(candidates, logits), key=lambda x:
                        scores[x[0]] / scale + 0.15 * math.tanh(x[1]))[0])
                else:
                    d = int(candidates[0])
                new = terms(self.responses[d]) - seen
                # Keep only the strongest new indexed terms to limit topic drift.
                frontier = set(sorted(new, key=lambda t: (-self.idf[t], t))[:16])
                seen.update(new)
                chosen.append(d)
                previous = self.responses[d].encode("utf-8")[-128:]
                stale = stale + 1 if not frontier else 0
                trace.append(f"step {step}: page {d} | relevance={scores[d]:.3f} | "
                             f"new terms={len(new)} | frontier: " +
                             (", ".join(self._word(t) for t in sorted(frontier)) or "none"))
                progress.update(1)
                progress.set_postfix(pages=len(chosen), novelty=len(new))
                if step >= min_steps and stale >= 3:
                    trace.append("stop: lexical novelty converged for three steps")
                    break
        if len(chosen) < min_steps:
            trace.append(f"minimum not reached: {len(chosen)}/{min_steps}; grounded pages or budget exhausted")
        return [(d, float(base[d] + 1e-6)) for d in chosen], trace


# ============================================================ reassembly
def solve_jigsaw(seam, pile):
    """Greedy-edge jigsaw: sort every (A -> B) seam by score, accept it if A has no successor yet,
    B has no predecessor yet and it would not close a loop. Page-top/bottom margins are honoured."""
    n = len(pile)
    cand = []
    for i, a in enumerate(pile):
        if a.right_margin:
            continue
        for j, b in enumerate(pile):
            if i != j and not b.left_margin:
                cand.append((seam.score(a.data, b.data), i, j))
    cand.sort(key=lambda c: -c[0])
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    nxt, prv = {}, {}
    for _, i, j in cand:
        if i in nxt or j in prv or find(i) == find(j):
            continue
        nxt[i], prv[j] = j, i
        parent[find(i)] = find(j)
    chains = []
    for s in (i for i in range(n) if i not in prv):
        ch, cur = [s], s
        while cur in nxt:
            cur = nxt[cur]
            ch.append(cur)
        chains.append(ch)
    chains.sort(key=lambda ch: (not pile[ch[0]].left_margin, -len(ch)))
    return [i for ch in chains for i in ch]


class NeuralSeamNet(nn.Module):
    """Input row = [2k byte ids (pad 256)] + [n_deg * 2k division values (pad DIV_PAD)]."""

    def __init__(self, k=32, n_deg=5):
        super().__init__()
        self.k, self.n_deg = k, n_deg
        self.embedding = nn.Embedding(257, 16, padding_idx=256)
        self.div_embedding = nn.Embedding(3, 4, padding_idx=DIV_PAD)
        width = 2 * k * 16 + n_deg * 2 * k * 4
        self.net = nn.Sequential(nn.Linear(width, 128), nn.GELU(),
                                 nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        nb = 2 * self.k
        byt = self.embedding(x[:, :nb]).flatten(1)
        div = self.div_embedding(x[:, nb:]).flatten(1)
        return self.net(torch.cat([byt, div], dim=1)).squeeze(-1)


class NeuralSeam:
    def __init__(self, bpe, texts, args):
        self.bpe, self.k = bpe, 32
        self.device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device)
        if self.device.type == "cuda":
            log(f"CUDA GPU: {torch.cuda.get_device_name(self.device)} | PyTorch CUDA: {torch.version.cuda}")
            torch.set_float32_matmul_precision("high")
        else:
            log("Using CPU for neural training and inference")
        torch.manual_seed(args.seed or 0)
        full = len(bpe.merges)
        self.degrees = tuple(sorted({d for d in (args.degrees or []) if 0 <= d < full}))
        self.model = NeuralSeamNet(self.k, len(self.degrees) + 1).to(self.device)
        self.deg_labels = [str(d) for d in self.degrees] + [f"full({full})"]
        self.deg_mask = [True] * len(self.deg_labels)  # False = row zeroed out (all pad -> zero embedding)
        log(f'Division degrees (merges applied): {list(self.degrees)} + full ({full})')
        self.cache = {}
        rng = random.Random(args.seed or 0)
        edges = []  # (tail, head, page id)
        for d, text in enumerate(tqdm(texts, desc="Preparing byte seams", unit="page")):
            data = text.encode('utf-8')
            for phase in range(2):
                pts = bpe.cut_points(data, args.width, phase, args.min_width, args.max_width, d)
                for i in pts[1:-1]:
                    edges.append((data[max(0, i - self.k):i], data[i:i + self.k], d))
        if not edges:
            raise ValueError('No training seams; use longer documents or smaller strips')
        rng.shuffle(edges)
        edges = edges[:args.neural_samples]
        positives = {(a, b) for a, b, _ in edges}

        # ---- validation split BY PAGE (seams of one page never straddle train/val)
        self.val = None
        dof_on = getattr(args, "dof_correct", False)
        pages = sorted({d for _, _, d in edges})
        n_val = int(round(len(pages) * getattr(args, "val_frac", 0.1)))
        if dof_on and n_val < 3:
            log(f"DOF correction disabled: only {n_val} validation pages (need >= 3 for a t test)")
            dof_on = False
        if dof_on:
            val_pages = set(random.Random(f"val:{args.seed or 0}").sample(pages, n_val))
            val_edges = [e for e in edges if e[2] in val_pages]
            edges = [e for e in edges if e[2] not in val_pages]
            vrows, vy, vcl = [], [], []
            for a, b, d in val_edges:          # one positive + one fixed negative from ANOTHER page
                vrows.append(self.features(a, b)); vy.append(1.0); vcl.append(d)
                for _ in range(8):
                    na, nb, nd = rng.choice(val_edges)
                    if nd != d:
                        vrows.append(self.features(a, nb)); vy.append(0.0); vcl.append(d)
                        break
            self.val = (torch.tensor(vrows, dtype=torch.long, device=self.device),
                        torch.tensor(vy, device=self.device), np.asarray(vcl))
            log(f"Split by page: train {len(pages) - n_val} / test {n_val} ({1 - n_val / len(pages):.0%} / "
                f"{n_val / len(pages):.0%}); test is forward-only (no_grad, eval mode), never backpropagated. "
                f"DOF correction on: {len(val_edges):,} test seams from {n_val} held-out pages "
                f"-> inference uses df = pages - 1, not seams - 1")
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        loss_fn = nn.BCEWithLogitsLoss()
        amp = args.amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        log(f'Neural training: {len(edges):,} positive seams on {self.device}')
        for epoch in range(args.epochs):
            self.model.train()
            rng.shuffle(edges)
            total = correct = count = 0
            progress = tqdm(range(0, len(edges), args.batch_size), desc=f"Epoch {epoch+1}/{args.epochs}", unit="batch")
            for start in progress:
                rows, labels = [], []
                for a, b, _ in edges[start:start + args.batch_size]:
                    rows.append(self.features(a, b)); labels.append(1.)
                    for _ in range(8):
                        neg = rng.choice(edges)[1]
                        if (a, neg) not in positives:
                            rows.append(self.features(a, neg)); labels.append(0.)
                            break
                x = torch.tensor(rows, dtype=torch.long, device=self.device)
                y = torch.tensor(labels, device=self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=amp):
                    logits = self.model(x)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item() * len(rows)
                correct += ((logits.detach() > 0) == (y > 0.5)).sum().item()
                count += len(rows)
                progress.set_postfix(loss=f"{total/count:.4f}", accuracy=f"{correct/count:.1%}", device=str(self.device))
            log(f'Epoch {epoch+1}/{args.epochs} loss={total/count:.4f} train_accuracy={correct/count:.1%}')
            if self.val is not None:
                may_prune = epoch + 1 >= args.dof_warmup and epoch + 1 < args.epochs
                self.dof_correct(args.dof_alpha, args.dof_margin, prune=may_prune)
        self.model.eval()
        if args.neural_file:
            torch.save({"state_dict": self.model.state_dict(), "degrees": list(self.degrees),
                        "deg_mask": list(self.deg_mask)}, args.neural_file)

    # ---------------- DOF correction: infer, while training, which division degrees earn their keep
    def _masked(self, x, mask):
        """Copy of feature rows `x` with every disabled degree row set to pad (zero embedding)."""
        x = x.clone()
        nb, w = 2 * self.k, 2 * self.k
        for r, on in enumerate(mask):
            if not on:
                x[:, nb + r * w: nb + (r + 1) * w] = DIV_PAD
        return x

    @torch.no_grad()
    def _losses(self, x, y):
        self.model.eval()
        out_l, out_c = [], []
        for i in range(0, len(x), 2048):
            logits = self.model(x[i:i + 2048]).float()
            assert not logits.requires_grad, "test split must never enter the autograd graph"
            out_l.append(nn.functional.binary_cross_entropy_with_logits(logits, y[i:i + 2048], reduction="none"))
            out_c.append(((logits > 0) == (y[i:i + 2048] > 0.5)).float())
        self.model.train()
        return torch.cat(out_l).cpu().numpy(), torch.cat(out_c).cpu().numpy()

    def dof_correct(self, alpha=0.05, margin=1e-3, prune=True):
        """Ablation inference on held-out pages.  For each active degree row r:
            D_i = loss(row r removed) - loss(full)   (per validation sample, nats)
        D is averaged per page and tested with a cluster-robust t test on df = pages - 1.
        H0: the row helps by at least `margin` (mean D >= margin).  The row is pruned only when H0
        is REJECTED after Holm correction over all active rows: i.e. there is positive evidence that
        it is useless or harmful.  A row is never dropped just because its benefit is not yet significant."""
        x, y, cl = self.val
        mask = list(self.deg_mask)
        base_x = self._masked(x, mask)
        base_l, base_c = self._losses(base_x, y)
        acc, se, df, G = cluster_mean(base_c, cl)
        lo_hi = t_ppf(0.975, df) * se if df > 0 else float("inf")
        bl, bse, _, _ = cluster_mean(base_l, cl)
        log(f"  val loss={bl:.4f}±{bse:.4f}  val acc={acc:.1%} (95% CI ±{lo_hi:.1%}, t df={df} over {G} pages, "
            f"vs {len(base_c) - 1:,} if seams were treated as independent)")
        active = [r for r, on in enumerate(mask) if on]
        if not active:
            return
        stats = []
        for r in active:
            m = list(mask); m[r] = False
            abl_l, _ = self._losses(self._masked(x, m), y)
            mean, se_r, df_r, _ = cluster_mean(abl_l - base_l, cl)
            t = (mean - margin) / se_r if se_r > 0 else (math.inf if mean > margin else -math.inf)
            p = 1.0 - t_sf(t, df_r) if df_r > 0 else 1.0      # one-sided: evidence that mean D < margin
            stats.append((r, mean, se_r, t, df_r, p))
        reject = holm([s[-1] for s in stats], alpha)
        print(f"    {'degree':>12} {'Δloss if removed':>18} {'t':>8} {'df':>5} {'p(useless)':>11}  decision")
        for (r, mean, se_r, t, df_r, p), rej in zip(stats, reject):
            if rej and prune:
                decision = "PRUNED"
                self.deg_mask[r] = False
            elif rej:
                decision = "useless (prune deferred)"
            else:
                decision = "keep"
            print(f"    {self.deg_labels[r]:>12} {mean:+10.4f}±{se_r:.4f} {t:+8.2f} {df_r:>5} {p:>11.4f}  {decision}")
        if self.deg_mask != mask:
            self.cache.clear()
            log(f"  active degrees now: {[l for l, on in zip(self.deg_labels, self.deg_mask) if on] or 'none (bytes only)'}")

    def features(self, a, b):
        """Byte window (padded) + multi-degree token-division rows (padded), as one flat int row.
        Degree rows pruned by the DOF correction are emitted as pure padding."""
        k = self.k
        ta, hb = self.bpe._tail(a, k), self.bpe._head(b, k)
        byt = [256] * (k - len(ta)) + list(ta) + list(hb) + [256] * (k - len(hb))
        rows = self.bpe.division(ta, hb, k, self.degrees)
        div = [v for row, on in zip(rows, self.deg_mask) for v in (row if on else [DIV_PAD] * len(row))]
        return byt + div

    @torch.inference_mode()
    def score_many(self, a, bs):
        if not bs:
            return []
        result = []
        for i in range(0, len(bs), 512):
            x = torch.tensor([self.features(a, b) for b in bs[i:i + 512]], dtype=torch.long, device=self.device)
            result.extend(self.model(x).cpu().tolist())
        return result

    def score(self, a, b):
        return self.score_many(a, [b])[0]


class Reassembler:
    def __init__(self, bpe, pairs, seam, retr, width=32, copies=2, min_overlap=8, min_width=8, max_width=48, seed=0):
        self.bpe, self.pairs, self.seam, self.retr = bpe, pairs, seam, retr
        self.width, self.copies, self.min_overlap = width, max(1, copies), min_overlap
        self.min_width, self.max_width, self.seed = min_width, max_width, seed

    def pile_for(self, doc_ids):
        """The heap of strips on the floor: every shredded copy of the chosen pages."""
        pile = []
        for d in doc_ids:
            for ph in range(self.copies):
                pile.extend(self.bpe.shred(self.pairs[d][1], self.width, ph, d,
                                           self.min_width, self.max_width, self.seed))
        return pile

    def generate(self, prompt, max_bytes=800, temperature=1.0, seed=None, docs=5,
                 ov_gain=0.5, topic_gain=1.5, k_best=8, min_bytes=160, reason=True, reason_steps=100, min_reason_steps=10, ordered=True, context_bytes=0):
        rng = random.Random(seed)
        if reason:
            near, trace = self.retr.reason(prompt, docs, reason_steps, min_reason_steps, self.seam)
        else:
            near, trace = self.retr.top(prompt, docs), []
        if not near:
            near = [(i, 1.0) for i in rng.sample(range(len(self.pairs)), min(docs, len(self.pairs)))]
            trace.append("fallback: no grounded pages found, sampling pages at random")
        if ordered:
            sections, all_seams, context_meta = [], [], []
            for step, (doc, score) in enumerate(tqdm(near, desc="Generating ordered contexts", unit="context"), 1):
                instruction, source = self.pairs[doc]
                # Keep only the first response line (including CRLF support).
                source = re.split(r"\r\n|\n|\r", source, maxsplit=1)[0]
                limit = context_bytes or len(source.encode("utf-8"))
                expected = self.bpe._head(source.encode("utf-8"), limit)
                # Run the neural shredder independently for each retrieved page.
                text, info = self._assemble(instruction, [(doc, score)], limit,
                    temperature, rng, ov_gain, topic_gain, k_best, min_bytes, [])
                # A seam classifier cannot guarantee factual or grammatical fidelity.
                # If it loses or rearranges bytes, rebuild the original ordered strips.
                text = re.split(r"\r\n|\n|\r", text, maxsplit=1)[0].strip()
                fallback = text != expected.decode("utf-8").strip()
                if fallback:
                    strips = self.bpe.shred(expected.decode("utf-8"), self.width, 0, doc,
                                            self.min_width, self.max_width, self.seed)
                    pieces = [strip.data for strip in strips]
                    ids, healed, saved = self.bpe.heal_all(pieces)
                    text = self.bpe.decode(ids).strip()
                    info = dict(seams=[dict(kind="abut", score=0.0, overlap=0,
                        healed=self.bpe.merge_seam(pieces[i-1], pieces[i])[2], doc=doc)
                        for i in range(1, len(pieces))], healed_total=healed,
                        tokens_saved=saved, finished=True, roundtrip=True)
                sections.append(f"[{step}] {text}")
                all_seams.extend(info["seams"])
                context_meta.append(dict(step=step, doc=doc, fallback=fallback,
                    truncated=len(expected) < len(source.encode("utf-8")), **info))
            result = "\n".join(sections)
            ids = self.bpe.encode(result)
            return result, dict(seams=all_seams, docs=[d for d, _ in near],
                finished=all(not c["truncated"] for c in context_meta),
                roundtrip=self.bpe.decode(ids)==result, tokens=len(ids),
                healed_total=sum(c["healed_total"] for c in context_meta),
                tokens_saved=sum(c["tokens_saved"] for c in context_meta),
                reasoning=trace, contexts=context_meta)
        return self._assemble(prompt, near, max_bytes, temperature, rng,
                              ov_gain, topic_gain, k_best, min_bytes, trace)

    def _assemble(self, prompt, near, max_bytes, temperature, rng,
                  ov_gain, topic_gain, k_best, min_bytes, trace):
        pile = self.pile_for([d for d, _ in near])
        lows = [s.data.lower() for s in pile]
        qwords = {w for w in re.findall(r"[a-z]{4,}", prompt.lower())}
        topic = [topic_gain * sum(w.encode() in lo for w in qwords) for lo in lows]

        heads = [(j, s) for j, s in enumerate(pile) if s.left_margin]
        if not heads:
            return "", dict(seams=[], docs=[], finished=False, tokens=0,
                            healed_total=0, tokens_saved=0, roundtrip=True, reasoning=trace)
        dscore = dict(near)
        top = max(dscore.values())
        hw = [(dscore[s.doc] / top) ** 3 + 1e-6 for _, s in heads]
        j0 = rng.choices([j for j, _ in heads], weights=hw, k=1)[0]

        asm = bytearray(self.bpe._head(pile[j0].data, max_bytes))
        pieces = [bytes(asm)]          # ordered strips (overlaps removed) for whole-page BPE healing
        used, seams, docs_used = {j0}, [], [pile[j0].doc]
        finished = pile[j0].right_margin and len(asm) == len(pile[j0].data)
        while len(asm) < max_bytes and not finished:
            tail = self.bpe._tail(bytes(asm), max(self.max_width + 3, self.seam.k + 3))
            main, ends = [], []
            pending = []
            for j, s in enumerate(pile):
                if j in used or s.left_margin:
                    continue
                if s.data in asm:
                    continue
                o = self.bpe.overlap(tail, s.data, self.min_overlap)
                if o and len(s.data) > o:
                    if s.data[o:] in asm:
                        continue
                    sc, kind = ov_gain * o, "overlap"
                else:
                    o, sc, kind = 0, 0.0, "abut"
                if len(asm) + len(s.data) - o > max_bytes:
                    continue
                pending.append((sc, j, o, kind))
            neural_scores = self.seam.score_many(tail, [pile[j].data[o:] for _, j, o, _ in pending])
            for (sc, j, o, kind), neural in zip(pending, neural_scores):
                s = pile[j]
                sc += neural + topic[j]
                (ends if s.right_margin and len(asm) < min_bytes else main).append((sc, j, o, kind))
            cands = main or ends
            if not cands:
                break
            cands.sort(key=lambda c: -c[0])
            cands = cands[:k_best]
            m = cands[0][0]
            w = [math.exp((c[0] - m) / max(temperature, 1e-3)) for c in cands]
            sc, j, o, kind = rng.choices(cands, weights=w, k=1)[0]
            s = pile[j]
            piece = s.data[o:]
            # every seam (overlap or abut) is healed by the BPE merge function
            _, _, healed = self.bpe.merge_seam(tail, piece)
            asm.extend(piece)
            pieces.append(piece)
            used.add(j)
            seams.append(dict(kind=kind, score=sc, overlap=o, healed=healed, doc=s.doc,
                              phase=s.phase, strip_bytes=len(s.data)))
            if s.doc not in docs_used:
                docs_used.append(s.doc)
            finished = s.right_margin

        # full stops are NOT recognised: the reply keeps every strip that was taped on,
        # even if the last one ends mid-sentence (no tear-off at the last sentence boundary)
        text = bytes(asm).decode("utf-8", "replace")

        # whole page re-tokenised as one stream: every seam healed by the BPE
        ids, n_healed, saved = self.bpe.heal_all(pieces)
        meta = dict(seams=seams, docs=docs_used, finished=finished,
                    roundtrip=self.bpe.decode(ids) == text,
                    tokens=len(ids), healed_total=n_healed, tokens_saved=saved, reasoning=trace)
        return text.strip(), meta


def describe(meta):
    s = meta["seams"]
    ov = sum(x["kind"] == "overlap" for x in s)
    hl = sum(x["healed"] for x in s)
    mean = sum(x["score"] for x in s) / len(s) if s else 0.0
    steps = "".join(f"  {line}\n" for line in meta.get("reasoning", []))
    contexts = meta.get("contexts")
    coverage = (f"[ordered contexts: {len(contexts)} | source-order repairs: "
                f"{sum(c['fallback'] for c in contexts)} | truncated: "
                f"{sum(c['truncated'] for c in contexts)}]\n") if contexts is not None else ""
    return coverage + ((f"[reasoning]\n{steps}" if steps else "") + f"[strips {len(s) + 1} | seams: {ov} overlap + {len(s) - ov} abut, "
            f"{hl}/{len(s)} healed by BPE ({meta.get('tokens_saved', 0)} tokens merged away) | "
            f"tokens {meta.get('tokens', 0)} | pages spliced: {len(meta['docs'])} | mean seam {mean:+.1f} | "
            f"{'bottom margin reached' if meta['finished'] else 'torn off'}]")


# ============================================================ jigsaw self-test
def jigsaw_trial(bpe, seam, text, width, rng, min_width=None, max_width=None):
    strips = bpe.shred(text, width, 0, min_width=min_width, max_width=max_width, seed=rng.randrange(2**32))
    n = len(strips)
    if n < 4:
        return None
    perm = list(range(n))
    rng.shuffle(perm)
    pile = [strips[i] for i in perm]
    rebuilt = [perm[k] for k in solve_jigsaw(seam, pile)]
    found = set(zip(rebuilt, rebuilt[1:]))
    adj = sum((i, i + 1) in found for i in range(n - 1)) / (n - 1)
    healed = sum(bpe.merge_seam(strips[i].data, strips[i + 1].data)[2] for i in range(n - 1)) / (n - 1)
    return adj, rebuilt == list(range(n)), healed, n


def run_shred_test(bpe, seam, train, test, widths, seed=0, max_pages=40, min_width=None, max_width=None):
    print(f"\nJigsaw test: shuffle each page's strips, rebuild by greedy edge matching.")
    print(f"'held-out' pages were never seen by the seam model or the BPE; 'seen' pages were.\n")
    print(f"Target strip range: {min_width}-{max_width} bytes")
    print(f"{'set':<9}{'width':>6}{'pages':>7}{'strips/pg':>11}{'adjacency':>11}{'exact':>8}{'chance':>8}{'healed seams':>14}")
    rng = random.Random(seed)
    for label, pages in (("held-out", test), ("seen", rng.sample(train, min(len(test), len(train))))):
        for w in widths:
            res = [jigsaw_trial(bpe, seam, o, w, rng, min_width, max_width) for _, o in pages[:max_pages]]
            res = [r for r in res if r]
            if not res:
                continue
            n = len(res)
            print(f"{label:<9}{w:>6}{n:>7}{np.mean([r[3] for r in res]):>11.1f}"
                  f"{np.mean([r[0] for r in res]):>11.3f}{np.mean([r[1] for r in res]):>8.2f}"
                  f"{np.mean([1 / (r[3] - 1) for r in res]):>8.3f}{np.mean([r[2] for r in res]):>14.3f}")
    print("\nadjacency = share of true neighbouring strips that ended up side by side; chance = 1/(strips-1).")
    print("healed seams = share of true seams where re-tokenising the glued edge differs from the cut tokens.")


def show_shred(bpe, text, width, n=6, min_width=8, max_width=48, seed=0, degrees=DEFAULT_DEGREES):
    print(f"\nShredding the first {n} strips of a page (target {min_width}-{max_width} bytes); cut tokens stay broken:")
    for s in bpe.shred(text, width, min_width=min_width, max_width=max_width, seed=seed)[:n]:
        toks = [bpe.tok_bytes[t].decode("utf-8", "replace") for t in bpe.encode_strip(s.data)]
        tag = "top" if s.left_margin else "   "
        print(f"  {tag} [{s.start:4d}:{s.end:4d}] {len(s.data):3d} B {s.data.decode('utf-8', 'replace')!r:<40} {toks}")
    strips = bpe.shred(text, width, min_width=min_width, max_width=max_width, seed=seed)
    if len(strips) > 1:
        k = 32
        print(f"\nDivision structure across the first seam (1 = token ends, 0 = token continues, . = pad; seam after column {k}):")
        for d, row in zip(list(degrees) + ["full"], bpe.division(strips[0].data, strips[1].data, k, degrees)):
            print(f"  degree {str(d):>5}: " + "".join("01."[v] for v in row[:k]) + " | " +
                  "".join("01."[v] for v in row[k:]))
    print()


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", nargs="*", help="local .json/.jsonl/.gz/.txt files or folders")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--hf", default=None, help="HuggingFace dataset name")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-examples", type=int, default=20000)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--bpe-file", help="load merges from here if it exists, otherwise train and save here")
    ap.add_argument("--width", type=int, default=17, help="strip width in bytes")
    ap.add_argument("--min-width", type=int, default=8)
    ap.add_argument("--max-width", type=int, default=48)
    ap.add_argument("--copies", type=int, default=2, help="shredded copies with different cut phases")
    ap.add_argument("--docs", type=int, default=100, help="pages pulled into the pile per prompt")
    ap.add_argument("--no-reason", action="store_true",
                    help="skip step-by-step context acquisition; use one-shot top-k retrieval")
    ap.add_argument("--reason-steps", type=int, default=7,
                    help="maximum recursive retrieval steps (also bounded by --docs)")
    ap.add_argument("--min-reason-steps", type=int, default=5, help="minimum steps before convergence stopping, when grounded pages exist")
    ap.add_argument("--min-overlap", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0001)
    ap.add_argument("--mixed-generation", action="store_true", help="restore old mixed-page generation")
    ap.add_argument("--context-bytes", type=int, default=0, help="byte cap per ordered context; 0 = full first line")
    ap.add_argument("--bytes", type=int, default=800, help="max reply size in mixed-generation mode")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ask", default="")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--show-shred", action="store_true")
    ap.add_argument("--shred-test", action="store_true")
    ap.add_argument("--holdout", type=float, default=0.25)
    ap.add_argument("--test-widths", type=int, nargs="*", default=[16, 32, 64])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--neural-samples", type=int, default=100000)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--amp", action="store_true", help="enable CUDA mixed precision training")
    ap.add_argument("--neural-file", help="save trained neural weights")
    ap.add_argument("--degrees", type=int, nargs="*", default=list(DEFAULT_DEGREES),
                    help="merge depths for the token-division features (full BPE is always added)")
    ap.add_argument("--dof-correct", default=True, action="store_true",
                    help="during training, test each division degree on held-out pages and prune the useless ones")
    ap.add_argument("--dof-alpha", type=float, default=0.05, help="family-wise error rate (Holm) for pruning")
    ap.add_argument("--dof-margin", type=float, default=1e-3,
                    help="a degree must lower val loss by at least this many nats to count as useful")
    ap.add_argument("--dof-warmup", type=int, default=0, help="first epoch at which pruning is allowed")
    ap.add_argument("--val-frac", type=float, default=0.9,
                    help="fraction of pages held out as the test split (never seen by backward)")
    ap.add_argument("--train-split", type=float, default=0.9,
                    help="fraction of pages used for training, e.g. 0.9; overrides --val-frac (= 1 - train-split)")
    args = ap.parse_args()
    if args.train_split is not None:
        args.val_frac = 1.0 - args.train_split
    if not 0 < args.dof_alpha < 1 or not 0 <= args.val_frac < 1:
        ap.error("--dof-alpha must be in (0,1) and --val-frac in [0,1)")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable: install CUDA-enabled PyTorch and check your NVIDIA driver, or use --device cpu")
    if args.amp and (args.device == "cpu" or not torch.cuda.is_available()):
        log("AMP requested but CUDA unavailable; using FP32")
    if min(args.epochs, args.batch_size, args.neural_samples, args.min_overlap) < 1:
        ap.error("training parameters must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if not 1 <= args.min_width <= args.max_width or args.bytes < 1 or args.context_bytes < 0:
        ap.error("Require 1 <= min-width <= max-width and positive --bytes")

    if args.demo:
        pairs = list(DEMO_ROWS)
    elif args.dataset:
        pairs = list(iter_local_pairs(args.dataset))
    elif args.hf:
        pairs = load_hf_pairs(args.hf, args.split, args.max_examples)
    else:
        raise SystemExit("give a dataset, --demo or --hf")
    if args.max_examples and len(pairs) > args.max_examples:
        random.Random(0).shuffle(pairs)
        pairs = pairs[:args.max_examples]
    if not pairs:
        raise SystemExit("no usable (instruction, response) pairs found")

    train, test = pairs, []
    if args.shred_test:
        idx = list(range(len(pairs)))
        random.Random(args.seed or 0).shuffle(idx)
        h = max(1, int(len(pairs) * args.holdout))
        test = [pairs[i] for i in idx[:h]]
        train = [pairs[i] for i in idx[h:]]

    if args.bpe_file and os.path.exists(args.bpe_file):
        bpe = BPE.load(args.bpe_file)
    else:
        bpe = BPE.train("".join(f"{i}\n{o}\n" for i, o in train), max(0, args.vocab - 256))
        if args.bpe_file:
            bpe.save(args.bpe_file)
    sample = train[0][1]
    log(f"{len(train):,} pages | BPE vocab {bpe.size} | "
        f"roundtrip={bpe.decode(bpe.encode(sample)) == sample}")

    seam = NeuralSeam(bpe, [o for _, o in train], args)
    log("seam model ready")

    if args.show_shred:
        show_shred(bpe, sample, args.width, min_width=args.min_width, max_width=args.max_width,
                   seed=args.seed or 0, degrees=seam.degrees)

    if args.shred_test:
        run_shred_test(bpe, seam, train, test, [args.width], args.seed or 0,
                       min_width=args.min_width, max_width=args.max_width)
        return

    retr = Retriever(bpe, train)
    rea = Reassembler(bpe, train, seam, retr, args.width, args.copies, args.min_overlap,
                      args.min_width, args.max_width, args.seed or 0)

    def answer(q):
        text, meta = rea.generate(q, args.bytes, args.temp, args.seed, args.docs,
                                  reason=not args.no_reason, reason_steps=args.reason_steps,
                                  min_reason_steps=args.min_reason_steps, ordered=not args.mixed_generation,
                                  context_bytes=args.context_bytes)
        print(text)
        print(describe(meta))

    if args.ask:
        answer(args.ask)
    if args.chat:
        print("\nCommands: /width N /range MIN MAX /copies N /docs N /temp X /bytes N /quit")
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            if q.startswith("/"):
                cmd, _, arg = q[1:].partition(" ")
                if cmd in ("quit", "exit", "q"):
                    break
                try:
                    if cmd == "width":
                        rea.width = max(1, int(arg))
                        rea.min_width = rea.max_width = rea.width
                    elif cmd == "range":
                        lo, hi = map(int, arg.split())
                        if not 1 <= lo <= hi:
                            raise ValueError("invalid range")
                        rea.min_width, rea.max_width = lo, hi
                    elif cmd == "copies":
                        rea.copies = max(1, int(arg))
                    elif cmd == "docs":
                        args.docs = max(1, int(arg))
                    elif cmd == "temp":
                        args.temp = float(arg)
                    elif cmd == "bytes":
                        args.bytes = max(32, int(arg))
                    else:
                        print("unknown command")
                except ValueError:
                    print("bad value")
                continue
            print("bot>", end=" ")
            answer(q)


if __name__ == "__main__":
    main()
