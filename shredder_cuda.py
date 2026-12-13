#!/usr/bin/env python3
"""Direct prompt-to-response direct token n-gram generator with corpus word validation and terminal tokens."""
from __future__ import annotations
import os, re, gzip, json, math, time, random, argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np
import torch
from tqdm import tqdm
T0 = time.time()
PRETOK = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)
LOG_BO = math.log(0.4)  # stupid-backoff penalty
DIV_PAD = 22            # padding value in division rows (0 = inside a token, 1 = token ends here)
DEFAULT_DEGREES = (16, 64, 256, 1024)  # merge depths; the full vocabulary is always added as the last degree


def log(*msg):
    print(f"[{time.time() - T0:5.1f}s]", *msg, flush=True)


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
        self.terminal_tokens = frozenset(i for i, data in enumerate(self.tok_bytes) if data.endswith(b"."))

    @property
    def size(self):
        return len(self.tok_bytes)

    # ---------------- training (UTF-8-safe merges, token->bytes table instead of recursion)
    @staticmethod
    def train(text, n_merges):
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
        for m in tqdm(range(n_merges), desc="BPE training"):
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
        # Cut only after complete whitespace-delimited units, never inside words.
        import bisect
        boundaries = [0]
        offset = 0
        for unit in re.findall(r"\s+|\S+", data.decode("utf-8")):
            offset += len(unit.encode("utf-8"))
            boundaries.append(offset)
        pts, pos = [0], 0
        while pos < len(data):
            target = min(len(data), pos + rng.randint(lo, hi))
            pos = boundaries[bisect.bisect_left(boundaries, target)]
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


class Correlation2D:
    def __init__(self, bpe, texts, window=4, k=32):
        self.bpe, self.k, self.window = bpe, k, window
        self.rows = defaultdict(Counter)
        self.frequency = Counter()
        for text in tqdm(texts, desc="Counting token correlations"):
            ids = bpe.encode(text)
            self.frequency.update(ids)
            for i, a in enumerate(ids):
                self.rows[a].update(b for b in ids[i+1:i+1+window])
        self.totals = {a: sum(row.values()) for a,row in self.rows.items()}
        self.total = sum(self.frequency.values())
    def probability(self, a, b):
        prior = (self.frequency[b]+1)/(self.total+self.bpe.size)
        return (self.rows.get(a, {}).get(b,0)+prior)/(self.totals.get(a,0)+1)
    def score(self, a, b):
        ids, first = self.bpe.heal(a,b,self.k)
        values = []
        for i in range(first,min(first+3,len(ids))):
            prev = ids[max(0,i-self.window):i]
            p = sum(self.probability(t,ids[i]) for t in prev)/len(prev) if prev else (self.frequency[ids[i]]+1)/(self.total+self.bpe.size)
            values.append(math.log(p))
        return sum(values)/len(values) if values else -30.
    def score_many(self,a,bs):
        return [self.score(a,b) for b in bs]
    def save(self,path):
        with open(path,'w',encoding='utf-8') as f:
            json.dump({'merges':self.bpe.merges,'window':self.window,'encoding':'direct','columns':['token_index','count'],'rows':{a:[[z,c] for z,c in sorted(row.items())] for a,row in self.rows.items()},'frequency':dict(self.frequency)},f)

class WholeWords:
    """Corpus lexicon; permit unfinished words only if they have a valid prefix."""
    pattern = re.compile(r"[^\W\d_]+", re.UNICODE)

    def __init__(self, pairs):
        self.words = {w.casefold() for pair in pairs for text in pair
                      for w in self.pattern.findall(text)}
        self.prefixes = {w[:i] for w in self.words for i in range(1, len(w)+1)}

    def valid(self, text, final=False):
        for m in self.pattern.finditer(text):
            vocab = self.prefixes if not final and m.end() == len(text) else self.words
            if m.group().casefold() not in vocab:
                return False
        return True

    def trim(self, text):
        m = re.search(r"[^\W\d_]+$", text)
        if m and m.group().casefold() not in self.words:
            return text[:m.start()].rstrip()
        return text

    def accepts(self, existing, piece, final=False):
        # Include the entire unfinished word, not just a fixed byte window.
        m = re.search(r"[^\W\d_]+$", existing)
        tail = m.group() if m else ""
        return self.valid(tail + piece, final)


@dataclass
class MembershipObject:
    label: str
    members: dict
    support: dict

    def membership(self, token):
        return self.members.get(token, .5)

    def classify(self, token):
        if token not in self.members: return "UNKNOWN"
        v = self.members[token]
        return "IN_SET" if v >= .65 else "OUT_SET" if v <= .35 else "BOUNDARY"


class CorrelationSets:
    """Sparse fuzzy sets learned from document presence and local direct token edges."""
    def __init__(self, bpe, pairs, window=4, epochs=2):
        self.bpe = bpe
        self.U = frozenset(range(bpe.size))
        self.G = {}
        self.window = window
        for epoch in range(epochs):
            rows = defaultdict(Counter)
            exposure = Counter()
            background = Counter()
            total = 0
            for q, a in tqdm(pairs, desc=f"Set training {epoch+1}/{epochs}"):
                ids = bpe.encode(a)
                targets = set(ids)
                if not targets: continue
                # Document-level prompt/response groups.
                background.update(targets)
                total += 1
                for x in set(bpe.encode(' '+q)):
                    key = ('prompt', x)
                    exposure[key] += 1
                    rows[key].update(targets)
                # Local directed correlation groups, one observation per anchor.
                for i, x in enumerate(ids):
                    key = ('context', x)
                    exposure[key] += 1
                    rows[key].update(set(y for y in ids[i+1:i+1+window]))
            local_bg = Counter()
            local_total = 0
            for key, row in rows.items():
                if key[0] == 'context':
                    local_total += exposure[key]
                    local_bg.update(dict(row))
            for key, row in tqdm(rows.items(), desc='Constructing fuzzy objects'):
                n = exposure[key]
                bg, denom = (background,total) if key[0]=='prompt' else (local_bg,local_total)
                # Include common absent tokens as negative evidence; unseen rare tokens stay unknown.
                observed = dict(row)
                candidates = set(observed) | {t for t,_ in bg.most_common(64)}
                members, support = {}, {}
                for t in candidates:
                    prior = (bg[t]+.5)/(denom+1.)
                    c = observed.get(t,0)
                    posterior = (c+4*prior)/(n+4)
                    lift = math.log(max(posterior,1e-12)/max(prior,1e-12))
                    mu = .5 + .5*math.tanh(lift) * n/(n+4)
                    members[t] = mu
                    support[t] = c
                old = self.G.get(key)
                if old is not None:
                    members = {t:.5*old.membership(t)+.5*v for t,v in members.items()}
                self.G[key] = MembershipObject(f'{key[0]}:{key[1]}', members, support)

    def object(self, kind, ids):
        groups = [self.G[(kind,t)] for t in set(ids) if (kind,t) in self.G]
        return groups

    @staticmethod
    def combine(groups, t):
        values = [g.members[t] for g in groups if t in g.members]
        return sum(values)/len(values) if values else .5

    def mask(self, P, C, choices, strength, device):
        values = []
        for t in choices:
            p, c = self.combine(P,t), self.combine(C,t)
            intersection, union = min(p,c), max(p,c)
            difference = min(p,1-c)
            complement = 1-union
            mu = .6*intersection + .4*union
            # Soft mask: never override hard UTF-8/lexicon/terminal constraints.
            values.append(strength*(mu-.5))
        return torch.tensor(values, dtype=torch.float32, device=device)

    def save(self, path):
        with open(path,'w',encoding='utf-8') as f:
            json.dump({'merges':self.bpe.merges,'objects':[
                {'label':g.label,'members':g.members,'support':g.support,
                 'labels':{t:g.classify(t) for t in g.members}}
                for g in self.G.values()]},f)


class NeuralMembership(torch.nn.Module):
    """Prompt and causal continuation objects, trained from scratch."""
    def __init__(self, vocab, hidden=128):
        super().__init__()
        self.vocab = vocab
        self.embedding = torch.nn.Embedding(vocab+3, hidden, padding_idx=vocab+2)
        self.prompt = torch.nn.Linear(hidden, hidden)
        self.context = torch.nn.GRU(hidden, hidden, batch_first=True)
        self.p_head = torch.nn.Linear(hidden, vocab)
        self.c_head = torch.nn.Linear(hidden, vocab)
        self.fuse = torch.nn.Linear(hidden*2, vocab)

    def forward(self, q, x):
        valid = (q != self.vocab+2).unsqueeze(-1)
        p = torch.tanh(self.prompt((self.embedding(q)*valid).sum(1)/valid.sum(1).clamp_min(1)))
        c, _ = self.context(self.embedding(x), p.unsqueeze(0))
        p = p[:,None,:].expand(-1,x.shape[1],-1)
        P = self.p_head(p).sigmoid()
        C = self.c_head(c).sigmoid()
        intersection = torch.minimum(P,C)
        union = torch.maximum(P,C)
        difference = torch.minimum(P,1-C)
        complement = 1-union
        M = .6*intersection+.4*union
        logits = self.fuse(torch.cat((p,c),-1)) + 6*(M-.5)
        return logits, P, C, M

    def fit(self, bpe, pairs, sets, device, epochs=3, batch=16, lr=.001, chunk=64):
        import torch.nn.functional as F
        opt = torch.optim.AdamW(self.parameters(), lr=lr)
        pad = self.vocab+2
        encoded = [(bpe.encode(' '+q), bpe.encode(a)) for q,a in pairs]
        for epoch in range(epochs):
            self.train()
            order = list(range(len(encoded)))
            random.Random(epoch).shuffle(order)
            buf=[]; total=0.; steps=0
            def update(buf):
                qs,xs,ys,ps,cs=zip(*buf)
                def tensor(rows, fill):
                    n=max(map(len,rows))
                    return torch.tensor([r+[fill]*(n-len(r)) for r in rows],device=device)
                q=tensor(qs,pad); x=tensor(xs,pad); y=tensor(ys,-100)
                logits,P,C,M=self(q,x)
                valid=y!=-100; idx=y.clamp_min(0).unsqueeze(-1)
                pm=P.gather(-1,idx).squeeze(-1); cm=C.gather(-1,idx).squeeze(-1)
                pt=torch.tensor([r+[.5]*(x.shape[1]-len(r)) for r in ps],device=device)
                ct=torch.tensor([r+[.5]*(x.shape[1]-len(r)) for r in cs],device=device)
                loss=F.cross_entropy(logits.reshape(-1,self.vocab),y.flatten(),ignore_index=-100)
                loss=loss+.25*((pm[valid]-pt[valid]).square().mean()+(cm[valid]-ct[valid]).square().mean())
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(),1.0); opt.step()
                return loss.item()
            bar=tqdm(order,desc=f'Neural epoch {epoch+1}/{epochs}')
            for i in bar:
                q,a=encoded[i]
                if not a: continue
                seq=[self.vocab]+a
                pg=sets.object('prompt',q)
                for start in range(0,len(a),chunk):
                    x=seq[start:start+chunk]; y=a[start:start+chunk]
                    ps=[sets.combine(pg,t) for t in y]
                    cs=[sets.combine(sets.object('context',x[max(0,j-sets.window+1):j+1]),t) for j,t in enumerate(y)]
                    buf.append((q or [pad],x,y,ps,cs))
                    if len(buf)>=batch:
                        total+=update(buf); steps+=1; buf=[]
                        bar.set_postfix(loss=f'{total/steps:.4f}')
            if buf: total+=update(buf); steps+=1
            log(f'Neural epoch {epoch+1}: loss {total/max(1,steps):.4f}')
        self.eval()

    @torch.no_grad()
    def predict(self, query, seq, device):
        q=torch.tensor([query or [self.vocab+2]],device=device)
        x=torch.tensor([seq[-64:]],device=device)
        logits,P,C,M=self(q,x)
        return logits[0,-1], P[0,-1], C[0,-1], M[0,-1]

class ResponseGenerator:
    """Sparse direct token n-gram transitions; no instruction retrieval or copying."""
    def __init__(self, bpe, pairs, order=3, device="cpu", batch_size=256, group_strength=6., set_epochs=2, neural_epochs=3, neural_batch=16, hidden=128, neural_strength=1.):
        self.bpe, self.order = bpe, order
        self.bos, self.eos = bpe.size, bpe.size + 1
        self.rows = defaultdict(Counter)
        self.lexicon = WholeWords(pairs)
        self.newline_tokens = {i for i, data in enumerate(bpe.tok_bytes)
                               if b"\n" in data or b"\r" in data}
        self.condition = defaultdict(Counter)
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.group_strength = group_strength
        self.sets = CorrelationSets(bpe, pairs, epochs=set_epochs)
        self.neural_strength = neural_strength
        self.neural = NeuralMembership(bpe.size, hidden).to(self.device)
        self.neural.fit(bpe,pairs,self.sets,self.device,epochs=neural_epochs,batch=neural_batch)
        # Packed integer keys preserve exact context and direct token counts.
        base = 1 << (bpe.size + 2).bit_length()
        if base ** (order + 1) >= 2**63:
            raise ValueError("Vocabulary/order too large for packed int64 keys")
        for start in tqdm(range(0, len(pairs), batch_size), desc="Device direct token training"):
            keys = [[] for _ in range(order)]
            associations = []
            for instruction, answer in pairs[start:start+batch_size]:
                ids = bpe.encode(answer)
                seq = [self.bos] + ids + [self.eos]
                for k in range(1, order+1):
                    for n in range(k, len(seq)):
                        key = 0
                        for t in seq[n-k:n]: key = key * base + t
                        keys[k-1].append(key * base + seq[n])
                qids = set(bpe.encode(" " + instruction))
                # Compress response frequency on CPU before device reduction.
                freq = Counter(ids)
                for q in qids:
                    for t,c in freq.items():
                        associations.append((q*base+t,c))
                        if len(associations) >= 100000:
                            self.reduce_associations(associations, base)
                            associations.clear()
            for k, values in enumerate(keys, 1):
                if not values: continue
                u,c = torch.unique(torch.tensor(values,device=self.device,dtype=torch.long),return_counts=True)
                for key,count in zip(u.tolist(),c.tolist()):
                    z = key % base; key //= base
                    ctx = []
                    for _ in range(k): ctx.append(key % base); key //= base
                    self.rows[tuple(reversed(ctx))][z] += k
            if associations:
                self.reduce_associations(associations, base)

    def reduce_associations(self, associations, base):
        v = torch.tensor(associations,device=self.device,dtype=torch.long)
        u,inv = torch.unique(v[:,0],return_inverse=True)
        c = torch.zeros_like(u).scatter_add_(0,inv,v[:,1])
        for key,count in zip(u.tolist(),c.tolist()):
            self.condition[key//base][key%base] += count

    def generate(self, prompt, rng, limit=1200, temperature=.8, min_tokens=600, attempts=2):
        query = set(self.bpe.encode(' '+' '.join(prompt.split())))
        P = self.sets.object("prompt", query)
        affinity = Counter()
        for q in query:
            counts = self.condition.get(q, {})
            total = sum(counts.values())
            for t, c in counts.items():
                affinity[t] += c / total
        peak = max(affinity.values(), default=1.)
        bias = torch.tensor([math.log1p(2*affinity[t]/peak) + (math.log(1.5) if t in query else 0.) for t in range(self.bpe.size)],device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(rng.randrange(2**63-1))
        best, best_score = '', -1.
        best_length = 0
        target = min(limit, max(min_tokens, int(limit * .85)))
        for attempt in range(attempts):
            seq = [self.bos]
            last_complete = None
            tail = ""
            pending = b""
            for step in tqdm(range(limit), desc=f"Generating {attempt+1}/{attempts}", leave=False):
                row = Counter()
                for k in range(1,min(self.order,len(seq))+1):
                    ctx = tuple(seq[-k:])
                    counts = self.rows.get(ctx,{})
                    total = sum(counts.values())
                    for z,c in counts.items():
                        row[z] += (2**k)*c/total
                row.pop(self.eos, None)
                for t in self.newline_tokens:
                    row.pop(t, None)
                if step == limit - 1:
                    row = Counter({t:c for t,c in row.items() if t in self.bpe.terminal_tokens})
                if not row: break
                choices = []
                states = {}
                for t in row:
                    raw = pending + self.bpe.tok_bytes[t]
                    try:
                        piece = raw.decode('utf-8')
                    except UnicodeDecodeError as exc:
                        if exc.reason == 'unexpected end of data' and exc.start == 0:
                            choices.append(t)
                            states[t] = (tail, raw)
                        continue
                    candidate = tail + piece
                    if self.lexicon.valid(candidate, final=t in self.bpe.terminal_tokens):
                        choices.append(t)
                        m = re.search(r"[^\W\d_]+$", candidate)
                        states[t] = (m.group() if m else "", b"")
                if not choices: break
                ids_device = torch.tensor(choices, device=self.device, dtype=torch.long)
                counts_device = torch.tensor([row[t] for t in choices], device=self.device, dtype=torch.float32)
                C = self.sets.object("context", seq[-self.sets.window:])
                M = self.sets.mask(P, C, choices, self.group_strength, self.device)
                N, NP, NC, NM = self.neural.predict(sorted(query), seq, self.device)
                logits = (counts_device.log() + bias[ids_device] + M + self.neural_strength * N[ids_device]) / temperature
                t = choices[torch.multinomial(torch.softmax(logits,dim=0),1,generator=generator).item()]
                seq.append(t)
                tail, pending = states[t]
                if t in self.bpe.terminal_tokens:
                    last_complete = seq.copy()
                    if step + 1 >= target: break
            if last_complete is None: continue
            seq = last_complete
            try: text = self.bpe.decode(seq[1:]).strip()
            except ValueError: continue
            if not text or not self.lexicon.valid(text, final=True): continue
            ids = set(self.bpe.encode(' '+text))
            score = len(ids & query)/max(1,len(ids | query))
            score += sum(affinity[t]/peak for t in seq[1:])/max(1,len(seq)-1)
            length = len(seq)-1
            score += .8 * length / limit
            if (length >= min_tokens, score if length >= min_tokens else length) > (best_length >= min_tokens, best_score if best_length >= min_tokens else best_length):
                best, best_score, best_length = text, score, length
            if best_length >= target: break
        return best


def terminal_text(bpe, text):
    ids = bpe.encode(text.rstrip())
    return bool(ids and ids[-1] in bpe.terminal_tokens)


def last_terminal(bpe, text):
    # Roll back to an actual emitted terminal token, never append punctuation.
    ids = bpe.encode(text.rstrip())
    for n in range(len(ids)-1, -1, -1):
        if ids[n] in bpe.terminal_tokens:
            try:
                return bpe.decode(ids[:n+1]).strip()
            except ValueError:
                continue
    return ""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',nargs='*'); p.add_argument('--demo',action='store_true')
    p.add_argument('--hf'); p.add_argument('--split',default='train'); p.add_argument('--max-examples',type=int,default=0)
    p.add_argument('--vocab',type=int,default=8192); p.add_argument('--window',type=int,default=32)
    p.add_argument('--width',type=int,default=17); p.add_argument('--min-width',type=int,default=16); p.add_argument('--max-width',type=int,default=48)
    p.add_argument('--copies',type=int,default=2); p.add_argument('--docs',type=int,default=50); p.add_argument('--bytes',type=int,default=800)
    p.add_argument('--temp',type=float,default=.8); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--ask',default=''); p.add_argument('--chat',action='store_true'); p.add_argument('--save-index',default='')
    p.add_argument('--additional',nargs='*',default=[]); p.add_argument('--show-index',action='store_true')
    p.add_argument("--neural-epochs",type=int,default=3)
    p.add_argument("--neural-batch",type=int,default=16)
    p.add_argument("--hidden",type=int,default=128)
    p.add_argument("--neural-strength",type=float,default=1.)
    p.add_argument("--save-neural",default="")
    p.add_argument("--set-epochs",type=int,default=2)
    p.add_argument("--save-sets",default="")
    p.add_argument("--group-strength",type=float,default=6.)
    p.add_argument("--response-tokens",type=int,default=1200)
    p.add_argument("--response-min-tokens",type=int,default=600)
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--attempts', type=int, default=3)
    a=p.parse_args()
    if min(a.neural_epochs,a.neural_batch,a.hidden)<1 or a.neural_strength<0: p.error("invalid neural parameters")
    torch.manual_seed(a.seed)
    if a.set_epochs < 1: p.error("set epochs must be positive")
    if a.attempts < 1: p.error('attempts must be positive')
    if a.batch_size < 1: p.error('batch size must be positive')
    if a.device == 'cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable in this PyTorch installation')
    device = 'cuda' if a.device == 'cuda' or (a.device == 'auto' and torch.cuda.is_available()) else 'cpu'
    log('Compute device:', torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU')
    if not 1 <= a.response_min_tokens <= a.response_tokens: p.error("invalid response token limits")
    if not 0 <= a.group_strength <= 20: p.error("invalid group strength")
    if min(a.window,a.width,a.min_width,a.copies,a.docs,a.bytes)<1 or a.max_width<a.min_width or a.temp<=0 or a.vocab<256: p.error('invalid dimensions or temperature')
    log('Loading dataset...')
    pairs=list(DEMO_ROWS) if a.demo else list(iter_local_pairs(a.dataset)) if a.dataset else load_hf_pairs(a.hf,a.split,a.max_examples) if a.hf else []
    pairs.extend(iter_local_pairs(a.additional))
    if a.max_examples: pairs=pairs[:a.max_examples]
    if not pairs: p.error('provide a dataset or --demo')
    pairs = [(" ".join(i.split()), " ".join(o.split())) for i, o in pairs]
    bpe=BPE.train(' '.join(i+' '+o for i,o in pairs),a.vocab-256)
    log(f'Vocabulary {bpe.size}')
    seam=Correlation2D(bpe,[o for _,o in pairs],a.window) if a.save_index or a.show_index else None
    if a.save_index:
        seam.save(a.save_index)
    if a.show_index:
        for i,row in list(seam.rows.items())[:10]: print(i, repr(bpe.tok_bytes[i]), [(z,c) for z,c in row.most_common(8)])
    response_gen=ResponseGenerator(bpe,pairs,device=device,batch_size=a.batch_size,group_strength=a.group_strength,set_epochs=a.set_epochs,neural_epochs=a.neural_epochs,neural_batch=a.neural_batch,hidden=a.hidden,neural_strength=a.neural_strength)
    if a.save_neural: torch.save({"state_dict":response_gen.neural.state_dict(),"merges":bpe.merges,"hidden":a.hidden},a.save_neural)
    if a.save_sets: response_gen.sets.save(a.save_sets)
    log(f"Learned {len(response_gen.sets.G):,} correlation objects")
    rng=random.Random(a.seed)
    log(f"Compiled {len(response_gen.rows):,} response transition rows")
    def answer(q):
        text=response_gen.generate(q,rng,a.response_tokens,a.temp,a.response_min_tokens,a.attempts)
        print("Response:", text if text else "[No terminal response generated]")
        if text and len(bpe.encode(text)) < a.response_min_tokens:
            log("Warning: no complete candidate reached the requested minimum length.")
    if a.ask: answer(a.ask)
    if a.chat or not a.ask:
        while True:
            try: q=input('Prompt> ').strip()
            except (EOFError,KeyboardInterrupt): break
            if not q or q in ('/quit','/exit'): break
            answer(q)
if __name__=='__main__': main()
