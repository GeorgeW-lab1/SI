"""
Singularity Computer - Tuned Instruct Model (BPE tokenizer edition)
===================================================================
Changes vs. the word-level version:
  * Byte-level BPE tokenizer (GPT-2 / Llama style), trained from your dataset, in pure Python.
      - 256 raw byte tokens as the base alphabet -> no <unk> ever; any text round-trips exactly
      - learned merges build subword pieces ("tokenization" -> "token" + "ization")
      - case-sensitive, real newlines/whitespace, leading-space-attached words, single-digit numbers
      - detokenisation is just bytes -> UTF-8 (no hand-written capitalisation/spacing rules)
  * Content-word logic (retrieval boost, repetition penalty, F1) now uses a learned "content token"
    mask instead of assuming the first 45 vocab ids are stop-words.
  * /tok command in chat to see how text is split into tokens.

Everything else (PPMI-SVD codes, quadratic reservoir, masked-loss MLP head, 4-gram PoE blend,
cosine LR, label smoothing, repetition penalty) is unchanged.
Note: perplexity is now PER SUBWORD TOKEN, so it is not comparable with the old per-word numbers.
"""
import os
import re
import sys
import json
import time
import pickle
import numpy as np
from collections import Counter, defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAST = "--fast" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(3)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def flag(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


PROMPT = flag("--prompt")
GEN_LEN = int(flag("--len", 100))
MAX_EX = int(flag("--max-examples", 8000 if FAST else 0))
PLATE_TOK = int(flag("--plate-tokens", 50000 if FAST else 250000))
VOCAB_SIZE = int(flag("--vocab", 2048 if FAST else 4096))
VALUE_FLAGS = ("--prompt", "--len", "--max-examples", "--plate-tokens", "--vocab")
ARGS = [a for i, a in enumerate(sys.argv) if i > 0 and not a.startswith("--")
        and sys.argv[i - 1] not in VALUE_FLAGS]

# Special tokens occupy ids 0..4; raw bytes occupy NS..NS+255; learned merges follow.
SPECIAL = ["<unk>", "<user>", "<bot>", "<end>", "<pad>"]
UNK, USER, BOT, END, PAD = range(5)
NS = len(SPECIAL)
N_BYTES = 256
MODEL_PATH = os.path.join(HERE, "singularity_instruct_bpe.pkl")
LOAD = os.path.exists(MODEL_PATH) and "--retrain" not in sys.argv
URLS = [
    "https://huggingface.co/datasets/llm-wizard/alpaca-gpt4-data/resolve/main/data/alpaca_gpt4_data.json",
    "https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/main/data/alpaca_gpt4_data.json",
]

# --------------------------------------------------------------- BPE tokenizer
# GPT-2-style pre-tokenizer (stdlib `re` version): contractions, letter runs, single digits,
# symbol runs, whitespace. A leading space stays attached to the word that follows it.
PRETOK = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+""")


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


class BPE:
    """Byte-level Byte-Pair-Encoding tokenizer."""

    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.tok_bytes = [b""] * NS + [bytes([i]) for i in range(N_BYTES)]
        for a, b in self.merges:
            self.tok_bytes.append(self.tok_bytes[a] + self.tok_bytes[b])
        self.size = len(self.tok_bytes)
        self.cache = {}

    @staticmethod
    def train(texts, n_merges):
        counts = Counter()
        for t in texts:
            counts.update(PRETOK.findall(" " + t))
        words = [[b + NS for b in w.encode("utf-8")] for w in counts]
        freq = list(counts.values())
        log(f"BPE: {len(words):,} unique pre-tokens, learning up to {n_merges} merges")

        pc, where = defaultdict(int), defaultdict(set)
        for wi, w in enumerate(words):
            for p in zip(w, w[1:]):
                pc[p] += freq[wi]
                where[p].add(wi)

        merges = []
        for m in range(n_merges):
            if not pc:
                break
            best = max(pc, key=pc.get)
            if pc[best] < 2:
                break
            new = NS + N_BYTES + m
            merges.append(best)
            touched = set()
            for wi in list(where.pop(best, ())):
                w, f = words[wi], freq[wi]
                old_pairs = list(zip(w, w[1:]))
                for p in old_pairs:
                    pc[p] -= f
                touched.update(old_pairs)
                w = merge_word(w, best[0], best[1], new)
                words[wi] = w
                for p in zip(w, w[1:]):
                    pc[p] += f
                    where[p].add(wi)
                    touched.add(p)
            for p in touched:
                if pc.get(p, 0) <= 0:
                    pc.pop(p, None)
            if (m + 1) % 500 == 0:
                log(f"   BPE merge {m + 1}/{n_merges}")
        return BPE(merges)

    def _encode_chunk(self, chunk):
        r = self.cache.get(chunk)
        if r is not None:
            return r
        w = [b + NS for b in chunk.encode("utf-8")]
        while len(w) > 1:
            best_rank, best = 1 << 30, None
            for p in zip(w, w[1:]):
                rk = self.rank.get(p, 1 << 30)
                if rk < best_rank:
                    best_rank, best = rk, p
            if best is None:
                break
            w = merge_word(w, best[0], best[1], NS + N_BYTES + best_rank)
        r = tuple(w)
        self.cache[chunk] = r
        return r

    def encode(self, text):
        ids = []
        for chunk in PRETOK.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        return b"".join(self.tok_bytes[i] for i in ids if i >= NS).decode("utf-8", errors="replace")


# Globals filled by set_vocab()
bpe = None
V = 0
CONTENT = None     # bool[V]: "content" subword tokens (alphabetic, len>=3, not super-common)
PUNCT_IDS = None   # ids of pure-punctuation tokens


def set_vocab(b, content=None):
    global bpe, V, CONTENT, PUNCT_IDS
    bpe, V = b, b.size
    CONTENT = np.zeros(V, bool) if content is None else content
    punct = set(b".,;:!?")
    PUNCT_IDS = np.array([i for i in range(NS, V)
                          if b.tok_bytes[i].strip(b" ") and set(b.tok_bytes[i].strip(b" ")) <= punct], dtype=np.int64)


def build_content_mask(counts, n_common=40):
    top = set(np.argsort(-counts)[:n_common].tolist())
    m = np.zeros(V, bool)
    for i in range(NS, V):
        s = bpe.tok_bytes[i].decode("utf-8", "ignore").strip()
        if i not in top and len(s) >= 3 and s.isalpha():
            m[i] = True
    return m


def encode(text):
    """Text -> token ids. A dummy leading space makes the first word tokenise like every other word."""
    return bpe.encode(" " + text)


def detok(ids):
    return bpe.decode(ids).lstrip(" ")


# ------------------------------------------------------------- dataset
def find_dataset():
    paths = [p for p in ARGS if os.path.exists(p)]
    if paths:
        return paths
    for name in ("alpaca_gpt4_data.json", "instruct.json", "instruct.jsonl"):
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            return [p]
    import urllib.request
    dest = os.path.join(HERE, "alpaca_gpt4_data.json")
    for url in URLS:
        try:
            log(f"Downloading dataset: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            log(f"Saved {os.path.getsize(dest) / 1e6:.1f} MB to {dest}")
            return [dest]
        except Exception as e:
            log(f"  failed ({e})")
    sys.exit("Could not download dataset. Place alpaca_gpt4_data.json next to this script.")


def load_examples(paths):
    ex = []
    for p in paths:
        txt = open(p, encoding="utf-8", errors="ignore").read()
        try:
            data = json.loads(txt)
        except json.JSONDecodeError:
            data = [json.loads(l) for l in txt.splitlines() if l.strip()]
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        for d in data:
            if not isinstance(d, dict):
                continue
            g = lambda *ks: next((str(d[k]) for k in ks if d.get(k)), "")
            ins = g("instruction", "prompt", "question", "query")
            inp = g("input", "context")
            out = g("output", "response", "answer", "completion")
            if ins and out:
                ex.append((ins + ("\n\n" + inp if inp else ""), out))
    return ex


def prepare_data():
    ex = load_examples(find_dataset())
    if len(ex) < 200:
        sys.exit(f"Only {len(ex)} usable examples found; need at least 200.")
    r = np.random.default_rng(0)
    order = r.permutation(len(ex))
    if MAX_EX:
        order = order[:MAX_EX]
    ex = [ex[i] for i in order]
    log(f"{len(ex):,} examples loaded")

    # cheap character-length prefilter before tokenising
    ex = [(a, b) for a, b in ex if 4 <= len(a) <= 1000 and 8 <= len(b) <= 2200]

    # train the tokenizer on (a capped amount of) the text
    texts, chars = [], 0
    for a, b in ex:
        texts += [a, b]
        chars += len(a) + len(b)
        if chars > 8_000_000:
            break
    b = BPE.train(texts, VOCAB_SIZE - NS - N_BYTES)
    set_vocab(b)
    log(f"BPE vocab {V} ({len(b.merges)} merges)")

    ins_list, resp_list = [], []
    for a, o in ex:
        ta, tb = encode(a), encode(o)
        if 2 <= len(ta) <= 200 and 3 <= len(tb) <= 420:
            ins_list.append(np.array(ta, np.int32))
            resp_list.append(np.array(tb, np.int32))
    del ex
    log(f"kept {len(ins_list):,} examples | avg {np.mean([len(x) for x in resp_list]):.0f} tokens/response")

    counts = np.bincount(np.concatenate(ins_list + resp_list), minlength=V)
    CONTENT[:] = build_content_mask(counts)
    log(f"{int(CONTENT.sum())} content tokens (stop/short/sub-word pieces excluded)")

    n_hold = min(600, max(40, len(ins_list) // 50))
    split = len(ins_list) - 2 * n_hold
    parts = lambda lo, hi: (ins_list[lo:hi], resp_list[lo:hi])
    return dict(train=parts(0, split), val=parts(split, split + n_hold),
                test=parts(split + n_hold, len(ins_list)))


def stream_of(ins, resp, limit=None, return_mask=False):
    """Builds token stream and optional boolean mask where True = response token to predict."""
    out, masks, n = [], [], 0
    for a, b in zip(ins, resp):
        seq = np.concatenate([[USER], a, [BOT], b, [END]]).astype(np.int64)
        out.append(seq)
        if return_mask:
            m = np.zeros(len(seq), dtype=bool)
            resp_start = 1 + len(a)  # index of <bot>, whose target is first token of b
            m[resp_start:-1] = True
            masks.append(m)
        n += len(seq)
        if limit and n >= limit:
            break
    full_seq = np.concatenate(out)
    if return_mask:
        return full_seq, np.concatenate(masks)
    return full_seq


if LOAD:
    with open(MODEL_PATH, "rb") as _f:
        _hdr = pickle.load(_f)
    set_vocab(BPE(_hdr["merges"]), _hdr["content"])
    log(f"Found saved tuned model (BPE vocab {V}); loading")
    DATA = None
else:
    DATA = prepare_data()


# ---------------------------------------------------------- components
def softmax(z):
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def build_ppmi_embeddings(ids, dim=96, window=4):
    """Fast PPMI + SVD token embeddings so related tokens drive similar reservoir trajectories."""
    log(f"Building {dim}-d PPMI semantic token codes...")
    C = np.zeros((V, V), dtype=np.float32)
    for shift in range(1, window + 1):
        w = 1.0 / shift
        C += w * np.bincount(ids[:-shift] * V + ids[shift:], minlength=V * V).reshape(V, V).astype(np.float32)
        C += w * np.bincount(ids[shift:] * V + ids[:-shift], minlength=V * V).reshape(V, V).astype(np.float32)
    total = C.sum() + 1e-9
    row_sum = C.sum(axis=1, keepdims=True) + 1e-9
    col_sum = C.sum(axis=0, keepdims=True) + 1e-9
    pmi = np.log(np.maximum((C * total) / (row_sum * col_sum), 1.0))
    U, S, _ = np.linalg.svd(pmi, full_matrices=False)
    emb = U[:, :dim] * np.sqrt(S[:dim])
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
    emb = (emb / norms) * np.sqrt(dim)
    return emb.astype(np.float32)


class NGram4:
    """Interpolated 4-gram language model with trigram/bigram/unigram backoff."""

    def __init__(self, ids, k2=4.0, k3=8.0, k4=12.0):
        self.k2, self.k3, self.k4 = k2, k3, k4
        u = np.bincount(ids, minlength=V).astype(np.float64) + 0.5
        self.uni = u / u.sum()
        a, b = ids[:-1].astype(np.int64), ids[1:].astype(np.int64)
        self.keys2, self.c2 = np.unique(a * V + b, return_counts=True)

        a2, b2, c3 = ids[:-2].astype(np.int64), ids[1:-1].astype(np.int64), ids[2:].astype(np.int64)
        self.keys3, self.c3 = np.unique((a2 * V + b2) * V + c3, return_counts=True)

        # 4-token key is < V^4 which fits in int64 for V <= 16384
        a3, b3, c3_, d4 = (ids[:-3].astype(np.int64), ids[1:-2].astype(np.int64),
                           ids[2:-1].astype(np.int64), ids[3:].astype(np.int64))
        ctx3 = ((a3 * V + b3) * V + c3_)
        self.keys4, self.c4 = np.unique(ctx3 * V + d4, return_counts=True)

    def _slice(self, keys, counts, ctx):
        lo = np.searchsorted(keys, ctx * V)
        hi = np.searchsorted(keys, (ctx + 1) * V)
        return keys[lo:hi] - ctx * V, counts[lo:hi]

    def _mix(self, base, words, counts, k):
        tot = counts.sum()
        a = tot / (tot + k)
        q = (1.0 - a) * base
        q[words] += a * counts / tot
        return q

    def probs(self, w0, w1, w2):
        q = self.uni
        w, c = self._slice(self.keys2, self.c2, int(w2))
        if len(w):
            q = self._mix(q, w, c, self.k2)
        ctx2 = int(w1) * V + int(w2)
        w, c = self._slice(self.keys3, self.c3, ctx2)
        if len(w):
            q = self._mix(q, w, c, self.k3)
        ctx3 = (int(w0) * V + int(w1)) * V + int(w2)
        w, c = self._slice(self.keys4, self.c4, ctx3)
        if len(w):
            q = self._mix(q, w, c, self.k4)
        return q

    def matrix(self, seq, indices):
        return np.stack([
            self.probs(seq[max(0, t - 2)], seq[max(0, t - 1)], seq[t])
            for t in indices
        ]).astype(np.float32)


class Plate:
    """Multi-timescale Echo State Reservoir with nonlinear quadratic readout."""

    def __init__(self, n, code_mat, noise=0.02, rho=0.98, in_scale=0.85, leak_lo=0.06, leak_hi=0.85, seed=0):
        r = np.random.default_rng(seed)
        n_ch = code_mat.shape[1]
        mask = (r.random((n, n)) < 0.15).astype(np.float32)
        W = (r.normal(size=(n, n)).astype(np.float32) * mask) / np.sqrt(0.15 * n)
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        W *= rho / (eig + 1e-6)
        self.W = W.astype(np.float32)

        lk = np.exp(np.linspace(np.log(leak_lo), np.log(leak_hi), n))
        r.shuffle(lk)
        self.leak = lk.astype(np.float32)
        self.code = code_mat
        self.Win = (r.normal(size=(n, n_ch)) * (in_scale / np.sqrt(n_ch))).astype(np.float32)
        self.bias = (r.uniform(-0.2, 0.2, size=n)).astype(np.float32)
        self.n, self.noise = n, noise

    def step(self, x, w):
        pre = self.W @ x + self.Win @ self.code[w] + self.bias
        return (1.0 - self.leak) * x + self.leak * np.tanh(pre)

    def readout(self, x, w):
        return np.concatenate([x, x * x, self.code[w]])

    def feats(self, seq):
        x = np.zeros(self.n, np.float32)
        d_code = self.code.shape[1]
        F = np.zeros((len(seq), 2 * self.n + d_code), np.float32)
        for t in range(len(seq)):
            x = self.step(x, seq[t])
            xn = x + self.noise * 0.25 * rng.normal(size=self.n).astype(np.float32)
            F[t, :self.n] = xn
            F[t, self.n:2 * self.n] = xn * xn
        F[:, 2 * self.n:] = self.code[seq]
        return F


class Head:
    """2-layer MLP readout with cosine LR decay and label smoothing."""

    def __init__(self, d, H):
        r = np.random.default_rng(1)
        self.P = {
            "W1": (r.normal(size=(d, H)) * np.sqrt(2.0 / d)).astype(np.float32),
            "b1": np.zeros(H, np.float32),
            "W2": (r.normal(size=(H, V)) * 0.015).astype(np.float32),
            "b2": np.zeros(V, np.float32),
        }

    def logits(self, X, P=None):
        P = P or self.P
        h = np.maximum(0.0, X @ P["W1"] + P["b1"])
        return h @ P["W2"] + P["b2"]

    def probs(self, X, chunk=2000):
        return np.concatenate([softmax(self.logits(X[i:i + chunk])) for i in range(0, len(X), chunk)])

    def fit(self, Xtr, ytr, Xva, yva, epochs, bs=256, lr=1.5e-3, wd=1.5e-3, drop=0.45, smooth=0.05, patience=4):
        P = self.P
        M = {k: np.zeros_like(v) for k, v in P.items()}
        S = {k: np.zeros_like(v) for k, v in P.items()}
        best, bestP, bad, step = 1e9, None, 0, 0
        total_steps = epochs * ((len(Xtr) + bs - 1) // bs)

        for ep in range(1, epochs + 1):
            idx = rng.permutation(len(Xtr))
            for i in range(0, len(idx), bs):
                b = idx[i:i + bs]
                xb = Xtr[b]
                pre = xb @ P["W1"] + P["b1"]
                h = np.maximum(0.0, pre)
                m = (rng.random(h.shape) > drop).astype(np.float32) / (1.0 - drop)
                hd = h * m
                g = softmax(hd @ P["W2"] + P["b2"])

                g -= smooth / V
                g[np.arange(len(b)), ytr[b]] -= (1.0 - smooth)
                g /= len(b)

                dh = (g @ P["W2"].T) * m * (pre > 0)
                G = {"W2": hd.T @ g, "b2": g.sum(0), "W1": xb.T @ dh, "b1": dh.sum(0)}
                step += 1
                cur_lr = lr * 0.5 * (1.0 + np.cos(np.pi * min(step, total_steps) / total_steps))
                for k in P:
                    gk = G[k] + (wd * P[k] if k[0] == "W" else 0.0)
                    M[k] = 0.9 * M[k] + 0.1 * gk
                    S[k] = 0.999 * S[k] + 0.001 * gk ** 2
                    P[k] -= cur_lr * (M[k] / (1.0 - 0.9 ** step)) / (np.sqrt(S[k] / (1.0 - 0.999 ** step)) + 1e-8)

            ppl = ppl_of(self.probs(Xva), yva)
            log(f"   epoch {ep:2d}  val response perplexity {ppl:.1f}")
            if ppl < best - 0.15:
                best, bestP, bad = ppl, {k: v.copy() for k, v in P.items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        self.P = bestP


def ppl_of(P, y):
    return float(np.exp(-np.log(P[np.arange(len(y)), y] + 1e-12).mean()))


class Retriever:
    def __init__(self, ins_list, resp_list):
        N = len(ins_list)
        lens = np.array([len(a) for a in ins_list])
        flat = np.concatenate(ins_list).astype(np.int64)
        ex = np.repeat(np.arange(N), lens)
        pairs = np.unique(flat * N + ex)
        w, self.ex = pairs // N, (pairs % N).astype(np.int32)
        self.starts = np.searchsorted(w, np.arange(V + 1))
        df = np.diff(self.starts).astype(np.float64)
        self.idf = np.log((N + 1) / (df + 1))
        self.ilen, self.N, self.ins, self.resp = lens, N, ins_list, resp_list

    def top(self, qids, k=10):
        q = [w for w in set(int(t) for t in qids) if w >= NS and CONTENT[w] and self.idf[w] > 1.3]
        if not q:
            return []
        sc = np.zeros(self.N)
        for w in q:
            sc[self.ex[self.starts[w]:self.starts[w + 1]]] += self.idf[w] ** 1.2
        sc /= np.sqrt(self.ilen + 4)
        k = min(k, self.N)
        idx = np.argpartition(-sc, k - 1)[:k]
        idx = idx[np.argsort(-sc[idx])]
        return [(int(i), float(sc[i])) for i in idx if sc[i] > 0]

    def boost(self, scored_idxs):
        if not scored_idxs:
            return np.zeros(V)
        c = np.zeros(V, dtype=np.float64)
        for idx, score in scored_idxs:
            np.add.at(c, self.resp[idx], score)
        b = c * np.maximum(self.idf, 0)
        b[~CONTENT] = 0.0
        return b / (b.max() + 1e-9)


# ----------------------------------------------------------- generation
def log_blend(pn, pt, alpha):
    """Product-of-Experts geometric blend: enforces both syntax (ng) and context (plate)."""
    logp = alpha * np.log(pn + 1e-12) + (1.0 - alpha) * np.log(pt + 1e-12)
    return softmax(logp)


def generate(S, prompt_ids, n, temp, top_p, mode, rep, beta, boost, min_len=8):
    plate, head, mu, sd, ng, a = S["plate"], S["head"], S["mu"], S["sd"], S["ng"], S["a"]
    hist = [END, USER] + [int(t) for t in prompt_ids] + [BOT]
    x = np.zeros(plate.n, np.float32)
    for w in hist:
        x = plate.step(x, w)

    out = []
    seen_bigrams = set()

    for _ in range(n):
        pt = ng.probs(hist[-3], hist[-2], hist[-1])
        if mode == "trigram":
            p = pt.copy()
        else:
            xn = x + plate.noise * 0.25 * rng.normal(size=plate.n).astype(np.float32)
            f = (plate.readout(xn, hist[-1]) - mu) / sd
            pn = softmax(head.logits(f[None, :]))[0].astype(np.float64)
            p = pn if mode == "plate" else log_blend(pn, pt, a)

        p[UNK] = p[USER] = p[BOT] = p[PAD] = 0.0
        if len(out) < min_len:
            p[END] = 0.0
        if hist[-1] in PUNCT_IDS:
            p[PUNCT_IDS] = 0.0

        if beta > 0 and boost is not None:
            p = p * (1.0 + beta * boost)

        # Unigram (content tokens) + bigram repetition penalty to prevent looping phrases
        if rep > 1.0:
            recent = hist[-40:]
            for w in set(recent):
                if w >= NS and CONTENT[w]:
                    p[w] /= rep ** recent.count(w)
            prev = hist[-1]
            for (b1, b2) in seen_bigrams:
                if b1 == prev and b2 >= NS:
                    p[b2] /= (rep ** 1.5)

        p = np.maximum(p, 0.0) ** (1.0 / max(temp, 1e-3))
        s = p.sum()
        if s <= 0:
            break
        p /= s

        if top_p < 1.0:
            o = np.argsort(-p)
            keep = o[:int(np.searchsorted(np.cumsum(p[o]), top_p)) + 1]
            q = np.zeros_like(p)
            q[keep] = p[keep]
            p = q / q.sum()

        w = int(rng.choice(V, p=p))
        if w == END:
            break
        seen_bigrams.add((hist[-1], w))
        out.append(w)
        hist.append(w)
        x = plate.step(x, w)
    return out


def answer(S, text, n, temp, top_p, mode, rep, beta):
    ids_ = encode(text)
    near = S["retr"].top(ids_)
    boost = S["retr"].boost(near)
    gen = generate(S, ids_, n, temp, top_p, mode, rep, beta, boost)
    return detok(gen), [i for i, _ in near]


def f1_content(gen, ref):
    g = {w for w in gen if CONTENT[w]}
    r = {w for w in ref if CONTENT[w]}
    if not g or not r:
        return 0.0
    hit = len(g & r)
    if hit == 0:
        return 0.0
    p, rc = hit / len(g), hit / len(r)
    return 2 * p * rc / (p + rc)


# ----------------------------------------------------------------- train
def train_model():
    tr_ins, tr_resp = DATA["train"]
    log(f"Building 4-gram LM over {len(tr_ins):,} training examples")
    full = stream_of(tr_ins, tr_resp)
    log(f"   {len(full):,} tokens")
    retr = Retriever(tr_ins, tr_resp)

    vs, vmask = stream_of(*DATA["val"], limit=3500 if FAST else 6000, return_mask=True)
    ts, tmask = stream_of(*DATA["test"], limit=3500 if FAST else 6000, return_mask=True)
    v_idx = np.where(vmask[:-1])[0]
    t_idx = np.where(tmask[:-1])[0]

    best_k, best_p = 8.0, 1e9
    for k in (4.0, 8.0, 14.0):
        ng = NGram4(full, k2=k * 0.5, k3=k, k4=k * 1.5)
        pv = ppl_of(ng.matrix(vs, v_idx), vs[v_idx + 1])
        log(f"   4-gram smoothing k={k}: val response perplexity {pv:.1f}")
        if pv < best_p:
            best_k, best_p = k, pv
    ng = NGram4(full, k2=best_k * 0.5, k3=best_k, k4=best_k * 1.5)

    code_dim = 64 if FAST else 96
    code_mat = build_ppmi_embeddings(full, dim=code_dim)

    n_nodes = 320 if FAST else 896
    log(f"Plate: {n_nodes} electrodes (quadratic readout); driving over ~{PLATE_TOK:,} tokens")
    plate = Plate(n_nodes, code_mat, seed=3)
    order = np.random.default_rng(1).permutation(len(tr_ins))
    sub, smask = stream_of([tr_ins[i] for i in order], [tr_resp[i] for i in order],
                           limit=PLATE_TOK, return_mask=True)
    tr_idx = np.where(smask[:-1])[0]

    F_all = plate.feats(sub[:-1])
    Ftr, ytr = F_all[tr_idx], sub[tr_idx + 1]
    del F_all
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr -= mu
    Ftr /= sd

    Fva = (plate.feats(vs[:-1])[v_idx] - mu) / sd
    Fte = (plate.feats(ts[:-1])[t_idx] - mu) / sd
    yva, yte = vs[v_idx + 1], ts[t_idx + 1]

    log("Training digital head (response tokens only)")
    head = Head(Ftr.shape[1], 256 if FAST else 512)
    head.fit(Ftr, ytr, Fva, yva, epochs=5 if FAST else 12)
    del Ftr

    Pn_va, Pn_te = head.probs(Fva), head.probs(Fte)
    Pt_va, Pt_te = ng.matrix(vs, v_idx), ng.matrix(ts, t_idx)
    best_a, best_b = 0.5, 1e9
    for a in np.linspace(0, 1, 21):
        v = ppl_of(log_blend(Pn_va, Pt_va, a), yva)
        if v < best_b:
            best_a, best_b = float(a), v

    ppl = {
        "4-gram": ppl_of(Pt_te, yte),
        "plate+head": ppl_of(Pn_te, yte),
        f"log-blend (a={best_a:.2f})": ppl_of(log_blend(Pn_te, Pt_te, best_a), yte),
    }
    log("Held-out response perplexity (per BPE token):")
    for k, v in ppl.items():
        log(f"   {k:<20} {v:8.1f}")
    del Pn_va, Pn_te, Pt_va, Pt_te

    S = dict(plate=plate, head=head, mu=mu, sd=sd, ng=ng, a=best_a, retr=retr,
             temp=0.65, top_p=1.9, rep=1.25, beta=4.0)

    log("Instruction-following check on held-out prompts (content-token F1)")
    te_ins, te_resp = DATA["test"]
    nev = 25 if FAST else 60
    gen_len = 50
    res = {}
    configs = [
        ("4-gram only", "trigram", 0.0),
        ("log-blend", "blend", 0.0),
        ("log-blend + retr b=3", "blend", 3.0),
        ("log-blend + retr b=6", "blend", 6.0),
    ]
    for name, mode, beta in configs:
        sc = []
        for i in range(nev):
            near = retr.top(te_ins[i])
            bst = retr.boost(near)
            g = generate(S, te_ins[i], gen_len, S["temp"], S["top_p"], mode, S["rep"], beta, bst)
            sc.append(f1_content(g, te_resp[i]))
        res[name] = float(np.mean(sc))
        log(f"   {name:<24} F1 {res[name]:.3f}")

    S["beta"] = 3.0 if res.get("log-blend + retr b=3", 0) >= res.get("log-blend + retr b=6", 0) else 6.0
    log(f"   chosen retrieval strength beta = {S['beta']}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(dict(merges=bpe.merges, content=CONTENT), f)
        pickle.dump(S, f)
    log(f"Saved tuned model to {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.0f} MB)")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].barh(list(ppl), list(ppl.values()), color=["#888", "#2a7", "#37c"])
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Held-out response perplexity per BPE token (lower is better)")
    ax[0].set_title("Language modelling (response tokens only)")
    ax[1].barh(list(res), list(res.values()), color="#c63")
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Content-token F1 vs reference (higher is better)")
    ax[1].set_title("Instruction-following proxy")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "singularity_instruct_bpe.png"), dpi=140)
    return S


# ----------------------------------------------------------------- chat
def chat(S):
    st = dict(temp=S["temp"], top_p=S["top_p"], mode="blend", n=GEN_LEN, rep=S["rep"], beta=S["beta"])
    show = False
    print("\nAsk or instruct. Commands: /temp /top /len /mode /rep /beta /show /tok <text> /quit")
    print(f"Settings: {st}  (len is in BPE tokens)")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line[1:].partition(" ")
            try:
                if cmd in ("quit", "exit", "q"):
                    break
                elif cmd == "show":
                    show = not show
                    print(f"show nearest training instructions: {show}")
                    continue
                elif cmd == "tok":
                    ids_ = encode(arg)
                    print(f"{len(ids_)} tokens:", [bpe.tok_bytes[i].decode("utf-8", "replace") for i in ids_])
                    print("ids:", ids_)
                    continue
                elif cmd in ("temp", "top", "rep", "beta"):
                    st[{"top": "top_p"}.get(cmd, cmd)] = float(arg)
                elif cmd == "len":
                    st["n"] = int(arg)
                elif cmd == "mode" and arg in ("blend", "plate", "trigram"):
                    st["mode"] = arg
                else:
                    print("Unknown command or bad value.")
                    continue
                print(f"Settings: {st}")
            except ValueError:
                print("Bad value.")
            continue
        out, near = answer(S, line, st["n"], st["temp"], st["top_p"], st["mode"], st["rep"], st["beta"])
        if show:
            for i in near[:3]:
                print("  ~ similar training instruction:", detok(S["retr"].ins[i][:20]))
        print("\nbot> " + out)


def main():
    if LOAD:
        with open(MODEL_PATH, "rb") as f:
            pickle.load(f)      # tokenizer header (already loaded at import time)
            S = pickle.load(f)
    else:
        S = train_model()
    if PROMPT is not None:
        out, _ = answer(S, PROMPT, GEN_LEN, S["temp"], S["top_p"], "blend", S["rep"], S["beta"])
        print(out)
    elif "--no-chat" not in sys.argv:
        chat(S)


if __name__ == "__main__":
    main()
