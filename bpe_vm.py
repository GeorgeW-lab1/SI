#!/usr/bin/env python3
"""
Byte-level BPE whose training step is a *bytecode program* executing
transposes and dot products.

Pair statistics for a byte stream s with per-position weights w are exactly
    C = A^T . diag(w) . B
with A = onehot(s[:-1]), B = onehot(s[1:]).  C[a,b] = weighted count of the
adjacent pair (a,b).  The VM runs that program, picks the argmax pair
(brute force over every pair, deterministic tie-break), merges it, repeats.

Usage:
  python bpe_vm.py train WizardLM_evol_instruct_V2_143k.jsonl --vocab 4096 --out model.json
  python bpe_vm.py encode model.json "some text"
  python bpe_vm.py lm-train WizardLM_evol_instruct_V2_143k.jsonl --model model.json --out lm.npz
  python bpe_vm.py generate model.json lm.npz --prompt "Write a function" --max-new 120
  python bpe_vm.py selftest
Requires: numpy, scipy
"""
import argparse, json, re, struct, sys, time
from collections import Counter
import numpy as np
import scipy.sparse as sp

# ---------------------------------------------------------------- data ----
PRETOK = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")


def _walk(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def iter_texts(path, max_docs=None):
    """Accepts true JSONL or the WizardLM-style single JSON array."""
    with open(path, "r", encoding="utf-8") as f:
        first = ""
        while True:
            ch = f.read(1)
            if not ch or not ch.isspace():
                first = ch
                break
        f.seek(0)
        if first == "[":
            docs = json.load(f)
            for i, d in enumerate(docs):
                if max_docs and i >= max_docs:
                    return
                yield from _walk(d)
        else:
            for i, line in enumerate(f):
                if max_docs and i >= max_docs:
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    yield from _walk(json.loads(line))
                except json.JSONDecodeError:
                    continue


def build_corpus(texts):
    """Dedupe pre-tokenised words -> (seq, weights, stats). -1 marks boundaries."""
    words = Counter()
    total = 0
    for t in texts:
        b = t.encode("utf-8")
        total += len(b)
        words.update(m.group() for m in PRETOK.finditer(b))
    n = sum(len(w) + 1 for w in words)
    seq = np.empty(n, dtype=np.int32)
    wt = np.empty(n, dtype=np.float64)
    p = 0
    for w, c in words.items():
        L = len(w)
        seq[p:p + L] = np.frombuffer(w, dtype=np.uint8)
        seq[p + L] = -1
        wt[p:p + L + 1] = c
        p += L + 1
    return seq, wt, {"raw_bytes": total, "unique_words": len(words), "stream_len": n}


# ------------------------------------------------------------- bytecode ----
FMT = "<BHHH"
SZ = struct.calcsize(FMT)
OPS = {"ONEHOT": 1, "HEAD": 2, "TAIL": 3, "SCALE": 4, "TRANSPOSE": 5,
       "DOT": 6, "ARGMAX": 7, "MERGE": 8, "HALT": 9,
       "CTX2": 10, "CTX1": 11, "SELECT": 12, "SAMPLE": 13, "EMIT": 14}
NAMES = {v: k for k, v in OPS.items()}


def assemble(prog):
    return b"".join(struct.pack(FMT, OPS[o], d, a, b) for o, d, a, b in prog)


def disassemble(code):
    out = []
    for pc in range(0, len(code), SZ):
        op, d, a, b = struct.unpack_from(FMT, code, pc)
        out.append(f"{pc:03d}  {NAMES[op]:<9} r{d}, r{a}, r{b}")
    return "\n".join(out)


# r0 = byte/token stream, r1 = weights.  One BPE step:
STEP = assemble([
    ("ONEHOT", 2, 0, 0),     # r2 = onehot(stream)          N x V  (boundary rows = 0)
    ("HEAD", 3, 2, 0),       # r3 = A = r2[:-1]
    ("TAIL", 4, 2, 0),       # r4 = B = r2[1:]
    ("HEAD", 5, 1, 0),       # r5 = w[:-1]
    ("SCALE", 6, 4, 5),      # r6 = diag(w) . B
    ("TRANSPOSE", 7, 3, 0),  # r7 = A^T
    ("DOT", 8, 7, 6),        # r8 = A^T . diag(w) . B       V x V pair counts
    ("ARGMAX", 9, 8, 0),     # r9 = (a, b, count)
    ("MERGE", 0, 9, 0),      # rewrite r0/r1, append token
    ("HALT", 0, 0, 0),
])


class VM:
    def __init__(self, seq, wt, vocab):
        self.r = {0: seq, 1: wt}
        self.vocab = vocab           # list[bytes]
        self.merges = []             # [(a, b)]
        self.halted = False
        self.min_count = 2

    def run(self, code):
        r, pc = self.r, 0
        while pc < len(code):
            op, d, a, b = struct.unpack_from(FMT, code, pc)
            pc += SZ
            name = NAMES[op]
            if name == "ONEHOT":
                s = r[a]
                idx = np.nonzero(s >= 0)[0]
                r[d] = sp.csr_matrix((np.ones(len(idx)), (idx, s[idx])),
                                     shape=(len(s), len(self.vocab)))
            elif name == "HEAD":
                r[d] = r[a][:-1]
            elif name == "TAIL":
                r[d] = r[a][1:]
            elif name == "SCALE":
                r[d] = (sp.diags(r[b]) @ r[a]).tocsr()
            elif name == "TRANSPOSE":
                r[d] = r[a].T.tocsr()
            elif name == "DOT":
                r[d] = (r[a] @ r[b]).tocoo()
            elif name == "ARGMAX":
                m = r[a]
                if m.nnz == 0:
                    r[d] = (0, 0, 0)
                else:
                    best = m.data.max()
                    K = m.shape[1]
                    sel = m.data == best
                    key = m.row[sel].astype(np.int64) * K + m.col[sel]
                    k = int(key.min())          # deterministic tie-break
                    r[d] = (k // K, k % K, int(best))
            elif name == "MERGE":
                x, y, cnt = r[a]
                if cnt < self.min_count:
                    self.halted = True
                else:
                    self._merge(x, y)
            elif name == "HALT":
                return

    def _merge(self, x, y):
        s, w = self.r[0], self.r[1]
        nxt = np.empty_like(s)
        nxt[:-1], nxt[-1] = s[1:], -1
        cand = (s == x) & (nxt == y)
        if x == y:  # overlapping runs: merge left-to-right, non-overlapping
            isx = s == x
            prev = np.empty_like(isx)
            prev[0], prev[1:] = False, isx[:-1]
            start = np.maximum.accumulate(np.where(isx & ~prev, np.arange(len(s)), 0))
            cand &= ((np.arange(len(s)) - start) % 2 == 0)
        new_id = len(self.vocab)
        self.vocab.append(self.vocab[x] + self.vocab[y])
        self.merges.append((x, y))
        s = s.copy()
        s[cand] = new_id
        drop = np.zeros(len(s), dtype=bool)
        drop[np.nonzero(cand)[0] + 1] = True
        self.r[0], self.r[1] = s[~drop], w[~drop]


# ------------------------------------------------------------- training ----
def train(seq, wt, vocab_size, log=True):
    vm = VM(seq, wt, [bytes([i]) for i in range(256)])
    t0 = time.time()
    while len(vm.vocab) < vocab_size and not vm.halted:
        vm.run(STEP)
        if log and len(vm.vocab) % 100 == 0:
            n = int(vm.r[1][vm.r[0] >= 0].sum())
            print(f"  vocab={len(vm.vocab):6d}  weighted tokens={n:,}  {time.time()-t0:.1f}s",
                  file=sys.stderr)
    return vm


# -------------------------------------------------------------- encoders ----
class Tokenizer:
    def __init__(self, merges):
        self.vocab = [bytes([i]) for i in range(256)]
        self.rank = {}
        for i, (a, b) in enumerate(merges):
            self.rank[(a, b)] = i
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.maxlen = max(len(t) for t in self.vocab)
        self._g, self._o = {}, {}

    def _greedy_word(self, w):
        if w in self._g:
            return self._g[w]
        ids = list(w)
        while len(ids) > 1:
            best = min(((self.rank.get(p, 1 << 60), i)
                        for i, p in enumerate(zip(ids, ids[1:]))))
            if best[0] == 1 << 60:
                break
            r, i = best
            ids[i:i + 2] = [256 + r]
        self._g[w] = ids
        return ids

    def _optimal_word(self, w):
        """Exact DP over ALL segmentations: fewest tokens, ties -> lowest id sum."""
        if w in self._o:
            return self._o[w]
        n = len(w)
        best = [(0, 0, None)] + [(1 << 30, 0, None)] * n
        for i in range(1, n + 1):
            for j in range(max(0, i - self.maxlen), i):
                t = self.tok2id.get(w[j:i])
                if t is None:
                    continue
                cand = (best[j][0] + 1, best[j][1] + t, j)
                if cand[:2] < best[i][:2]:
                    best[i] = cand
        out, i = [], n
        while i > 0:
            j = best[i][2]
            out.append(self.tok2id[w[j:i]])
            i = j
        out.reverse()
        self._o[w] = out
        return out

    def encode(self, text, mode="optimal"):
        f = self._optimal_word if mode == "optimal" else self._greedy_word
        ids = []
        for m in PRETOK.finditer(text.encode("utf-8")):
            ids.extend(f(m.group()))
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


# ------------------------------------------------- generation (token LM) ----
# Next-token statistics are again A^T . B:  A = onehot(context), B = onehot(next).
# Order-2 contexts (pairs) with order-1 backoff.  BOS/EOS are extra symbols.
GEN_STEP = assemble([
    ("CTX2", 2, 0, 0),     # r2 = onehot(last-2 context) or empty   (1 x C2)
    ("DOT", 3, 2, 10),     # r3 = r2 . T2                           (1 x A)
    ("CTX1", 4, 0, 0),     # r4 = onehot(last token)                (1 x A)
    ("DOT", 5, 4, 11),     # r5 = r4 . T1
    ("SELECT", 6, 3, 5),   # r6 = r3 if it has mass else r5  (backoff)
    ("SAMPLE", 7, 6, 0),   # r7 = token ~ r6 (temperature / top-k)
    ("EMIT", 0, 7, 0),     # append r7 to history r0; halt on EOS / length
    ("HALT", 0, 0, 0),
])


def count_matrix(ctx, nxt, nc, nv):
    """C = A^T . B  (context -> next-token counts)."""
    n = len(ctx)
    ones = np.ones(n)
    A = sp.csr_matrix((ones, (np.arange(n), ctx)), shape=(n, nc))
    B = sp.csr_matrix((ones, (np.arange(n), nxt)), shape=(n, nv))
    return (A.T @ B).tocsr()


class LM:
    def __init__(self, V, T1, T2, keys):
        self.V, self.A = V, V + 2
        self.BOS, self.EOS = V, V + 1
        self.T1, self.T2, self.keys = T1, T2, keys


def build_lm(tk, texts, mode="optimal"):
    from array import array
    V = len(tk.vocab)
    A, BOS, EOS = V + 2, V, V + 1
    buf = array("i")
    for t in texts:
        buf.append(BOS)
        buf.extend(tk.encode(t, mode))
        buf.append(EOS)
    s = np.frombuffer(buf, dtype=np.int32).astype(np.int64)
    a, b = s[:-1], s[1:]
    m = a != EOS
    T1 = count_matrix(a[m], b[m], A, A)
    p, c, n = s[:-2], s[1:-1], s[2:]
    m = (p != EOS) & (c != EOS)
    keys, inv = np.unique(p[m] * A + c[m], return_inverse=True)
    T2 = count_matrix(inv, n[m], len(keys), A)
    return LM(V, T1, T2, keys), len(s)


def save_lm(lm, mode, path):
    a, b = lm.T1.tocoo(), lm.T2.tocoo()
    np.savez_compressed(path, V=lm.V, mode=np.array(mode), keys=lm.keys,
                        t1=np.stack([a.row, a.col]), t1d=a.data,
                        t2=np.stack([b.row, b.col]), t2d=b.data)


def load_lm(path):
    z = np.load(path)
    V = int(z["V"])
    A = V + 2
    T1 = sp.coo_matrix((z["t1d"], tuple(z["t1"])), shape=(A, A)).tocsr()
    T2 = sp.coo_matrix((z["t2d"], tuple(z["t2"])), shape=(len(z["keys"]), A)).tocsr()
    return LM(V, T1, T2, z["keys"]), str(z["mode"])


class GenVM:
    def __init__(self, lm, hist, seed=None, temp=0.8, top_k=40, max_new=100):
        self.lm, self.rng = lm, np.random.default_rng(seed)
        self.temp, self.top_k, self.max_new = temp, top_k, max_new
        self.new, self.halted = 0, False
        self.r = {0: hist, 10: lm.T2, 11: lm.T1}

    def run(self, code):
        r, lm, pc = self.r, self.lm, 0
        while pc < len(code):
            op, d, a, b = struct.unpack_from(FMT, code, pc)
            pc += SZ
            name = NAMES[op]
            if name == "CTX2":
                h, nc = r[a], lm.T2.shape[0]
                row = sp.csr_matrix((1, nc))
                if len(h) >= 2:
                    key = h[-2] * lm.A + h[-1]
                    i = int(np.searchsorted(lm.keys, key))
                    if i < len(lm.keys) and lm.keys[i] == key:
                        row = sp.csr_matrix(([1.0], ([0], [i])), shape=(1, nc))
                r[d] = row
            elif name == "CTX1":
                r[d] = sp.csr_matrix(([1.0], ([0], [r[a][-1]])), shape=(1, lm.A))
            elif name == "DOT":
                r[d] = (r[a] @ r[b]).tocsr()
            elif name == "SELECT":
                r[d] = r[a] if r[a].nnz > 0 else r[b]
            elif name == "SAMPLE":
                m = r[a]
                if m.nnz == 0:
                    r[d] = lm.EOS
                    continue
                cols, cnt = m.indices, m.data
                if self.top_k and len(cols) > self.top_k:
                    idx = np.argpartition(-cnt, self.top_k - 1)[:self.top_k]
                    cols, cnt = cols[idx], cnt[idx]
                if self.temp <= 0:
                    j = np.lexsort((cols, -cnt))[0]
                    r[d] = int(cols[j])
                else:
                    p = cnt ** (1.0 / self.temp)
                    r[d] = int(self.rng.choice(cols, p=p / p.sum()))
            elif name == "EMIT":
                tok = r[a]
                r[d].append(tok)
                self.new += 1
                if tok == lm.EOS or self.new >= self.max_new:
                    self.halted = True
            elif name == "HALT":
                return


def generate(tk, lm, mode, prompt="", max_new=100, temp=0.8, top_k=40, seed=None):
    hist = [lm.BOS] + (tk.encode(prompt, mode) if prompt else [])
    vm = GenVM(lm, hist, seed, temp, top_k, max_new)
    while not vm.halted:
        vm.run(GEN_STEP)
    return tk.decode([t for t in hist if t < lm.V])


# ------------------------------------------------------------------ CLI ----
def save(vm, stats, path):
    json.dump({"merges": vm.merges, "stats": stats,
               "step_bytecode_hex": STEP.hex()}, open(path, "w"))


def selftest():
    base = ("The quick brown fox jumps over the lazy dog. Evolve the instruction: "
            "write a function that transposes a matrix and returns the dot product. ")
    texts = [base * 3 + f" sample {i} " + "matrix transpose dot " * (i % 5) for i in range(300)]
    seq, wt, stats = build_corpus(texts)
    print("stats:", stats)
    print("STEP bytecode:\n" + disassemble(STEP))
    vm = train(seq, wt, 400, log=False)
    tk = Tokenizer(vm.merges)
    sample = "Write a function that transposes a matrix, then the dot product."
    g, o = tk.encode(sample, "greedy"), tk.encode(sample, "optimal")
    assert tk.decode(g) == sample and tk.decode(o) == sample
    print(f"merges learned: {len(vm.merges)}  greedy tokens: {len(g)}  optimal tokens: {len(o)}")
    assert len(o) <= len(g)
    print("roundtrip OK")
    lm, n = build_lm(tk, texts)
    o1 = generate(tk, lm, "optimal", "Write a function", 40, 0.8, 40, seed=1)
    o2 = generate(tk, lm, "optimal", "Write a function", 40, 0.8, 40, seed=1)
    o0 = generate(tk, lm, "optimal", "Write a function", 40, 0.0)
    assert o1 == o2 and o1.startswith("Write a function") and len(o0) > 16
    print("GEN_STEP bytecode:\n" + disassemble(GEN_STEP))
    print(f"LM stream tokens: {n}\nsample (seed=1): {o1!r}\ngreedy (temp 0): {o0!r}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("path")
    t.add_argument("--vocab", type=int, default=4096)
    t.add_argument("--max-docs", type=int, default=None)
    t.add_argument("--out", default="model.json")
    e = sub.add_parser("encode")
    e.add_argument("model")
    e.add_argument("text")
    e.add_argument("--mode", choices=["optimal", "greedy"], default="optimal")
    l = sub.add_parser("lm-train")
    l.add_argument("path")
    l.add_argument("--model", required=True)
    l.add_argument("--max-docs", type=int, default=None)
    l.add_argument("--mode", choices=["optimal", "greedy"], default="optimal")
    l.add_argument("--out", default="lm.npz")
    g = sub.add_parser("generate")
    g.add_argument("model")
    g.add_argument("lm")
    g.add_argument("--prompt", default="")
    g.add_argument("--max-new", type=int, default=100)
    g.add_argument("--temp", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=40)
    g.add_argument("--seed", type=int, default=None)
    sub.add_parser("selftest")
    a = ap.parse_args()

    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "train":
        seq, wt, stats = build_corpus(iter_texts(a.path, a.max_docs))
        print(stats, file=sys.stderr)
        vm = train(seq, wt, a.vocab)
        save(vm, stats, a.out)
        print(f"saved {len(vm.merges)} merges -> {a.out}")
    elif a.cmd == "lm-train":
        m = json.load(open(a.model))
        tk = Tokenizer([tuple(x) for x in m["merges"]])
        lm, n = build_lm(tk, iter_texts(a.path, a.max_docs), a.mode)
        save_lm(lm, a.mode, a.out)
        print(f"{n:,} tokens, {len(lm.keys):,} order-2 contexts -> {a.out}")
    elif a.cmd == "generate":
        m = json.load(open(a.model))
        tk = Tokenizer([tuple(x) for x in m["merges"]])
        lm, mode = load_lm(a.lm)
        print(generate(tk, lm, mode, a.prompt, a.max_new, a.temp, a.top_k, a.seed))
    elif a.cmd == "encode":
        m = json.load(open(a.model))
        tk = Tokenizer([tuple(x) for x in m["merges"]])
        ids = tk.encode(a.text, a.mode)
        print(ids)
        print(tk.decode(ids))


if __name__ == "__main__":
    main()
