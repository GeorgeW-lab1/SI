#!/usr/bin/env python3
"""
Byte-level BPE whose training step is a *bytecode program* executing
transposes and dot products, plus a sparse-matrix bytecode instruction LM.

Usage:
  python bpe_vm.py train data.jsonl --vocab 4096 --out model.json
  python bpe_vm.py encode model.json "some text"
  python bpe_vm.py lm-train data.jsonl --model model.json --out lm.npz
  python bpe_vm.py generate model.json lm.npz --prompt "Write a function" --max-new 120
  python bpe_vm.py selftest
Requires: numpy, scipy
"""
import argparse
from array import array
from collections import Counter
import json
import re
import struct
import sys
import time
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


def iter_docs(path, max_docs=None):
    """Yield parsed JSON records from JSONL or a single JSON array."""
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
                yield d
        else:
            for i, line in enumerate(f):
                if max_docs and i >= max_docs:
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def iter_texts(path, max_docs=None):
    """Accepts true JSONL or a single JSON array."""
    for d in iter_docs(path, max_docs):
        yield from _walk(d)


def extract_pairs(d):
    """Yield (instruction, response) pairs from instruction/chat records."""
    if not isinstance(d, dict):
        return
    msgs = d.get("conversations") or d.get("messages")
    if isinstance(msgs, list):
        prev_user = None
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("from") or m.get("role") or "").strip().lower()
            text = str(m.get("value") or m.get("content") or "").strip()
            if not text:
                continue
            if role in ("human", "user"):
                prev_user = text
            elif role in ("gpt", "assistant", "bot", "model") and prev_user:
                yield prev_user, text
                prev_user = None
        return

    inst = str(d.get("instruction") or d.get("prompt") or d.get("question") or "").strip()
    ctx = str(d.get("input") or d.get("context") or "").strip()
    resp = str(d.get("output") or d.get("response") or d.get("answer") or d.get("completion") or "").strip()
    if inst and resp:
        full_inst = f"{inst}\n\n{ctx}".strip() if ctx else inst
        yield full_inst, resp


def iter_instruct_records(path, max_docs=None):
    """Yield ('pair', (inst, resp)) or ('text', raw_str) for each record."""
    for d in iter_docs(path, max_docs):
        pairs = list(extract_pairs(d))
        if pairs:
            for p in pairs:
                yield ("pair", p)
        else:
            for txt in _walk(d):
                if txt.strip():
                    yield ("text", txt.strip())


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


STEP = assemble([
    ("ONEHOT", 2, 0, 0),     # r2 = onehot(stream)          N x V
    ("HEAD", 3, 2, 0),       # r3 = A = r2[:-1]
    ("TAIL", 4, 2, 0),       # r4 = B = r2[1:]
    ("HEAD", 5, 1, 0),       # r5 = w[:-1]
    ("SCALE", 6, 4, 5),      # r6 = diag(w) . B
    ("TRANSPOSE", 7, 3, 0),  # r7 = A^T
    ("DOT", 8, 7, 6),        # r8 = A^T . diag(w) . B
    ("ARGMAX", 9, 8, 0),     # r9 = (a, b, count)
    ("MERGE", 0, 9, 0),      # rewrite r0/r1, append token
    ("HALT", 0, 0, 0),
])


class VM:
    def __init__(self, seq, wt, vocab):
        self.r = {0: seq, 1: wt}
        self.vocab = vocab
        self.merges = []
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
                    k = int(key.min())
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
        if x == y:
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


# -------------------------------------------- instruction LM (bytecode) ----
GEN_STEP = assemble([
    ("CTX2", 2, 0, 0),     # r2 = onehot(last-2 context)
    ("DOT", 3, 2, 10),     # r3 = r2 . T2
    ("CTX1", 4, 0, 0),     # r4 = onehot(last token)
    ("DOT", 5, 4, 11),     # r5 = r4 . T1
    ("SELECT", 6, 3, 5),   # r6 = r3 if non-empty else r5 (backoff)
    ("SAMPLE", 7, 6, 0),   # r7 = token ~ r6
    ("EMIT", 0, 7, 0),     # append r7 to history r0
    ("HALT", 0, 0, 0),
])


def count_matrix(ctx, nxt, nc, nv):
    n = len(ctx)
    ones = np.ones(n)
    A = sp.csr_matrix((ones, (np.arange(n), ctx)), shape=(n, nc))
    B = sp.csr_matrix((ones, (np.arange(n), nxt)), shape=(n, nv))
    return (A.T @ B).tocsr()


class LM:
    def __init__(self, V, T1, T2, keys):
        self.V = V
        self.INST_BOS = V
        self.RESP_BOS = V + 1
        self.EOS = V + 2
        self.A = V + 3
        self.T1, self.T2, self.keys = T1, T2, keys


def build_instruct_lm(tk, records, mode="optimal"):
    """Build order-1 and order-2 transition tables over instruction/response streams."""
    V = len(tk.vocab)
    INST_BOS, RESP_BOS, EOS = V, V + 1, V + 2
    A = V + 3
    buf = array("i")
    for kind, payload in records:
        if kind == "pair":
            inst, resp = payload
            buf.append(INST_BOS)
            buf.extend(tk.encode(inst, mode))
            buf.append(RESP_BOS)
            buf.extend(tk.encode(resp, mode))
            buf.append(EOS)
        else:
            buf.append(INST_BOS)
            buf.extend(tk.encode(payload, mode))
            buf.append(EOS)

    if len(buf) < 2:
        return LM(V, sp.csr_matrix((A, A)), sp.csr_matrix((0, A)), np.zeros(0, dtype=np.int64)), len(buf)

    s = np.frombuffer(buf, dtype=np.int32).astype(np.int64)
    a, b = s[:-1], s[1:]
    m1 = a != EOS
    T1 = count_matrix(a[m1], b[m1], A, A)

    if len(s) >= 3:
        p, c, n = s[:-2], s[1:-1], s[2:]
        m2 = (p != EOS) & (c != EOS)
        keys, inv = np.unique(p[m2] * A + c[m2], return_inverse=True)
        T2 = count_matrix(inv, n[m2], len(keys), A)
    else:
        keys = np.zeros(0, dtype=np.int64)
        T2 = sp.csr_matrix((0, A))

    return LM(V, T1, T2, keys), len(s)


def save_lm(lm, mode, path):
    a, b = lm.T1.tocoo(), lm.T2.tocoo()
    np.savez_compressed(path, V=lm.V, mode=np.array(mode), keys=lm.keys,
                        t1=np.stack([a.row, a.col]), t1d=a.data,
                        t2=np.stack([b.row, b.col]), t2d=b.data)


def load_lm(path):
    z = np.load(path)
    V = int(z["V"])
    A = V + 3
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
                if len(h) >= 2 and nc > 0:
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


def generate_response(tk, lm, mode, prompt="", max_new=100, temp=0.8, top_k=40, seed=None):
    """Condition on an instruction prompt and generate the response tokens."""
    hist = [lm.INST_BOS] + (tk.encode(prompt, mode) if prompt else []) + [lm.RESP_BOS]
    resp_start = len(hist)
    vm = GenVM(lm, hist, seed, temp, top_k, max_new)
    while not vm.halted:
        vm.run(GEN_STEP)
    resp_ids = []
    for t in hist[resp_start:]:
        if t == lm.EOS:
            break
        if t < lm.V:
            resp_ids.append(t)
    return tk.decode(resp_ids)


# ------------------------------------------------------------------ CLI ----
def save(vm, stats, path):
    json.dump({"merges": vm.merges, "stats": stats,
               "step_bytecode_hex": STEP.hex()}, open(path, "w"))


def selftest():
    pairs = [
        ("Write a function that transposes a matrix",
         "Use numpy transpose or zip(*matrix) and return the dot product."),
        ("Explain matrix dot product",
         "Multiply corresponding row and column elements and sum the products."),
    ]
    records = [("pair", (q * 2, a * 2)) for i in range(150) for q, a in pairs]
    seq, wt, stats = build_corpus(t for _, (q, a) in records for t in (q, a))
    print("stats:", stats)
    vm = train(seq, wt, 380, log=False)
    tk = Tokenizer(vm.merges)
    lm, n = build_instruct_lm(tk, records)
    r1 = generate_response(tk, lm, "optimal", "Write a function that transposes a matrix", 40, 0.8, 40, seed=1)
    r2 = generate_response(tk, lm, "optimal", "Write a function that transposes a matrix", 40, 0.8, 40, seed=1)
    r0 = generate_response(tk, lm, "optimal", "Write a function that transposes a matrix", 40, 0.0)
    assert r1 == r2 and len(r1) > 0 and len(r0) > 0
    print(f"instruct LM stream tokens: {n}\nsample (seed=1): {r1!r}\ngreedy (temp 0): {r0!r}")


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
        lm, n = build_instruct_lm(tk, iter_instruct_records(a.path, a.max_docs), a.mode)
        save_lm(lm, a.mode, a.out)
        print(f"{n:,} tokens, {len(lm.keys):,} order-2 contexts -> {a.out}")
    elif a.cmd == "generate":
        m = json.load(open(a.model))
        tk = Tokenizer([tuple(x) for x in m["merges"]])
        lm, mode = load_lm(a.lm)
        print(generate_response(tk, lm, mode, a.prompt, a.max_new, a.temp, a.top_k, a.seed))
    elif a.cmd == "encode":
        m = json.load(open(a.model))
        tk = Tokenizer([tuple(x) for x in m["merges"]])
        ids = tk.encode(a.text, a.mode)
        print(ids)
        print(tk.decode(ids))


if __name__ == "__main__":
    main()
