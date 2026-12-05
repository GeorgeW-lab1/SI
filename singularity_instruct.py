#!/usr/bin/env python3
"""vocabpack (compact): BPE + n-gram/retrieval generator + boundary-aware validity gate. Offline, numpy only.
Gate zones: IN (supported by retrieved rows) / AT (uncertified) / BEYOND (index cannot represent request).
A generated reply is INF(p|e), never ACT; unresolved is U/POSS, not 'false'. Gate scores are uncalibrated.
Deps: numpy (required), tqdm (optional, progress bars). Usage: vocabpack.py data.jsonl --save x.pack --ask "..." | --load x.pack --chat | --eval-heldout 40
Parallel training: --workers N (default: all cores; 1 = serial). Uses processes, not threads (pure-Python hot loops are GIL-bound);
the result (merges, vocab, n-gram table) is identical for every worker count.
Two guards against self-certification (both off by default; see --independent-evidence and --transfer-check):
  1. independent evidence: the rows that steer generation (instruction-side retrieval) are never the rows that certify it
     (response-side retrieval, generation rows excluded), so 'verifiable' measures corroboration instead of echo.
  2. transfer check: an IN-BOUNDARY verdict must survive meaning-preserving-ish perturbations of the request
     (leave-one-content-word-out), otherwise it is downgraded to AT-BOUNDARY and reported as 'fragile'."""
import os, re, sys, gzip, json, math, heapq, pickle, random, socket, zlib, argparse, itertools
import multiprocessing as mp
from collections import Counter, defaultdict
import numpy as np
try: from tqdm import tqdm
except ImportError:  # tqdm is optional: without it the bars silently become plain iteration
    def tqdm(it=None, **_k): return it

U, A, END = "<|user|>\n", "<|assistant|>\n", "<|end|>"
PRETOK = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+")
ZIN, ZAT, ZBEY = "IN-BOUNDARY", "AT-BOUNDARY", "BEYOND-BOUNDARY"
THR = dict(verifiable=.5, relevant=.5, sufficient=.5, consistent=.15, representable=.8,
           clear=.5, coverage=.25, follows=.5, coherent=.6)
EVID, PROP = ("verifiable", "relevant", "sufficient", "consistent", "representable"), ("clear", "coverage", "follows", "coherent")
BEY_REL, BEY_REP, Z_CERT, SE_FLOOR = .10, .50, 1.64, .005

# ---- data: rows -> (instruction, response, meta) ----------------------------
def row_pairs(d):
    g = lambda *k: next((str(d[x]).strip() for x in k if d.get(x)), "")
    ins, out, inp = g("instruction", "prompt", "question"), g("output", "response", "answer"), g("input", "context")
    if ins and out: return [(f"{ins}\n\n{inp}" if inp else ins, out, 0)]
    res, u = [], None
    for m in d.get("conversations") or d.get("messages") or []:
        role = str(m.get("from") or m.get("role") or "").lower(); v = str(m.get("value") or m.get("content") or "").strip()
        if role in ("human", "user") and v: u = v
        elif u and v and role in ("gpt", "assistant", "bot", "model"): res.append((u, v, len(res))); u = None
    return res

def load_rows(paths):
    for p in paths:
        if os.path.isdir(p): yield from load_rows(sorted(os.path.join(p, n) for n in os.listdir(p))); continue
        with (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        if ".txt" in p[-7:]:
            rows = [{"instruction": b.split(A)[0].split(U)[-1], "output": b.split(A)[1]} for b in txt.split(END) if U in b and A in b]
        elif txt.lstrip().startswith("["): rows = json.loads(txt)
        else: rows = [json.loads(l) for l in txt.splitlines() if l.strip()]
        for r, d in enumerate(rows):
            for i, o, t in row_pairs(d) if isinstance(d, dict) else []: yield i, o, dict(src=p, row=r, turn=t, conv=f"{p}#{r}")

def split(triples, max_conv, hold, seed):
    convs = defaultdict(list)
    for t in triples: convs[t[2]["conv"]].append(t)
    keys = sorted(convs); random.Random(seed).shuffle(keys); keys = keys[:max_conv]
    nh = int(len(keys) * hold)
    flat = lambda ks: [t for k in ks for t in convs[k]]
    return flat(keys[nh:]), flat(keys[:nh])

# ---- parallel helpers -----------------------------------------------------------------
def _ctx():  # fork where it is cheap and safe (Linux); spawn elsewhere. Never forkserver (it needs socket.connect, which main() blocks).
    return mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")

def _nw(workers, n_items, per_worker):  # cap workers so each one has enough work to beat the process/IPC overhead
    return max(1, min(workers or 1, n_items // per_worker))

def _slices(xs, k):  # k contiguous, order-preserving slices (order matters for deterministic n-gram tie order)
    q, r = divmod(len(xs), k); out, i = [], 0
    for j in range(k): out.append(xs[i:i + q + (j < r)]); i += q + (j < r)
    return out

# ---- BPE + index ----------------------------------------------------------------
def _wc_job(rows):  # pretokenise a slice of rows -> chunk counts (rows are self-delimiting, so slicing doesn't change tokens)
    return Counter(PRETOK.findall("".join(f"{U}{i}\n{A}{o}\n{END}\n" for i, o in rows)))

class _BPEShard:
    """A slice of the word list. Pair counts are maintained incrementally: a merge only revisits words that contain the pair."""
    def __init__(s, words):  # words: [(tuple_of_bytes, count)]
        s.w, s.c, s.where = [list(t) for t, _ in words], [c for _, c in words], defaultdict(set)
    def counts(s):
        pc = Counter()
        for i, w in enumerate(s.w):
            for p in zip(w, w[1:]): pc[p] += s.c[i]; s.where[p].add(i)
        return pc
    def merge(s, best):  # -> {pair: count change}
        a, b = best; ab = a + b; delta = {}
        for i in s.where.pop(best, ()):
            w, c = s.w[i], s.c[i]
            for p in zip(w, w[1:]):
                delta[p] = delta.get(p, 0) - c
                if p != best: s.where[p].discard(i)
            o, j = [], 0
            while j < len(w):
                if j + 1 < len(w) and w[j] == a and w[j + 1] == b: o.append(ab); j += 2
                else: o.append(w[j]); j += 1
            s.w[i] = o
            for p in zip(o, o[1:]): delta[p] = delta.get(p, 0) + c; s.where[p].add(i)
        return {p: d for p, d in delta.items() if d}

def _bpe_worker(conn, words):
    try:
        sh = _BPEShard(words); conn.send(sh.counts())
        while (best := conn.recv()) is not None: conn.send(sh.merge(best))
    finally: conn.close()

def train_bpe(wc, n, workers=1):
    """wc: Counter of pretoken chunks. Words are sharded across worker processes; each merge is applied in parallel and only
    count deltas travel back. Ties break on (count, pair), so the merge list does not depend on the worker count."""
    words = [(tuple(bytes([b]) for b in w.encode()), c) for w, c in wc.items()]
    k = _nw(workers, len(words), 5000); shards = [words[j::k] for j in range(k)]  # strided = balanced load
    procs, conns, gc = [], [], Counter()
    if k == 1: local = _BPEShard(shards[0]); gc.update(local.counts())
    else:
        ctx = _ctx()
        for sh in shards:
            a, b = ctx.Pipe(); pr = ctx.Process(target=_bpe_worker, args=(b, sh), daemon=True); pr.start(); b.close()
            procs.append(pr); conns.append(a)
        for a in conns: gc.update(a.recv())
    heap = [(-c, p) for p, c in gc.items()]; heapq.heapify(heap); merges = []
    bar = tqdm(range(n), desc=f"BPE merges ({k} proc)" if k > 1 else "BPE merges", unit="merge")
    try:
        for _ in bar:
            while heap and gc.get(heap[0][1], 0) != -heap[0][0]: heapq.heappop(heap)  # drop stale heap entries
            if not heap or -heap[0][0] < 2: break
            cnt, best = -heap[0][0], heap[0][1]; merges.append(best)
            if hasattr(bar, "set_postfix"): bar.set_postfix(pair_count=cnt, words=len(words))
            if k == 1: deltas = [local.merge(best)]
            else:
                for a in conns: a.send(best)
                deltas = [a.recv() for a in conns]
            touched = set()
            for d in deltas:
                for p, v in d.items(): gc[p] += v; touched.add(p)
            for p in touched:
                if gc[p] > 0: heapq.heappush(heap, (-gc[p], p))
                else: del gc[p]
    finally:
        for a in conns:
            try: a.send(None)
            except (OSError, ValueError): pass
        for pr in procs: pr.join(timeout=5)
    return merges

def _enc_init(merges, vocab):
    global _ENC; _ENC = Index(merges, vocab, [], [], [], {})

def _enc_job(texts): return [_ENC.enc(t)[0] for t in texts]

def _ngram_count(items, order):  # items: [(stream, start)] -> {context tuple: Counter(next token)}
    tab = defaultdict(Counter)
    for st, b in items:
        for i in range(max(b, 1), len(st)):
            for k in range(1, min(order, i) + 1): tab[tuple(st[i - k:i])][st[i]] += 1
    return tab

def _ngram_job(a): return dict(_ngram_count(*a))

class Index:
    def __init__(s, merges, vocab, pairs, meta, heldout, info, workers=1):
        s.merges, s.vocab, s.pairs, s.meta, s.heldout, s.info = merges, vocab, pairs, meta, heldout, info
        s.rank = {m: i for i, m in enumerate(merges)}; s.lookup = {t: i for i, t in enumerate(vocab)}; s.cache = {}
        k, n = _nw(workers, len(pairs), 500), len(pairs)
        if k > 1:  # encode instructions then responses across processes; chunk order is preserved
            texts = [i for i, _ in pairs] + [o for _, o in pairs]
            with _ctx().Pool(k, _enc_init, (merges, vocab)) as pool:
                enc = [v for part in tqdm(pool.imap(_enc_job, _slices(texts, k * 8)), total=k * 8, desc=f"encode ({k} proc)") for v in part]
            s.ins, s.resp = enc[:n], enc[n:]
        else:
            s.ins = [s.enc(i)[0] for i, _ in tqdm(pairs, desc="encode instructions", unit="pair", disable=n < 500)]
            s.resp = [s.enc(o)[0] for _, o in tqdm(pairs, desc="encode responses", unit="pair", disable=n < 500)]
        s.u, s.a, s.end = s.enc(U, "")[0], s.enc(A, "")[0], s.enc(END, "")[0]
        s.streams = [s.u + i + s.a + r + s.end for i, r in zip(s.ins, s.resp)]
        s.starts = [len(s.u) + len(i) + len(s.a) for i in s.ins]  # only learn transitions INSIDE the response
    def piece(s, chunk):
        if chunk not in s.cache:
            w = [bytes([b]) for b in chunk.encode()]
            while len(w) > 1:
                r, i = min((s.rank.get(p, 1 << 60), i) for i, p in enumerate(zip(w, w[1:])))
                if r == 1 << 60: break
                w[i:i + 2] = [w[i] + w[i + 1]]
            s.cache[chunk] = w
        return s.cache[chunk]
    def enc(s, text, lead=" "):  # -> (vids, n_dropped, n_tokens): out-of-vocab drops are counted, not hidden
        toks = [t for c in PRETOK.findall(lead + text) for t in s.piece(c)]
        v = [s.lookup[t] for t in toks if t in s.lookup]
        return v, len(toks) - len(v), len(toks)
    def dec(s, vids): return b"".join(s.vocab[v] for v in vids).decode("utf-8", "replace")
    @classmethod
    def build(cls, train, held, vocab, info, workers=1):
        rows = [(i, o) for i, o, _ in train]; k = _nw(workers, len(rows), 500); wc = Counter()
        if k > 1:
            with _ctx().Pool(k) as pool:
                for part in tqdm(pool.imap(_wc_job, _slices(rows, k * 4)), total=k * 4, desc=f"pretokenize ({k} proc)"): wc.update(part)
        else: wc = _wc_job(rows)
        merges = train_bpe(wc, max(vocab - 256, 0), workers)
        tmp = cls(merges, [bytes([b]) for b in range(256)] + [a + b for a, b in merges], [], [], [], {})
        freq = Counter()
        for c, n in wc.items():
            for t in tmp.piece(c): freq[t] += n
        keep = sorted(freq, key=lambda t: -freq[t])[:vocab]
        return cls(merges, keep, rows, [m for *_, m in train], [list(h) for h in held], info, workers)
    def save(s, p):
        with gzip.open(p, "wb") as f: pickle.dump((s.merges, s.vocab, s.pairs, s.meta, s.heldout, s.info), f)
    @classmethod
    def load(cls, p, workers=1):
        with gzip.open(p, "rb") as f: return cls(*pickle.load(f), workers=workers)

# ---- retriever + generator --------------------------------------------------------
class Gen:
    def __init__(s, ix, order=4, workers=1):
        s.ix, s.order = ix, order; items = list(zip(ix.streams, ix.starts)); k = _nw(workers, len(items), 500)
        s.independent, s.xfer, s.xfer_min, s._rp, s._ridf = False, 0, .67, None, {}  # guards: set by main() / callers
        if k == 1: s.tab = _ngram_count(tqdm(items, desc="n-gram table", unit="pair", disable=len(items) < 500), order)
        else:  # shard streams in order, count in parallel, merge in order: same counts AND same Counter insertion order as serial
            s.tab = defaultdict(Counter)
            with _ctx().Pool(k) as pool:
                for part in tqdm(pool.imap(_ngram_job, [(c, order) for c in _slices(items, k)]), total=k, desc=f"n-gram table ({k} proc)"):
                    for key, cnt in part.items():
                        if key in s.tab: s.tab[key].update(cnt)
                        else: s.tab[key] = cnt
        df = Counter(v for r in ix.ins for v in set(r)); n = max(len(ix.ins), 1)
        s.content = {v for v, _ in df.most_common()[40:]}
        s.idf = defaultdict(lambda: math.log(n + 1), {v: math.log(n / (1 + c)) for v, c in df.items()})
        s.post = defaultdict(list)
        for i, r in enumerate(ix.ins):
            for v in set(r) & s.content: s.post[v].append(i)
    def top(s, q, k=8):  # generation retriever: query tokens vs INSTRUCTION tokens
        sc, tot = Counter(), sum(max(s.idf[w], 0) for w in q) + 1e-9
        for w in q:
            for i in s.post.get(w, ()): sc[i] += max(s.idf[w], 0) / tot
        return [i for i, _ in sc.most_common(k)]
    def _rpost(s):  # lazily built response-side postings: the evidence retriever's own index
        if s._rp is None:
            resp = s.ix.resp; n = max(len(resp), 1); df = Counter(v for r in resp for v in set(r))
            s._ridf = {v: math.log(n / (1 + c)) for v, c in df.items()}; s._rp = defaultdict(list)
            for i, r in enumerate(resp):
                for v in set(r) & s.content: s._rp[v].append(i)
        return s._rp
    def ev_top(s, q, exclude, k=5):  # evidence retriever: query tokens vs RESPONSE tokens, minus the generation rows
        rp = s._rpost(); sc, tot = Counter(), sum(max(s._ridf.get(w, 0), 0) for w in q) + 1e-9
        for w in q:
            for i in rp.get(w, ()):
                if i not in exclude: sc[i] += max(s._ridf.get(w, 0), 0) / tot
        return [i for i, _ in sc.most_common(k)]
    def respond(s, prompt, n=300, temperature=.8, seed=None, bias=2., gamma=0., rep=.15, obey=1.):
        ix, rng = s.ix, random.Random(seed)
        q = ix.enc(prompt)[0]; qs = {v for v in q if v in s.content}
        near = s.top(qs); boost = Counter(v for i in near for v in set(ix.resp[i]))
        ctx, out = ix.u + q + ix.a, []
        for _ in range(n):
            h = ctx + out; cnt = None
            for k in range(min(s.order, len(h)), 0, -1):
                cnt = s.tab.get(tuple(h[-k:]))
                if cnt: break
            if not cnt: break
            toks = list(cnt); w = np.array([cnt[t] for t in toks], float)
            for j, t in enumerate(toks):
                w[j] *= (1 + bias * boost[t] / max(len(near), 1)) * (1 + obey * (t in qs)) * (1 + gamma * (t in q))
                if t in out[-32:]: w[j] /= 1 + rep
            w = w ** (1 / max(temperature, 1e-3)); out.append(rng.choices(toks, w / w.sum())[0])
            if out[-len(ix.end):] == ix.end: out = out[:-len(ix.end)]; break
        return ix.dec(out).strip(), near, out

# ---- validity gate -----------------------------------------------------------------
def certify(m):
    m = np.asarray(m, float)
    if m.size == 0 or not np.isfinite(m).all(): return "ambiguous", 0., float("inf"), .5  # I/O anomaly: unresolved
    se = m.std(ddof=1) / math.sqrt(len(m)) if len(m) > 1 else float("inf")
    z = m.mean() / max(se, SE_FLOOR) if math.isfinite(se) else 0.
    return ("valid" if z > Z_CERT else "invalid" if z < -Z_CERT else "ambiguous"), float(m.mean()), se, .5 * (1 + math.erf(z / 2 ** .5))

def boundary(m, status):
    """Signed margin, 90% interval, boundary contact, and samples needed to certify (None if margin ~ 0: more data won't help)."""
    m = np.asarray(m, float)
    if m.size < 2 or not np.isfinite(m).all():
        return dict(status=status, touches_boundary=True, samples_to_certify=None, interval_90=None)
    mean, sd = float(m.mean()), float(m.std(ddof=1)); se = max(sd / math.sqrt(len(m)), SE_FLOOR)
    iv = [mean - Z_CERT * se, mean + Z_CERT * se]; touch = iv[0] <= 0 <= iv[1]
    k = max(2, math.ceil((Z_CERT * max(sd, SE_FLOOR * math.sqrt(len(m))) / abs(mean)) ** 2)) if abs(mean) > 1e-9 else None
    return dict(status=status, mean_margin=mean, interval_90=iv, touches_boundary=touch,
                samples_to_certify=k if touch and k and k <= 10000 else None)

def gate_eval(g, text, samples):
    ix = g.ix; q, nd, nt = ix.enc(text); qv = {v for v in q if v in g.content}
    near = samples[0][1]; sets = [{v for v in gv if v in g.content} for _, _, gv in samples]
    qw = sum(g.idf[w] ** 1.2 for w in qv)
    cov = lambda rows, field: [sum(g.idf[w] ** 1.2 for w in qv & set(field[i])) / (qw + 1e-9) if qv else 0. for i in rows]
    covs = cov(near, ix.ins)
    relevant, repr_ = max(covs, default=0.), 1 - nd / max(nt, 1)
    # Evidence rows. Default: the generation rows themselves (the generator is steered toward exactly what certifies it).
    # --independent-evidence: a separate response-side retriever with the generation rows excluded, so overlap = corroboration.
    ev = g.ev_top(qv, set(near)) if g.independent else near[:5]
    n_good = sum(c >= .5 for c in (cov(ev, ix.resp) if g.independent else covs))
    src = set().union(*[set(ix.resp[i]) for i in ev]) if ev else set()
    cons = float(np.mean([len(a & b) / (len(a | b) + 1e-9) for a, b in itertools.combinations(sets, 2)] or [0.]))
    E, P, det = [], [], []
    for (_, _, gv), gs in zip(samples, sets):
        nc, bg = len(gs) or 1, list(zip(gv, gv[1:]))
        e = dict(verifiable=len(gs & src) / nc if gs else 0., relevant=relevant, consistent=cons, representable=repr_,
                 sufficient=min(1., n_good / (1 + len(gv) // 60)))
        p = dict(clear=float(bool(qv)), coverage=len(gs & qv) / len(qv) if qv else 0.,
                 follows=1 - len(gs - src - qv) / nc, coherent=len(set(bg)) / len(bg) if bg else 0.)
        E.append(min(e[k] - THR[k] for k in e)); P.append(min(p[k] - THR[k] for k in p)); det.append({**e, **p})
    return E, P, det, near, n_good, relevant, repr_, nd, ev

def judge(g, text, runs, extractive=False):
    E, P, det, near, n_good, rel, rp, nd, ev = gate_eval(g, text, [(o, n, v) for o, n, v, *_ in runs])
    (es, em, *_), (ps, pm, *_) = certify(E), certify(P)
    degen = not extractive and len(runs) > 1 and len({r[0] for r in runs}) == 1  # identical samples: one observation, not evidence
    if degen: es = ps = "ambiguous"
    beyond = rp < BEY_REP or rel < BEY_REL
    zone = ZBEY if beyond else ZAT if "ambiguous" in (es, ps) or (es, ps) != ("valid", "valid") else ZIN
    crit = {k: float(np.mean([d[k] - THR[k] for d in det])) for k in THR}
    return dict(runs=runs, E=E, P=P, es=es, ps=ps, em=em, pm=pm, zone=zone, degenerate=degen, crit=crit, near=near, ev=ev,
                n_good=n_good, beyond=beyond, rp=rp, nd=nd, score=min(em, pm), best=int(np.argmax([min(a, b) for a, b in zip(E, P)])),
                satisfied=zone == ZIN and not degen)

FIX = dict(  # failing gate -> knob update (all knobs bounded, so repair is a deterministic map that halts)
    verifiable=lambda c, J: dict(bias=min(20, c("bias") + 4), temperature=max(.2, c("temperature") * .8)),
    follows=lambda c, J: dict(bias=min(20, c("bias") + 4), temperature=max(.2, c("temperature") * .8)),
    consistent=lambda c, J: dict(temperature=max(.2, c("temperature") * .7), bias=min(20, c("bias") + 2)),
    coverage=lambda c, J: dict(gamma=min(30, c("gamma") + 2), obey=min(20, max(c("obey"), 1) + .5)),
    coherent=lambda c, J: dict(rep=min(2, c("rep") + .25)),
    sufficient=lambda c, J: dict(n=max(16, min(c("n"), 60 * (2 * J["n_good"] - 1) - 1))))
UNFIXABLE = ("relevant", "clear", "representable")  # the index lacks it: knobs cannot add evidence

# ---- transfer check: does an IN-BOUNDARY verdict survive re-framing the request? ------------------------------
def perturb(g, text, m):
    """Leave-one-content-word-out variants of the request (deterministic per text). Needs >= 3 content words, otherwise
    dropping one changes the request itself and the test would measure that change, not fragility."""
    words = text.split()
    idx = [i for i, w in enumerate(words) if any(t in g.content for t in g.ix.enc(w)[0])]
    if len(idx) < 3: return []
    pick = sorted(random.Random(zlib.crc32(text.encode())).sample(idx, min(m, len(idx))))
    return [" ".join(w for j, w in enumerate(words) if j != i) for i in pick]

def _probe(g, v, make, k, over, ext, n):  # zone of one perturbed request, judged with the same knobs/mode as the original verdict
    if ext:  # original was an extractive quote: quote the perturbed request's best row and judge that
        near = g.top({w for w in g.ix.enc(v)[0] if w in g.content})
        if not near: return ZBEY
        rv = g.ix.resp[near[0]][:n]
        return judge(g, v, [(g.ix.dec(rv).strip(), near, rv)] * 2, extractive=True)["zone"]
    s = make(v)
    return judge(g, v, [s(**over) for _ in range(k)])["zone"]

def gated(g, text, sample, k=3, rounds=4, base=None, strict=False, repair=True, make=None):
    base, over, trail, tries = base or {}, {}, [], []
    seen = {()}
    for r in range(rounds + 1 if repair else 1):
        J = judge(g, text, [sample(**over) for _ in range(k)]); J["over"] = dict(over); tries.append(J)
        trail.append(f"round {r}: {J['zone']} (evidence {J['es']}, proposition {J['ps']})")
        if J["beyond"] or J["satisfied"] or not repair: break
        bad = [c for c in THR if J["crit"][c] <= 0]
        if any(c in UNFIXABLE for c in bad): trail.append("stop: unfixable by knobs: " + ",".join(c for c in bad if c in UNFIXABLE)); break
        if "sufficient" in bad and J["n_good"] < 1: trail.append("stop: no relevant example"); break
        cur = lambda key: over.get(key, base[key]); new = dict(over)
        for c in bad:
            if c in FIX: new.update(FIX[c](cur, J))
        key = tuple(sorted(new.items()))
        if key in seen: trail.append("stop: fixed point / cycle in repair knobs"); break
        seen.add(key); trail.append("repair: " + ", ".join(f"{a}={b:.2f}" for a, b in new.items() if over.get(a) != b)); over = new
    final = next((t for t in tries if t["satisfied"]), None)
    if not final and not tries[-1]["beyond"] and tries[-1]["near"] and repair:  # extractive fallback: quote a dataset row (REP)
        i = tries[-1]["near"][0]; rv = g.ix.resp[i][:base["n"]]
        J = judge(g, text, [(g.ix.dec(rv).strip(), tries[-1]["near"], rv)] * 2, extractive=True); J["extractive"] = True; tries.append(J)
        trail.append(f"extractive fallback (row #{i}): {J['zone']}"); final = J if J["satisfied"] else None
    final = final or max(tries, key=lambda t: t["score"])
    # transfer check: only an IN-BOUNDARY claim needs it; a verdict that flips under perturbation is downgraded to AT
    xf = dict(status="off")
    if g.xfer:
        xf = dict(status="not-applicable", reason="reply was not certified IN-BOUNDARY")
        if final["satisfied"]:
            vs = perturb(g, text, g.xfer) if make else []
            if not vs: xf = dict(status="untested", reason="fewer than 3 content words (or no sampler): too short to perturb without changing the request")
            else:
                zs = [_probe(g, v, make, k, final.get("over", {}), final.get("extractive", False), base.get("n", 300)) for v in vs]
                fr = sum(z == ZIN for z in zs) / len(zs)
                xf = dict(status="robust" if fr >= g.xfer_min else "fragile", fraction_in=fr, required=g.xfer_min,
                          variants=[dict(prompt=v, zone=z) for v, z in zip(vs, zs)])
                trail.append(f"transfer: {sum(z == ZIN for z in zs)}/{len(zs)} perturbed requests stay IN-BOUNDARY -> {xf['status']}")
                if xf["status"] == "fragile": final = {**final, "zone": ZAT, "satisfied": False, "fragile": True}
    out, near, gv = final["runs"][final["best"]][:3]
    ext, zone = final.get("extractive", False), final["zone"]
    mod = "U" if final["degenerate"] or zone == ZBEY else "POSS" if zone == ZAT else "REP" if ext else "INF"
    ident = lambda rows: [dict(pair=i, **{k: g.ix.meta[i].get(k) for k in ("src", "row", "turn", "conv")}) for i in rows[:5]]
    rep = dict(zone=zone, trail=trail, satisfied=final["satisfied"], representable=final["rp"],
               evidence=boundary(final["E"], final["es"]), proposition=boundary(final["P"], final["ps"]),
               source_identity=ident(near), evidence_identity=ident(final["ev"]), independent_evidence=g.independent, transfer=xf,
               claim=dict(target="LEXICAL" if ext else "SEMANTIC", modality=mod, status="SUPPORTED" if mod in ("REP", "INF") else "UNRESOLVED",
                          provenance="REP(dataset_row)" if ext else "INF(reply|retrieved_rows)", confidence_calibrated=False,
                          note="scores describe the reply; they do not constitute its validity"))
    if strict and not final["satisfied"]:
        out = "[withheld: beyond what the index can represent; a limit of the index, not evidence the request is invalid]" if zone == ZBEY \
            else "[withheld: certification did not survive rephrasing the request; not certified IN-BOUNDARY]" if final.get("fragile") \
            else "[withheld: not certified IN-BOUNDARY; add specific keywords or rephrase]"
    return out, gv, rep

# ---- held-out evaluation (TP/FP/FN/TN: gate asserts <=> IN-BOUNDARY; truth <=> reference-F1 >= threshold) ------------
def f1(a, b):
    i = len(a & b)
    return 0. if not i else 2 * i / (len(a) + len(b))

def sampler(g, prompt, cfg, seed=None):
    c = itertools.count()
    return lambda **o: g.respond(prompt, seed=random.randrange(10 ** 6) if seed is None else seed + next(c), **{**cfg, **o})

def eval_heldout(g, cfg, n, k, seed, truth=None):
    held = [h for h in g.ix.heldout if h[2].get("turn", 0) == 0]
    if not held: return print("[heldout] none: build with --holdout > 0")
    rng = random.Random(seed); items = rng.sample(held, min(n, len(held)))
    pool = [{v for v in g.ix.resp[i] if v in g.content} for i in rng.sample(range(len(g.ix.pairs)), min(300, len(g.ix.pairs)))]
    rec, null, xs = [], [], []
    for j, (ins, resp, _) in enumerate(items):
        sd = seed * 1000003 + j * 101
        _, gv, rep = gated(g, ins, sampler(g, ins, cfg, sd), k=k, rounds=1, base=cfg, repair=False,
                           make=lambda p, sd=sd: sampler(g, p, cfg, sd))
        ref = {v for v in g.ix.enc(resp)[0] if v in g.content}
        rec.append((rep["zone"], f1({v for v in gv if v in g.content}, ref))); null.append(f1(rng.choice(pool), ref)); xs.append(rep["transfer"]["status"])
    thr = truth if truth is not None else float(np.mean(null)) + .05
    for z in (ZIN, ZAT, ZBEY):
        v = [f for zz, f in rec if zz == z]; print(f"[heldout] {z:<16} n={len(v):<3} mean F1 {np.mean(v) if v else float('nan'):.3f}")
    if g.xfer: print(f"[heldout] transfer check: {dict(Counter(xs))} (fragile verdicts are counted as AT, i.e. as not asserted)")
    if g.independent: print("[heldout] evidence: independent response-side retriever, generation rows excluded")
    tp, fp = [sum(z == ZIN and (f >= thr) == t for z, f in rec) for t in (1, 0)]
    fn, tn = [sum(z != ZIN and (f >= thr) == t for z, f in rec) for t in (1, 0)]
    print(f"[heldout] null baseline F1 {np.mean(null):.3f}; truth = F1 >= {thr:.3f} (lexical-overlap proxy, not correctness)")
    print(f"[heldout] TP={tp} FP={fp} (over-attribution) FN={fn} (missed support) TN={tn} | precision "
          f"{tp / max(tp + fp, 1):.2f} recall {tp / max(tp + fn, 1):.2f} | abstaining is U, not 'false'; n={len(rec)} is rough")

# ---- CLI -------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(); a = ap.add_argument
    a("dataset", nargs="*"); a("--max-examples", type=int, default=20000); a("--holdout", type=float, default=.05)
    a("--data-seed", type=int, default=0); a("--save"); a("--load"); a("--ask", default=""); a("--chat", action="store_true")
    a("--eval-heldout", type=int, default=0); a("--truth-f1", type=float); a("--seed", type=int); a("--vocab", type=int, default=8000)
    a("--order", type=int, default=3); a("--n", type=int, default=3000); a("--temp", type=float, default=.8); a("--bias", type=float, default=.1)
    a("--gamma", type=float, default=3.5); a("--rep", type=float, default=.15); a("--obey", type=float, default=1.7)
    a("--no-gate", action="store_true"); a("--strict", action="store_true"); a("--gate-k", type=int, default=3)
    a("--gate-rounds", type=int, default=4); a("--explain", action="store_true")
    a("--independent-evidence", action="store_true",
      help="certify against rows from a separate response-side retriever, excluding the rows that steered generation")
    a("--transfer-check", type=int, nargs="?", const=3, default=0, metavar="M",
      help="re-run the gate on M leave-one-content-word-out variants of the request (default 3 when given); costs M extra gate runs")
    a("--transfer-min", type=float, default=.67, help="fraction of variants that must stay IN-BOUNDARY for the verdict to count as robust")
    a("--workers", type=int, default=0, help="training processes (0 = all cores, 1 = serial)")
    args = ap.parse_args(); workers = args.workers or os.cpu_count() or 1
    def blocked(*_a, **_k): raise RuntimeError("network access is disabled: runs fully offline")
    for nm in ("create_connection", "getaddrinfo", "gethostbyname"): setattr(socket, nm, blocked)
    socket.socket.connect = socket.socket.connect_ex = blocked
    if args.load: ix = Index.load(args.load, workers)
    else:
        if not args.dataset: ap.error("give dataset files/folders or --load")
        train, held = split(list(load_rows(args.dataset)), args.max_examples, args.holdout, args.data_seed)
        if not train: ap.error("no (instruction, response) pairs found")
        ix = Index.build(train, held, args.vocab, dict(source=args.dataset, vocab=args.vocab), workers)
        if args.save: ix.save(args.save)
    print(f"index: {len(ix.pairs):,} pairs, {len(ix.vocab)} tokens, {len(ix.heldout):,} held out", file=sys.stderr)
    g = Gen(ix, args.order, workers); cfg = dict(n=args.n, temperature=args.temp, bias=args.bias, gamma=args.gamma, rep=args.rep, obey=args.obey)
    g.independent, g.xfer, g.xfer_min = args.independent_evidence, max(args.transfer_check, 0), args.transfer_min
    def answer(q, seed):
        s = sampler(g, q, cfg, seed)
        if args.no_gate: return s()[0]
        out, _, rep = gated(g, q, s, args.gate_k, args.gate_rounds, cfg, args.strict, make=lambda p: sampler(g, p, cfg, seed))
        if args.explain: print("[gate-report]", json.dumps(rep, indent=1, default=str))
        return out
    if args.ask: print(answer(args.ask, args.seed))
    if args.eval_heldout: eval_heldout(g, cfg, args.eval_heldout, max(2, args.gate_k), args.seed or 0, args.truth_f1)
    while args.chat:
        try: q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt): break
        if q: print("bot>", answer(q, None))

if __name__ == "__main__": main()
