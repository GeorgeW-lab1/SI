"""
Singularity Computer - Tuned Instruct Model (BPE tokenizer, large-dataset edition) + TERAFOLD ANCHOR BITS
(log-space generation: tokens are sorted by log-score and turned into probabilities with exp(log()))
=========================================================================================================
Usage
  python singularity_bpe_terafold.py                  # no file given: auto-downloads WizardLM Evol-Instruct V2
                                                      #   (WizardLMTeam/WizardLM_evol_instruct_V2_196k, ~375 MB)
  python singularity_bpe_terafold.py big.jsonl        # train on a large file (JSON / JSONL / .gz)
  python singularity_bpe_terafold.py a.jsonl b.json folder/    # several files or a folder
  python singularity_bpe_terafold.py --prompt "Explain gravity."

Terafold anchor bits
  Instead of ONE anchor bit b0, every conversation carries a vector of K one-bit representations
  B in {+1,-1}^K (default K = 40, so 2^40 = 1,099,511,627,776 ~ 1.1 tera joint patterns), derived once
  from the first prompt (t0) and held fixed for the whole conversation:
    * bits 0..7  : SEMANTIC predicates  constraint | question | code | list | math | creative | short | explain
                   (these gate generation: copy / retrieval / keyword-obedience / repetition / temperature)
    * bits 8..K-1: SIGNATURE bits - a SimHash of the prompt's content words, one bit per random hyperplane.
  B is injected into the reservoir on EVERY step (Wb @ B) and appended to the head's instruction-context
  vector. The log-blend weight (plate vs 4-gram) is recompiled per semantic bit: a small table
  alpha_tab[bit, state] is fitted on held-out data and averaged over the active bits at generation time.

Large-data pipeline
  * STREAMING reader: JSONL, big JSON arrays and .gz are parsed incrementally.
  * Two passes: (1) reservoir-sample examples to LEARN the byte-level BPE merges,
    (2) stream every example through the tokenizer in PARALLEL worker processes.
  * Tokenised data is CACHED to singularity_tokens_<hash>.npz (use --retokenize to force it).

Flags
  --bits K             number of one-bit anchors (default 40, min 8, max 264). First 8 are semantic.
  --max-examples N     random subset of N examples (reservoir sampled); 0 = use everything
  --vocab N            BPE vocab size (default 4096; max 32000 because token ids are stored as int16)
  --workers N          tokenizer processes (default: min(8, CPUs))
  --ngram-tokens N     max training tokens for the 4-gram LM (default 30,000,000; 0 = all)
  --plate-tokens N     tokens that drive the reservoir (default 250,000)
  --obey X             keyword obedience strength (default 1.0; 0 = off)
  --ctx N              chat context window in BPE tokens (default 512; 0 = no memory)
  --retokenize / --retrain / --fast / --no-chat / --prompt TEXT / --len N
"""
import os
import re
import sys
import json
import gzip
import time
import random
import pickle
import hashlib
import numpy as np
from functools import lru_cache
from collections import Counter, defaultdict, deque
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
GEN_LEN = int(flag("--len", 1000))
MAX_EX = int(flag("--max-examples", 0 if FAST else 50000))
PLATE_TOK = int(flag("--plate-tokens", 5000 if FAST else 250000))
VOCAB_SIZE = max(300, min(32000, int(flag("--vocab", 1000 if FAST else 4096))))   # int16 ids
WORKERS = int(flag("--workers", min(8, os.cpu_count() or 1)))
NGRAM_TOK = int(flag("--ngram-tokens", 5000 if FAST else 30_000_000))
CTX_TOK = int(flag("--ctx", 128 if FAST else 512))
OBEY = float(flag("--obey", 1.0))
N_SEM = 8                                            # semantic bits come first
BITS = max(N_SEM, min(N_SEM + 256, int(flag("--bits", 40))))   # signature bits <= 256
PPMI_TOK = 20_000 if FAST else 1_000_000
BPE_SAMPLE = 3000 if FAST else 30000
VALUE_FLAGS = ("--prompt", "--len", "--max-examples", "--plate-tokens", "--vocab", "--workers",
               "--ngram-tokens", "--ctx", "--obey", "--bits")
ARGS = [a for i, a in enumerate(sys.argv) if i > 0 and not a.startswith("--")
        and sys.argv[i - 1] not in VALUE_FLAGS]

# Special tokens occupy ids 0..4; raw bytes occupy NS..NS+255; learned merges follow.
SPECIAL = ["<unk>", "<user>", "<bot>", "<end>", "<pad>"]
UNK, USER, BOT, END, PAD = range(5)
NS = 8
N_BYTES = 256
MODEL_PATH = os.path.join(HERE, "singularity_instruct_bpe_terafold.pkl")
LOAD = os.path.exists(MODEL_PATH) and "--retrain" not in sys.argv
URLS = [
    # default: official WizardLM Evol-Instruct V2 (143k examples, ~375 MB, MIT, public, ShareGPT-style JSON array)
    "https://huggingface.co/datasets/WizardLMTeam/WizardLM_evol_instruct_V2_196k/resolve/main/WizardLM_evol_instruct_V2_143k.json",
    # small fallbacks (~45 MB)
    "https://huggingface.co/datasets/llm-wizard/alpaca-gpt4-data/resolve/main/data/alpaca_gpt4_data.json",
    "https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/main/data/alpaca_gpt4_data.json",
]
DEFAULT_FILE = URLS[0].rsplit("/", 1)[-1]

# --------------------------------------------------------------- BPE tokenizer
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
        self.merges = [tuple(int(x) for x in m) for m in merges]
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
        if len(self.cache) > 400_000:      # bound memory on huge corpora
            self.cache.clear()
        self.cache[chunk] = r
        return r

    def encode(self, text):
        ids = []
        for chunk in PRETOK.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        return b"".join(self.tok_bytes[i] for i in ids if i >= NS).decode("utf-8", errors="replace")


bpe = None
V = 0
CONTENT = None
PUNCT_IDS = None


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
    """Text -> ids. A dummy leading space makes the first word tokenise like every other word."""
    return bpe.encode(" " + text)


def detok(ids):
    return bpe.decode(ids).lstrip(" ")


# ------------------------------------------------- parallel tokenisation workers
_WBPE = None


def _init_worker(merges):
    global _WBPE
    _WBPE = BPE(merges)


def _enc_batch(batch, tok=None):
    tok = tok if tok is not None else _WBPE
    out = []
    for a, b in batch:
        ta, tb = tok.encode(" " + a), tok.encode(" " + b)
        if 2 <= len(ta) <= 200 and 3 <= len(tb) <= 420:
            out.append((np.array(ta, np.int32), np.array(tb, np.int32)))
    return out


def encode_stream(pairs, workers, batch=256):
    """Yield (ins_ids, resp_ids) for every example, tokenising in worker processes.
    Only a bounded window of batches is in flight, so memory stays flat on huge inputs."""
    def batches():
        buf = []
        for p in pairs:
            buf.append(p)
            if len(buf) >= batch:
                yield buf
                buf = []
        if buf:
            yield buf

    if workers <= 1:
        for bt in batches():
            yield from _enc_batch(bt, bpe)
        return
    from multiprocessing import Pool
    with Pool(workers, initializer=_init_worker, initargs=(bpe.merges,)) as pool:
        pending = deque()
        for bt in batches():
            pending.append(pool.apply_async(_enc_batch, (bt,)))
            if len(pending) >= workers * 3:
                yield from pending.popleft().get()
        while pending:
            yield from pending.popleft().get()


# ------------------------------------------------------------- streaming dataset
def _iter_json_array(f):
    """Incrementally yield the elements of a (possibly huge) top-level JSON array."""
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


def _opener(path):
    return gzip.open if path.endswith(".gz") else open


def iter_records(path):
    op = _opener(path)
    with op(path, "rt", encoding="utf-8", errors="ignore") as f:
        head = f.read(4096).lstrip()
    kind = "array" if head.startswith("[") else "lines"
    n = 0
    with op(path, "rt", encoding="utf-8", errors="ignore") as f:
        if kind == "array":
            for obj in _iter_json_array(f):
                n += 1
                yield obj
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n += 1
                yield obj
    if n == 0:   # e.g. a pretty-printed {"data": [...]} file: fall back to loading it whole
        with op(path, "rt", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        yield from data


def rec_to_pair(d):
    """Alpaca-style or chat-style record -> (instruction_text, response_text)."""
    if not isinstance(d, dict):
        return None
    g = lambda *ks: next((str(d[k]) for k in ks if d.get(k)), "")
    ins = g("instruction", "prompt", "question", "query")
    out = g("output", "response", "answer", "completion")
    if ins and out:
        inp = g("input", "context")
        return ins + ("\n\n" + inp if inp else ""), out
    msgs = d.get("conversations") or d.get("messages") or d.get("conversation")
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except json.JSONDecodeError:
            msgs = None
    if isinstance(msgs, list):
        u = a = None
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("from") or m.get("role") or "").lower()
            text = m.get("value") if m.get("value") is not None else m.get("content")
            if not text:
                continue
            if u is None and role in ("human", "user"):
                u = str(text)
            elif u is not None and role in ("gpt", "assistant", "bot", "model"):
                a = str(text)
                break
        if u and a:
            return u, a
    return None


def iter_pairs(paths):
    n = 0
    for p in paths:
        for rec in iter_records(p):
            pr = rec_to_pair(rec)
            if pr and 4 <= len(pr[0]) <= 1000 and 8 <= len(pr[1]) <= 2200:
                n += 1
                if n % 100000 == 0:
                    log(f"   read {n:,} usable examples")
                yield pr


def reservoir(it, k, seed=0):
    r, out = random.Random(seed), []
    for n, x in enumerate(it):
        if n < k:
            out.append(x)
        else:
            j = r.randint(0, n)
            if j < k:
                out[j] = x
    return out


def download(url):
    """Stream a URL to disk next to this script. Returns the path, or None on failure."""
    import urllib.request
    dest = os.path.join(HERE, url.rsplit("/", 1)[-1])
    tmp = dest + ".part"          # incomplete downloads are never mistaken for the dataset
    try:
        log(f"Downloading dataset: {url}")
        headers = {"User-Agent": "Mozilla/5.0"}
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if tok and "huggingface.co" in url:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done, next_log = 0, 50 << 20
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if done >= next_log:
                    pct = f" ({100 * done / total:.0f}%)" if total else ""
                    log(f"   {done / 1e6:.0f} MB{pct}")
                    next_log += 50 << 20
        os.replace(tmp, dest)
        log(f"Saved {os.path.getsize(dest) / 1e6:.1f} MB to {dest}")
        return dest
    except Exception as e:
        log(f"  failed ({e})")
        if "401" in str(e) or "403" in str(e):
            log("  (private/gated repo? set a Hugging Face token: export HF_TOKEN=hf_...  then re-run)")
        if os.path.exists(tmp):
            os.remove(tmp)
        return None


def find_dataset():
    # 1) files / folders given on the command line
    paths = []
    for p in ARGS:
        if os.path.isdir(p):
            paths += sorted(os.path.join(p, n) for n in os.listdir(p)
                            if n.endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz")))
        elif os.path.exists(p):
            paths.append(p)
    if paths:
        return paths
    # 2) the default WizardLM file if already downloaded, else download it
    default = os.path.join(HERE, DEFAULT_FILE)
    if os.path.exists(default) and os.path.getsize(default) > 0:
        return [default]
    got = download(URLS[0])
    if got:
        return [got]
    # 3) only if that failed: any older local dataset, then the small fallback URLs
    for name in ("alpaca_gpt4_data.json", "instruct.json", "instruct.jsonl"):
        p = os.path.join(HERE, name)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            log(f"WARNING: could not get the WizardLM dataset; falling back to local {name}")
            return [p]
    for url in URLS[1:]:
        got = download(url)
        if got:
            log("WARNING: using the small Alpaca fallback dataset")
            return [got]
    sys.exit("No dataset found. Pass a .json/.jsonl file: python singularity_bpe_terafold.py data.jsonl")


def _split(flat, lens):
    off = np.concatenate([[0], np.cumsum(lens)])
    return [flat[off[i]:off[i + 1]] for i in range(len(lens))]


def prepare_data():
    paths = find_dataset()
    total_mb = sum(os.path.getsize(p) for p in paths) / 1e6
    log(f"Dataset: {len(paths)} file(s), {total_mb:.0f} MB")
    tag = hashlib.md5(json.dumps([[p, os.path.getsize(p)] for p in paths] + [MAX_EX, VOCAB_SIZE]).encode()).hexdigest()[:10]
    cache = os.path.join(HERE, f"singularity_tokens_{tag}.npz")

    if os.path.exists(cache) and "--retokenize" not in sys.argv:
        log(f"Loading cached tokens: {cache}")
        z = np.load(cache)
        set_vocab(BPE(z["merges"].reshape(-1, 2)), z["content"].astype(bool))
        ins_list, resp_list = _split(z["ins"], z["ilen"]), _split(z["resp"], z["rlen"])
    else:
        if MAX_EX:
            log(f"Reservoir-sampling {MAX_EX:,} examples")
            ex = reservoir(iter_pairs(paths), MAX_EX)
            sample, pairs_iter = ex, (lambda: iter(ex))
        else:
            log(f"Pass 1: sampling {BPE_SAMPLE:,} examples to learn the tokenizer")
            sample = reservoir(iter_pairs(paths), BPE_SAMPLE)
            pairs_iter = lambda: iter_pairs(paths)
        if len(sample) < 200:
            sys.exit(f"Only {len(sample)} usable examples found; need at least 200.")

        texts, chars = [], 0
        for a, b in sample:
            texts += [a, b]
            chars += len(a) + len(b)
            if chars > 8_000_000:
                break
        set_vocab(BPE.train(texts, VOCAB_SIZE - NS - N_BYTES))
        del texts, sample
        log(f"BPE vocab {V} ({len(bpe.merges)} merges)")

        log(f"Pass 2: tokenising everything with {WORKERS} worker(s)")
        ins_list, resp_list = [], []
        for ta, tb in encode_stream(pairs_iter(), WORKERS):
            ins_list.append(ta)
            resp_list.append(tb)
            if len(ins_list) % 50000 == 0:
                log(f"   tokenised {len(ins_list):,} examples")
        if len(ins_list) < 200:
            sys.exit(f"Only {len(ins_list)} usable examples after length filtering; need at least 200.")

        perm = np.random.default_rng(0).permutation(len(ins_list))
        ins_list = [ins_list[i] for i in perm]
        resp_list = [resp_list[i] for i in perm]

        counts = np.bincount(np.concatenate(ins_list + resp_list), minlength=V)
        CONTENT[:] = build_content_mask(counts)
        np.savez(cache, ins=np.concatenate(ins_list), ilen=np.array([len(x) for x in ins_list]),
                 resp=np.concatenate(resp_list), rlen=np.array([len(x) for x in resp_list]),
                 merges=np.array(bpe.merges, np.int32).reshape(-1, 2), content=CONTENT)
        log(f"Cached tokens to {cache}")

    ntok = sum(len(x) for x in ins_list) + sum(len(x) for x in resp_list)
    log(f"{len(ins_list):,} examples | {ntok / 1e6:.1f}M tokens | "
        f"avg {np.mean([len(x) for x in resp_list[:20000]]):.0f} tokens/response | "
        f"{int(CONTENT.sum())} content tokens")

    n_hold = min(600, max(40, len(ins_list) // 50))
    split = len(ins_list) - 2 * n_hold
    parts = lambda lo, hi: (ins_list[lo:hi], resp_list[lo:hi])
    return dict(train=parts(0, split), val=parts(split, split + n_hold),
                test=parts(split + n_hold, len(ins_list)))


def stream_of(ins, resp, limit=None, return_mask=False):
    """Builds token stream and optional boolean mask where True = position whose NEXT token is a response token."""
    out, masks, n = [], [], 0
    for a, b in zip(ins, resp):
        seq = np.concatenate([[USER], a, [BOT], b, [END]]).astype(np.int16)
        out.append(seq)
        if return_mask:
            m = np.zeros(len(seq), dtype=bool)
            m[1 + len(a):-1] = True
            masks.append(m)
        n += len(seq)
        if limit and n >= limit:
            break
    full_seq = np.concatenate(out)
    if return_mask:
        return full_seq, np.concatenate(masks)
    return full_seq


DATA = None


# ---------------------------------------------------------- components
def softmax(z):
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def build_ppmi_embeddings(ids, dim=96, window=4):
    """PPMI + (randomised) SVD token embeddings so related tokens drive similar reservoir trajectories."""
    log(f"Building {dim}-d PPMI semantic token codes from {len(ids):,} tokens...")
    ids = ids.astype(np.int64)
    C = np.zeros((V, V), dtype=np.float32)
    flat = C.reshape(-1)                                    # view
    for shift in range(1, window + 1):
        w = 1.0 / shift
        u, c = np.unique(ids[:-shift] * V + ids[shift:], return_counts=True)
        flat[u] += (w * c).astype(np.float32)
    C += C.T                                                # symmetric window
    total = float(C.sum(dtype=np.float64)) + 1e-9
    row_sum = C.sum(axis=1, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-9
    col_sum = C.sum(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-9
    pmi = np.log(np.maximum((C * total) / (row_sum * col_sum), 1.0)).astype(np.float32)
    del C, flat
    # randomised SVD (cheap for any V; pmi is V x V)
    k = min(dim + 10, V)
    Q, _ = np.linalg.qr(pmi @ np.random.default_rng(0).normal(size=(V, k)).astype(np.float32))
    for _ in range(2):
        Q, _ = np.linalg.qr(pmi.T @ Q)
        Q, _ = np.linalg.qr(pmi @ Q)
    Ub, S, _ = np.linalg.svd(Q.T @ pmi, full_matrices=False)
    U = Q @ Ub
    emb = U[:, :dim] * np.sqrt(S[:dim])
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
    emb = (emb / norms) * np.sqrt(dim)
    return emb.astype(np.float32)


class NGram4:
    """Interpolated 4-gram LM with backoff. On very large streams, singleton 4-grams are pruned."""

    def __init__(self, ids, k2=4.0, k3=8.0, k4=12.0, prune_over=20_000_000):
        self.k2, self.k3, self.k4 = k2, k3, k4
        ids = ids.astype(np.int64)                           # int64: V^4 overflows int16/int32
        cnt = np.bincount(ids, minlength=V).astype(np.float64) + 0.01
        self.uni = cnt / cnt.sum()
        self.keys2, self.c2 = np.unique(ids[:-1] * V + ids[1:], return_counts=True)
        self.keys3, self.c3 = np.unique((ids[:-2] * V + ids[1:-1]) * V + ids[2:], return_counts=True)
        self.keys4, self.c4 = np.unique(((ids[:-3] * V + ids[1:-2]) * V + ids[2:-1]) * V + ids[3:],
                                        return_counts=True)
        if len(ids) > prune_over:
            keep = self.c4 >= 2
            log(f"   pruning singleton 4-grams: {len(self.c4):,} -> {int(keep.sum()):,}")
            self.keys4, self.c4 = self.keys4[keep], self.c4[keep]

    def _slice(self, keys, counts, ctx):
        lo = np.searchsorted(keys, ctx * V)
        hi = np.searchsorted(keys, (ctx + 1) * V)
        return keys[lo:hi] - ctx * V, counts[lo:hi]

    def _mix(self, base, words, counts, k):
        tot = counts.sum()
        if tot <= 0:
            return base
        a = tot / (tot + k)
        q = (1.0 - a) * base
        q[words] += a * counts / tot
        return q

    def probs(self, w0, w1, w2):
        q = self.uni
        w, c = self._slice(self.keys2, self.c2, int(w2))
        q = self._mix(q, w, c, self.k2)
        ctx2 = int(w1) * V + int(w2)
        w, c = self._slice(self.keys3, self.c3, ctx2)
        q = self._mix(q, w, c, self.k3)
        ctx3 = (int(w0) * V + int(w1)) * V + int(w2)
        w, c = self._slice(self.keys4, self.c4, ctx3)
        q = self._mix(q, w, c, self.k4)
        return q

    def matrix(self, seq, indices):
        return np.stack([
            self.probs(seq[max(0, t - 2)], seq[max(0, t - 1)], seq[t])
            for t in indices
        ]).astype(np.float32)


class Plate:
    """Multi-timescale Echo State Reservoir with nonlinear quadratic readout.
    K non-decaying ANCHOR channels: the one-bit vector B in {+1,-1}^K is projected by Wb (n x K)
    and added to the pre-activation of every electrode on every step."""

    def __init__(self, n, code_mat, noise=0.02, rho=0.98, in_scale=0.85, leak_lo=0.06, leak_hi=0.85, seed=0,
                 n_bits=BITS):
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
        self.Wb = (r.normal(size=(n, n_bits)) * (0.8 / np.sqrt(n_bits))).astype(np.float32)
        self.inp = (code_mat @ self.Win.T).astype(np.float32)      # (V, n): per-token input drive, precomputed
        self.n, self.noise, self.n_bits = n, noise, n_bits

    def step(self, x, w, pb=0.0):
        """pb = Wb @ B, precomputed once per conversation / example (the bit never changes)."""
        pre = self.W @ x + self.inp[w] + self.bias + pb
        return ((1.0 - self.leak) * x + self.leak * np.tanh(pre)).astype(np.float32)

    def readout(self, x, w):
        return np.concatenate([x, x * x, self.code[w]])

    def feats(self, seq, bits, keep=None):
        """bits: (len(seq), K) per-token anchor vectors (constant within an example).
        keep: optional sorted index array - only those rows are returned (saves a lot of memory)."""
        x = np.zeros(self.n, np.float32)
        d_code = self.code.shape[1]
        keep = np.arange(len(seq)) if keep is None else np.asarray(keep)
        pos = -np.ones(len(seq), np.int64)
        pos[keep] = np.arange(len(keep))
        F = np.zeros((len(keep), 2 * self.n + d_code), np.float32)
        prev, pb = None, 0.0
        for t in range(len(seq)):
            b = bits[t]
            if prev is None or not np.array_equal(b, prev):
                pb, prev = self.Wb @ b, b
            x = self.step(x, seq[t], pb)
            p = pos[t]
            if p >= 0:
                xn = x + self.noise * rng.normal(size=self.n).astype(np.float32)
                F[p, :self.n] = xn
                F[p, self.n:2 * self.n] = xn * xn
                F[p, 2 * self.n:] = self.code[seq[t]]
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
    """Perplexity of the rows of P (N x V probabilities) on targets y."""
    return float(np.exp(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12))))


class Retriever:
    """TF-IDF-style nearest-instruction index. Data is stored as flat arrays + offsets so it
    pickles quickly even with hundreds of thousands of examples."""

    def __init__(self, ins_list, resp_list):
        N = len(ins_list)
        lens = np.array([len(a) for a in ins_list])
        rl = np.array([len(b) for b in resp_list])
        self.ins_flat = np.concatenate(ins_list).astype(np.int32)
        self.ins_off = np.concatenate([[0], np.cumsum(lens)])
        self.resp_flat = np.concatenate(resp_list).astype(np.int32)
        self.resp_off = np.concatenate([[0], np.cumsum(rl)])
        ex = np.repeat(np.arange(N), lens)
        pairs = np.unique(self.ins_flat.astype(np.int64) * N + ex)      # int64: avoids overflow
        del ex
        w, self.ex = pairs // N, (pairs % N).astype(np.int32)
        self.starts = np.searchsorted(w, np.arange(V + 1))
        df = np.diff(self.starts).astype(np.float32)                    # float32: float16 overflows at 65k
        self.idf = np.log((N + 1) / (df + 1)).astype(np.float32)
        self.ilen, self.N = lens, N

    def ins_of(self, i):
        return self.ins_flat[self.ins_off[i]:self.ins_off[i + 1]]

    def resp_of(self, i):
        return self.resp_flat[self.resp_off[i]:self.resp_off[i + 1]]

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
            return np.zeros(V, np.float32)
        c = np.zeros(V, dtype=np.float32)
        for idx, score in scored_idxs:
            np.add.at(c, self.resp_of(idx), score)
        b = c * np.maximum(self.idf, 0)
        b[~CONTENT] = 0.0
        return b / (b.max() + 1e-9)


# ------------------------------------------------- instruction conditioning
def ctx_of(ids, code):
    """Fixed-size 'what was I asked about' vector: mean semantic code of the instruction's content tokens.
    It is appended to EVERY response-position feature, so the head sees the instruction directly
    instead of relying only on what survives in the reservoir's fading memory."""
    c = [int(i) for i in ids if i >= NS and CONTENT[i]] or [int(i) for i in ids if i >= NS]
    if not c:
        return np.zeros(code.shape[1], np.float32)
    return code[c].mean(0).astype(np.float32)


# --------------------------------------------------------- keyword obedience
_LEAD = re.compile(r"^(?:the|a|an|some|these|those|following|words?|terms?|keywords?|phrases?)\s+", re.I)
_DIRECTIVE = re.compile(
    r"(?:\binclud(?:e|ing)|\bmention(?:ing)?|\bcontain(?:ing|s)?|\buse the (?:words?|terms?|keywords?|phrases?)"
    r"|\bkeywords?|\bthe words?)\s*:?\s+([^.?!;\n]+)", re.I)
_QUOTED = re.compile(r'"([^"\n]{1,40})"|\u201c([^\u201d\n]{1,40})\u201d|`([^`\n]{1,40})`')


def _kw_tokens(word):
    return tuple(bpe._encode_chunk(" " + word)) if bpe else ()


def extract_keywords(text, idf, max_soft=5):
    """Returns [(token_tuple, text, hard)].
    hard = explicitly requested by the user (quoted, or after include / mention / contain / keywords:)
    soft = distinctive content words of the prompt (biased towards, never forced)."""
    kws, seen = [], set()

    def add(word, hard):
        w = word.strip().lower()
        if not w or w in seen:
            return
        toks = _kw_tokens(w)
        if not toks or not any(t >= NS for t in toks):
            return
        seen.add(w)
        kws.append((toks, w, hard))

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
        toks = _kw_tokens(w)
        if not any(CONTENT[t] for t in toks if t >= NS):
            continue
        soft.append((sum(float(idf[t]) for t in toks if t >= NS and CONTENT[t]), w, toks))
    soft.sort(key=lambda z: -z[0])
    for _, w, toks in soft[:max_soft]:
        if w not in seen:
            seen.add(w)
            kws.append((toks, w, False))
    return kws


# --------------------------------------------------------- terafold anchor bits
SEM_NAMES = ["constraint", "question", "code", "list", "math", "creative", "short", "explain"]
_RE_Q = re.compile(r"\s*(?:what|why|how|who|when|where|which|can|could|is|are|do|does)\b")
_RE_CODE = re.compile(r"```|\b(?:code|python|javascript|function|sql|algorithm|program|script|java|c\+\+|html|css|api|regex)\b")
_RE_LIST = re.compile(r"\b(?:list|steps?|bullets?|bullet points|outline|enumerate|itemi[sz]e|examples?)\b")
_RE_MATH = re.compile(r"\d|\b(?:calculate|equation|solve|sum|probability|percent|formula)\b")
_RE_CREATIVE = re.compile(r"\b(?:write|compose|story|poem|essay|imagine|creative|narrative|song)\b")
_RE_EXPLAIN = re.compile(r"\b(?:explain|describe|summari[sz]e|discuss|compare|define|overview)\b")
_STOP = frozenset("that this with from have will your what when where which would could should about there their "
                  "them then than into some more most also been were does just like only over such very".split())


def sem_bits(text):
    """The N_SEM semantic one-bit predicates of a prompt."""
    t = text.lower()
    return [
        bool(_QUOTED.search(text) or _DIRECTIVE.search(text)),
        bool("?" in t or _RE_Q.match(t)),
        bool(_RE_CODE.search(t)),
        bool(_RE_LIST.search(t)),
        bool(_RE_MATH.search(t)),
        bool(_RE_CREATIVE.search(t)),
        len(t.split()) < 12,
        bool(_RE_EXPLAIN.search(t)),
    ]


@lru_cache(maxsize=200_000)
def _word_hash_bits(word):
    """256 stable pseudo-random +/-1 values for a word (sha256, so identical across processes and runs)."""
    d = np.frombuffer(hashlib.sha256(word.encode("utf-8")).digest(), np.uint8)
    return (np.unpackbits(d).astype(np.int8) * 2 - 1)


def sig_bits(text, m):
    """m SimHash bits of the prompt's content words: bit j = sign of the summed +/-1 hash votes."""
    if m <= 0:
        return np.zeros(0, np.float32)
    words = [w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOP]
    if not words:
        return -np.ones(m, np.float32)
    v = np.zeros(256, np.int32)
    for w in words:
        v += _word_hash_bits(w)
    return np.where(v[:m] > 0, 1.0, -1.0).astype(np.float32)


def bit_vector(text, k=None):
    """B in {+1,-1}^K: N_SEM semantic bits followed by K-N_SEM SimHash signature bits."""
    k = BITS if k is None else k
    sem = np.where(np.array(sem_bits(text)[:min(k, N_SEM)]), 1.0, -1.0).astype(np.float32)
    return np.concatenate([sem, sig_bits(text, k - len(sem))]).astype(np.float32)


def anchor_bit(text):
    """Bit 0 (explicit constraint) on its own, as 0/1."""
    return int(sem_bits(text)[0])


def bits_summary(B):
    on = [SEM_NAMES[j] for j in range(N_SEM) if B[j] > 0]
    sig = "".join("1" if b > 0 else "0" for b in B[N_SEM:])
    h = f"{int(sig, 2):x}" if sig else "-"
    return f"semantic: {', '.join(on) or 'none'} | signature: 0x{h} ({len(sig)} bits)"


def alpha_rows(tab, brows):
    """Per-row blend weight: mean over the semantic bits of alpha_tab[bit, state]."""
    st = (brows[:, :N_SEM] > 0).astype(int)
    return tab[np.arange(N_SEM)[None, :], st].astype(np.float32).mean(1)


def alpha_for(S, B):
    tab = S.get("alpha_tab")
    if tab is None:
        return S["a"]
    return float(alpha_rows(tab, np.asarray(B, np.float32)[None, :])[0])


def fit_alpha_table(Pn, Pt, y, brows, a0, grid=None, min_n=50, prior=300, cap=1500):
    """Recompile the plate/4-gram blend per semantic bit state. Each (bit, state) gets the blend weight
    that minimises held-out perplexity on the tokens where that state holds, shrunk toward the global a0."""
    grid = np.linspace(0, 1, 11) if grid is None else grid
    tab = np.full((N_SEM, 2), a0, dtype=np.float32)
    lpn, lpt = np.log(Pn + 1e-12), np.log(Pt + 1e-12)
    r = np.random.default_rng(0)
    for j in range(N_SEM):
        for s in (0, 1):
            idx = np.where((brows[:, j] > 0) == bool(s))[0]
            if len(idx) < min_n:
                continue
            if len(idx) > cap:
                idx = r.choice(idx, cap, replace=False)
            best, ba = 1e9, a0
            for a in grid:
                lb = log_softmax(a * lpn[idx] + (1.0 - a) * lpt[idx])
                v = -float(np.mean(lb[np.arange(len(idx)), y[idx]]))
                if v < best:
                    best, ba = v, float(a)
            n = len(idx)
            tab[j, s] = (n * ba + prior * a0) / (n + prior)
    return tab


def stream_ctx(ins, resp, code, limit=None):
    """Like stream_of(return_mask=True) but also returns, per token, the instruction-context vector
    (mean semantic code + the K anchor bits) and the (len, K) anchor-bit matrix that drives the reservoir."""
    seqs, masks, ctxs, bitl, n = [], [], [], [], 0
    for a, b in zip(ins, resp):
        seq = np.concatenate([[USER], a, [BOT], b, [END]]).astype(np.int16)
        m = np.zeros(len(seq), dtype=bool)
        m[1 + len(a):-1] = True
        B = bit_vector(detok([int(t) for t in a]))
        c = np.concatenate([ctx_of(a, code), B]).astype(np.float32)
        seqs.append(seq)
        masks.append(m)
        ctxs.append(np.broadcast_to(c, (len(seq), len(c))))
        bitl.append(np.broadcast_to(B, (len(seq), len(B))))
        n += len(seq)
        if limit and n >= limit:
            break
    return (np.concatenate(seqs), np.concatenate(masks),
            np.concatenate(ctxs), np.concatenate(bitl))


# ----------------------------------------------------------- generation
def log_blend(pn, pt, alpha):
    """Product-of-Experts geometric blend: enforces both syntax (ng) and context (plate).
    alpha may be a scalar or one weight per row."""
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.ndim == 1:
        alpha = alpha[:, None]
    logp = alpha * np.log(pn + 1e-12) + (1.0 - alpha) * np.log(pt + 1e-12)
    return softmax(logp)


def logsumexp(x):
    """Stable log(sum(exp(x))) over a 1-D array with at least one finite entry."""
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def sample_sorted(lp, top_p, r):
    """Sample a token id from unnormalised log-scores lp (-inf = banned).
    1) sort the tokens by log-score, best first
    2) lp - logsumexp(lp)  ->  exp()  gives the probabilities in sorted order
    3) nucleus cut on the cumulative probability of the sorted tokens, renormalise in log space
    4) sample inside the kept prefix and map back to the original token id.
    Returns None if every token is banned."""
    order = np.argsort(-lp)
    ls = lp[order]
    ok = np.isfinite(ls)
    if not ok.any():
        return None
    order, ls = order[ok], ls[ok]
    lps = ls - logsumexp(ls)                       # sorted log-probabilities
    if top_p < 1.0:
        cum = np.cumsum(np.exp(lps))
        cut = min(int(np.searchsorted(cum, top_p)) + 1, len(lps))
        order, lps = order[:cut], lps[:cut]
        lps = lps - logsumexp(lps)
    pr = np.exp(lps)
    pr /= pr.sum()
    return int(order[r.choice(len(pr), p=pr)])


# --------------------------------------------------------- context window
def turn_tokens(u, b):
    return [USER] + [int(t) for t in u] + [BOT] + [int(t) for t in b] + [END]


def build_window(turns, prompt_len, n_gen, budget):
    """Sliding context window. Keeps the most recent whole turns such that
    history + current prompt + generated reply <= budget tokens. Oldest turns fall out first.
    Returns (flat_token_list, number_of_turns_kept)."""
    room = budget - prompt_len - n_gen - 3          # -3: the USER / BOT / END markers of this turn
    kept, used = [], 0
    for u, b in reversed(turns):
        t = turn_tokens(u, b)
        if used + len(t) > room:
            break
        kept.append(t)
        used += len(t)
    kept.reverse()
    return [x for t in kept for x in t], len(kept)


def generate(S, prompt_ids, n, temp, top_p, mode, rep, beta, boost, gamma=0.0, min_len=8,
             context=None, topic_ids=None, keywords=None, obey=0.0, bits=None, force0=None):
    """context  : flat token list of earlier turns (from build_window); primes the reservoir and n-gram history.
    topic_ids: tokens used for the instruction-context vector / copy words (defaults to the prompt itself).
    keywords : [(token_tuple, text, hard)] from extract_keywords. With obey > 0 they are boosted while unused,
               multi-token keywords are completed once started, and hard keywords are forced in if the
               reply is about to end (or the length budget about to run out) without them.
    bits     : anchor vector B in {+1,-1}^K (None = derive from the topic text). B is projected into the
               reservoir on every step, appended to the head's context vector, picks the blend weight
               (alpha_tab) and gates the mix:
                 constraint -> stronger copy + keyword obedience, weaker retrieval (else the reverse)
                 code       -> weaker repetition penalty (code repeats tokens legitimately)
                 creative   -> slightly higher temperature
                 list       -> longer minimum reply
    force0   : diagnostic override of bit 0 (+1 / -1)."""
    plate, head, mu, sd, ng = S["plate"], S["head"], S["mu"], S["sd"], S["ng"]
    topic = prompt_ids if topic_ids is None else topic_ids
    if bits is None:
        bits = bit_vector(detok([int(t) for t in topic]), plate.n_bits)
    bits = np.asarray(bits, np.float32).copy()
    if force0 is not None:
        bits[0] = force0
    sem = bits[:N_SEM] > 0
    a = alpha_for(S, bits)

    anch = bool(sem[0])
    gamma = gamma * (2.0 if anch else 0.5)
    beta = beta * (0.5 if anch else 1.5)
    obey = obey * (1.5 if anch else 1.0)
    if sem[2]:
        rep = max(1.0, rep * 0.85)
    if sem[5]:
        temp = temp * 1.1
    if sem[3]:
        min_len = max(min_len, 16)
    log_rep = float(np.log(max(rep, 1.0)))

    pb = plate.Wb @ bits                             # the invariant bits' constant drive
    hist = [END] + (list(context) if context else []) + [USER] + [int(t) for t in prompt_ids] + [BOT]
    x = np.zeros(plate.n, np.float32)
    for w in hist:
        x = plate.step(x, w, pb)

    ctx = np.concatenate([ctx_of(topic, plate.code), bits]).astype(np.float32)
    copy_ids = sorted({int(t) for t in topic if t >= NS and CONTENT[t]})
    used = Counter()
    out = []
    seen_bigrams = {}                               # previous token -> set of tokens that already followed it
    kws = list(keywords) if (keywords and obey > 0) else []
    kw_done = [False] * len(kws)
    queue = []                                      # tokens being force-emitted

    def emit(w):
        nonlocal x
        seen_bigrams.setdefault(hist[-1], set()).add(w)
        used[w] += 1
        out.append(w)
        hist.append(w)
        x = plate.step(x, w, pb)
        for i, (k, _t, _h) in enumerate(kws):       # mark a keyword as said once its tokens just appeared
            if not kw_done[i] and len(hist) >= len(k) and hist[-len(k):] == list(k):
                kw_done[i] = True

    def pending_hard():
        return [i for i, (_k, _t, h) in enumerate(kws) if h and not kw_done[i]]

    for step_i in range(n):
        if queue:                                   # finishing a forced keyword
            emit(queue.pop(0))
            continue
        remaining = n - step_i
        ph = pending_hard()
        if ph and remaining <= sum(len(kws[i][0]) for i in ph) + 1:
            for i in ph:                            # out of room: insert the missing keywords now
                queue.extend(kws[i][0])
            emit(queue.pop(0))
            continue
        lpt = np.log(ng.probs(hist[-3], hist[-2], hist[-1]) + 1e-12)
        if mode == "trigram":
            lp = lpt.copy()
        else:
            xn = x + plate.noise * 0.25 * rng.normal(size=len(x)).astype(np.float32)
            f = np.concatenate([plate.readout(xn, hist[-1]), ctx])
            f = (f - mu) / sd                       # same standardisation as in training
            lpn = log_softmax(head.logits(f[None, :].astype(np.float32)))[0]
            if mode == "plate":
                lp = lpn.astype(np.float64)
            else:
                # product of experts, kept in log space: a*log(pn) + (1-a)*log(pt)
                lp = a * lpn + (1.0 - a) * lpt
        lp[[UNK, USER, BOT, PAD]] = -np.inf
        if len(out) < min_len:
            lp[END] = -np.inf
        if hist[-1] in PUNCT_IDS:
            lp[PUNCT_IDS] = -np.inf

        # repetition control (log-space penalties)
        if log_rep > 0:
            for w_, c_ in used.items():
                if w_ != END:
                    lp[w_] -= log_rep * min(c_, 4) * (0.5 if CONTENT[w_] else 0.15)
            nxt = seen_bigrams.get(hist[-1])
            if nxt:
                lp[list(nxt)] -= 2.0 * log_rep

        # every multiplicative boost / penalty becomes an additive log term
        if beta > 0 and boost is not None:
            lp += np.log1p(beta * boost)

        # Stay on topic: favour the instruction's own content words (fading as each gets used)
        if gamma > 0:
            for w in copy_ids:
                lp[w] += np.log1p(gamma / (1.0 + used[w]))

        if kws:
            prog = step_i / max(n, 1)
            for i, (k, _t, hard) in enumerate(kws):
                if len(k) > 1:                      # already inside this keyword? finish it
                    for j in range(min(len(k) - 1, len(hist)), 0, -1):
                        if hist[-j:] == list(k[:j]):
                            lp[k[j]] += np.log1p((10.0 if hard else 8.0) * obey)
                            break
                if not kw_done[i]:                  # not yet said: pull it in, harder as the reply goes on
                    lp[k[0]] += np.log1p((6.0 if hard else 1.5) * obey * (0.5 + prog))

        lp = lp / max(temp, 1e-3)                   # temperature = division in log space
        w = sample_sorted(lp, top_p, rng)           # sort -> exp(log) -> nucleus -> sample
        if w is None:
            break
        if w == END:
            ph = pending_hard()
            if ph and remaining > 1:                # don't stop before the requested keywords appear
                for i in ph:
                    queue.extend(kws[i][0])
                emit(queue.pop(0))
                continue
            break
        emit(w)
    return out


def answer(S, text, n, temp, top_p, mode, rep, beta, gamma, turns=None, window=0, return_ids=False,
           obey=None, bits=None):
    """turns: list of earlier (user_ids, bot_ids); window: context budget in tokens (0 = stateless).
    bits: anchor vector held for the whole conversation (None = derive from this prompt)."""
    ids_ = encode(text)
    context, topic = None, ids_
    if turns and window > 0:
        ids_ = ids_[-max(16, window - n - 3):]       # an over-long prompt keeps its tail
        context, _ = build_window(turns, len(ids_), n, window)
        # A short follow-up ("why?", "give an example") carries little topic by itself: borrow the
        # previous question's content words for retrieval, the context vector and copy-boosting.
        if sum(1 for t in ids_ if t >= NS and CONTENT[t]) < 3:
            topic = list(turns[-1][0]) + list(ids_)
    if bits is None:
        bits = bit_vector(text, S["plate"].n_bits)
    near = S["retr"].top(topic)
    boost = S["retr"].boost(near)
    obey = OBEY if obey is None else obey
    kws = extract_keywords(text, S["retr"].idf) if obey > 0 else None
    gen = generate(S, ids_, n, temp, top_p, mode, rep, beta, boost, gamma, context=context, topic_ids=topic,
                   keywords=kws, obey=obey, bits=bits)
    out = (detok(gen), [i for i, _ in near])
    return out + (gen, ids_) if return_ids else out


def f1_content(gen, ref):
    """Content-token F1 between a generated id list and the reference response."""
    g = Counter(int(t) for t in gen if t >= NS and CONTENT[t])
    r = Counter(int(t) for t in ref if t >= NS and CONTENT[t])
    ov = sum((g & r).values())
    if ov == 0:
        return 0.0
    p, rc = ov / sum(g.values()), ov / sum(r.values())
    return 2 * p * rc / (p + rc)


# ----------------------------------------------------------------- train
def train_model():
    tr_ins, tr_resp = DATA["train"]
    cap = f" (capped at {NGRAM_TOK:,} tokens)" if NGRAM_TOK else ""
    log(f"Building token stream over {len(tr_ins):,} training examples{cap}")
    full = stream_of(tr_ins, tr_resp, limit=NGRAM_TOK or None)
    log(f"   {len(full):,} tokens for n-gram / PPMI")
    log("Indexing retriever over ALL training examples")
    retr = Retriever(tr_ins, tr_resp)

    vs, vmask = stream_of(*DATA["val"], limit=3500 if FAST else 6000, return_mask=True)
    ts, tmask = stream_of(*DATA["test"], limit=3500 if FAST else 6000, return_mask=True)
    v_idx = np.where(vmask[:-1])[0]
    t_idx = np.where(tmask[:-1])[0]

    # tune smoothing on a modest sub-stream so we don't build the full 4-gram table three times
    tune = full if len(full) <= 8_000_000 else full[:5_000_000]
    best_k, best_p = 8.0, 1e9
    for k in (4.0, 8.0, 14.0):
        ng = NGram4(tune, k2=k * 0.5, k3=k, k4=k * 1.5)
        pv = ppl_of(ng.matrix(vs, v_idx), vs[v_idx + 1])
        log(f"   4-gram smoothing k={k}: val response perplexity {pv:.1f}")
        if pv < best_p:
            best_k, best_p = k, pv
    del ng
    log(f"Building final 4-gram LM (k={best_k}) over {len(full):,} tokens")
    ng = NGram4(full, k2=best_k * 0.5, k3=best_k, k4=best_k * 1.5)

    code_dim = 16 if FAST else 96
    code_mat = build_ppmi_embeddings(full[:PPMI_TOK], dim=code_dim)
    del full

    n_nodes = 320 if FAST else 896
    log(f"Terafold anchors: {BITS} one-bit channels ({N_SEM} semantic + {BITS - N_SEM} signature) "
        f"-> 2^{BITS} = {2 ** BITS:,} joint patterns")
    log(f"Plate: {n_nodes} electrodes (quadratic readout) + instruction-context vector + anchor bits; "
        f"driving over ~{PLATE_TOK:,} tokens")
    plate = Plate(n_nodes, code_mat, seed=3, n_bits=BITS)
    order = np.random.default_rng(1).permutation(len(tr_ins))[: max(2000, PLATE_TOK // 150)]
    sub, smask, sctx, sbits = stream_ctx([tr_ins[i] for i in order], [tr_resp[i] for i in order],
                                         code_mat, limit=PLATE_TOK)
    tr_idx = np.where(smask[:-1])[0]
    frac = (sbits[:-1][tr_idx][:, :N_SEM] > 0).mean(0)
    log("   semantic bit rates on the plate sample: " +
        ", ".join(f"{SEM_NAMES[j]} {frac[j]:.2f}" for j in range(N_SEM)))

    F_all = plate.feats(sub[:-1], sbits[:-1], tr_idx)       # only response rows are kept
    Ftr = np.concatenate([F_all, sctx[:-1][tr_idx]], axis=1)
    ytr = sub[tr_idx + 1].astype(np.int64)
    del F_all, sctx
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr -= mu
    Ftr /= sd

    def feats_ctx(seq, ctx, bits, idx):
        return (np.concatenate([plate.feats(seq[:-1], bits[:-1], idx), ctx[:-1][idx]], axis=1) - mu) / sd

    lim = 3500 if FAST else 6000
    _, _, vctx, vbits = stream_ctx(*DATA["val"], code_mat, limit=lim)
    _, _, tctx, tbits = stream_ctx(*DATA["test"], code_mat, limit=lim)
    Fva, Fte = feats_ctx(vs, vctx, vbits, v_idx), feats_ctx(ts, tctx, tbits, t_idx)
    yva, yte = vs[v_idx + 1].astype(np.int64), ts[t_idx + 1].astype(np.int64)
    vb_rows, tb_rows = vbits[:-1][v_idx], tbits[:-1][t_idx]

    log("Training digital head (response tokens only, conditioned on the instruction and the anchor bits)")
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

    log("Recompiling the blend weight per semantic bit (alpha_tab)")
    alpha_tab = fit_alpha_table(Pn_va, Pt_va, yva, vb_rows, best_a)
    for j in range(N_SEM):
        log(f"   {SEM_NAMES[j]:<11} a(off)={alpha_tab[j, 0]:.2f}  a(on)={alpha_tab[j, 1]:.2f}")

    ppl = {
        "4-gram": ppl_of(Pt_te, yte),
        "plate+head": ppl_of(Pn_te, yte),
        f"log-blend (a={best_a:.2f})": ppl_of(log_blend(Pn_te, Pt_te, best_a), yte),
        "log-blend (per-bit a)": ppl_of(log_blend(Pn_te, Pt_te, alpha_rows(alpha_tab, tb_rows)), yte),
    }
    log("Held-out response perplexity (per BPE token):")
    for k, v in ppl.items():
        log(f"   {k:<22} {v:8.1f}")
    del Pn_va, Pn_te, Pt_va, Pt_te

    S = dict(plate=plate, head=head, mu=mu, sd=sd, ng=ng, a=best_a, alpha_tab=alpha_tab, K=BITS, retr=retr,
             temp=0.65, top_p=0.9, rep=1.25, beta=4.0, gamma=0.0)

    log("Instruction-alignment check on held-out prompts (content-token F1 vs reference answer)")
    te_ins, te_resp = DATA["test"]
    nev = min(len(te_ins), 25 if FAST else 60)
    gen_len = 50
    res = {}
    # (name, mode, retrieval beta, copy-from-instruction gamma, forced bit 0: None = auto from the prompt)
    configs = [
        ("4-gram only", "trigram", 0.0, 0.0, None),
        ("log-blend", "blend", 0.0, 0.0, None),
        ("blend + retr b=3", "blend", 3.0, 0.0, None),
        ("blend + retr b=6", "blend", 6.0, 0.0, None),
        ("blend + copy g=1.5", "blend", 0.0, 1.5, None),
        ("blend + retr b=3 + copy g=1.5", "blend", 3.0, 1.5, None),
        ("blend + retr b=3 + copy g=3", "blend", 3.0, 3.0, None),
        ("blend + retr b=6 + copy g=3", "blend", 6.0, 3.0, None),
        # diagnostics: force the constraint bit on every prompt (not eligible as the default)
        ("[force b0=1] retr b=3 + copy g=1.5", "blend", 3.0, 1.5, 1.0),
        ("[force b0=0] retr b=3 + copy g=1.5", "blend", 3.0, 1.5, -1.0),
    ]
    cfg = {}
    for name, mode, beta, gamma, forced in configs:
        sc = []
        for i in range(nev):
            bst = retr.boost(retr.top(te_ins[i]))
            g = generate(S, te_ins[i], gen_len, S["temp"], S["top_p"], mode, S["rep"], beta, bst, gamma,
                         force0=forced)
            sc.append(f1_content(g, te_resp[i]))
        res[name] = float(np.mean(sc))
        cfg[name] = (mode, beta, gamma, forced)
        log(f"   {name:<38} F1 {res[name]:.3f}")

    best = max((n for n in res if cfg[n][0] == "blend" and cfg[n][3] is None), key=lambda n: res[n])
    S["beta"], S["gamma"] = cfg[best][1], cfg[best][2]
    log(f"   chosen: '{best}'  (retrieval beta={S['beta']}, copy gamma={S['gamma']}; "
        f"generate() rescales them by the anchor bits)")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(dict(merges=bpe.merges, content=CONTENT), f, protocol=4)
        pickle.dump(S, f, protocol=4)
    log(f"Saved tuned model to {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.0f} MB)")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].barh(list(ppl), list(ppl.values()), color=["#888", "#2a7", "#37c", "#a3c"])
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Held-out response perplexity per BPE token (lower is better)")
    ax[0].set_title("Language modelling (response tokens only)")
    ax[1].barh(list(res), list(res.values()), color="#c63")
    ax[1].tick_params(axis="y", labelsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Content-token F1 vs reference (higher is better)")
    ax[1].set_title("Instruction alignment (F1 vs reference)")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "singularity_instruct_bpe_terafold.png"), dpi=140)
    return S


# ----------------------------------------------------------------- chat
def chat(S):
    st = dict(temp=S["temp"], top_p=S["top_p"], mode="blend", n=GEN_LEN, rep=S["rep"], beta=S["beta"],
              gamma=S["gamma"], ctx=CTX_TOK, obey=OBEY)
    show = False
    anchor = None       # B in {+1,-1}^K: fixed by the FIRST message of a conversation, then held (like t0)
    pending0 = None     # /anchor 1|0 given before the first message
    turns = []          # [(user_ids, bot_ids)] - the conversation so far (trimmed by the window when used)
    print("\nAsk or instruct. Commands: /temp /top /len /mode /rep /beta /copy /obey X /ctx N "
          "/anchor 1|0|auto /bits /clear /window /show /tok <text> /quit")
    print(f"Settings: {st}  (len and ctx are in BPE tokens)  |  anchors: {S['plate'].n_bits} one-bit channels")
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
                elif cmd == "clear":
                    turns.clear()
                    anchor, pending0 = None, None
                    print("conversation cleared (anchor bits will be re-derived from the next message)")
                    continue
                elif cmd == "bits":
                    print("anchor bits: not set yet" if anchor is None else bits_summary(anchor))
                    continue
                elif cmd == "anchor":
                    a = arg.strip().lower()
                    if a in ("1", "0"):
                        v = 1.0 if a == "1" else -1.0
                        if anchor is None:
                            pending0 = v
                        else:
                            anchor = anchor.copy()
                            anchor[0] = v
                        print(f"constraint bit set to {a}")
                    elif a == "auto":
                        anchor, pending0 = None, None
                        print("anchor bits will be re-derived from the next message")
                    else:
                        print("Use /anchor 1, /anchor 0 or /anchor auto.")
                    continue
                elif cmd == "window":
                    ctx_, k = build_window(turns, 0, st["n"], st["ctx"]) if st["ctx"] > 0 else ([], 0)
                    print(f"{len(turns)} turns stored, {k} fit in the {st['ctx']}-token window "
                          f"({len(ctx_)} history tokens; reply budget {st['n']})")
                    continue
                elif cmd == "tok":
                    ids_ = encode(arg)
                    print(f"{len(ids_)} tokens:", [bpe.tok_bytes[i].decode("utf-8", "replace") for i in ids_])
                    print("ids:", ids_)
                    continue
                elif cmd in ("temp", "top", "rep", "beta", "copy", "obey"):
                    st[{"top": "top_p", "copy": "gamma"}.get(cmd, cmd)] = float(arg)
                elif cmd == "len":
                    st["n"] = int(arg)
                elif cmd == "ctx":
                    st["ctx"] = max(0, int(arg))
                elif cmd == "mode" and arg in ("blend", "plate", "trigram"):
                    st["mode"] = arg
                else:
                    print("Unknown command or bad value.")
                    continue
                print(f"Settings: {st}")
            except ValueError:
                print("Bad value.")
            continue
        if anchor is None:                         # t0: the first message designates the invariant bits
            anchor = bit_vector(line, S["plate"].n_bits)
            if pending0 is not None:
                anchor[0] = pending0
            print(f"  [anchor bits held for this conversation - {bits_summary(anchor)}]")
        out, near, gen, pids = answer(S, line, st["n"], st["temp"], st["top_p"], st["mode"], st["rep"],
                                      st["beta"], st["gamma"], turns=turns, window=st["ctx"], return_ids=True,
                                      obey=st["obey"], bits=anchor)
        if st["ctx"] > 0:
            turns.append((pids, gen))
            del turns[:-200]                       # hard cap on stored turns; the window trims further
        if show:
            for i in near[:3]:
                print("  ~ similar training instruction:", detok(S["retr"].ins_of(i)[:20]))
        print("\nbot> " + out)


def main():
    global DATA, BITS
    if LOAD:
        with open(MODEL_PATH, "rb") as f:
            hdr = pickle.load(f)
            set_vocab(BPE(hdr["merges"]), hdr["content"])
            log(f"Found saved model {os.path.basename(MODEL_PATH)} (BPE vocab {V}) - loading it. "
                f"It was trained on whatever data existed then; add --retrain to train on the new dataset.")
            S = pickle.load(f)
        BITS = S["K"]                              # the loaded model fixes the number of anchors
    else:
        DATA = prepare_data()
        S = train_model()
    if PROMPT is not None:
        out, _ = answer(S, PROMPT, GEN_LEN, S["temp"], S["top_p"], "blend", S["rep"], S["beta"], S["gamma"])
        print(out)
    elif "--no-chat" not in sys.argv:
        chat(S)


if __name__ == "__main__":
    main()
