"""
Singularity Computer - Tuned Instruct Model (BPE tokenizer, large-dataset edition) + Validity Gate
==================================================================================================
Usage
  python singularity_bpe.py                           # no file given: auto-downloads WizardLM Evol-Instruct V2
                                                      #   (WizardLMTeam/WizardLM_evol_instruct_V2_196k, ~375 MB)
  python singularity_bpe.py big.jsonl                 # train on a large file (JSON / JSONL / .gz)
  python singularity_bpe.py a.jsonl b.json folder/    # several files or a folder
  python singularity_bpe.py --prompt "Explain gravity."
  python singularity_bpe.py --gate                    # certify every reply (see "Validity gate")
  python singularity_bpe.py --strict-gate             # same, and withhold replies that are not REAL

Large-data pipeline (built for ~500 MB inputs)
  * STREAMING reader: JSONL, big JSON arrays and .gz are parsed incrementally (never loaded whole).
    Understands Alpaca-style (instruction/input/output) and chat-style (conversations / messages,
    ShareGPT + OpenAI roles) records.
  * Two passes: (1) reservoir-sample ~30k examples to LEARN the byte-level BPE merges,
    (2) stream every example through the tokenizer in PARALLEL worker processes.
  * Tokenised data is CACHED to singularity_tokens_<hash>.npz, so re-runs skip the slow step
    (use --retokenize to force it).
  * Memory caps for the heavy stages (see flags) so the 4-gram LM / PPMI don't need the whole corpus.

Validity gate (applies the papers "Valid Truth: Evidence and Purpose" and "Excluded Middle Applied to
Quadratic Equations")
  Paper 1: a reply is REAL only if it has valid EVIDENCE (how it is) AND a valid PROPOSITION (why it is
           addressed). Four cells: REAL / NOISE / HALLUCINATION / PURE HALLUCINATION.
             evidence    : verifiable, relevant, sufficient, consistent
             proposition : clear, covers-the-prompt, follows-from-evidence, coherent
           ("honest" cannot be checked by a program, so it is not scored.)
  Paper 2: validity is bivalent, certifying it is not. Every criterion gets a margin m = score - threshold
           (valid iff m >= 0, like Delta >= 0). Over k samples a side is certified valid (m/se > z),
           certified invalid (m/se < -z) or AMBIGUOUS (inside measurement resolution = the Delta = 0
           boundary). Ambiguous is reported as UNCERTIFIED, never as hallucination: "not known valid" is
           not "known invalid". More samples do not rescue a boundary case, so k is fixed.
  Sources shown are training-example ids, so the evidence can be checked.
  Limits: this checks support against the TRAINING DATA only; it cannot show a reply is true in the world.

Flags
  --max-examples N     random subset of N examples (reservoir sampled); 0 = use everything
  --vocab N            BPE vocab size (default 4096; 8192 is good for 500 MB)
  --workers N          tokenizer processes (default: min(8, CPUs))
  --ngram-tokens N     max training tokens for the 4-gram LM (default 30,000,000; 0 = all)
  --plate-tokens N     tokens that drive the reservoir (default 250,000)
  --obey X             keyword obedience strength (default 1.0; 0 = off). Keywords in the prompt are tracked and
                       boosted during generation; ones you ask for explicitly ("quoted", 'include X, Y',
                       'mention X', 'keywords: X') are GUARANTEED to appear in the reply
  --ctx N              chat context window in BPE tokens (default 512): earlier turns + prompt + reply must fit;
                       the oldest turns are dropped first. 0 = no memory (every question stands alone)
  --gate               run the validity gate on every reply (chat command /gate toggles it)
  --strict-gate        gate + withhold any reply not certified REAL
  --gate-k N           samples per reply for certification (default 5; more does not help on the boundary)
  --max-gate           maximise REAL verdicts HONESTLY: diagnose the failing criterion and repair the reply
                       (stronger retrieval grounding, cooler sampling, shorter claim, anti-repetition, copy-from-prompt),
                       then fall back to a verbatim quote of the best training example. Thresholds are NEVER lowered;
                       if no evidence exists in the data the verdict stays non-REAL and says why.
  --gate-rounds N      max repair rounds for --max-gate (default 2)
  --retokenize / --retrain / --fast / --no-chat / --prompt TEXT / --len N
Rough RAM guide for a 500 MB file with defaults: 12-16 GB.
"""
import os
import re
import sys
import json
import gzip
import time
import math
import random
import pickle
import hashlib
import numpy as np
from itertools import combinations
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
MAX_EX = int(flag("--max-examples", 8000 if FAST else 0))
PLATE_TOK = int(flag("--plate-tokens", 50000 if FAST else 250000))
VOCAB_SIZE = int(flag("--vocab", 2048 if FAST else 4096))
WORKERS = int(flag("--workers", min(8, os.cpu_count() or 1)))
NGRAM_TOK = int(flag("--ngram-tokens", 0 if FAST else 30_000_000))
CTX_TOK = int(flag("--ctx", 512))
OBEY = float(flag("--obey", 1.0))
STRICT = "--strict-gate" in sys.argv
MAX_GATE = "--max-gate" in sys.argv
GATE = "--gate" in sys.argv or STRICT or MAX_GATE
GATE_ROUNDS = max(1, int(flag("--gate-rounds", 2)))
GATE_K = max(2, int(flag("--gate-k", 5)))
PPMI_TOK = 20_000_000
BPE_SAMPLE = 30000
VALUE_FLAGS = ("--prompt", "--len", "--max-examples", "--plate-tokens", "--vocab", "--workers", "--ngram-tokens",
               "--ctx", "--obey", "--gate-k", "--gate-rounds")
ARGS = [a for i, a in enumerate(sys.argv) if i > 0 and not a.startswith("--")
        and sys.argv[i - 1] not in VALUE_FLAGS]

# Special tokens occupy ids 0..4; raw bytes occupy NS..NS+255; learned merges follow.
SPECIAL = ["<unk>", "<user>", "<bot>", "<end>", "<pad>"]
UNK, USER, BOT, END, PAD = range(5)
NS = len(SPECIAL)
N_BYTES = 256
MODEL_PATH = os.path.join(HERE, "singularity_instruct_bpe_aligned.pkl")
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
    sys.exit("No dataset found. Pass a .json/.jsonl file: python singularity_bpe.py data.jsonl")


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
    """Builds token stream and optional boolean mask where True = response token to predict."""
    out, masks, n = [], [], 0
    for a, b in zip(ins, resp):
        seq = np.concatenate([[USER], a, [BOT], b, [END]]).astype(np.int64)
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
    """PPMI + SVD token embeddings so related tokens drive similar reservoir trajectories."""
    log(f"Building {dim}-d PPMI semantic token codes from {len(ids):,} tokens...")
    C = np.zeros((V, V), dtype=np.float32)
    for shift in range(1, window + 1):
        w = 1.0 / shift
        C += w * np.bincount(ids[:-shift] * V + ids[shift:], minlength=V * V).reshape(V, V).astype(np.float32)
        C += w * np.bincount(ids[shift:] * V + ids[:-shift], minlength=V * V).reshape(V, V).astype(np.float32)
    total = C.sum() + 1e-9
    row_sum = C.sum(axis=1, keepdims=True) + 1e-9
    col_sum = C.sum(axis=0, keepdims=True) + 1e-9
    pmi = np.log(np.maximum((C * total) / (row_sum * col_sum), 1.0))
    del C
    U, S, _ = np.linalg.svd(pmi, full_matrices=False)
    emb = U[:, :dim] * np.sqrt(S[:dim])
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
    emb = (emb / norms) * np.sqrt(dim)
    return emb.astype(np.float32)


class NGram4:
    """Interpolated 4-gram LM with backoff. On very large streams, singleton 4-grams are pruned."""

    def __init__(self, ids, k2=4.0, k3=8.0, k4=12.0, prune_over=20_000_000):
        self.k2, self.k3, self.k4 = k2, k3, k4
        ids = ids.astype(np.int64)
        u = np.bincount(ids, minlength=V).astype(np.float64) + 0.5
        self.uni = u / u.sum()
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
        pairs = np.unique(self.ins_flat.astype(np.int64) * N + ex)
        del ex
        w, self.ex = pairs // N, (pairs % N).astype(np.int32)
        self.starts = np.searchsorted(w, np.arange(V + 1))
        df = np.diff(self.starts).astype(np.float64)
        self.idf = np.log((N + 1) / (df + 1))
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
            return np.zeros(V)
        c = np.zeros(V, dtype=np.float64)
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


def stream_ctx(ins, resp, code, limit=None):
    """Like stream_of(return_mask=True) but also returns the per-token instruction-context vectors."""
    seqs, masks, ctxs, n = [], [], [], 0
    for a, b in zip(ins, resp):
        seq = np.concatenate([[USER], a, [BOT], b, [END]]).astype(np.int64)
        m = np.zeros(len(seq), dtype=bool)
        m[1 + len(a):-1] = True
        seqs.append(seq)
        masks.append(m)
        ctxs.append(np.broadcast_to(ctx_of(a, code), (len(seq), code.shape[1])))
        n += len(seq)
        if limit and n >= limit:
            break
    return np.concatenate(seqs), np.concatenate(masks), np.concatenate(ctxs)


# ----------------------------------------------------------- generation
def log_blend(pn, pt, alpha):
    """Product-of-Experts geometric blend: enforces both syntax (ng) and context (plate)."""
    logp = alpha * np.log(pn + 1e-12) + (1.0 - alpha) * np.log(pt + 1e-12)
    return softmax(logp)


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
             context=None, topic_ids=None, keywords=None, obey=0.0):
    """context  : flat token list of earlier turns (from build_window); primes the reservoir and n-gram history.
    topic_ids: tokens used for the instruction-context vector / copy words (defaults to the prompt itself).
    keywords : [(token_tuple, text, hard)] from extract_keywords. With obey > 0 they are boosted while unused,
               multi-token keywords are completed once started, and hard keywords are forced in if the
               reply is about to end (or the length budget about to run out) without them."""
    plate, head, mu, sd, ng, a = S["plate"], S["head"], S["mu"], S["sd"], S["ng"], S["a"]
    hist = [END] + (list(context) if context else []) + [USER] + [int(t) for t in prompt_ids] + [BOT]
    x = np.zeros(plate.n, np.float32)
    for w in hist:
        x = plate.step(x, w)

    topic = prompt_ids if topic_ids is None else topic_ids
    ctx = ctx_of(topic, plate.code)
    copy_ids = sorted({int(t) for t in topic if t >= NS and CONTENT[t]})
    used = Counter()
    out = []
    seen_bigrams = set()
    kws = list(keywords) if (keywords and obey > 0) else []
    kw_done = [False] * len(kws)
    out_bytes = bytearray(b" ")
    queue = []                                      # tokens being force-emitted

    def emit(w):
        nonlocal x
        seen_bigrams.add((hist[-1], w))
        used[w] += 1
        out.append(w)
        hist.append(w)
        out_bytes.extend(bpe.tok_bytes[w].lower())
        x = plate.step(x, w)
        if kws:
            tail = bytes(out_bytes[-200:])
            for i, (k, txt, _h) in enumerate(kws):
                if not kw_done[i] and (b" " + txt.encode("utf-8")) in tail:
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
        pt = ng.probs(hist[-3], hist[-2], hist[-1])
        if mode == "trigram":
            p = pt.copy()
        else:
            xn = x + plate.noise * 0.25 * rng.normal(size=plate.n).astype(np.float32)
            f = (np.concatenate([plate.readout(xn, hist[-1]), ctx]) - mu) / sd
            pn = softmax(head.logits(f[None, :]))[0].astype(np.float64)
            p = pn if mode == "plate" else log_blend(pn, pt, a)

        p[UNK] = p[USER] = p[BOT] = p[PAD] = 0.0
        if len(out) < min_len:
            p[END] = 0.0
        if hist[-1] in PUNCT_IDS:
            p[PUNCT_IDS] = 0.0

        if beta > 0 and boost is not None:
            p = p * (1.0 + beta * boost)

        # Stay on topic: favour the instruction's own content words (fading as each gets used)
        if gamma > 0:
            for w in copy_ids:
                p[w] *= 1.0 + gamma / (1.0 + used[w])

        if rep > 1.0:
            recent = hist[-40:]
            for w in set(recent):
                if w >= NS and CONTENT[w]:
                    p[w] /= rep ** recent.count(w)
            prev = hist[-1]
            for (b1, b2) in seen_bigrams:
                if b1 == prev and b2 >= NS:
                    p[b2] /= (rep ** 1.5)

        if kws:
            prog = step_i / max(n, 1)
            for i, (k, _t, hard) in enumerate(kws):
                if len(k) > 1:                      # already inside this keyword? finish it
                    for j in range(min(len(k) - 1, len(hist)), 0, -1):
                        if hist[-j:] == list(k[:j]):
                            p[k[j]] *= 1.0 + (30.0 if hard else 8.0) * obey
                            break
                if not kw_done[i]:                  # not yet said: pull it in, harder as the reply goes on
                    p[k[0]] *= 1.0 + (6.0 if hard else 1.5) * obey * (0.5 + prog)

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
            ph = pending_hard()
            if ph and remaining > 1:                # don't stop before the requested keywords appear
                for i in ph:
                    queue.extend(kws[i][0])
                emit(queue.pop(0))
                continue
            break
        emit(w)
    return out


def answer(S, text, n, temp, top_p, mode, rep, beta, gamma, turns=None, window=0, return_ids=False, obey=None):
    """turns: list of earlier (user_ids, bot_ids); window: context budget in tokens (0 = stateless)."""
    ids_ = encode(text)
    context, topic = None, ids_
    if turns and window > 0:
        ids_ = ids_[-max(16, window - n - 3):]       # an over-long prompt keeps its tail
        context, _ = build_window(turns, len(ids_), n, window)
        # A short follow-up ("why?", "give an example") carries little topic by itself: borrow the
        # previous question's content words for retrieval, the context vector and copy-boosting.
        if sum(1 for t in ids_ if t >= NS and CONTENT[t]) < 3:
            topic = list(turns[-1][0]) + list(ids_)
    near = S["retr"].top(topic)
    boost = S["retr"].boost(near)
    obey = OBEY if obey is None else obey
    kws = extract_keywords(text, S["retr"].idf) if obey > 0 else None
    gen = generate(S, ids_, n, temp, top_p, mode, rep, beta, boost, gamma, context=context, topic_ids=topic,
                   keywords=kws, obey=obey)
    out = (detok(gen), [i for i, _ in near])
    return out + (gen, ids_) if return_ids else out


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


# ============================================================ VALIDITY GATE
# Paper 1 (Valid Truth): REAL = valid evidence AND valid proposition. Weakest criterion decides each side.
# Paper 2 (Excluded Middle): validity is bivalent; certifying it is not. margin = score - threshold,
#   certified valid / certified invalid / ambiguous (inside resolution). Ambiguous != invalid.
GATE_THR = dict(verifiable=0.50, relevant=0.50, sufficient=0.50, consistent=0.15,
                clear=0.50, coverage=0.25, follows=0.50, coherent=0.60)
Z_CERT = 1.64          # one-sided 95% certification
GATE_CELLS = {("valid", "valid"): "REAL",
              ("valid", "invalid"): "NOISE (facts without a valid purpose)",
              ("invalid", "valid"): "HALLUCINATION (well-aimed, no valid evidence)",
              ("invalid", "invalid"): "PURE HALLUCINATION"}


def phi(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def certify(margins, z_cert=Z_CERT):
    """margins: one margin per sample. Returns (status, mean, standard error, confidence)."""
    m = np.asarray(margins, float)
    mean = float(m.mean())
    se = float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else 0.0
    if se < 1e-9:
        z = 0.0 if abs(mean) < 1e-9 else math.copysign(1e9, mean)
    else:
        z = mean / se
    status = "valid" if z > z_cert else "invalid" if z < -z_cert else "ambiguous"
    return status, mean, se, phi(z)


def _cset(ids):
    return {int(t) for t in ids if t >= NS and CONTENT[t]}


def _wt(retr, toks):
    return sum(float(retr.idf[t]) ** 1.2 for t in toks)


EVID_CRIT = ("verifiable", "relevant", "sufficient", "consistent")
PROP_CRIT = ("clear", "coverage", "follows", "coherent")
# Gaps that generation cannot fix: the data has no relevant evidence / the prompt states no clear question.
UNFIXABLE = {"relevant": "no training example is relevant to this prompt (no valid evidence exists in the data)",
             "clear": "the prompt has no content words, so no clear purpose can be stated: rephrase the question"}


def make_sampler(S, text, st, turns=None):
    """Returns f(**overrides) -> answer(..., return_ids=True). Overrides may set n/temp/rep/beta/gamma/obey."""
    def f(**o):
        g = lambda k: o.get(k, st[k])
        return answer(S, text, g("n"), g("temp"), st["top_p"], st["mode"], g("rep"), g("beta"), g("gamma"),
                      turns=turns, window=st.get("ctx", 0), return_ids=True, obey=g("obey"))
    return f


def gate_evaluate(S, text, samples, n_src=5):
    """samples: [(out_text, near_idx_list, gen_ids)]. Returns per-sample evidence / proposition margins."""
    retr = S["retr"]
    q = _cset(encode(text))
    near = samples[0][1]
    sets = [_cset(g) for _, _, g in samples]

    # evidence that depends only on retrieval (shared across samples)
    covs = []
    for i in near:
        ins = {int(t) for t in retr.ins_of(i)}
        covs.append(_wt(retr, q & ins) / (_wt(retr, q) + 1e-9) if q else 0.0)
    relevant = max(covs) if covs else 0.0
    n_good = sum(c >= 0.5 for c in covs)
    src = set()
    for i in near[:n_src]:
        src |= _cset(retr.resp_of(i))
    jac = [len(a & b) / (len(a | b) + 1e-9) for a, b in combinations(sets, 2)] or [0.0]
    consistent = float(np.mean(jac))

    E, P, det = [], [], []
    for (_, _, gen), g in zip(samples, sets):
        n = len(g) or 1
        verifiable = len(g & src) / n if g else 0.0
        need = 1 + len(gen) // 60                      # a longer / stronger claim needs more evidence
        sufficient = min(1.0, n_good / need)
        follows = 1.0 - len(g - src - q) / n           # purpose must not demand more than the evidence gives
        coverage = len(g & q) / len(q) if q else 0.0
        bg = list(zip(gen, gen[1:]))
        coherent = len(set(bg)) / len(bg) if bg else 0.0
        clear = 1.0 if q else 0.0
        e = dict(verifiable=verifiable, relevant=relevant, sufficient=sufficient, consistent=consistent)
        p = dict(clear=clear, coverage=coverage, follows=follows, coherent=coherent)
        E.append(min(e[k] - GATE_THR[k] for k in e))   # strict conjunction: weakest criterion decides
        P.append(min(p[k] - GATE_THR[k] for k in p))
        det.append((e, p))
    return E, P, det, near[:n_src], n_good


def gate_verdict(es, ps):
    if "ambiguous" in (es, ps):
        return "UNCERTIFIED (inside measurement resolution: not known valid, NOT shown invalid)"
    return GATE_CELLS[(es, ps)]


def _judge(S, text, runs):
    """runs: [(out, near, gen, prompt_ids)]. Certifies evidence and proposition for one batch of samples."""
    samples = [(o, nr, g) for o, nr, g, _ in runs]
    E, P, det, src_ids, n_good = gate_evaluate(S, text, samples)
    es, em, ese, ec = certify(E)
    ps, pm, pse, pc = certify(P)
    crit = {}
    for e, p in det:
        for d in (e, p):
            for k_, v in d.items():
                crit.setdefault(k_, []).append(v - GATE_THR[k_])
    crit = {k_: float(np.mean(v)) for k_, v in crit.items()}
    best = int(np.argmax([min(a, b) for a, b in zip(E, P)]))
    return dict(runs=runs, E=E, P=P, det=det, src=[int(i) for i in src_ids], n_good=n_good,
                es=es, em=em, ese=ese, ec=ec, ps=ps, pm=pm, pse=pse, pc=pc,
                verdict=gate_verdict(es, ps), crit=crit, best=best, score=min(em, pm), over={})


def diagnose(J, over, base):
    """Paper 1, section 7: 'find valid evidence, or state a valid purpose'. Map each failing criterion to a change
    in HOW the reply is generated. Returns (new_overrides, actions) or (None, reason)."""
    cur = lambda k: over.get(k, base[k])
    failing = {k_ for k_, v in J["crit"].items() if v <= 0}
    for status, side in ((J["es"], EVID_CRIT), (J["ps"], PROP_CRIT)):
        if status != "valid":                           # ambiguous side: strengthen its weakest criterion
            failing.add(min(side, key=J["crit"].get))
    blocked = [UNFIXABLE[k_] for k_ in failing if k_ in UNFIXABLE]
    if blocked:
        return None, "; ".join(blocked)
    new, acts = dict(over), []
    for k_ in sorted(failing):
        if k_ in ("verifiable", "follows"):             # ground harder in the retrieved evidence
            new["beta"] = min(20.0, cur("beta") + 4.0)
            new["temp"] = max(0.2, cur("temp") * 0.8)
            acts.append(f"{k_}: retrieval boost -> {new['beta']:.0f}, temp -> {new['temp']:.2f}")
        elif k_ == "consistent":                        # reduce sample-to-sample variance
            new["temp"] = max(0.2, cur("temp") * 0.7)
            new["beta"] = min(20.0, cur("beta") + 2.0)
            acts.append(f"consistent: temp -> {new['temp']:.2f}, retrieval boost -> {new['beta']:.0f}")
        elif k_ == "coverage":                          # speak to the question asked
            new["gamma"] = min(8.0, cur("gamma") + 2.0)
            new["obey"] = min(3.0, max(cur("obey"), 1.0) + 0.5)
            acts.append(f"coverage: copy-from-prompt -> {new['gamma']:.1f}, obey -> {new['obey']:.1f}")
        elif k_ == "coherent":
            new["rep"] = min(2.0, cur("rep") + 0.25)
            acts.append(f"coherent: repetition penalty -> {new['rep']:.2f}")
        elif k_ == "sufficient":                        # a claim may not exceed its evidence: shorten it
            if J["n_good"] < 1:
                return None, "no relevant example strong enough to support even a short claim"
            new["n"] = min(cur("n"), 60 * (2 * J["n_good"] - 1) - 1)
            acts.append(f"sufficient: claim length -> {new['n']} tokens (matched to {J['n_good']} supporting example(s))")
    if new == over:
        return None, "repair knobs are exhausted"
    return new, acts


def gated_answer(S, text, sample_fn, k=GATE_K, strict=False, max_gate=False, rounds=GATE_ROUNDS, base=None):
    """sample_fn(**overrides) -> (out, near_ids, gen_ids, prompt_ids). Fixed k samples per round (more samples do
    not rescue a boundary case). With max_gate: bounded diagnose-and-repair rounds that change the generation,
    then an extractive fallback quoting the best training example. Thresholds are never lowered.
    Returns (out, near, gen, prompt_ids, report)."""
    base = base or dict(temp=S["temp"], beta=S["beta"], gamma=S["gamma"], rep=S["rep"], n=GEN_LEN, obey=OBEY)
    trail, tries, over = [], [], {}
    for rnd in range(rounds + 1 if max_gate else 1):
        J = _judge(S, text, [sample_fn(**over) for _ in range(k)])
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
        if last[1]:                                     # extractive: quote the best training response itself
            ids = [int(t) for t in S["retr"].resp_of(last[1][0])][:base["n"]]
            cand = [(detok(ids), last[1], ids, last[3])] * 2
            J = _judge(S, text, cand)
            J["extractive"], J["extract_id"] = True, int(last[1][0])
            tries.append(J)
            trail.append(f"extractive fallback (verbatim quote of training example #{J['extract_id']}): {J['verdict']}")
            if J["verdict"] == "REAL":
                final = J
    if final is None:
        final = max(tries, key=lambda t: t["score"])

    out, near, gen, pids = final["runs"][final["best"]]
    v = final["verdict"]
    weakest = lambda side: min(side, key=final["crit"].get)
    rep = dict(verdict=v, evidence=(final["es"], final["em"], final["ese"], final["ec"]),
               proposition=(final["ps"], final["pm"], final["pse"], final["pc"]), sources=final["src"],
               weakest_evidence=weakest(EVID_CRIT), weakest_proposition=weakest(PROP_CRIT), trail=trail,
               extractive=bool(final.get("extractive")))
    print(f"\n[gate] {v}")
    if max_gate:
        for t in trail:
            print(f"[gate]   {t}")
    print(f"[gate] evidence    {final['es']:<9} margin {final['em']:+.3f} +/- {final['ese']:.3f}  "
          f"confidence {final['ec']:.2f}  weakest: {rep['weakest_evidence']}")
    print(f"[gate] proposition {final['ps']:<9} margin {final['pm']:+.3f} +/- {final['pse']:.3f}  "
          f"confidence {final['pc']:.2f}  weakest: {rep['weakest_proposition']}")
    print(f"[gate] checkable sources (training example ids): {rep['sources']}")
    if rep["extractive"]:
        print(f"[gate] note: this reply is a verbatim quote of training example #{final['extract_id']}, not generated text")
    if v != "REAL":
        print("[gate] to fix: find valid evidence (rephrase / add data) or state a valid purpose (clearer question)")
    if strict and v != "REAL":
        out = ("[withheld: reply not certified as valid evidence + valid purpose. "
               "Rephrase the question or add keywords so evidence can be found.]")
    return out, near, gen, pids, rep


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

    code_dim = 64 if FAST else 96
    code_mat = build_ppmi_embeddings(full[:PPMI_TOK], dim=code_dim)
    del full

    n_nodes = 320 if FAST else 896
    log(f"Plate: {n_nodes} electrodes (quadratic readout) + instruction-context vector; "
        f"driving over ~{PLATE_TOK:,} tokens")
    plate = Plate(n_nodes, code_mat, seed=3)
    order = np.random.default_rng(1).permutation(len(tr_ins))[: max(2000, PLATE_TOK // 150)]
    sub, smask, sctx = stream_ctx([tr_ins[i] for i in order], [tr_resp[i] for i in order],
                                  code_mat, limit=PLATE_TOK)
    tr_idx = np.where(smask[:-1])[0]

    F_all = plate.feats(sub[:-1])
    Ftr = np.concatenate([F_all[tr_idx], sctx[:-1][tr_idx]], axis=1)
    ytr = sub[tr_idx + 1]
    del F_all, sctx
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr -= mu
    Ftr /= sd

    def feats_ctx(seq, ctx, idx):
        return (np.concatenate([plate.feats(seq[:-1])[idx], ctx[:-1][idx]], axis=1) - mu) / sd

    lim = 3500 if FAST else 6000
    _, _, vctx = stream_ctx(*DATA["val"], code_mat, limit=lim)
    _, _, tctx = stream_ctx(*DATA["test"], code_mat, limit=lim)
    Fva, Fte = feats_ctx(vs, vctx, v_idx), feats_ctx(ts, tctx, t_idx)
    yva, yte = vs[v_idx + 1], ts[t_idx + 1]

    log("Training digital head (response tokens only, conditioned on the instruction)")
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
             temp=0.65, top_p=1.9, rep=1.25, beta=4.0, gamma=0.0)

    log("Instruction-alignment check on held-out prompts (content-token F1 vs reference answer)")
    te_ins, te_resp = DATA["test"]
    nev = 25 if FAST else 60
    gen_len = 50
    res = {}
    configs = [   # (name, mode, retrieval beta, copy-from-instruction gamma)
        ("4-gram only", "trigram", 0.0, 0.0),
        ("log-blend", "blend", 0.0, 0.0),
        ("blend + retr b=3", "blend", 3.0, 0.0),
        ("blend + retr b=6", "blend", 6.0, 0.0),
        ("blend + copy g=1.5", "blend", 0.0, 1.5),
        ("blend + retr b=3 + copy g=1.5", "blend", 3.0, 1.5),
        ("blend + retr b=3 + copy g=3", "blend", 3.0, 3.0),
        ("blend + retr b=6 + copy g=3", "blend", 6.0, 3.0),
    ]
    cfg = {}
    for name, mode, beta, gamma in configs:
        sc = []
        for i in range(nev):
            bst = retr.boost(retr.top(te_ins[i]))
            g = generate(S, te_ins[i], gen_len, S["temp"], S["top_p"], mode, S["rep"], beta, bst, gamma)
            sc.append(f1_content(g, te_resp[i]))
        res[name] = float(np.mean(sc))
        cfg[name] = (mode, beta, gamma)
        log(f"   {name:<32} F1 {res[name]:.3f}")

    best = max((n for n in res if cfg[n][0] == "blend"), key=lambda n: res[n])
    S["beta"], S["gamma"] = cfg[best][1], cfg[best][2]
    log(f"   chosen: '{best}'  (retrieval beta={S['beta']}, copy gamma={S['gamma']})")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(dict(merges=bpe.merges, content=CONTENT), f, protocol=4)
        pickle.dump(S, f, protocol=4)
    log(f"Saved tuned model to {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.0f} MB)")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].barh(list(ppl), list(ppl.values()), color=["#888", "#2a7", "#37c"])
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Held-out response perplexity per BPE token (lower is better)")
    ax[0].set_title("Language modelling (response tokens only)")
    ax[1].barh(list(res), list(res.values()), color="#c63")
    ax[1].tick_params(axis="y", labelsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Content-token F1 vs reference (higher is better)")
    ax[1].set_title("Instruction alignment (F1 vs reference)")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "singularity_instruct_bpe_aligned.png"), dpi=140)
    return S


# ----------------------------------------------------------------- chat
def chat(S):
    st = dict(temp=S["temp"], top_p=S["top_p"], mode="blend", n=GEN_LEN, rep=S["rep"], beta=S["beta"],
              gamma=S["gamma"], ctx=CTX_TOK, obey=OBEY, gate=GATE)
    show = False
    turns = []          # [(user_ids, bot_ids)] - the conversation so far (trimmed by the window when used)
    print("\nAsk or instruct. Commands: /temp /top /len /mode /rep /beta /copy /obey X /ctx N /gate /clear /window /show /tok <text> /quit")
    print(f"Settings: {st}  (len and ctx are in BPE tokens)")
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
                elif cmd == "gate":
                    st["gate"] = not st["gate"]
                    print(f"validity gate: {st['gate']} (strict={STRICT}, k={GATE_K})")
                    continue
                elif cmd == "clear":
                    turns.clear()
                    print("conversation cleared")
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
        sample = make_sampler(S, line, st, turns)
        if st["gate"]:
            out, near, gen, pids, _ = gated_answer(S, line, sample, strict=STRICT, max_gate=MAX_GATE, base=st)
        else:
            out, near, gen, pids = sample()
        if st["ctx"] > 0:
            turns.append((pids, gen))
            del turns[:-200]                       # hard cap on stored turns; the window trims further
        if show:
            for i in near[:3]:
                print("  ~ similar training instruction:", detok(S["retr"].ins_of(i)[:20]))
        print("\nbot> " + out)


def main():
    global DATA
    if LOAD:
        with open(MODEL_PATH, "rb") as f:
            hdr = pickle.load(f)
            set_vocab(BPE(hdr["merges"]), hdr["content"])
            log(f"Found saved model {os.path.basename(MODEL_PATH)} (BPE vocab {V}) - loading it. "
                f"It was trained on whatever data existed then; add --retrain to train on the new dataset.")
            S = pickle.load(f)
    else:
        DATA = prepare_data()
        S = train_model()
    if PROMPT is not None:
        st = dict(temp=S["temp"], top_p=S["top_p"], mode="blend", n=GEN_LEN, rep=S["rep"], beta=S["beta"],
                  gamma=S["gamma"], ctx=0, obey=OBEY)
        sample = make_sampler(S, PROMPT, st)
        if GATE:
            out = gated_answer(S, PROMPT, sample, strict=STRICT, max_gate=MAX_GATE, base=st)[0]
        else:
            out = sample()[0]
        print(out)
    elif "--no-chat" not in sys.argv:
        chat(S)


if __name__ == "__main__":
    main()
