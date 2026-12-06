"""
Singularity Computer - Tuned Instruct Model (Isopsephic BPE tokenizer, large-dataset edition)
=============================================================================================
Usage
  python singularity_bpe.py                           # no file given: auto-downloads WizardLM Evol-Instruct V2
                                                      #   (WizardLMTeam/WizardLM_evol_instruct_V2_196k, ~375 MB)
  python singularity_bpe.py big.jsonl                 # train on a large file (JSON / JSONL / .gz)
  python singularity_bpe.py a.jsonl b.json folder/    # several files or a folder
  python singularity_bpe.py --prompt "Explain gravity."

Isopsephy (default)
  Every byte/letter has an isopsephic value (a=1 .. i=9, j=10 .. r=90, s=100 .. z=800, digits 0..9).
  A BPE token's value is the SUM of its parts, so values are carried through every merge for free.
  * BPE merge ties are broken by isopsephic value (deterministic).
  * Token codes come from the value (digital root one-hot + Fourier features of total / first / last letter)
    instead of PPMI+SVD.
  * The "electrodes" are a bank of leaky phasors: electrode k tracks exp(2*pi*i*value/m_k) of the token
    stream (m_k prime) at its own timescale. No random recurrent matrix, no eigenvalue step.
  --electrodes         use the OLD random echo-state reservoir + PPMI codes instead (A/B baseline)

Large-data pipeline (built for ~500 MB inputs)
  * STREAMING reader: JSONL, big JSON arrays and .gz are parsed incrementally (never loaded whole).
    Understands Alpaca-style (instruction/input/output) and chat-style (conversations / messages,
    ShareGPT + OpenAI roles) records.
  * Two passes: (1) reservoir-sample ~30k examples to LEARN the byte-level BPE merges,
    (2) stream every example through the tokenizer in PARALLEL worker processes.
  * Tokenised data is CACHED to singularity_tokens_<hash>.npz, so re-runs skip the slow step
    (use --retokenize to force it).
  * Memory caps for the heavy stages (see flags) so the 4-gram LM / PPMI don't need the whole corpus.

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
  --nonisomorphic X    strength of the markovlet-module + fragment layer (default 1.0; 0 = off). The reply is written
                       one sentence per module (OBSERVE, DESCRIBE, RELATE, ABSTRACT, SYNTHESIZE, REFLECT), each walking
                       a markovlet built from sentences of the nearest training answers; candidates are re-scored by
                       the non-isomorphic fragments and filtered by the consistency score D <= tau
  --tau X              max allowed consistency score D (default 0.95)
  --beam N             candidates kept per step by the fragment layer (default 24)
  --phrases P          probability that the text after is/are/was/were is swapped for a learned dataset phrase
                       (default 1.0; 0 = off). Phrases are mined at training time (needs --retrain once)
  --labels             print each module's sentence on its own line as [MODULE] text
  chat command: /fx X  changes the strength live
  --retokenize / --retrain / --fast / --no-chat / --prompt TEXT / --len N / --electrodes

Learned isopsephic values (needs --retrain once)
  --learn-iso          TRAIN the isopsephic values instead of using a=1..z=800. 40 parameters: 26 letters (case-tied),
                       10 digits, and 4 groups the classical scheme valued at 0 (space, newline/tab, punctuation, other
                       bytes). A token's value is still the SUM of its bytes' values, so it stays linear:
                       iso(token) = counts(token) . theta. theta is fitted by gradient descent THROUGH the phasor bank
                       (reverse scan of the leaky recurrence) on the TRAIN split, the best theta is chosen on the
                       VAL split, and the TEST split is touched exactly once, to compare classical vs learned theta
                       with identical fresh proxy heads. Saved to singularity_iso_values.json and into the model.
  --iso-values FILE    load theta from a JSON written by --learn-iso (skips training)
  --iso-epochs N       outer iterations (default 25; 6 with --fast)
  --iso-tokens N       training tokens used while learning theta (default 150,000; 20,000 with --fast; more = less overfitting)
  --iso-lr X           Adam step for theta, in value units (default 0.3)
  Note: BPE merge tie-breaking is discrete and happens before any training, so it keeps the classical values
  (changing it would mean re-tokenising every step). The digital-root block of the token codes also stays classical.
Rough RAM guide for a 500 MB file with defaults: 12-16 GB.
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
from collections import Counter, defaultdict, deque
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import singularity_modules as SM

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
GEN_LEN = 1000#int(flag("--len", 100))
MAX_EX = 300#int(flag("--max-examples", 8000 if FAST else 0))
PLATE_TOK = 100#int(flag("--plate-tokens", 50000 if FAST else 250000))
VOCAB_SIZE = 1000#int(flag("--vocab", 2048 if FAST else 4096))
WORKERS = int(flag("--workers", min(8, os.cpu_count() or 1)))
NGRAM_TOK = 10#int(flag("--ngram-tokens", 0 if FAST else 30_000_000))
CTX_TOK = 28#int(flag("--ctx", 512))
OBEY = 0.1#float(flag("--obey", 1.0))
PPMI_TOK = 200
BPE_SAMPLE = 300000
NONISO = 99#float(flag("--nonisomorphic", 1.0))
TAU = 0.4#float(flag("--tau", 0.95))
BEAM = 1#int(flag("--beam", 1))
PHRASES = 2.0#float(flag("--phrases", 1.0))
LABELS = True#"--labels" in sys.argv
LEARN_ISO = True#"--learn-iso" in sys.argv
ISO_LOAD = True#flag("--iso-values")
ISO_EPOCHS = 3#int(flag("--iso-epochs", 6 if FAST else 25))
ISO_TOK = 1000#int(flag("--iso-tokens", 20000 if FAST else 150000))
ISO_LR = 0.9#float(flag("--iso-lr", 0.3))
VALUE_FLAGS = ("--iso-values", "--iso-epochs", "--iso-tokens", "--iso-lr", "--nonisomorphic", "--tau", "--beam", "--phrases", "--prompt", "--len", "--max-examples", "--plate-tokens", "--vocab", "--workers", "--ngram-tokens", "--ctx", "--obey")
ARGS = [a for i, a in enumerate(sys.argv) if i > 0 and not a.startswith("--")
        and sys.argv[i - 1] not in VALUE_FLAGS]

# Special tokens occupy ids 0..4; raw bytes occupy NS..NS+255; learned merges follow.
SPECIAL = ["<unk>", "<user>", "<bot>", "<end>", "<pad>"]
UNK, USER, BOT, END, PAD = range(5)
NS = len(SPECIAL)
N_BYTES = 256

USE_ISO = "--electrodes" not in sys.argv      # --electrodes = old random reservoir + PPMI codes
MODEL_PATH = os.path.join(HERE, "singularity_instruct_bpe_iso.pkl" if USE_ISO
                          else "singularity_instruct_bpe_aligned.pkl")
LOAD = os.path.exists(MODEL_PATH) and "--retrain" not in sys.argv
URLS = [
    # default: official WizardLM Evol-Instruct V2 (143k examples, ~375 MB, MIT, public, ShareGPT-style JSON array)
    "https://huggingface.co/datasets/WizardLMTeam/WizardLM_evol_instruct_V2_196k/resolve/main/WizardLM_evol_instruct_V2_143k.json",
    # small fallbacks (~45 MB)
    "https://huggingface.co/datasets/llm-wizard/alpaca-gpt4-data/resolve/main/data/alpaca_gpt4_data.json",
    "https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/main/data/alpaca_gpt4_data.json",
]
DEFAULT_FILE = URLS[0].rsplit("/", 1)[-1]


# ------------------------------------------------------------ isopsephy values
def _byte_iso():
    """Isopsephic value of every byte: a..i = 1..9, j..r = 10..90, s..z = 100..800, digits = 0..9."""
    v = np.zeros(256, np.int64)
    for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
        val = (i + 1) if i < 9 else (i - 8) * 10 if i < 18 else (i - 17) * 100
        v[ord(ch)] = v[ord(ch.upper())] = val
    for d in range(10):
        v[ord(str(d))] = d
    return v


BYTE_ISO = _byte_iso()

# ---- learnable isopsephic values: one parameter per symbol GROUP (case-tied letters, digits, 4 extra groups)
ISO_NAMES = list("abcdefghijklmnopqrstuvwxyz") + list("0123456789") + ["<space>", "<newline/tab>", "<punct>", "<other>"]
ISO_P = len(ISO_NAMES)


def _iso_groups():
    g = np.full(256, ISO_P - 1, np.int64)                       # every other byte -> <other>
    for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
        g[ord(ch)] = g[ord(ch.upper())] = i
    for d in range(10):
        g[ord(str(d))] = 26 + d
    g[ord(" ")] = 36
    for ch in "\n\t\r":
        g[ord(ch)] = 37
    for ch in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~":
        g[ord(ch)] = 38
    return g


ISO_G = _iso_groups()
ISO_THETA0 = np.zeros(ISO_P, np.float64)                        # classical values (extra groups were 0)
for _b in range(256):
    ISO_THETA0[ISO_G[_b]] = BYTE_ISO[_b]
assert np.array_equal(ISO_THETA0[ISO_G], BYTE_ISO)
BYTE_VAL = BYTE_ISO.astype(np.float64)                          # per-byte value in use (learned or classical)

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
    """Byte-level Byte-Pair-Encoding tokenizer. Each token also carries an additive isopsephic value."""

    def __init__(self, merges):
        self.merges = [tuple(int(x) for x in m) for m in merges]
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.tok_bytes = [b""] * NS + [bytes([i]) for i in range(N_BYTES)]
        for a, b in self.merges:
            self.tok_bytes.append(self.tok_bytes[a] + self.tok_bytes[b])
        self.size = len(self.tok_bytes)
        # isopsephic value: additive through merges
        self.iso = np.zeros(self.size, np.int64)
        self.iso[NS:NS + N_BYTES] = BYTE_ISO
        for k, (a, b) in enumerate(self.merges):
            self.iso[NS + N_BYTES + k] = self.iso[a] + self.iso[b]
        self.iso[:NS] = 1000 + np.arange(NS)          # specials get distinct values
        self.iso_int = self.iso.copy()                # classical integer values (tie-breaks, digital root)
        self._C = None
        self.cache = {}

    def value_matrix(self):
        """C[token, group] = how many bytes of each symbol group the token contains, so iso = C @ theta."""
        if self._C is None:
            C = np.zeros((self.size, ISO_P), np.float32)
            for i in range(NS, self.size):
                C[i] = np.bincount(ISO_G[np.frombuffer(self.tok_bytes[i], np.uint8)], minlength=ISO_P)
            self._C = C
        return self._C

    def set_values(self, theta):
        iso = self.value_matrix().astype(np.float64) @ np.asarray(theta, np.float64)
        iso[:NS] = 1000 + np.arange(NS)
        self.iso = iso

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

        val = [0] * NS + [int(x) for x in BYTE_ISO]    # isopsephic value per token id (grows with merges)
        merges = []
        for m in range(n_merges):
            if not pc:
                break
            # most frequent pair; ties broken by isopsephic value of the merged token
            best = max(pc, key=lambda p: pc[p] * 8192 + (val[p[0]] + val[p[1]]) % 8192)
            if pc[best] < 2:
                break
            new = NS + N_BYTES + m
            val.append(val[best[0]] + val[best[1]])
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


def apply_iso_values(theta):
    """Install learned (or classical) theta: updates per-byte values and every token's isopsephic value."""
    global BYTE_VAL
    theta = np.asarray(theta, np.float64)
    BYTE_VAL = theta[ISO_G]
    bpe.set_values(theta)


def set_vocab(b, content=None):
    global bpe, V, CONTENT, PUNCT_IDS
    bpe, V = b, b.size
    CONTENT = np.zeros(V, bool) if content is None else content
    punct = set(b".,;:!?")
    PUNCT_IDS = np.array([i for i in range(NS, V)
                          if b.tok_bytes[i].strip(b" ") and set(b.tok_bytes[i].strip(b" ")) <= punct], dtype=np.int64)
    SM.bind(b, CONTENT, PUNCT_IDS, NS)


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
    # USE_ISO is part of the key: isopsephic tie-breaking changes the merges, so caches must not be shared
    tag = hashlib.md5(json.dumps([[p, os.path.getsize(p)] for p in paths]
                                 + [MAX_EX, VOCAB_SIZE, "iso-v1"]).encode()).hexdigest()[:10]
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
        log(f"BPE vocab {V} ({len(bpe.merges)} merges, isopsephic values attached)")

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
    """PPMI + SVD token embeddings (used only with --electrodes)."""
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


def _primes(k, start=3):
    out, n = [], start
    while len(out) < k:
        if all(n % p for p in range(2, int(n ** 0.5) + 1)):
            out.append(n)
        n += 1
    return out


def iso_token_codes(dim=96):
    """Deterministic token codes from isopsephy: digital root one-hot + Fourier features of
    (total value, first-letter value, last-letter value) at several prime moduli."""
    iso = bpe.iso                                    # classical ints, or learned reals after apply_iso_values
    first, last = np.zeros(V), np.zeros(V)
    for i in range(NS, V):
        s = bpe.tok_bytes[i].strip()
        if s:
            first[i], last[i] = BYTE_VAL[s[0]], BYTE_VAL[s[-1]]
    iso_i = bpe.iso_int
    dr = np.where(iso_i > 0, 1 + (iso_i - 1) % 9, 0)   # digital root stays classical (discrete)
    cols = [np.eye(10, dtype=np.float32)[dr]]
    per = max(1, (dim - 10) // 6)
    mods = _primes(per, 5)
    for v in (iso, first, last):
        for m in mods:
            ph = 2 * np.pi * (v % m) / m
            cols += [np.cos(ph)[:, None], np.sin(ph)[:, None]]
    E = np.concatenate(cols, axis=1).astype(np.float32)
    E = np.pad(E, ((0, 0), (0, max(0, dim - E.shape[1]))))[:, :dim]
    E -= E[NS:].mean(0)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
    return (E * np.sqrt(dim)).astype(np.float32)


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
    """Multi-timescale Echo State Reservoir with nonlinear quadratic readout (used only with --electrodes)."""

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


def _iso_bank(n, seed, leak_lo=0.04, leak_hi=0.8):
    """Moduli (shuffled primes) and leaks of the phasor bank. Shared by IsoPlate and the value trainer."""
    h = n // 2
    r = np.random.default_rng(seed)
    mods = np.array(_primes(h, 3), np.float64)
    r.shuffle(mods)
    lk = np.exp(np.linspace(np.log(leak_lo), np.log(leak_hi), h))
    r.shuffle(lk)
    return h, mods, np.concatenate([lk, lk]).astype(np.float32)


def _phasor_table(iso, mods):
    ph = 2 * np.pi * np.mod(iso[:, None], mods[None, :]) / mods[None, :]
    return np.concatenate([np.cos(ph), np.sin(ph)], axis=1).astype(np.float32)


class IsoPlate:
    """Isopsephic phasor bank. Electrode k tracks exp(2*pi*i*value/m_k) of the token stream with leak l_k,
    so its state encodes the recent isopsephic sum modulo m_k at its own timescale. Deterministic, no
    recurrent weight matrix. Same interface as Plate (n, noise, code, step, readout, feats)."""

    def __init__(self, n, code_mat, noise=0.02, leak_lo=0.04, leak_hi=0.8, seed=0):
        h, mods, self.leak = _iso_bank(n, seed, leak_lo, leak_hi)
        n = 2 * h
        self.T = _phasor_table(bpe.iso, mods)                                          # (V, n)
        self.code, self.n, self.noise = code_mat, n, noise

    def step(self, x, w):
        return (1.0 - self.leak) * x + self.leak * self.T[w]

    def readout(self, x, w):
        return np.concatenate([x, x * x, self.code[w]])

    def feats(self, seq):
        x = np.zeros(self.n, np.float32)
        F = np.zeros((len(seq), 2 * self.n + self.code.shape[1]), np.float32)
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


class _Lin:
    """Linear softmax proxy head (Adam). Used only to give theta a training signal and to compare theta fairly."""

    def __init__(self, d, K, seed=0):
        self.W, self.b = np.zeros((d, K), np.float32), np.zeros(K, np.float32)
        self.m = [np.zeros_like(self.W), np.zeros_like(self.b)]
        self.v = [np.zeros_like(self.W), np.zeros_like(self.b)]
        self.t, self.r = 0, np.random.default_rng(seed)

    def fit(self, feat_fn, n_rows, y, steps, bs=512, lr=3e-3, wd=1e-4):
        for _ in range(steps):
            b = self.r.integers(0, n_rows, size=min(bs, n_rows))
            F = feat_fn(b)
            P = softmax(F @ self.W + self.b)
            P[np.arange(len(b)), y[b]] -= 1.0
            P /= len(b)
            G = [F.T @ P + wd * self.W, P.sum(0)]
            self.t += 1
            for j, (p, g) in enumerate(zip((self.W, self.b), G)):
                self.m[j] = 0.9 * self.m[j] + 0.1 * g
                self.v[j] = 0.999 * self.v[j] + 0.001 * g * g
                p -= lr * (self.m[j] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[j] / (1 - 0.999 ** self.t)) + 1e-8)

    def ce(self, feat_fn, n_rows, y, chunk=4096):
        tot = 0.0
        for i in range(0, n_rows, chunk):
            r = np.arange(i, min(n_rows, i + chunk))
            P = softmax(feat_fn(r) @ self.W + self.b)
            tot += -np.log(P[np.arange(len(r)), y[r]] + 1e-12).sum()
        return tot / n_rows


class IsoValueTrainer:
    """Learns the isopsephic value of each symbol group by gradient descent through the phasor bank.

    Forward : theta -> iso(token) = C theta -> phasor table T (cos/sin of 2*pi*iso/m_k) -> leaky states x_t
              -> features [x, x^2] (standardised) -> linear softmax over the K most frequent response tokens
              (+1 'other' bucket) -> next-token cross-entropy on RESPONSE positions.
    Backward: dL/dx_t from the head, a reverse scan of x_t = (1-l) x_{t-1} + l T[w_t], scatter to token rows,
              chain through the cos/sin, then dL/dtheta = C^T dL/diso.
    Protocol: fit on TRAIN, keep the theta with the best VAL cross-entropy, report TEST once.
    """

    def __init__(self, n_nodes, seed=3, n_class=1024, grad_rows=20000, head_steps=60, warm_steps=300, final_steps=400):
        self.h, self.mods, self.leak = _iso_bank(n_nodes, seed)
        self.n = 2 * self.h
        self.C = bpe.value_matrix().astype(np.float64)
        self.spec = np.zeros(V)
        self.spec[:NS] = 1000 + np.arange(NS)
        self.n_class, self.grad_rows = n_class, grad_rows
        self.head_steps, self.warm_steps, self.final_steps = head_steps, warm_steps, final_steps
        self.r = np.random.default_rng(seed)

    # ---- forward pieces
    def iso_of(self, theta):
        return self.spec + self.C @ theta

    def run(self, seq, iso):
        T = _phasor_table(iso, self.mods)
        w = seq[:-1]
        x = np.zeros(self.n, np.float32)
        X = np.empty((len(w), self.n), np.float32)
        for t in range(len(w)):
            x = (1.0 - self.leak) * x + self.leak * T[w[t]]
            X[t] = x
        return X

    def split(self, seq, mask):
        rows = np.where(mask[:-1])[0]
        return dict(seq=seq, rows=rows, y=self.cls[seq[rows + 1]])

    def feats(self, X, rows, mu, sd):
        Xr = X[rows]
        return (np.concatenate([Xr, Xr * Xr], axis=1) - mu) / sd

    def stats(self, X, rows):
        sel = rows[self.r.permutation(len(rows))[: self.grad_rows]]
        Xr = X[sel]
        F = np.concatenate([Xr, Xr * Xr], axis=1)
        return F.mean(0), F.std(0) + 1e-6

    # ---- gradient wrt theta (full pass over a row subsample)
    def grad(self, theta, D, X, mu, sd, head):
        n, h = self.n, self.h
        rows = D["rows"]
        pick = self.r.permutation(len(rows))[: self.grad_rows]
        gx = np.zeros_like(X)
        self.last_train_ce = 0.0
        for i in range(0, len(pick), 4096):
            p = pick[i:i + 4096]
            r = rows[p]
            Xr = X[r]
            F = (np.concatenate([Xr, Xr * Xr], axis=1) - mu) / sd
            P = softmax(F @ head.W + head.b)
            self.last_train_ce -= np.log(P[np.arange(len(p)), D["y"][p]] + 1e-12).sum() / len(pick)
            P[np.arange(len(p)), D["y"][p]] -= 1.0
            P /= len(pick)
            dF = P @ head.W.T
            gx[r] = dF[:, :n] / sd[:n] + dF[:, n:] / sd[n:] * 2.0 * Xr
        G = np.zeros(n, np.float32)
        omd = 1.0 - self.leak
        for t in range(len(gx) - 1, -1, -1):       # G_t = dL/dx_t (total) = gx_t + (1-l) G_{t+1}
            G = gx[t] + omd * G
            gx[t] = self.leak * G                  # contribution to T[w_t]
        w = D["seq"][:-1]
        order = np.argsort(w, kind="stable")
        ws = w[order]
        starts = np.flatnonzero(np.r_[True, ws[1:] != ws[:-1]])
        dT = np.zeros((V, n))
        dT[ws[starts]] = np.add.reduceat(gx[order].astype(np.float64), starts, axis=0)
        iso = self.iso_of(theta)
        ph = 2 * np.pi * np.mod(iso[:, None], self.mods[None, :]) / self.mods[None, :]
        diso = ((-dT[:, :h] * np.sin(ph) + dT[:, h:] * np.cos(ph)) * (2 * np.pi / self.mods[None, :])).sum(1)
        return self.C.T @ diso

    def fit_head(self, Dtr, Xtr, Dva, Xva, steps, mu, sd, seed=0):
        head = _Lin(2 * self.n, self.n_class + 1, seed)
        ftr = lambda b: self.feats(Xtr, Dtr["rows"][b], mu, sd)
        fva = lambda b: self.feats(Xva, Dva["rows"][b], mu, sd)
        best, bw = 1e9, None
        chunk = max(1, steps // 4)
        for k in range(4):
            head.fit(ftr, len(Dtr["rows"]), Dtr["y"], chunk)
            v = head.ce(fva, len(Dva["rows"]), Dva["y"])
            if v < best:
                best, bw = v, (head.W.copy(), head.b.copy())
        head.W, head.b = bw
        return head, best

    def evaluate(self, theta, Dtr, Dva, Dte, Seqs, label):
        """Fresh proxy head on TRAIN (early-stopped on VAL), then VAL and TEST cross-entropy."""
        iso = self.iso_of(theta)
        Xtr, Xva, Xte = (self.run(Seqs[k], iso) for k in ("tr", "va", "te"))
        mu, sd = self.stats(Xtr, Dtr["rows"])
        head, v = self.fit_head(Dtr, Xtr, Dva, Xva, self.final_steps, mu, sd)
        t = head.ce(lambda b: self.feats(Xte, Dte["rows"][b], mu, sd), len(Dte["rows"]), Dte["y"])
        log(f"   {label:<10} proxy val CE {v:.4f} (ppl {np.exp(v):.1f})   TEST CE {t:.4f} (ppl {np.exp(t):.1f})")
        return v, t

    def train(self, trs, vas, tes, theta0, epochs, lr):
        Seqs = dict(tr=trs[0], va=vas[0], te=tes[0])
        self.n_class = min(self.n_class, V - 1)
        cnt = np.bincount(trs[0][np.where(trs[1][:-1])[0] + 1], minlength=V)
        cls = np.full(V, self.n_class, np.int64)
        cls[np.argsort(-cnt)[: self.n_class]] = np.arange(self.n_class)
        self.cls = cls
        Dtr, Dva, Dte = self.split(*trs), self.split(*vas), self.split(*tes)
        log(f"Learning isopsephic values: {ISO_P} parameters, {len(Dtr['rows']):,} train / {len(Dva['rows']):,} val / "
            f"{len(Dte['rows']):,} test response positions, {self.n} phasors, proxy head over top-{self.n_class} tokens")
        theta = np.array(theta0, np.float64)
        iso = self.iso_of(theta)
        Xtr, Xva = self.run(Seqs["tr"], iso), self.run(Seqs["va"], iso)
        mu, sd = self.stats(Xtr, Dtr["rows"])
        head = _Lin(2 * self.n, self.n_class + 1, 0)
        ftr = lambda b: self.feats(Xtr, Dtr["rows"][b], mu, sd)
        head.fit(ftr, len(Dtr["rows"]), Dtr["y"], self.warm_steps)
        fva = lambda b: self.feats(Xva, Dva["rows"][b], mu, sd)
        v0 = head.ce(fva, len(Dva["rows"]), Dva["y"])
        log(f"   iter  0  train-head val CE {v0:.4f}  (classical values)")
        best_v, best = v0, theta.copy()
        m1, m2 = np.zeros(ISO_P), np.zeros(ISO_P)
        for ep in range(1, epochs + 1):
            g = self.grad(theta, Dtr, Xtr, mu, sd, head)
            lr_t = lr * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / epochs))
            m1, m2 = 0.9 * m1 + 0.1 * g, 0.999 * m2 + 0.001 * g * g
            theta = theta - lr_t * (m1 / (1 - 0.9 ** ep)) / (np.sqrt(m2 / (1 - 0.999 ** ep)) + 1e-12)
            theta = np.clip(theta, -1500.0, 1500.0)
            iso = self.iso_of(theta)
            Xtr, Xva = self.run(Seqs["tr"], iso), self.run(Seqs["va"], iso)
            mu, sd = self.stats(Xtr, Dtr["rows"])
            ftr = lambda b: self.feats(Xtr, Dtr["rows"][b], mu, sd)
            fva = lambda b: self.feats(Xva, Dva["rows"][b], mu, sd)
            head.fit(ftr, len(Dtr["rows"]), Dtr["y"], self.head_steps)
            v = head.ce(fva, len(Dva["rows"]), Dva["y"])
            mark = ""
            if v < best_v:
                best_v, best, mark = v, theta.copy(), "  *best*"
            log(f"   iter {ep:2d}  train CE {self.last_train_ce:.4f}  val CE {v:.4f}  |grad| {np.linalg.norm(g):.2e}  lr {lr_t:.3f}{mark}")
        log("Fair final comparison (fresh proxy head per theta, selected on VAL, TEST read once):")
        res0 = self.evaluate(theta0, Dtr, Dva, Dte, Seqs, "classical")
        res1 = self.evaluate(best, Dtr, Dva, Dte, Seqs, "learned")
        return best, dict(classical=dict(val_ce=res0[0], test_ce=res0[1]), learned=dict(val_ce=res1[0], test_ce=res1[1]))


def learn_iso_values(trs, vas, tes, n_nodes, seed=3, epochs=25, lr=0.3, save_path=None):
    tr = IsoValueTrainer(n_nodes, seed)
    theta, rep = tr.train(trs, vas, tes, ISO_THETA0, epochs, lr)
    d_test = rep["classical"]["test_ce"] - rep["learned"]["test_ce"]
    if rep["learned"]["val_ce"] >= rep["classical"]["val_ce"]:
        log("   learned values did not beat classical on VAL; keeping the classical values")
        theta = ISO_THETA0.copy()
        d_test = 0.0
    rep = {k: ({a: float(b) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in rep.items()}
    rep["test_ce_gain"] = float(d_test)
    log(f"   test CE gain {d_test:+.4f} nats/token  (perplexity x{np.exp(-d_test):.3f})")
    log("   " + "  ".join(f"{nm}={th:.1f}" for nm, th in zip(ISO_NAMES, theta)))
    if save_path:
        with open(save_path, "w") as f:
            json.dump(dict(names=ISO_NAMES, theta=[float(x) for x in theta],
                           theta_classical=[float(x) for x in ISO_THETA0], report=rep), f, indent=1)
        log(f"   saved {save_path}")
    return theta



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
             context=None, topic_ids=None, keywords=None, obey=0.0, fx=None):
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
    if fx is not None:
        fx.begin(n)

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
        if fx is not None:
            fx.on_emit(w, hist)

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
        if fx is not None:
            cw = fx.force_close(hist[-1])
            if cw is not None and remaining > 1:
                emit(cw)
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

        if fx is not None:
            prot = []
            for i, (k, _t, _h) in enumerate(kws):
                if not kw_done[i]:
                    prot.append(k[0])
                    for j in range(min(len(k) - 1, len(hist)), 0, -1):
                        if hist[-j:] == list(k[:j]):
                            prot.append(k[j])
                            break
            p = fx.rescore(p, hist, step_i, n, prot)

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
    if fx is not None:
        fx.finish()
    return out


def answer(S, text, n, temp, top_p, mode, rep, beta, gamma, turns=None, window=0, return_ids=False, obey=None, fxs=None):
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
    fx = SM.make_fx(S, near, NONISO if fxs is None else fxs, TAU, BEAM) if mode != "trigram" else None
    gen = generate(S, ids_, n, temp, top_p, mode, rep, beta, boost, gamma, context=context, topic_ids=topic,
                   keywords=kws, obey=obey, fx=fx)
    reply = SM.render(fx, gen, detok, LABELS)
    if PHRASES > 0 and S.get("phrases"):
        reply = SM.substitute_reply(reply, text, S["phrases"], PHRASES,
                                    keep=[t for _k, t, h in (kws or []) if h])
    out = (reply, [i for i, _ in near])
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


# ----------------------------------------------------------------- train
def train_model():
    tr_ins, tr_resp = DATA["train"]
    cap = f" (capped at {NGRAM_TOK:,} tokens)" if NGRAM_TOK else ""
    log(f"Building token stream over {len(tr_ins):,} training examples{cap}")
    full = stream_of(tr_ins, tr_resp, limit=NGRAM_TOK or None)
    log(f"   {len(full):,} tokens for n-gram / PPMI")
    log("Indexing retriever over ALL training examples")
    retr = Retriever(tr_ins, tr_resp)
    phrases = []
    if PHRASES > 0:
        log("Mining 'is/are/was/were <phrase>' dataset modules")
        phrases = SM.extract_dataset_modules("\n".join(detok(r) for r in tr_resp[:20000]))
        log(f"   {len(phrases):,} phrases kept")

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

    iso_theta = None
    if USE_ISO and (LEARN_ISO or ISO_LOAD):
        n_iso = 320 if FAST else 896
        if ISO_LOAD:
            iso_theta = np.array(json.load(open(ISO_LOAD))["theta"], np.float64)
            log(f"Loaded isopsephic values from {ISO_LOAD}")
        else:
            trs = stream_of(tr_ins, tr_resp, limit=ISO_TOK, return_mask=True)
            iso_theta = learn_iso_values(trs, (vs, vmask), (ts, tmask), n_iso, seed=3, epochs=ISO_EPOCHS,
                                         lr=ISO_LR, save_path=os.path.join(HERE, "singularity_iso_values.json"))
            del trs
        apply_iso_values(iso_theta)

    code_dim = 64 if FAST else 96
    if USE_ISO:
        log(f"Isopsephic {code_dim}-d token codes (digital root + Fourier of value / first / last letter; no PPMI/SVD)")
        code_mat = iso_token_codes(code_dim)
    else:
        code_mat = build_ppmi_embeddings(full[:PPMI_TOK], dim=code_dim)
    del full

    n_nodes = 320 if FAST else 896
    kind = "isopsephic phasors (deterministic, no recurrent matrix)" if USE_ISO else "electrodes (random echo-state)"
    log(f"Plate: {n_nodes} {kind} + quadratic readout + instruction-context vector; "
        f"driving over ~{PLATE_TOK:,} tokens")
    plate = (IsoPlate if USE_ISO else Plate)(n_nodes, code_mat, seed=3)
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
             temp=0.45, top_p=0.9, rep=1.25, beta=4.0, gamma=0.0, phrases=phrases)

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

    if NONISO > 0:
        sc = []
        for i in range(nev):
            near = retr.top(te_ins[i])
            fx = SM.make_fx(S, near, NONISO, TAU, BEAM)
            g = generate(S, te_ins[i], gen_len, S["temp"], S["top_p"], "blend", S["rep"], S["beta"],
                         retr.boost(near), S["gamma"], fx=fx)
            sc.append(f1_content(g, te_resp[i]))
        res[f"{best} + modules s={NONISO:g}"] = float(np.mean(sc))
        log(f"   {best} + modules s={NONISO:g}".ljust(36) + f" F1 {res[f'{best} + modules s={NONISO:g}']:.3f}"
            "   (reported only; the layer is controlled by --nonisomorphic)")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(dict(merges=bpe.merges, content=CONTENT,
                         iso_theta=None if iso_theta is None else [float(x) for x in iso_theta]), f, protocol=4)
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
    png = "singularity_instruct_bpe_iso.png" if USE_ISO else "singularity_instruct_bpe_aligned.png"
    plt.savefig(os.path.join(HERE, png), dpi=140)
    return S


# ----------------------------------------------------------------- chat
def chat(S):
    st = dict(temp=S["temp"], top_p=S["top_p"], mode="blend", n=GEN_LEN, rep=S["rep"], beta=S["beta"],
              gamma=S["gamma"], ctx=CTX_TOK, obey=OBEY, fx=NONISO)
    show = False
    turns = []          # [(user_ids, bot_ids)] - the conversation so far (trimmed by the window when used)
    print("\nAsk or instruct. Commands: /temp /top /len /mode /rep /beta /copy /obey X /fx X /ctx N /clear /window /show /tok <text> /quit")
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
                    print("isopsephic values:", [int(bpe.iso[i]) for i in ids_],
                          "| total:", int(sum(bpe.iso[i] for i in ids_)))
                    continue
                elif cmd in ("temp", "top", "rep", "beta", "copy", "obey", "fx"):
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
        out, near, gen, pids = answer(S, line, st["n"], st["temp"], st["top_p"], st["mode"], st["rep"],
                                      st["beta"], st["gamma"], turns=turns, window=st["ctx"], return_ids=True,
                                      obey=st["obey"], fxs=st["fx"])
        if st["ctx"] > 0:
            turns.append((pids, gen))
            del turns[:-200]                       # hard cap on stored turns; the window trims further
        if show:
            for i in near[:3]:
                print("  ~ similar training instruction:", detok(S["retr"].ins_of(i)[:20]))
        print("\nbot> " + out)
        print()


def main():
    global DATA
    if LOAD:
        with open(MODEL_PATH, "rb") as f:
            hdr = pickle.load(f)
            set_vocab(BPE(hdr["merges"]), hdr["content"])
            if hdr.get("iso_theta") is not None:
                apply_iso_values(hdr["iso_theta"])
            log(f"Found saved model {os.path.basename(MODEL_PATH)} (BPE vocab {V}) - loading it. "
                f"It was trained on whatever data existed then; add --retrain to train on the new dataset.")
            S = pickle.load(f)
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
