"""
Instruction-tuned N-gram Transition-Matrix LLM + BPE  (trained on alpaca_gpt4_data.json)
-------------------------------------------------------------------------------------------
An "instruct" model in the chat sense: it is trained on (instruction, input, response) triples
rendered with a chat template, and it answers conversations made of system / user / assistant turns.

Chat template (special tokens are atomic and never BPE-split):
    <|system|>\n{system}<|end|>\n
    <|user|>\n{instruction}\n\n{input}<|end|>\n
    <|assistant|>\n{response}<|end|>\n

Matrix (stored transposed, so  signals = W @ x ):
    Rows    (Y): response n-grams, padded  <|assistant|>... response ...<|end|>   (exp-weighted)
    Columns (X): user-turn n-grams. The instruction and the optional input are featurised
                 separately, each with its own turn-opener / <|end|> padding, so the opening
                 verb ("write", "explain", "list" ...) and the closing constraints ("in one
                 sentence.") become position-aware features                       (log-weighted)

Inference:
    llm.chat([{"role": "system", "content": ...}, {"role": "user", "content": ...}, ...])
    session = llm.session(system="..."); session.say("hello")      # multi-turn, keeps history
    llm.generate_text("prompt")                                    # single-turn convenience

Multi-turn: earlier user turns still contribute to the signal vector with geometric decay, and the
system prompt contributes with a small constant weight, so follow-ups keep their topic.

Usage:  python trigram_matrix_llm.py [--n 4] [--max-pairs 5000] [--bpe-merges 4000] [--system "..."]
        Chat commands:  /reset  /system <text>  /template  /quit
        Send an Alpaca-style input with   instruction ||| input
"""
import argparse, heapq, json, os, pickle, re, time, urllib.request
import numpy as np
import scipy.sparse as sp
from collections import Counter, defaultdict

# ---- chat special tokens -------------------------------------------------------------
SYSTEM, USER, INPUT, ASSISTANT, END = "<|system|>", "<|user|>", "<|input|>", "<|assistant|>", "<|end|>"
SPECIALS = {SYSTEM, USER, INPUT, ASSISTANT, END}
DEFAULT_SYSTEM = "You are a helpful assistant."
FALLBACK_REPLY = "I'm not sure how to help with that yet. Could you rephrase or give me more detail?"

EOW = "</w>"  # BPE end-of-word marker appended to the last symbol of every word
HERE = os.path.dirname(os.path.abspath(__file__))
ALPACA_PATH = os.path.join(HERE, "alpaca_gpt4_data.json")
ALPACA_URL = ("https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/"
              "GPT-4-LLM/main/data/alpaca_gpt4_data.json")


def load_alpaca_pairs(path=ALPACA_PATH, max_pairs=None):
    """Training triples (instruction, input, output) from alpaca_gpt4_data.json."""
    if not os.path.exists(path):
        print(f"Downloading {ALPACA_URL} ...")
        urllib.request.urlretrieve(ALPACA_URL, path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    triples = [(d["instruction"].strip(), d.get("input", "").strip(), d["output"]) for d in data]
    return triples[:max_pairs] if max_pairs else triples


def _norm_triples(pairs):
    """Accept (instruction, output) pairs or (instruction, input, output) triples."""
    return [(p[0], "", p[1]) if len(p) == 2 else (p[0], p[1], p[2]) for p in pairs]


def tokenize(text):
    """Pre-tokenisation: lowercase whitespace split (BPE then splits words into subwords)."""
    return text.lower().split()


def ngrams(tokens, n=4, left=None, right=None):
    """n-grams of size n. `left` adds n-1 copies of that token in front, `right` adds one at the end."""
    w = ([left] * (n - 1) if left else []) + list(tokens) + ([right] if right else [])
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def format_chat(messages, add_generation_prompt=True):
    """Render a list of {"role", "content"[, "input"]} messages with the chat template."""
    out = []
    for m in messages:
        body = m["content"] + (("\n\n" + m["input"]) if m.get("input") else "")
        out.append(f"<|{m['role']}|>\n{body}{END}\n")
    if add_generation_prompt:
        out.append(f"{ASSISTANT}\n")
    return "".join(out)


# ======================================================================================
# Byte-Pair Encoding
# ======================================================================================
def _word_symbols(word):
    """'cat' -> ['c', 'a', 't</w>']"""
    return list(word[:-1]) + [word[-1] + EOW]


def _merge_symbols(syms, pair, new):
    out, i = [], 0
    while i < len(syms):
        if i < len(syms) - 1 and syms[i] == pair[0] and syms[i + 1] == pair[1]:
            out.append(new); i += 2
        else:
            out.append(syms[i]); i += 1
    return out


class BPE:
    """Word-frequency BPE trainer + encoder/decoder."""

    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self._cache = {}

    @classmethod
    def train(cls, word_counts, num_merges, min_freq=2):
        """Incremental pair counts + lazy max-heap: each merge only touches words containing the pair."""
        words = [[_word_symbols(w), f] for w, f in word_counts.items()]
        pair_counts, where = Counter(), defaultdict(set)
        for idx, (syms, f) in enumerate(words):
            for p in zip(syms, syms[1:]):
                pair_counts[p] += f
                where[p].add(idx)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges = []
        while heap and len(merges) < num_merges:
            negc, pair = heapq.heappop(heap)
            cur = pair_counts.get(pair, 0)
            if cur < min_freq:
                continue
            if cur != -negc:                      # stale entry: re-queue with the true count
                heapq.heappush(heap, (-cur, pair))
                continue
            new = pair[0] + pair[1]
            merges.append(pair)
            touched = set()
            for idx in list(where[pair]):
                syms, f = words[idx]
                merged = _merge_symbols(syms, pair, new)
                if merged == syms:
                    continue
                for p in zip(syms, syms[1:]):
                    pair_counts[p] -= f
                for p in zip(merged, merged[1:]):
                    pair_counts[p] += f
                    where[p].add(idx)
                    touched.add(p)
                words[idx][0] = merged
            pair_counts.pop(pair, None)
            where.pop(pair, None)
            for p in touched:
                if pair_counts[p] > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
        return cls(merges)

    def encode_word(self, word):
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        syms = _word_symbols(word)
        while len(syms) > 1:
            best = min(zip(syms, syms[1:]), key=lambda p: self.ranks.get(p, 1 << 60))
            if best not in self.ranks:
                break
            syms = _merge_symbols(syms, best, best[0] + best[1])
        self._cache[word] = syms
        return syms

    def encode_words(self, words):
        out = []
        for w in words:
            out.extend(self.encode_word(w))
        return out

    @staticmethod
    def decode(tokens):
        text = "".join(t for t in tokens if t not in SPECIALS).replace(EOW, " ")
        return re.sub(r"\s+", " ", text).strip()


# ======================================================================================
# Instruction-following n-gram matrix LLM
# ======================================================================================
class NgramMatrixLLM:
    def __init__(self, pairs=None, n=4, seed=0, max_x=30000, max_y=150000,
                 max_resp_words=120, bpe_merges=4000, cache=True):
        assert n >= 1, "n must be >= 1"
        self.n = n
        self.bpe_merges = bpe_merges
        self.rng = np.random.default_rng(seed)
        cache_file = os.path.join(HERE, f".ngram_instruct_cache_n{n}_bpe{bpe_merges}.pkl")
        if pairs is None and cache and os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                self.__dict__.update(pickle.load(f))
            self.bpe = BPE(self.merges) if self.merges else None
            self.rng = np.random.default_rng(seed)
            return
        self.fit(pairs if pairs is not None else load_alpaca_pairs(),
                 max_x, max_y, max_resp_words, bpe_merges)
        if pairs is None and cache:
            state = {k: v for k, v in self.__dict__.items() if k not in ("rng", "bpe")}
            with open(cache_file, "wb") as f:
                pickle.dump(state, f, protocol=4)

    # ---------- tokenisation (BPE or plain words) ----------
    def encode(self, text, max_words=None):
        words = tokenize(text or "")
        if max_words:
            words = words[:max_words]
        return self.bpe.encode_words(words) if self.bpe else words

    def decode(self, tokens):
        if self.bpe:
            return BPE.decode(tokens)
        return " ".join(t for t in tokens if t not in SPECIALS)

    # ---------- featurisation ----------
    def _turn_ngrams(self, instruction, inp=None):
        """X-side n-grams for one user turn: instruction and input featurised separately."""
        n = self.n
        feats = ngrams(self.encode(instruction), n, left=USER, right=END)
        if inp:
            feats += ngrams(self.encode(inp), n, left=INPUT, right=END)
        return feats

    # ---------- training ----------
    def fit(self, pairs, max_x=30000, max_y=150000, max_resp_words=120, bpe_merges=4000):
        t0, n = time.time(), self.n
        pairs = _norm_triples(pairs)

        # 1) learn BPE merges from instruction + input + (truncated) response words
        if bpe_merges and bpe_merges > 0:
            wc = Counter()
            for ins, inp, res in pairs:
                wc.update(tokenize(ins)); wc.update(tokenize(inp))
                wc.update(tokenize(res)[:max_resp_words])
            self.bpe = BPE.train(wc, bpe_merges)
            self.merges = self.bpe.merges
        else:
            self.bpe, self.merges = None, []
        self.bpe_seconds = time.time() - t0

        # 2) n-grams: user turn (X) and assistant turn (Y)
        ins_tg, res_tg = [], []
        ins_counts, res_counts = Counter(), Counter()
        for ins, inp, res in pairs:
            a = self._turn_ngrams(ins, inp)
            b = ngrams(self.encode(res, max_resp_words), n, left=ASSISTANT, right=END)
            ins_tg.append(a); res_tg.append(b)
            ins_counts.update(set(a)); res_counts.update(b)

        order = lambda c, k: sorted(c, key=lambda t: (-c[t], t))[:k]
        self.x_set = order(ins_counts, max_x)
        self.y_set = order(res_counts, max_y)
        self.xi = {t: i for i, t in enumerate(self.x_set)}
        self.yi = {t: i for i, t in enumerate(self.y_set)}

        # co-occurrence in transposed layout (Y x X), chunked for memory
        C = sp.csr_matrix((len(self.y_set), len(self.x_set)), dtype=np.float32)
        rows, cols = [], []
        for k, (a, b) in enumerate(zip(ins_tg, res_tg), 1):
            xa = np.unique([self.xi[t] for t in a if t in self.xi])
            yb = np.unique([self.yi[t] for t in b if t in self.yi])
            if len(xa) and len(yb):
                rows.append(np.repeat(yb, len(xa))); cols.append(np.tile(xa, len(yb)))
            if k % 4000 == 0 or k == len(ins_tg):
                if rows:
                    r, c = np.concatenate(rows), np.concatenate(cols)
                    C = C + sp.coo_matrix((np.ones(len(r), np.float32), (r, c)), shape=C.shape).tocsr()
                rows, cols = [], []
        self.C = C

        # log on X axis (instruction freq), exp on Y axis (response freq)
        x_freq = np.array([ins_counts[t] for t in self.x_set], np.float32)
        y_freq = np.array([res_counts[t] for t in self.y_set], np.float32)
        self.x_w = np.log1p(x_freq)
        self.y_w = np.exp(y_freq / y_freq.max())
        W = sp.diags(self.y_w) @ C @ sp.diags(self.x_w)
        colsum = np.asarray(W.sum(axis=0)).ravel() + 1e-9
        self.W = (W @ sp.diags(1.0 / colsum)).tocsr().astype(np.float32)
        self.y_freq = y_freq

        # successor index (n-1 token overlap) + back-off index
        self.next = {}
        for tg in self.y_set:
            self.next.setdefault(tg[:n - 1], []).append(tg)
        self.next1 = {}
        for tg in self.y_set:
            if tg[0] not in SPECIALS:
                self.next1.setdefault(tg[0], []).append(tg)
        self.n_pairs = len(pairs)
        self.vocab_size = len({t for tg in self.y_set for t in tg})
        self.fit_seconds = time.time() - t0

    # ---------- signals ----------
    def signals(self, turns, system=None, history_decay=0.5, system_weight=0.3):
        """Signal vector over response n-grams.
        turns: a prompt string, or a list of (instruction, input) user turns, newest last.
        Older turns are down-weighted by history_decay**age; the system prompt by system_weight."""
        if isinstance(turns, str):
            turns = [(turns, None)]
        x = np.zeros(len(self.x_set), np.float32)
        all_tokens = []

        def add(feats, w):
            for t in feats:
                i = self.xi.get(t)
                if i is not None and w > x[i]:
                    x[i] = w

        for age, (ins, inp) in enumerate(reversed(turns)):
            add(self._turn_ngrams(ins, inp), history_decay ** age)
            all_tokens += self.encode(ins) + self.encode(inp)
        if system:
            add(ngrams(self.encode(system), self.n), system_weight)
            all_tokens += self.encode(system)

        if x.sum() == 0:  # fallback: token overlap with instruction n-grams
            pw = {t for t in all_tokens}
            for t, i in self.xi.items():
                ov = len(pw & set(t) - SPECIALS)
                if ov:
                    x[i] = ov / self.n
        return self.W @ x

    # ---------- generation ----------
    def _generate(self, sig, max_tokens=400, temperature=0.3, top_k=3, min_len=12):
        n = self.n
        if sig.max() <= 0:
            return None
        sig = sig / (sig.max() + 1e-9)
        prior = self.y_freq / self.y_freq.max()
        # project n-gram signals onto tokens so topic carries between n-grams
        wsig = {}
        for i in np.argsort(sig)[::-1][:3000]:
            if sig[i] <= 0:
                break
            for w in self.y_set[i]:
                if w not in SPECIALS:
                    wsig[w] = wsig.get(w, 0.0) + float(sig[i])
        wmax = max(wsig.values(), default=1.0)
        state, out, seen = (ASSISTANT,) * (n - 1), [], Counter()
        for _ in range(max_tokens):
            cands = self.next.get(state, [])
            if len(out) < min_len:  # no early end-of-turn on very short outputs
                cands = [c for c in cands if c[-1] != END]
            backoff = False
            if not cands and n > 1:  # back off: n-grams that start with the last token
                cands = self.next1.get(state[-1], []) if state else []
                if len(out) < min_len:
                    cands = [c for c in cands if c[-1] != END]
                backoff = True
            if not cands:
                break
            ids = np.fromiter((self.yi[c] for c in cands), int, len(cands))
            word = np.array([wsig.get(c[-1], 0.0) / wmax for c in cands])
            rep = np.array([seen[c[-1]] for c in cands])
            scores = sig[ids] + rep * word + 0.02 * prior[ids] - 0.3 * rep - (0.2 if backoff else 0.0)
            top = np.argsort(scores)[::-1][:top_k]
            s = scores[top] / max(temperature, 1e-3)
            p = np.exp(s - s.max()); p /= p.sum()
            pick = cands[top[self.rng.choice(len(top), p=p)]]
            if pick[-1] == END:  # end-of-turn
                break
            new = pick[1:] if backoff else pick[-1:]
            out.extend(new); seen.update(new)
            state = pick[1:]
        return self.decode(out)

    # ---------- chat API ----------
    def chat(self, messages, history_decay=0.5, system_weight=0.3, **gen):
        """messages: [{"role": "system"|"user"|"assistant", "content": str, "input": str (optional)}, ...]
        The last message must be a user message. Returns the assistant reply as a string."""
        assert messages and messages[-1]["role"] == "user", "last message must be from the user"
        system = " ".join(m["content"] for m in messages if m["role"] == "system") or None
        turns = [(m["content"], m.get("input")) for m in messages if m["role"] == "user"]
        sig = self.signals(turns, system, history_decay, system_weight)
        reply = self._generate(sig, **gen)
        return reply if reply else FALLBACK_REPLY

    def generate_text(self, prompt, input=None, system=None, max_tokens=400, **gen):
        """Single-turn convenience wrapper around chat()."""
        msgs = ([{"role": "system", "content": system}] if system else [])
        msgs.append({"role": "user", "content": prompt, "input": input})
        return self.chat(msgs, max_tokens=max_tokens, **gen)

    def session(self, system=DEFAULT_SYSTEM):
        return ChatSession(self, system)


class ChatSession:
    """Keeps the conversation history for multi-turn chat."""

    def __init__(self, model, system=DEFAULT_SYSTEM):
        self.model, self.system, self.history = model, system, []

    def reset(self):
        self.history = []

    def messages(self):
        sys_msg = [{"role": "system", "content": self.system}] if self.system else []
        return sys_msg + self.history

    def say(self, text, input=None, **gen):
        self.history.append({"role": "user", "content": text, "input": input})
        reply = self.model.chat(self.messages(), **gen)
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def template(self):
        return format_chat(self.messages())


TrigramMatrixLLM = NgramMatrixLLM  # backward-compatible name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="n-gram size over BPE tokens")
    ap.add_argument("--max-pairs", type=int, default=None, help="train on first N pairs only")
    ap.add_argument("--bpe-merges", type=int, default=8000,
                    help="number of BPE merges (0 = plain word tokens, no BPE)")
    ap.add_argument("--system", default=DEFAULT_SYSTEM, help="system prompt")
    args = ap.parse_args()
    llm = (NgramMatrixLLM(pairs=load_alpaca_pairs(max_pairs=args.max_pairs), n=args.n,
                          bpe_merges=args.bpe_merges)
           if args.max_pairs else NgramMatrixLLM(n=args.n, bpe_merges=args.bpe_merges))
    print(f"n={llm.n}  BPE merges={len(llm.merges)}  Pairs: {llm.n_pairs}  "
          f"Matrix (Y response x X instruction): {llm.W.shape}  nnz={llm.W.nnz:,}")
    print("Commands: /reset  /system <text>  /template  /quit    (instruction ||| input for an input field)")
    chat = llm.session(args.system)
    while True:
        try:
            p = input("USER: ").strip()
        except EOFError:
            break
        if p.lower() in ("", "quit", "exit", "/quit", "/exit"):
            break
        if p == "/reset":
            chat.reset(); print("  (history cleared)"); continue
        if p == "/template":
            print(chat.template()); continue
        if p.startswith("/system"):
            chat.system = p[len("/system"):].strip() or None; print("  (system prompt updated)"); continue
        ins, _, inp = p.partition("|||")
        print("ASSISTANT:", chat.say(ins.strip(), inp.strip() or None, max_tokens=500))
