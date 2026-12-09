"""
N-gram Transition-Matrix LLM  (trained on alpaca_gpt4_data.json by default; n=3 -> trigrams)
-------------------------------------------------------------------------------------------
Rows    (Y axis): n-grams found in RESPONSES,    sorted by frequency -> exp-weighted
Columns (X axis): n-grams found in INSTRUCTIONS, sorted by frequency -> log-weighted
The sparse matrix is stored axially transposed (response x instruction) so that
    signals = W @ x
maps an instruction n-gram vector x to a score ("signal") per response n-gram.
generate_text(prompt) chains overlapping response n-grams (n-1 word overlap) guided by those signals.

Usage:  python trigram_matrix_llm.py [--n 3] [--max-pairs 5000]
"""
import argparse, json, os, pickle, re, time, urllib.request
import numpy as np
import scipy.sparse as sp
from collections import Counter

BOS, EOS = "<s>", "</s>"
HERE = os.path.dirname(os.path.abspath(__file__))
ALPACA_PATH = os.path.join(HERE, "alpaca_gpt4_data.json")
ALPACA_URL = ("https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/"
              "GPT-4-LLM/main/data/alpaca_gpt4_data.json")


def load_alpaca_pairs(path=ALPACA_PATH, max_pairs=None):
    """Default training pairs: (instruction[+input], output) from alpaca_gpt4_data.json."""
    if not os.path.exists(path):
        print(f"Downloading {ALPACA_URL} ...")
        urllib.request.urlretrieve(ALPACA_URL, path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    pairs = [((d["instruction"] + " " + d.get("input", "")).strip(), d["output"]) for d in data]
    return pairs[:max_pairs] if max_pairs else pairs


def tokenize(text):
    return text.lower().split()


def ngrams(words, n=4, pad=True):
    """n-grams of size n; with pad=True the sequence gets n-1 <s> markers and one </s>."""
    w = [BOS] * (n - 1) + words + [EOS] if pad else words
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


class NgramMatrixLLM:
    def __init__(self, pairs=None, n=4, seed=0, max_x=30000, max_y=150000,
                 max_resp_words=120, cache=True):
        assert n >= 1, "n must be >= 1"
        self.n = n
        self.rng = np.random.default_rng(seed)
        cache_file = os.path.join(HERE, f".ngram_cache_n{n}.pkl")
        if pairs is None and cache and os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                self.__dict__.update(pickle.load(f))
            self.rng = np.random.default_rng(seed)
            return
        self.fit(pairs if pairs is not None else load_alpaca_pairs(),
                 max_x, max_y, max_resp_words)
        if pairs is None and cache:
            state = {k: v for k, v in self.__dict__.items() if k != "rng"}
            with open(cache_file, "wb") as f:
                pickle.dump(state, f, protocol=4)

    # ---------- training ----------
    def fit(self, pairs, max_x=30000, max_y=150000, max_resp_words=120):
        t0, n = time.time(), self.n
        ins_tg, res_tg = [], []
        ins_counts, res_counts = Counter(), Counter()
        for ins, res in pairs:
            a = ngrams(tokenize(ins), n, pad=False)
            b = ngrams(tokenize(res)[:max_resp_words], n)
            ins_tg.append(a); res_tg.append(b)
            ins_counts.update(set(a)); res_counts.update(b)

        # sorted n-gram sets (frequency desc, then alphabetical), pruned to the top-N
        order = lambda c, k: sorted(c, key=lambda t: (-c[t], t))[:k]
        self.x_set = order(ins_counts, max_x)   # X axis: instruction n-grams
        self.y_set = order(res_counts, max_y)   # Y axis: response n-grams
        self.xi = {t: i for i, t in enumerate(self.x_set)}
        self.yi = {t: i for i, t in enumerate(self.y_set)}

        # co-occurrence, built directly in transposed layout (Y x X), chunked for memory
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
        self.W = (W @ sp.diags(1.0 / colsum)).tocsr().astype(np.float32)  # column-normalised
        self.y_freq = y_freq

        # response n-gram -> successor n-grams (n-1 word overlap)
        self.next = {}
        for tg in self.y_set:
            self.next.setdefault(tg[:n - 1], []).append(tg)
        self.next1 = {}  # back-off index: n-grams starting with a given word
        for tg in self.y_set:
            if tg[0] != BOS:
                self.next1.setdefault(tg[0], []).append(tg)
        self.n_pairs = len(pairs)
        self.fit_seconds = time.time() - t0

    # ---------- signals ----------
    def signals(self, prompt):
        """Score every response n-gram for a prompt (the 'signal' vector)."""
        x = np.zeros(len(self.x_set), np.float32)
        for t in ngrams(tokenize(prompt), self.n, pad=False):
            if t in self.xi:
                x[self.xi[t]] = 1.0
        if x.sum() == 0:  # fallback: word overlap with instruction n-grams
            pw = set(tokenize(prompt))
            for t, i in self.xi.items():
                ov = len(pw & set(t))
                if ov:
                    x[i] = ov / self.n
        return self.W @ x

    # ---------- generation ----------
    def generate_text(self, prompt, max_words=400, temperature=0.3, top_k=3):
        n = self.n
        sig = self.signals(prompt)
        sig = sig / (sig.max() + 1e-9)
        prior = self.y_freq / self.y_freq.max()
        # project n-gram signals onto words so topic carries between n-grams
        wsig = {}
        for i in np.argsort(sig)[::-1][:3000]:
            if sig[i] <= 0:
                break
            for w in self.y_set[i]:
                if w not in (BOS, EOS):
                    wsig[w] = wsig.get(w, 0.0) + float(sig[i])
        wmax = max(wsig.values(), default=1.0)
        state, out, seen = (BOS,) * (n - 1), [], Counter()
        for _ in range(max_words):
            cands = self.next.get(state, [])
            if len(out) < 12:  # no early stop on very short outputs
                cands = [c for c in cands if c[-1] != EOS]
            backoff = False
            if not cands and n > 1:  # back off: n-grams that start with the last word
                cands = self.next1.get(state[-1], []) if state else []
                if len(out) < 12:
                    cands = [c for c in cands if c[-1] != EOS]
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
            if pick[-1] == EOS:
                break
            new = pick[1:] if backoff else pick[-1:]
            out.extend(new); seen.update(new)
            state = pick[1:]
        return " ".join(out)


TrigramMatrixLLM = NgramMatrixLLM  # backward-compatible name (n defaults to 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="n-gram size (4 = trigrams)")
    ap.add_argument("--max-pairs", type=int, default=None, help="train on first N pairs only")
    args = ap.parse_args()
    llm = (NgramMatrixLLM(pairs=load_alpaca_pairs(max_pairs=args.max_pairs), n=args.n)
           if args.max_pairs else NgramMatrixLLM(n=args.n))
    print(f"n={llm.n}  Pairs: {llm.n_pairs}  Matrix (Y response x X instruction): {llm.W.shape}  "
          f"nnz={llm.W.nnz:,}")
    while True:
        try:
            p = input("USER: ").strip()
        except EOFError:
            break
        if p.lower() in ("", "quit", "exit"):
            break
        print("  output:", llm.generate_text(p, 500))
