"""
Trigram Transition-Matrix LLM
-----------------------------
Rows    (Y axis): trigrams found in RESPONSES, sorted by frequency   -> exp-weighted
Columns (X axis): trigrams found in INSTRUCTIONS, sorted by frequency -> log-weighted
The matrix is stored axially transposed (response x instruction) so that
    signals = W @ x
maps an instruction-trigram vector x to a score ("signal") per response trigram.
generate_text(prompt) turns those signals into text by chaining overlapping trigrams.
"""
import re
import numpy as np
from collections import Counter

BOS, EOS = "<s>", "</s>"

DEFAULT_PAIRS = [
    ("explain what a neural network is", "a neural network is a set of layers that learn patterns from data"),
    ("explain what a language model is", "a language model is a system that predicts the next word from the words before it"),
    ("explain what a transition matrix is", "a transition matrix is a grid that stores the chance of moving from one state to another"),
    ("what is a trigram", "a trigram is a sequence of three words that appear next to each other in text"),
    ("describe how a language model predicts the next word", "a language model predicts the next word by scoring every trigram that follows the words before it"),
    ("describe how a neural network learns", "a neural network learns by adjusting weights so the layers learn patterns from data"),
    ("how do you generate text from a prompt", "you generate text from a prompt by scoring trigrams and chaining the best trigram to the next trigram"),
    ("what is a signal in a matrix", "a signal in a matrix is the score a trigram receives from the words in the prompt"),
    ("how does a log scale help", "a log scale helps by shrinking common trigram counts so rare trigram counts still matter"),
    ("how does an exp scale help", "an exp scale helps by boosting the best scores so the best trigram stands out"),
]


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def trigrams(words, pad=True):
    w = [BOS, BOS] + words + [EOS] if pad else words
    return [tuple(w[i:i + 3]) for i in range(len(w) - 2)]


class TrigramMatrixLLM:
    def __init__(self, pairs=None, seed=0):
        self.rng = np.random.default_rng(seed)
        self.fit(pairs or DEFAULT_PAIRS)

    # ---------- training ----------
    def fit(self, pairs):
        ins_counts, res_counts = Counter(), Counter()
        ins_tg, res_tg = [], []
        for ins, res in pairs:
            a = trigrams(tokenize(ins), pad=False)
            b = trigrams(tokenize(res))
            ins_tg.append(a); res_tg.append(b)
            ins_counts.update(set(a)); res_counts.update(b)

        # sorted trigram sets (frequency desc, then alphabetical)
        key = lambda c: sorted(c, key=lambda t: (-c[t], t))
        self.x_set = key(ins_counts)   # X axis: instruction trigrams
        self.y_set = key(res_counts)   # Y axis: response trigrams
        self.xi = {t: i for i, t in enumerate(self.x_set)}
        self.yi = {t: i for i, t in enumerate(self.y_set)}

        # raw co-occurrence, built directly in transposed layout (Y x X)
        C = np.zeros((len(self.y_set), len(self.x_set)))
        for a, b in zip(ins_tg, res_tg):
            for tb in set(b):
                for ta in set(a):
                    C[self.yi[tb], self.xi[ta]] += 1

        # log on X axis (instruction trigram frequency), exp on Y axis
        x_freq = np.array([ins_counts[t] for t in self.x_set], float)
        y_freq = np.array([res_counts[t] for t in self.y_set], float)
        self.x_w = np.log1p(x_freq)                     # log(1 + f)
        self.y_w = np.exp(y_freq / y_freq.max())        # exp(f / fmax)
        W = C * self.x_w[None, :] * self.y_w[:, None]
        self.W = W / (W.sum(axis=0, keepdims=True) + 1e-9)  # column-normalised transitions
        self.C = C

        # response-trigram -> successor trigrams (overlap of two words)
        self.next = {}
        for tg in self.y_set:
            self.next.setdefault(tg[:2], []).append(tg)
        self.y_freq = y_freq

    # ---------- signals ----------
    def signals(self, prompt):
        """Score every response trigram for a prompt (the 'signal' vector)."""
        x = np.zeros(len(self.x_set))
        for t in trigrams(tokenize(prompt), pad=False):
            if t in self.xi:
                x[self.xi[t]] = 1.0
        # fall back to word overlap when no instruction trigram matches
        if x.sum() == 0:
            pw = set(tokenize(prompt))
            for t, i in self.xi.items():
                x[i] = len(pw & set(t)) / 3.0
        return self.W @ x

    # ---------- generation ----------
    def generate_text(self, prompt, max_words=30, temperature=0.6, top_k=4):
        sig = self.signals(prompt)
        sig = sig / (sig.max() + 1e-9)
        # start from BOS trigrams, weighted by signal
        cands = self.next.get((BOS, BOS), [])
        out = []
        state = (BOS, BOS)
        for _ in range(max_words + 5):
            cands = self.next.get(state, [])
            if not cands:
                break
            scores = np.array([sig[self.yi[c]] + 0.05 * self.y_freq[self.yi[c]] / self.y_freq.max()
                               for c in cands])
            idx = np.argsort(scores)[::-1][:top_k]
            s = scores[idx] / max(temperature, 1e-3)
            p = np.exp(s - s.max()); p /= p.sum()
            pick = cands[idx[self.rng.choice(len(idx), p=p)]]
            if pick[2] == EOS:
                break
            out.append(pick[2])
            state = pick[1:]
            if len(out) >= max_words:
                break
        return " ".join(out)


if __name__ == "__main__":
    llm = TrigramMatrixLLM()
    print(f"Matrix shape (Y response trigrams x X instruction trigrams): {llm.W.shape}")
    for p in ["explain what a trigram is",
              "how does a language model generate text from a prompt",
              "what does a log scale do",
              "describe a neural network"]:
        sig = llm.signals(p)
        top = np.argsort(sig)[::-1][:3]
        print(f"\n> {p}")
        print("  top signals:", [(" ".join(llm.y_set[i]), round(float(sig[i]), 3)) for i in top])
        print("  output:", llm.generate_text(p))
