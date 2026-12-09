import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


WORD_RE = re.compile(r"[A-Za-z0-9']+|[.,!?;:]")


def record_to_text(record: dict) -> str:
    inst = record.get("instruction", "").strip()
    inp = record.get("input", "").strip()
    out = record.get("output", "").strip()
    if inp:
        return f"{inst} {inp} {out}".strip()
    return f"{inst} {out}".strip()


def tokenize_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def load_alpaca_word_records(json_path: str, limit: int | None = 500):
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Place alpaca_gpt4_data.json locally or pass its path."
        )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if limit is not None:
        data = data[:limit]

    records = []
    for idx, row in enumerate(data):
        text = record_to_text(row)
        words = tokenize_words(text)
        if not words:
            continue
        x = float(1 + len(row.get("instruction", "")))
        toks = float(len(words))
        records.append((x, toks, idx, words))

    return records


def transform_axes(records):
    """
    Sorts records by log(x) ascending on X, and builds exp(toks) on a reversed Y sequence.
    """
    sorted_records = sorted(records, key=lambda item: item[0])
    x_log = [math.log(item[0]) for item in sorted_records]
    toks_sorted_x = [item[1] for item in sorted_records]
    ordered_words = [item[3] for item in sorted_records]

    max_t = max(toks_sorted_x) if toks_sorted_x else 0.0
    y_exp_forward = [math.exp(t - max_t) for t in toks_sorted_x]
    y_exp_reversed = list(reversed(y_exp_forward))

    # Normalize weights around mean 1.0 for clean count scaling
    mean_w = sum(y_exp_reversed) / max(len(y_exp_reversed), 1)
    weights = [w / max(mean_w, 1e-12) for w in y_exp_reversed]
    return x_log, y_exp_reversed, weights, ordered_words


class WordTrigramLM:
    def __init__(self, smoothing: float = 0.0):
        self.smoothing = smoothing
        self.trigram_weights: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.context_totals: dict[tuple[str, str], float] = defaultdict(float)
        self.vocab: set[str] = set()
        self.start_contexts: list[tuple[str, str]] = []

    def fit(self, word_sequences: list[list[str]], weights: list[float]):
        self.trigram_weights.clear()
        self.context_totals.clear()
        self.vocab.clear()
        self.start_contexts.clear()

        for words, w in zip(word_sequences, weights):
            if len(words) < 2:
                continue
            self.vocab.update(words)
            padded = ["<s>", "<s>"] + words + ["</s>"]
            self.start_contexts.append((padded[1], padded[2]))

            for i in range(len(padded) - 2):
                ctx = (padded[i], padded[i + 1])
                nxt = padded[i + 2]
                self.trigram_weights[ctx][nxt] += w
                self.context_totals[ctx] += w

    def _sample_next(self, ctx: tuple[str, str], rng: random.Random, temperature: float = 1.0) -> str:
        counts = self.trigram_weights.get(ctx)
        if not counts:
            # Fallback to unigram-like sampling from available contexts
            if not self.vocab:
                return "</s>"
            return rng.choice(list(self.vocab))

        candidates = list(counts.keys())
        total = self.context_totals[ctx]
        v_size = len(self.vocab) + 1  # +1 for </s>

        scored = []
        for tok in candidates:
            prob = (counts[tok] + self.smoothing) / (total + self.smoothing * v_size)
            adj = prob ** (1.0 / max(temperature, 1e-4))
            scored.append((tok, adj))

        total_adj = sum(score for _, score in scored)
        pick = rng.uniform(0.0, total_adj)
        acc = 0.0
        for tok, score in scored:
            acc += score
            if pick <= acc:
                return tok
        return scored[-1][0]

    def generate(
        self,
        prompt: str = "explain how",
        max_words: int = 40,
        temperature: float = 0.9,
        seed: int = 42,
    ) -> str:
        rng = random.Random(seed)
        prompt_words = tokenize_words(prompt)

        if len(prompt_words) >= 2:
            ctx = (prompt_words[-2], prompt_words[-1])
            out_words = list(prompt_words)
        elif len(prompt_words) == 1:
            ctx = ("<s>", prompt_words[0])
            out_words = list(prompt_words)
        else:
            ctx = rng.choice(self.start_contexts) if self.start_contexts else ("<s>", "<s>")
            out_words = [tok for tok in ctx if tok != "<s>"]

        for _ in range(max_words):
            nxt = self._sample_next(ctx, rng, temperature=temperature)
            if nxt == "</s>":
                break
            out_words.append(nxt)
            ctx = (ctx[1], nxt)

        # Clean spacing before punctuation
        text = " ".join(out_words)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text


def main(json_path: str = "alpaca_gpt4_data.json"):
    records = load_alpaca_word_records(json_path, limit=500)
    x_log, _, weights, ordered_words = transform_axes(records)

    lm = WordTrigramLM(smoothing=0.05)
    lm.fit(ordered_words, weights)

    print(f"Loaded {len(ordered_words)} records | unique contexts: {len(lm.trigram_weights)}")
    print(f"x_log range: [{min(x_log):.2f}, {max(x_log):.2f}]")
    print("\n--- Generated Word-Trigram Text ---")
    while True:
        print(lm.generate(prompt=input("USER: "), max_words=450, temperature=0.9, seed=42))


if __name__ == "__main__":
    main()
