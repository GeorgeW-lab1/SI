
import argparse
import json
import math
import pickle
import re
from collections import Counter, defaultdict

import numpy as np
from tqdm import tqdm


EOS = "<END>"
BOS = "<START>"


def tokenize(text):
    return re.findall(
        r"\b[\w]+(?:['’-][\w]+)*\b|[.,!?;:]",
        text.lower()
    )


def detokenize(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text[:1].upper() + text[1:]


def load_alpaca(path):
    with open(path, encoding="utf-8-sig") as f:
        if path.endswith(".jsonl"):
            data = [json.loads(x) for x in f if x.strip()]
        else:
            data = json.load(f)

    if isinstance(data, dict):
        data = data.get("data", data.get("train", [data]))

    for row in data:
        if isinstance(row, str):
            yield row
            continue

        if not isinstance(row, dict):
            continue

        text = " ".join(
            str(row.get(k, ""))
            for k in ("instruction", "input", "output")
        )

        if text.strip():
            yield text


def load_unstructured(path):
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()

    for chunk in re.split(r"\n\s*\n", text):
        if chunk.strip():
            yield chunk


class FrequencyOffsetLM:

    def __init__(self, window=8):
        self.window = window

        self.freq_a = Counter()
        self.freq_u = Counter()

        self.corr = defaultdict(Counter)

        self.tri_a = defaultdict(Counter)
        self.bi_a = defaultdict(Counter)

        self.tri_u = defaultdict(Counter)
        self.bi_u = defaultdict(Counter)

        self.vocab = []
        self.index = {}
        self.offset = None
        self.pa = None
        self.pu = None

    def ingest(self, text, alpaca=True):
        words = tokenize(text)

        if not words:
            return

        freq = self.freq_a if alpaca else self.freq_u
        tri = self.tri_a if alpaca else self.tri_u
        bi = self.bi_a if alpaca else self.bi_u

        freq.update(words)

        seq = [BOS, BOS] + words + [EOS]

        # Overlapping whole-word trigrams
        for i in range(2, len(seq)):
            a, b, c = seq[i-2:i+1]

            tri[(a, b)][c] += 1
            bi[b][c] += 1

        # Alpaca contextual correlation field
        if alpaca:
            for i, word in enumerate(words):
                lo = max(0, i - self.window)
                hi = min(len(words), i + self.window + 1)

                for j in range(lo, hi):
                    if i == j:
                        continue

                    distance = abs(i - j)

                    self.corr[word][words[j]] += (
                        1.0 / distance
                    )

    def train(self, alpaca_path, raw_path):
        print("Building Alpaca correlation field...")

        for text in tqdm(load_alpaca(alpaca_path)):
            self.ingest(text, alpaca=True)

        print("Measuring unstructured frequencies...")

        for text in tqdm(load_unstructured(raw_path)):
            self.ingest(text, alpaca=False)

        self.finalize()

    def finalize(self):
        self.vocab = sorted(
            set(self.freq_a) | set(self.freq_u) | {EOS}
        )

        self.index = {
            word: i for i, word in enumerate(self.vocab)
        }

        a = np.array(
            [self.freq_a[w] for w in self.vocab],
            dtype=np.float64
        )

        u = np.array(
            [self.freq_u[w] for w in self.vocab],
            dtype=np.float64
        )

        # Smoothed relative frequencies
        self.pa = (a + 0.1) / (a.sum() + 0.1 * len(a))
        self.pu = (u + 0.1) / (u.sum() + 0.1 * len(u))

        # Signed logarithmic frequency offset
        self.offset = np.log(self.pu / self.pa)

        # Bound extreme offsets
        self.offset = np.tanh(self.offset / 3.0)

        print("Vocabulary:", len(self.vocab))
        print("Alpaca words:", sum(self.freq_a.values()))
        print("Unstructured words:", sum(self.freq_u.values()))
        print("Offset mean:", self.offset.mean())
        print("Offset deviation:", self.offset.std())

    def correlation_field(self, context):
        field = np.zeros(len(self.vocab))
        total_weight = 0.0

        for distance, word in enumerate(reversed(context)):
            associations = self.corr.get(word)

            if not associations:
                continue

            weight = 1.0 / (distance + 1)
            maximum = max(associations.values())

            for target, value in associations.items():
                idx = self.index.get(target)

                if idx is not None:
                    field[idx] += weight * value / maximum

            total_weight += weight

        if total_weight:
            field /= total_weight

        return np.clip(field, 0.0, 1.0)

    def distribution(self, counter):
        p = np.zeros(len(self.vocab))

        if counter:
            for word, count in counter.items():
                idx = self.index.get(word)

                if idx is not None:
                    p[idx] = count

            if p.sum():
                p /= p.sum()

        return p

    def baseline(self, context):
        a, b = ([BOS, BOS] + context)[-2:]

        ta = self.distribution(self.tri_a.get((a, b)))
        ba = self.distribution(self.bi_a.get(b))

        tu = self.distribution(self.tri_u.get((a, b)))
        bu = self.distribution(self.bi_u.get(b))

        # Prefer unstructured linguistic transitions.
        # Alpaca provides grammatical fallback.
        p = (
            0.45 * tu +
            0.20 * bu +
            0.20 * ta +
            0.10 * ba +
            0.05 * self.pu
        )

        return p / p.sum()

    def generate(
        self,
        prompt,
        max_words=150,
        min_words=60,
        alpha=2.0,
        temperature=0.7,
        top_k=40,
        debug=False
    ):
        context = tokenize(prompt)
        generated = []

        phase = 0.0
        eos_idx = self.index[EOS]

        for step in range(max_words):

            active_context = context[-self.window:]

            # 1. Baseline linguistic probabilities
            base = self.baseline(context)

            # 2. Alpaca correlation
            correlation = self.correlation_field(
                active_context
            )

            # 3. Isolate non-correlates
            noncorrelation = 1.0 - correlation

            # 4. Frequency offset modulation
            modulation = noncorrelation * self.offset

            # 5. Dynamic oscillator
            phase += 0.15 + abs(modulation.mean())

            carrier = 1.0 + 0.35 * math.sin(phase)

            signal = alpha * carrier * modulation

            # 6. Modulate baseline log probabilities
            logits = np.log(base + 1e-12) + signal

            # Retain contextual coherence
            logits += 0.8 * correlation

            # Repetition control
            for word, count in Counter(
                generated[-40:]
            ).items():

                idx = self.index.get(word)

                if idx is not None:
                    logits[idx] -= 0.7 * count

            # Prevent premature termination
            if step < min_words:
                logits[eos_idx] = -np.inf

            logits /= max(temperature, 0.001)

            # Top-k selection
            k = min(max(top_k, 1), len(logits))

            candidates = np.argpartition(
                logits, -k
            )[-k:]

            values = logits[candidates]
            values -= np.max(values)

            probs = np.exp(values)
            probs /= probs.sum()

            selected = np.random.choice(
                candidates, p=probs
            )

            word = self.vocab[selected]

            if word == EOS:
                break

            generated.append(word)
            context.append(word)

            if debug:
                print(
                    f"{word:18s} "
                    f"C={correlation[selected]:.4f} "
                    f"NC={noncorrelation[selected]:.4f} "
                    f"DF={self.offset[selected]:+.4f} "
                    f"MOD={signal[selected]:+.4f}"
                )

        text = detokenize(generated)

        if text and text[-1] not in ".!?":
            text = text.rstrip(",;:") + "."

        return text

    def inspect(self, n=15):
        order = np.argsort(self.offset)

        print("\nPositive frequency offsets:")

        for idx in order[-n:][::-1]:
            print(
                f"{self.vocab[idx]:20s} "
                f"{self.offset[idx]:+.6f}"
            )

        print("\nNegative frequency offsets:")

        for idx in order[:n]:
            print(
                f"{self.vocab[idx]:20s} "
                f"{self.offset[idx]:+.6f}"
            )

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

        print("Model saved:", path)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--alpaca")
    parser.add_argument("--raw")
    parser.add_argument("--save")
    parser.add_argument("--load")

    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-words", type=int, default=150)
    parser.add_argument("--min-words", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=40)

    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--inspect", action="store_true")

    args = parser.parse_args()

    if args.load:
        model = FrequencyOffsetLM.load(args.load)

    elif args.alpaca and args.raw:
        model = FrequencyOffsetLM(window=args.window)
        model.train(args.alpaca, args.raw)

    else:
        parser.error(
            "Supply --alpaca and --raw, or --load"
        )

    if args.save:
        model.save(args.save)

    if args.inspect:
        model.inspect()

    print("\nFrequency Offset Language Model")
    print("Type exit to quit.\n")

    while True:
        try:
            prompt = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if prompt.lower() == "exit":
            break

        if not prompt:
            continue

        response = model.generate(
            prompt,
            max_words=args.max_words,
            min_words=args.min_words,
            alpha=args.alpha,
            temperature=args.temperature,
            top_k=args.top_k,
            debug=args.debug
        )

        print("Response:", response)
        print()


if __name__ == "__main__":
    main()
