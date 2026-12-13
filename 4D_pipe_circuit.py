
import argparse
import json
import math
import pickle
import re

from collections import Counter, defaultdict

import numpy as np
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer


BOS = "<START>"
EOS = "<END>"


def tokenize(text):
    return re.findall(
        r"\b[\w]+(?:['’-][\w]+)*\b|[.,!?;:]",
        text.lower()
    )


def decode(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda m: m[1] + m[2].upper(),
        text
    )
    return text


def load_alpaca(path):
    with open(path, encoding="utf-8-sig") as f:
        if path.endswith(".jsonl"):
            data = [
                json.loads(line)
                for line in f if line.strip()
            ]
        else:
            data = json.load(f)

    if isinstance(data, dict):
        data = data.get("data", data.get("train", [data]))

    for row in data:
        if not isinstance(row, dict):
            continue

        q = str(row.get("instruction", ""))
        extra = str(row.get("input", ""))

        if extra:
            q += " " + extra

        a = str(row.get("output", row.get("response", "")))

        if q.strip() and a.strip():
            yield q, a


class InstructionOffsetLM:

    def __init__(self, window=8):
        self.window = window

        self.instructions = []
        self.responses = []

        self.freq_a = Counter()
        self.freq_u = Counter()

        self.tri_a = defaultdict(Counter)
        self.bi_a = defaultdict(Counter)

        self.tri_u = defaultdict(Counter)
        self.bi_u = defaultdict(Counter)

        self.corr = defaultdict(Counter)

        self.vocab = []
        self.index = {}

        self.vectorizer = None
        self.instruction_matrix = None

        self.raw_chunks = []
        self.raw_matrix = None

        self.pa = None
        self.pu = None
        self.offset = None

    def ingest(self, words, raw=False):

        if not words:
            return

        freq = self.freq_u if raw else self.freq_a
        tri = self.tri_u if raw else self.tri_a
        bi = self.bi_u if raw else self.bi_a

        freq.update(words)

        seq = [BOS, BOS] + words + [EOS]

        for i in range(2, len(seq)):
            a, b, c = seq[i-2:i+1]

            tri[(a, b)][c] += 1
            bi[b][c] += 1

        if not raw:
            for i, word in enumerate(words):

                lo = max(0, i - self.window)
                hi = min(len(words), i + self.window + 1)

                for j in range(lo, hi):
                    if i != j:
                        self.corr[word][words[j]] += (
                            1.0 / abs(i - j)
                        )

    def train(self, alpaca_path, raw_path):

        print("Learning Alpaca instructions...")

        for instruction, response in tqdm(
            load_alpaca(alpaca_path)
        ):
            self.instructions.append(instruction)
            self.responses.append(tokenize(response))

            self.ingest(tokenize(response))

        if not self.instructions:
            raise ValueError("No valid Alpaca records.")

        print("Learning unstructured frequency offsets...")

        with open(raw_path, encoding="utf-8-sig") as f:
            raw_words = tokenize(f.read())

        if not raw_words:
            raise ValueError("Unstructured corpus is empty.")

        # Divide unstructured text into contextual regions.
        chunk_size = 256

        for i in tqdm(range(0, len(raw_words), chunk_size)):
            chunk = raw_words[i:i + chunk_size]

            self.raw_chunks.append(chunk)
            self.ingest(chunk, raw=True)

        self.vocab = sorted(
            set(self.freq_a) |
            set(self.freq_u) |
            {EOS}
        )

        self.index = {
            w: i for i, w in enumerate(self.vocab)
        }

        self.pa = self.frequency(self.freq_a)
        self.pu = self.frequency(self.freq_u)

        self.offset = np.tanh(
            np.log(self.pu / self.pa) / 3.0
        )

        print("Encoding instruction-response relationships...")

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=100000,
            sublinear_tf=True,
            dtype=np.float32
        )

        self.vectorizer.fit(
            self.instructions +
            [" ".join(x) for x in self.responses] +
            [" ".join(x) for x in self.raw_chunks]
        )

        self.instruction_matrix = (
            self.vectorizer.transform(self.instructions)
        )

        self.raw_matrix = self.vectorizer.transform(
            [" ".join(x) for x in self.raw_chunks]
        )

        print("Training complete.")
        print("Instructions:", len(self.instructions))
        print("Raw regions:", len(self.raw_chunks))
        print("Vocabulary:", len(self.vocab))

    def frequency(self, counts):

        x = np.array(
            [counts.get(w, 0) for w in self.vocab],
            dtype=np.float64
        )

        x += 0.1

        return x / x.sum()

    def distribution(self, counts):

        p = np.zeros(len(self.vocab))

        if counts:
            for w, n in counts.items():
                idx = self.index.get(w)

                if idx is not None:
                    p[idx] += n

        total = p.sum()

        if total:
            p /= total

        return p

    def match(self, vector, matrix, k=8, tau=0.15):

        scores = (matrix @ vector.T).toarray().ravel()

        # Do not select arbitrary zero-similarity records.
        valid = np.flatnonzero(scores > 0)

        if not len(valid):
            return np.array([], dtype=int), np.array([])

        order = valid[
            np.argsort(scores[valid])[::-1]
        ][:k]

        weights = scores[order] / tau
        weights -= weights.max()

        weights = np.exp(weights)
        weights /= weights.sum()

        return order, weights

    def interpret(self, prompt, debug=False):

        query = self.vectorizer.transform([prompt])

        ids, weights = self.match(
            query,
            self.instruction_matrix,
            k=8
        )

        instruction_counts = Counter()
        interpreted_words = tokenize(prompt)

        local_tri = defaultdict(Counter)
        local_bi = defaultdict(Counter)

        # Construct instruction-conditioned response field.
        for idx, weight in zip(ids, weights):

            words = self.responses[idx]

            interpreted_words.extend(
                tokenize(self.instructions[idx])
            )

            for word, count in Counter(words).items():
                instruction_counts[word] += count * weight

            self.add_transitions(
                words,
                weight,
                local_tri,
                local_bi
            )

            if debug:
                print(
                    f"Instruction match {weight:.4f}:",
                    self.instructions[idx]
                )

        if instruction_counts:
            pi = self.frequency(instruction_counts)

            instruction_offset = np.tanh(
                np.log(pi / self.pa) / 3.0
            )
        else:
            pi = self.pa.copy()
            instruction_offset = np.zeros_like(self.pa)

        # Expand prompt through matched instruction context.
        expanded = self.vectorizer.transform([
            " ".join(interpreted_words)
        ])

        raw_ids, raw_weights = self.match(
            expanded,
            self.raw_matrix,
            k=12
        )

        raw_counts = Counter()

        # Match raw regions against interpreted instructions.
        for idx, weight in zip(raw_ids, raw_weights):

            words = self.raw_chunks[idx]

            for word, count in Counter(words).items():
                raw_counts[word] += count * weight

            self.add_transitions(
                words,
                weight * 1.5,
                local_tri,
                local_bi
            )

        if raw_counts:
            pr = self.frequency(raw_counts)
        else:
            pr = self.pu.copy()

        raw_offset = np.tanh(
            np.log(pr / self.pa) / 3.0
        )

        # Positive instruction compatibility.
        compatibility = np.maximum(
            instruction_offset, 0.0
        )

        # Match raw offsets with instruction offsets.
        matched_offset = (
            raw_offset *
            (0.2 + 0.8 * compatibility)
        )

        # Retain the global corpus frequency signature.
        matched_offset = (
            0.8 * matched_offset +
            0.2 * self.offset
        )

        if debug:
            print("\nMatched frequency offsets:")

            order = np.argsort(matched_offset)[-12:][::-1]

            for i in order:
                print(
                    f"{self.vocab[i]:20s}",
                    f"{matched_offset[i]:+.5f}"
                )

        return {
            "instruction_probability": pi,
            "raw_probability": pr,
            "offset": matched_offset,
            "tri": local_tri,
            "bi": local_bi
        }

    @staticmethod
    def add_transitions(words, weight, tri, bi):

        seq = [BOS, BOS] + words + [EOS]

        for i in range(2, len(seq)):
            a, b, c = seq[i-2:i+1]

            tri[(a, b)][c] += weight
            bi[b][c] += weight

    def correlation(self, context):

        field = np.zeros(len(self.vocab))
        total = 0.0

        for distance, word in enumerate(
            reversed(context[-self.window:])
        ):
            counts = self.corr.get(word)

            if not counts:
                continue

            weight = 1.0 / (distance + 1)
            maximum = max(counts.values())

            for target, count in counts.items():
                idx = self.index.get(target)

                if idx is not None:
                    field[idx] += (
                        weight * count / maximum
                    )

            total += weight

        if total:
            field /= total

        return np.clip(field, 0.0, 1.0)

    def baseline(self, context, interpretation):

        a, b = ([BOS, BOS] + context)[-2:]

        components = [
            (
                0.40,
                self.distribution(
                    interpretation["tri"].get((a, b))
                )
            ),
            (
                0.20,
                self.distribution(
                    interpretation["bi"].get(b)
                )
            ),
            (
                0.15,
                self.distribution(
                    self.tri_u.get((a, b))
                )
            ),
            (
                0.10,
                self.distribution(self.bi_u.get(b))
            ),
            (
                0.08,
                self.distribution(
                    self.tri_a.get((a, b))
                )
            ),
            (
                0.04,
                self.distribution(self.bi_a.get(b))
            ),
            (
                0.02,
                interpretation["raw_probability"]
            ),
            (
                0.01,
                interpretation["instruction_probability"]
            )
        ]

        p = np.zeros(len(self.vocab))

        for weight, distribution in components:
            p += weight * distribution

        return p / p.sum()

    def generate(
        self,
        prompt,
        max_words=180,
        min_words=60,
        alpha=2.0,
        temperature=0.65,
        top_k=30,
        debug=False
    ):

        # Interpret once and preserve throughout generation.
        interpretation = self.interpret(prompt, debug)

        prompt_words = tokenize(prompt)
        generated = []

        # Start a response rather than continue the prompt.
        context = []

        offset = interpretation["offset"]
        pi = interpretation["instruction_probability"]

        instruction_bias = np.clip(
            np.log(pi / self.pa),
            -3.0,
            3.0
        )

        eos = self.index[EOS]
        phase = 0.0
        word_count = 0

        for step in range(max_words * 3):

            base = self.baseline(context, interpretation)

            active = (
                prompt_words[-self.window:] +
                generated[-self.window:]
            )

            corr = self.correlation(active)

            # Isolate weakly correlated vocabulary.
            noncorr = 1.0 - corr

            # Instruction-conditioned frequency modulation.
            signal = noncorr * offset

            phase += 0.15 + np.mean(np.abs(signal))

            carrier = 1.0 + 0.25 * math.sin(phase)

            logits = (
                np.log(base + 1e-12) +
                alpha * carrier * signal +
                0.65 * instruction_bias +
                0.4 * corr
            )

            # Avoid repeating recent content.
            for word, count in Counter(
                generated[-30:]
            ).items():

                if word in ".,!?;:":
                    continue

                idx = self.index.get(word)

                if idx is not None:
                    logits[idx] -= 0.35 * count

            # Prevent repeating an existing trigram.
            if len(generated) >= 2:

                pair = tuple(generated[-2:])

                for i in range(len(generated) - 2):
                    if tuple(generated[i:i+2]) == pair:

                        idx = self.index[
                            generated[i+2]
                        ]

                        logits[idx] -= 3.0

            # Prevent premature termination.
            if (
                word_count < min_words or
                not generated or
                generated[-1] not in ".!?"
            ):
                logits[eos] = -np.inf

            # Prevent consecutive punctuation.
            if not generated or generated[-1] in ".,!?;:":
                for mark in ".,!?;:":
                    idx = self.index.get(mark)

                    if idx is not None:
                        logits[idx] = -np.inf

            logits /= max(temperature, 0.001)

            valid = np.flatnonzero(np.isfinite(logits))

            if not len(valid):
                break

            k = min(max(1, top_k), len(valid))

            candidates = valid[
                np.argsort(logits[valid])[-k:]
            ]

            values = logits[candidates]
            values -= values.max()

            probs = np.exp(values)
            probs /= probs.sum()

            selected = np.random.choice(
                candidates,
                p=probs
            )

            word = self.vocab[selected]

            if word == EOS:
                break

            generated.append(word)
            context.append(word)

            if word not in ".,!?;:":
                word_count += 1

            if debug:
                print(
                    f"{word:18s} "
                    f"CORR={corr[selected]:.3f} "
                    f"OFFSET={offset[selected]:+.3f} "
                    f"INTENT={instruction_bias[selected]:+.3f}"
                )

            if word_count >= max_words:
                break

        text = decode(generated)

        if text and text[-1] not in ".!?":
            text = text.rstrip(",;:") + "."

        return text

    def save(self, path):

        with open(path, "wb") as f:
            pickle.dump(self, f)

        print("Saved:", path)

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
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--min-words", type=int, default=60)
    parser.add_argument("--max-words", type=int, default=180)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--debug", action="store_true")

    args = parser.parse_args()

    if args.load:
        model = InstructionOffsetLM.load(args.load)

    elif args.alpaca and args.raw:
        model = InstructionOffsetLM(args.window)
        model.train(args.alpaca, args.raw)

    else:
        parser.error(
            "Supply --alpaca and --raw, or --load."
        )

    if args.save:
        model.save(args.save)

    print("\nINSTRUCTION FREQUENCY OFFSET MODEL")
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
