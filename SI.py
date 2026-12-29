import json
import math
import random
import time
import pickle
import os
import sys

from collections import Counter, defaultdict

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteDecoder


# ==========================================
# UNIVERSAL CAUSAL ORTHOGONALITY
# Unfiltered Trigram BPE Language Model
# George Wagenknecht
# ==========================================

DATASET = "alpaca_gpt4_data.json"

MODEL_FILE = "uco_bpe_all_symbols.pkl"
TOKENIZER_FILE = "uco_tokenizer_all_symbols.json"

P = 0.5
EPS = 1e-12

VOCAB_SIZE = 8192
DATASET_LIMIT = 20000
TEST_LIMIT = 10000

CONTEXT = 3
GENERATE_LENGTH = 512

TEMPERATURE = 1.8
TOP_K = 40

SMOOTHING = 0.01

SEED = 42

random.seed(SEED)

# Unicode console support

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="backslashreplace"
    )

if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(
        encoding="utf-8"
    )


# ==========================================
# DATASET - NO CHARACTER FILTERING
# ==========================================

def load_dataset(path):

    if path.lower().endswith(".txt"):

        with open(
            path,
            encoding="utf-8",
            newline=""
        ) as f:

            return [f.read()]

    with open(path, encoding="utf-8") as f:

        data = json.load(f)

    if isinstance(data, dict):

        data = data.get("data", [data])

    documents = []

    for record in data[:DATASET_LIMIT]:

        if isinstance(record, str):

            text = record

        elif isinstance(record, dict):

            text = "\n".join(
                str(record[key])
                for key in (
                    "instruction",
                    "input",
                    "output",
                    "text",
                    "response"
                )
                if key in record
                and record[key] is not None
            )

        else:

            text = json.dumps(
                record,
                ensure_ascii=False
            )

        # No filtering or whitespace stripping

        if text:

            documents.append(text)

    return documents


# ==========================================
# UNFILTERED BYTE LEVEL BPE TOKENIZER
# ==========================================

def train_tokenizer(documents):

    tokenizer = Tokenizer(
        BPE(
            unk_token=None
        )
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False,
        use_regex=False
    )

    tokenizer.decoder = ByteDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=1,
        special_tokens=[],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True
    )

    tokenizer.train_from_iterator(
        documents,
        trainer=trainer
    )

    tokenizer.save(TOKENIZER_FILE)

    return tokenizer


# ==========================================
# UCO TRIGRAM BPE
# ==========================================

# ==========================================
# STANDPOINT-INVARIANT CORRESPONDENCE MATRIX
# ==========================================

class SICM:
    ROWS = ("Positive", "Neutral", "Negative")
    COLS = ("Convergent", "Neutral", "Divergent")
    NAMES = (
        ("Affective alignment", "Affective independence", "Positive dissonance"),
        ("Semantic alignment", "Null correspondence", "Semantic divergence"),
        ("Negative alignment", "Affective isolation", "Affective dissonance"),
    )

    def __init__(self):
        self.counts = [[0] * 3 for _ in range(3)]
        self.unmeasured = [0] * 3
        self.threshold = 0.25

    def category(self, value):
        return 0 if value > self.threshold else 2 if value < -self.threshold else 1

    @staticmethod
    def correspondence(input_ids, output_ids):
        # Lexical BPE cosine similarity, not semantic truth or agreement.
        a, b = Counter(input_ids), Counter(output_ids)
        norm = math.sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values()))
        if not norm:
            return None
        cosine = sum(v * b.get(k, 0) for k, v in a.items()) / norm
        return max(-1.0, min(1.0, 2.0 * cosine - 1.0))

    def observe(self, input_ids, output_ids, mood=None):
        if mood is not None and (not math.isfinite(mood) or not -1 <= mood <= 1):
            raise ValueError("Mood must be finite and between -1 and 1.")
        score = self.correspondence(input_ids, output_ids)
        if score is None:
            print("SICM: insufficient linguistic data; observation skipped.")
            return
        c = self.category(score)
        print(f"\nSICM | lexical correspondence={score:+.4f}")
        print("Intellectual standpoint: indeterminate")
        if mood is None:
            self.unmeasured[c] += 1
            print("Mood: unmeasured | Linguistic category:", self.COLS[c])
        else:
            r = self.category(mood)
            self.counts[r][c] += 1
            print(f"Mood={mood:+.3f} | {self.NAMES[r][c]}")
        self.show()

    def show(self):
        total = sum(map(sum, self.counts))
        print("\nSICM cumulative observations")
        print(f"{'Mood':14s}" + ''.join(f'{x:>13s}' for x in self.COLS))
        for name, row in zip(self.ROWS, self.counts):
            print(f'{name:14s}' + ''.join(f'{n:13d}' for n in row))
        print(f'{"Unmeasured":14s}' + ''.join(f'{n:13d}' for n in self.unmeasured))
        if total:
            print("Joint probabilities (measured moods only):")
            for name, row in zip(self.ROWS, self.counts):
                print(f'{name:14s}' + ''.join(f'{n/total:13.4f}' for n in row))
        print(f"Measured={total} | Unmeasured={sum(self.unmeasured)}")


class UCO:

    def __init__(self, tokenizer):

        assert P == 0.5

        self.tokenizer = tokenizer

        self.trigrams = defaultdict(Counter)
        self.bigrams = defaultdict(Counter)
        self.unigrams = defaultdict(Counter)

        self.global_counts = Counter()

        self.vocab = tokenizer.get_vocab_size()

        # Internal markers outside the tokenizer
        # vocabulary prevent literal text collisions.

        self.bos = self.vocab
        self.eos = self.vocab + 1

        self.events = 0
        self.sicm = SICM()
        self.last_generated_ids = []

    # ======================================
    # TOKEN ENCODING
    # ======================================

    def encode(self, text):

        return self.tokenizer.encode(
            text,
            add_special_tokens=False
        ).ids

    def decode(self, ids):

        return self.tokenizer.decode(
            ids,
            skip_special_tokens=False
        )

    # ======================================
    # TOKENIZER VERIFICATION
    # ======================================

    def verify_tokenizer(self):

        text = (
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ\n"
            "abcdefghijklmnopqrstuvwxyz\n"
            "0123456789\n"
            "!@#$%^&*()-_=+[]{}<>?/\\|;:'\",.`~\n"
            "∑ ∫ √ π ∞ ≠ ± × ÷ ≤ ≥ ∆ Ω λ\n"
            "你好 日本語 한국어 😀 🚀\n"
            "\t    Multiple spaces\n"
            "[UNK] [BOS] [EOS]"
        )

        ids = self.encode(text)

        decoded = self.decode(ids)

        print("\nTOKENIZER VERIFICATION")
        print("=" * 65)

        print(decoded)

        print("=" * 65)

        print("Original characters:", len(text))
        print("Encoded tokens:", len(ids))
        print("Decoded characters:", len(decoded))
        print("Exact reconstruction:", decoded == text)

        assert decoded == text, (
            "Tokenizer failed exact reconstruction."
        )

    # ======================================
    # ASSOCIATION TRAINING
    # ======================================

    def train(self, documents):

        start = time.time()

        for index, document in enumerate(documents):

            ids = (
                [self.bos] * CONTEXT
                + self.encode(document)
                + [self.eos]
            )

            for i in range(CONTEXT, len(ids)):

                a, b, c = ids[i - 3:i]

                target = ids[i]

                self.trigrams[a, b, c][target] += 1

                self.bigrams[b, c][target] += 1

                self.unigrams[c][target] += 1

                self.global_counts[target] += 1

                self.events += 1

            if (index + 1) % 1000 == 0:

                print(
                    f"Documents={index + 1:,} | "
                    f"Events={self.events:,} | "
                    f"Trigrams={len(self.trigrams):,}"
                )

        print("\nTRAINING COMPLETE")

        print("Events:", self.events)
        print("Vocabulary:", self.vocab)
        print("Trigrams:", len(self.trigrams))
        print("Bigrams:", len(self.bigrams))
        print("Unigrams:", len(self.unigrams))

        print(
            f"Elapsed: {time.time() - start:.2f}s"
        )

    # ======================================
    # CONTEXTUAL ASSOCIATION
    # ======================================

    def association(self, context):

        context = tuple(context[-CONTEXT:])

        if len(context) >= 3:

            counts = self.trigrams.get(context)

            if counts:

                return counts, "TRIGRAM"

        if len(context) >= 2:

            counts = self.bigrams.get(
                context[-2:]
            )

            if counts:

                return counts, "BIGRAM"

        if context:

            counts = self.unigrams.get(
                context[-1]
            )

            if counts:

                return counts, "UNIGRAM"

        return self.global_counts, "GLOBAL"

    # ======================================
    # UCO RECONSTRUCTION
    # ======================================

    def probability(self, counts, token):

        total = sum(counts.values())

        return (
            counts.get(token, 0) + SMOOTHING
        ) / (
            total + SMOOTHING * (self.vocab + 1)
        )

    def predict(self, context):

        counts, mode = self.association(context)

        if not counts:

            return self.eos, 0.0, mode

        token = counts.most_common(1)[0][0]

        probability = self.probability(
            counts,
            token
        )

        return token, probability, mode

    # ======================================
    # TEMPERATURE SAMPLING
    # ======================================

    def sample(self, context):

        counts, mode = self.association(context)

        # No character or symbol filtering.

        candidates = (
            counts.most_common(TOP_K)
            if TOP_K > 0
            else list(counts.items())
        )

        if not candidates:

            return self.eos

        tokens = [
            token
            for token, count in candidates
        ]

        weights = [
            count ** (
                1.0 / max(TEMPERATURE, EPS)
            )
            for token, count in candidates
        ]

        return random.choices(
            tokens,
            weights=weights,
            k=1
        )[0]

    # ======================================
    # GENERATE ALL SYMBOLS
    # ======================================

    def generate(self, prompt):

        prompt_ids = self.encode(prompt)

        context = (
            [self.bos] * CONTEXT
            + prompt_ids
        )

        generated = []

        for _ in range(GENERATE_LENGTH):

            token = self.sample(context)

            if token == self.eos:

                break

            generated.append(token)

            context.append(token)

        # Decode the complete sequence together.
        # This preserves multibyte Unicode symbols.

        self.last_generated_ids = generated
        return self.decode(
            prompt_ids + generated
        )

    # ======================================
    # CONTEXTUAL ACCURACY
    # ======================================

    def test(self, documents):

        total = 0
        correct = 0
        logloss = 0.0

        mode_total = Counter()
        mode_correct = Counter()

        start = time.time()

        for document in documents:

            ids = (
                [self.bos] * CONTEXT
                + self.encode(document)
                + [self.eos]
            )

            for i in range(CONTEXT, len(ids)):

                context = ids[i - CONTEXT:i]

                actual = ids[i]

                predicted, confidence, mode = (
                    self.predict(context)
                )

                counts, _ = self.association(
                    context
                )

                actual_probability = (
                    self.probability(
                        counts,
                        actual
                    )
                )

                logloss -= math.log(
                    max(actual_probability, EPS)
                )

                total += 1

                mode_total[mode] += 1

                if predicted == actual:

                    correct += 1

                    mode_correct[mode] += 1

                if total >= TEST_LIMIT:

                    break

            if total >= TEST_LIMIT:

                break

        if total == 0:

            return

        accuracy = 100.0 * correct / total

        average_loss = logloss / total

        perplexity = math.exp(average_loss)

        print("\nCONTEXTUAL EVALUATION")
        print("=" * 65)

        print(f"Events:      {total:,}")
        print(f"Correct:     {correct:,}")
        print(f"Accuracy:    {accuracy:.4f}%")
        print(f"LogLoss:     {average_loss:.6f}")
        print(f"Perplexity:  {perplexity:.6f}")

        for mode in (
            "TRIGRAM",
            "BIGRAM",
            "UNIGRAM",
            "GLOBAL"
        ):

            n = mode_total[mode]

            if n:

                acc = (
                    100.0
                    * mode_correct[mode]
                    / n
                )

                print(
                    f"{mode:10s} | "
                    f"Events={n:8,d} | "
                    f"Accuracy={acc:8.4f}%"
                )

        print(
            f"Elapsed: {time.time() - start:.2f}s"
        )

    # ======================================
    # SAVE MODEL
    # ======================================

    def save(self):

        state = {
            "trigrams": dict(self.trigrams),
            "bigrams": dict(self.bigrams),
            "unigrams": dict(self.unigrams),
            "global_counts": self.global_counts,
            "events": self.events,
            "vocab": self.vocab
        }

        with open(MODEL_FILE, "wb") as f:

            pickle.dump(
                state,
                f,
                protocol=pickle.HIGHEST_PROTOCOL
            )

        print("\nModel saved.")

    # ======================================
    # LOAD MODEL
    # ======================================

    def load(self):

        with open(MODEL_FILE, "rb") as f:

            state = pickle.load(f)

        if state["vocab"] != self.vocab:

            raise ValueError(
                "Tokenizer vocabulary mismatch."
            )

        self.trigrams = defaultdict(
            Counter,
            state["trigrams"]
        )

        self.bigrams = defaultdict(
            Counter,
            state["bigrams"]
        )

        self.unigrams = defaultdict(
            Counter,
            state["unigrams"]
        )

        self.global_counts = state["global_counts"]

        self.events = state["events"]

        print("Model loaded.")


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 65)
    print("UNIVERSAL CAUSAL ORTHOGONALITY")
    print("UNFILTERED TRIGRAM BPE LANGUAGE MODEL")
    print("George Wagenknecht")
    print("=" * 65)

    print("P:", P)
    print("Context:", CONTEXT)
    print("Vocabulary:", VOCAB_SIZE)
    print("Temperature:", TEMPERATURE)
    print("Character filtering: DISABLED")
    print("Unicode support: ENABLED")

    if (
        os.path.exists(MODEL_FILE)
        and os.path.exists(TOKENIZER_FILE)
    ):

        tokenizer = Tokenizer.from_file(
            TOKENIZER_FILE
        )

        model = UCO(tokenizer)

        model.load()

        model.verify_tokenizer()

    else:

        documents = load_dataset(DATASET)

        if not documents:

            print("Empty dataset.")

            return

        if len(documents) == 1:

            text = documents[0]

            split = max(
                1,
                int(len(text) * 0.9)
            )

            # Preserve every original character.

            training = [text[:split]]
            testing = [text[split:]]

        else:

            random.shuffle(documents)

            split = max(
                1,
                int(len(documents) * 0.9)
            )

            training = documents[:split]
            testing = documents[split:]

        print("\nTraining BPE tokenizer...")

        tokenizer = train_tokenizer(training)

        model = UCO(tokenizer)

        model.verify_tokenizer()

        model.train(training)

        model.test(testing)

        model.save()

    print("\nEnter Q to quit; /matrix to show SICM; /mood VALUE to set mood for the next prompt.")
    print("Mood is optional, externally supplied, and never inferred from text.")
    mood = None

    while True:

        try:

            prompt = input("\nPrompt: ")

        except (KeyboardInterrupt, EOFError):

            break

        if prompt.lower() == "q":

            break

        if prompt.lower() == "/matrix":
            model.sicm.show()
            continue

        if prompt.lower().startswith("/mood"):
            try:
                value = prompt.split(maxsplit=1)[1].strip()
                candidate = None if value.lower() == "none" else float(value)
                if candidate is not None and (not math.isfinite(candidate) or not -1 <= candidate <= 1):
                    raise ValueError()
                mood = candidate
                print("Next mood:", mood)
            except (ValueError, IndexError):
                print("Use /mood -1 to 1, or /mood none")
            continue

        if not prompt:

            continue

        print("\nGENERATED TEXT")
        print("=" * 65)

        start = time.time()

        result = model.generate(prompt)

        print(result)
        model.sicm.observe(model.encode(prompt), model.last_generated_ids, mood)
        mood = None

        print("=" * 65)

        print(
            f"Generation time: "
            f"{time.time() - start:.4f}s"
        )


if __name__ == "__main__":

    main()
