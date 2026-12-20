import json
import re
import math
import random
import time
import pickle
import os

from collections import Counter, defaultdict

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteDecoder

# ==========================================
# UNIVERSAL CAUSAL ORTHOGONALITY
# Trigram BPE Language Model
# George Wagenknecht
# ==========================================

DATASET = "alpaca_gpt4_data.json"

MODEL_FILE = "uco_bpe.pkl"
TOKENIZER_FILE = "uco_tokenizer.json"

P = 0.5
EPS = 1e-12

VOCAB_SIZE = 8192
DATASET_LIMIT = 20000
TEST_LIMIT = 10000

CONTEXT = 3
GENERATE_LENGTH = 128

TEMPERATURE = 0.8
TOP_K = 40

SMOOTHING = 0.01

SEED = 42

random.seed(SEED)


# ==========================================
# DATASET
# ==========================================

def load_dataset(path):

    if path.lower().endswith(".txt"):

        with open(path, encoding="utf-8") as f:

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

            text = " ".join(
                str(record.get(key, ""))
                for key in (
                    "instruction",
                    "input",
                    "output",
                    "text",
                    "response"
                )
            )

        else:

            continue


        if len(text.split()) > 3:

            documents.append(text)

    return documents


# ==========================================
# BPE TOKENIZER
# ==========================================

def train_tokenizer(documents):

    tokenizer = Tokenizer(
        BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = ByteDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=[
            "[UNK]",
            "[BOS]",
            "[EOS]"
        ],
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

class UCO:

    def __init__(self, tokenizer):

        assert P == 0.5

        self.tokenizer = tokenizer

        self.trigrams = defaultdict(Counter)
        self.bigrams = defaultdict(Counter)
        self.unigrams = defaultdict(Counter)

        self.global_counts = Counter()

        self.vocab = tokenizer.get_vocab_size()

        self.bos = tokenizer.token_to_id("[BOS]")
        self.eos = tokenizer.token_to_id("[EOS]")
        self.unk = tokenizer.token_to_id("[UNK]")

        self.events = 0

    # ======================================
    # TOKEN ENCODING
    # ======================================

    def encode(self, text):

        return self.tokenizer.encode(
            text
        ).ids

    def decode(self, ids):

        return self.tokenizer.decode(ids)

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

                a, b, c = ids[i-3:i]

                target = ids[i]

                self.trigrams[a, b, c][target] += 1

                self.bigrams[b, c][target] += 1

                self.unigrams[c][target] += 1

                self.global_counts[target] += 1

                self.events += 1

            if (index + 1) % 1000 == 0:

                print(
                    f"Documents={index+1:,} | "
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
            f"Elapsed: {time.time()-start:.2f}s"
        )

        self.evaluate_orthogonality()

    # ======================================
    # ANALYTICAL UCO PROJECTION
    # ======================================

    def evaluate_orthogonality(self):

        energy = 0.0
        supported = 0.0

        for counts in self.trigrams.values():

            total = sum(counts.values())

            energy += total

            supported += (
                sum(n*n for n in counts.values())
                / total
            )

        residual = max(
            energy - supported,
            0.0
        )

        eta = supported / max(energy, EPS)

        error = math.sqrt(
            residual / max(energy, EPS)
        )

        print("\nUCO EVIDENCE DECOMPOSITION")

        print(f"Fixed P: {P:.6f}")
        print(f"Total energy: {energy:.8f}")
        print(f"Supported energy: {supported:.8f}")
        print(f"Residual energy: {residual:.8f}")
        print(f"Evidence alignment: {eta:.8f}")
        print(f"Residual error: {error:.8f}")

        print(
            "Orthogonality: 0 "
            "(analytical projection)"
        )

        print(
            f"Energy error: "
            f"{abs(energy-supported-residual):.4e}"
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
            total + SMOOTHING * self.vocab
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

        candidates = [
            (token, count)
            for token, count in counts.most_common(
                TOP_K
            )
            if token not in (
                self.bos,
                self.unk
            )
        ]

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
    # GENERATE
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

        return self.decode(
            prompt_ids + generated
        )

    # ======================================
    # CONTEXTUAL ACCURACY
    # ======================================

    def test(self, documents):

        correct = 0
        top5 = 0
        total = 0

        logloss = 0.0

        modes = Counter()
        mode_correct = Counter()

        baseline_correct = 0

        baseline_token = (
            self.global_counts.most_common(1)[0][0]
        )

        for document in documents:

            ids = (
                [self.bos] * CONTEXT
                + self.encode(document)
                + [self.eos]
            )

            for i in range(CONTEXT, len(ids)):

                context = ids[i-CONTEXT:i]

                actual = ids[i]

                counts, mode = self.association(
                    context
                )

                ranked = counts.most_common(5)

                if not ranked:

                    continue

                predicted = ranked[0][0]

                match = int(predicted == actual)

                correct += match

                top5 += int(
                    actual in [
                        token
                        for token, count in ranked
                    ]
                )

                baseline_correct += int(
                    actual == baseline_token
                )

                probability = self.probability(
                    counts,
                    actual
                )

                logloss -= math.log(
                    max(probability, EPS)
                )

                modes[mode] += 1

                mode_correct[mode] += match

                total += 1

                if total >= TEST_LIMIT:

                    break

            if total >= TEST_LIMIT:

                break

        if total == 0:

            print("Insufficient testing data.")

            return

        print("\n" + "=" * 65)
        print("UNSEEN CONTEXTUAL TEST")
        print("=" * 65)

        print(f"Predictions: {total:,}")
        print(f"Correct: {correct:,}")

        print(
            f"Contextual accuracy: "
            f"{correct/total:.4%}"
        )

        print(
            f"Top-5 accuracy: "
            f"{top5/total:.4%}"
        )

        print(
            f"Most frequent token baseline: "
            f"{baseline_correct/total:.4%}"
        )

        print(
            f"Random baseline: "
            f"{1/self.vocab:.6%}"
        )

        print(
            f"LogLoss: "
            f"{logloss/total:.6f}"
        )

        print(
            f"Perplexity: "
            f"{math.exp(logloss/total):.6f}"
        )

        print("\nCONTEXTUAL ASSOCIATIONS")

        for mode, count in modes.items():

            print(
                f"{mode:10s} | "
                f"Events={count:6d} | "
                f"Coverage={count/total:.2%} | "
                f"Accuracy="
                f"{mode_correct[mode]/count:.2%}"
            )

    # ======================================
    # INSPECT PREDICTIONS
    # ======================================

    def inspect(self, prompt):

        ids = (
            [self.bos] * CONTEXT
            + self.encode(prompt)
        )

        counts, mode = self.association(ids)

        print("\nBPE CONTEXT:")

        print([
            self.tokenizer.id_to_token(token)
            for token in ids[-CONTEXT:]
        ])

        print("Association:", mode)

        print("\nNEXT TOKEN CANDIDATES")

        for token, count in counts.most_common(10):

            probability = self.probability(
                counts,
                token
            )

            text = self.tokenizer.id_to_token(token)

            print(
                f"{text:20s} | "
                f"Count={count:6d} | "
                f"P={probability:.6%}"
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
            "events": self.events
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

        self.evaluate_orthogonality()


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 65)
    print("UNIVERSAL CAUSAL ORTHOGONALITY")
    print("TRIGRAM BPE LANGUAGE MODEL")
    print("George Wagenknecht")
    print("=" * 65)

    if (
        os.path.exists(MODEL_FILE)
        and os.path.exists(TOKENIZER_FILE)
    ):

        tokenizer = Tokenizer.from_file(
            TOKENIZER_FILE
        )

        model = UCO(tokenizer)

        model.load()

    else:

        documents = load_dataset(DATASET)

        if not documents:

            print("Empty dataset.")

            return

        if len(documents) == 1:

            words = documents[0].split()

            split = int(len(words) * 0.9)

            training = [
                " ".join(words[:split])
            ]

            testing = [
                " ".join(words[split:])
            ]

        else:

            random.shuffle(documents)

            split = int(len(documents) * 0.9)

            training = documents[:split]

            testing = documents[split:]

        print("Training BPE tokenizer...")

        tokenizer = train_tokenizer(training)

        model = UCO(tokenizer)

        model.train(training)

        model.test(testing)

        model.save()

    print("\nEnter Q to quit.")

    while True:

        prompt = input("\nPrompt: ").strip()

        if prompt.lower() == "q":

            break

        if not prompt:

            continue

        model.inspect(prompt)

        print("\nGENERATED TEXT")

        print(model.generate(prompt))


if __name__ == "__main__":

    main()
