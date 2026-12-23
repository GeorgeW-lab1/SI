
#!/usr/bin/env python3

"""
PARTIALLY ORDERED EXPONENTIAL CONTEXTUAL BPE
POEC-BPE

George Wagenknecht

Training:
    Contextual word sets
    Natural logarithmic number ordering
    Partially sorted exponential subsets
    Nested BPE probability trees

Generation:
    Contextual subset identification
    Exponential subset activation
    Causal BPE probability folding

No PyTorch or GPU required.
"""

import re
import math
import json
import pickle
import random
import argparse

from pathlib import Path
from collections import Counter, defaultdict

from tqdm import tqdm

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace


# ==================================================
# CONFIGURATION
# ==================================================

MODEL_FILE = Path("poec_bpe.pkl")

TOKENIZER_FILE = Path("poec_tokenizer.json")

MAX_RECORDS = 143000

VOCAB_SIZE = 16000
MAX_WORDS = 10000

MAX_ORDER = 4
CONTEXT = 128

PERIOD = 16

INTERVAL = 1.0

TEMPERATURE = 1.0
TOP_P = 0.95

GENERATE_LENGTH = 128

VALIDATION_RATIO = 0.05

EPS = 1e-12

END = None



# ==================================================
# WORD PROCESSING
# ==================================================

def words(text):

    return str(text).lower().split()


def clean(text):

    return " ".join(words(text))


# ==================================================
# DATASET PROCESSING
# ==================================================

def extract_record(record):

    if isinstance(record, str):

        return clean(record)

    if not isinstance(record, dict):

        return ""

    parts = []

    if isinstance(
        record.get("conversations"), list
    ):

        for item in record["conversations"]:

            if isinstance(item, dict):

                parts.append(
                    str(
                        item.get(
                            "value",
                            item.get("content", "")
                        )
                    )
                )

        return clean(" ".join(parts))

    if isinstance(record.get("messages"), list):

        for item in record["messages"]:

            if isinstance(item, dict):

                parts.append(
                    str(item.get("content", ""))
                )

        return clean(" ".join(parts))

    for key in (
        "instruction",
        "input",
        "prompt",
        "question",
        "output",
        "response",
        "answer",
        "completion",
        "text"
    ):

        value = record.get(key)

        if isinstance(value, str):

            parts.append(value)

    return clean(" ".join(parts))


def load_dataset(filename, limit):

    path = Path(filename)

    if not path.exists():

        raise FileNotFoundError(path)

    records = []

    if path.suffix.lower() == ".json":

        with open(path, encoding="utf-8") as f:

            data = json.load(f)

        if isinstance(data, dict):

            for key in (
                "data",
                "records",
                "train",
                "examples"
            ):

                if isinstance(data.get(key), list):

                    data = data[key]
                    break

        if isinstance(data, dict):

            data = [data]

        if not isinstance(data, list):

            raise ValueError(
                "Unsupported dataset structure"
            )

        for record in tqdm(
            data[:limit],
            desc="Loading dataset"
        ):

            text = extract_record(record)

            if text:

                records.append(text)

    elif path.suffix.lower() == ".jsonl":

        with open(path, encoding="utf-8") as f:

            for line in tqdm(
                f,
                desc="Loading JSONL"
            ):

                if len(records) >= limit:

                    break

                try:

                    record = json.loads(line)

                except json.JSONDecodeError:

                    continue

                text = extract_record(record)

                if text:

                    records.append(text)

    else:

        with open(path, encoding="utf-8") as f:

            for line in tqdm(
                f,
                desc="Loading text"
            ):

                if len(records) >= limit:

                    break

                text = clean(line)

                if text:

                    records.append(text)

    if not records:

        raise ValueError(
            "No usable training records"
        )

    return records


# ==================================================
# BPE TOKENIZER
# ==================================================

def train_tokenizer(records, vocab_size):

    tokenizer = Tokenizer(
        BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=list(
            "abcdefghijklmnopqrstuvwxyz"
        ),
        special_tokens=[
            "[UNK]",
            "[PAD]",
            "[BOS]",
            "[EOS]"
        ]
    )

    tokenizer.train_from_iterator(
        records,
        trainer=trainer,
        length=len(records)
    )

    return tokenizer


# ==================================================
# NATURAL LOGARITHMIC NUMBER ORDERING
# ==================================================

class NumberOrdering:

    def __init__(self, interval=1.0):

        self.interval = max(EPS, interval)

    def log_order(self, candidates):

        scores = {}

        for word, data in candidates.items():

            frequency = data["frequency"]

            contextual = data["contextual"]

            semantic = data["semantic"]

            # EXACT ORIGINAL EQUATION

            scores[word] = (
                math.log1p(frequency)
                + 2.0 * math.log1p(contextual)
                + semantic
            )

        return scores

    def interval_index(self, score):

        return math.floor(
            score / self.interval
        )

    def partial_sort(self, scores):

        subsets = defaultdict(list)

        for word, score in scores.items():

            index = self.interval_index(score)

            subsets[index].append(word)

        # Sort only the exponential intervals.
        # Do not globally sort individual words.

        return {
            index: tuple(subsets[index])
            for index in sorted(
                subsets,
                reverse=True
            )
        }

    def log_bounds(self, index):

        lower = index * self.interval

        upper = (
            index + 1
        ) * self.interval

        return lower, upper


# ==================================================
# EXPONENTIAL CONTEXTUAL BPE
# ==================================================

class ExponentialContextBPE:

    def __init__(
        self,
        tokenizer,
        interval=INTERVAL,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_order=MAX_ORDER,
        context=CONTEXT,
        period=PERIOD
    ):

        self.tokenizer = tokenizer

        self.interval = max(EPS, interval)

        self.temperature = max(
            EPS, temperature
        )

        self.top_p = min(
            1.0, max(EPS, top_p)
        )

        self.max_order = max(1, max_order)

        self.context = max(
            self.max_order, context
        )

        self.period = max(1, period)

        self.ordering = NumberOrdering(
            self.interval
        )

        # Global frequencies.

        self.frequency = Counter()

        # Observed contextual word sets.

        self.contextual_sets = defaultdict(
            Counter
        )

        # Periodic contextual sets.

        self.periodic_sets = defaultdict(
            Counter
        )

        # Word-level semantic associations.

        self.semantic_sets = defaultdict(
            Counter
        )

        self.semantic_totals = {}

        # Valid vocabulary.

        self.vocabulary = set()

        # BPE word subsets.

        self.word_bpe = {}

        # Learned logarithmic number assignments.

        self.logarithmic_numbers = {}

        # Persistent partially ordered subsets.

        self.exponential_subsets = {}

        # Persistent nested BPE prefix trees.

        self.bpe_subsets = {}

        self.total_words = 0

        self.trained = False

    # ==============================================
    # VOCABULARY TRAINING
    # ==============================================

    def train_vocabulary(self, records):

        for record in tqdm(
            records,
            desc="Learning word frequencies"
        ):

            self.frequency.update(
                words(record)
            )

        self.frequency = Counter(
            dict(
                self.frequency.most_common(
                    MAX_WORDS
                )
            )
        )

        unk = self.tokenizer.token_to_id(
            "[UNK]"
        )

        for word in tqdm(
            self.frequency,
            desc="Learning BPE word subsets"
        ):

            tokens = tuple(
                self.tokenizer.encode(
                    word,
                    add_special_tokens=False
                ).ids
            )

            if tokens and unk not in tokens:

                self.word_bpe[word] = tokens

        self.vocabulary = set(
            self.word_bpe
        )

        self.total_words = sum(
            self.frequency.values()
        )

        if not self.vocabulary:

            raise ValueError(
                "Empty BPE vocabulary"
            )

    # ==============================================
    # CONTEXTUAL SET TRAINING
    # ==============================================

    def train_contexts(self, records):

        for record in tqdm(
            records,
            desc="Learning contextual sets"
        ):

            sequence = words(record)

            for t, target in enumerate(sequence):

                if target not in self.vocabulary:

                    continue

                # Global fallback context.

                self.contextual_sets[
                    ()
                ][target] += 1

                # Nested causal contextual sets.

                maximum = min(
                    self.max_order,
                    t
                )

                for order in range(
                    1,
                    maximum + 1
                ):

                    context = tuple(
                        sequence[t-order:t]
                    )

                    self.contextual_sets[
                        context
                    ][target] += 1

                # Periodic position classes.

                phase = t % self.period

                self.periodic_sets[
                    phase
                ][target] += 1

                # Bounded semantic context.

                start = max(
                    0,
                    t - self.context
                )

                history = set(
                    sequence[start:t]
                )

                for previous in history:

                    if previous in self.vocabulary:

                        self.semantic_sets[
                            previous
                        ][target] += 1

        self.semantic_totals = {
            word: sum(counts.values())
            for word, counts
            in self.semantic_sets.items()
        }

        # Include periodic contexts in the learned
        # number-ordering topology.

        for phase, counts in (
            self.periodic_sets.items()
        ):

            key = ("@phase", phase)

            self.contextual_sets[key] = counts

    # ==============================================
    # SEMANTIC COMPATIBILITY
    # ==============================================

    def semantic(self, context, word):

        if not context:

            return 0.0

        if context[0] == "@phase":

            counts = self.contextual_sets[
                context
            ]

            return counts.get(
                word, 0
            ) / max(
                1,
                self.periodic_totals[context]
            )

        value = 0.0
        total_weight = 0.0

        length = len(context)

        for i, previous in enumerate(context):

            associations = self.semantic_sets.get(
                previous
            )

            if not associations:

                continue

            total = self.semantic_totals.get(
                previous, 0
            )

            if total <= 0:

                continue

            distance = length - i

            weight = math.exp(
                -distance / length
            )

            probability = (
                associations.get(word, 0)
                / total
            )

            value += weight * probability

            total_weight += weight

        if total_weight <= 0:

            return 0.0

        return value / total_weight

    # ==============================================
    # CORRECT WORD SUBSETS
    # ==============================================

    def correct_word_subset(
        self,
        context,
        candidates
    ):

        allowed = (
            set(candidates)
            & self.vocabulary
        )

        # Every higher-order contextual word
        # must also belong to its parent context.

        if (
            len(context) > 1
            and context[0] != "@phase"
        ):

            parent = context[1:]

            parent_set = self.contextual_sets.get(
                parent, {}
            )

            allowed.intersection_update(
                parent_set
            )

        return allowed

    # ==============================================
    # PARTIAL EXPONENTIAL ORDERING TRAINING
    # ==============================================

    def train_number_ordering(self):

        self.periodic_totals = {
            ("@phase", phase): sum(counts.values())
            for phase, counts
            in self.periodic_sets.items()
        }

        for context, observed in tqdm(
            self.contextual_sets.items(),
            desc="Training number ordering"
        ):

            allowed = self.correct_word_subset(
                context,
                observed
            )

            if not allowed:

                continue

            candidates = {}

            for word in allowed:

                candidates[word] = {
                    "frequency":
                        self.frequency[word],

                    "contextual":
                        observed[word],

                    "semantic":
                        self.semantic(
                            context,
                            word
                        )
                }

            # Calculate original ln(N) equation.

            scores = self.ordering.log_order(
                candidates
            )

            # Construct exponential intervals.

            subsets = self.ordering.partial_sort(
                scores
            )

            # Persist numerical topology.

            self.logarithmic_numbers[
                context
            ] = scores

            self.exponential_subsets[
                context
            ] = subsets

    # ==============================================
    # BPE PREFIX SUBSET TRAINING
    # ==============================================

    def train_bpe_subsets(self):

        for context, subsets in tqdm(
            self.exponential_subsets.items(),
            desc="Training nested BPE subsets"
        ):

            context_trees = {}

            for index, subset in subsets.items():

                tree = defaultdict(
                    lambda: defaultdict(list)
                )

                terminals = defaultdict(list)

                for word in subset:

                    tokens = self.word_bpe[word]

                    prefix = ()

                    for token in tokens:

                        # Each edge stores the
                        # compatible word subset.

                        tree[prefix][token].append(
                            word
                        )

                        prefix += (token,)

                    # Explicit end-of-word state.

                    tree[prefix][END].append(
                        word
                    )

                    terminals[prefix].append(
                        word
                    )

                # Convert lambda-based dictionaries
                # into serializable plain objects.

                context_trees[index] = {
                    "tree": {
                        prefix: {
                            token: tuple(compatible)
                            for token, compatible
                            in edges.items()
                        }
                        for prefix, edges
                        in tree.items()
                    },

                    "terminals": {
                        prefix: tuple(compatible)
                        for prefix, compatible
                        in terminals.items()
                    }
                }

            self.bpe_subsets[
                context
            ] = context_trees

    # ==============================================
    # FULL TRAINING
    # ==============================================

    def train(self, records):

        print("\nSTAGE 1: BPE vocabulary")

        self.train_vocabulary(records)

        print("\nSTAGE 2: Contextual sets")

        self.train_contexts(records)

        print("\nSTAGE 3: Number ordering")

        self.train_number_ordering()

        print("\nSTAGE 4: Nested BPE subsets")

        self.train_bpe_subsets()

        self.trained = True

        subset_count = sum(
            len(subsets)
            for subsets
            in self.exponential_subsets.values()
        )

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)

        print(
            "Vocabulary:",
            len(self.vocabulary)
        )

        print(
            "Training words:",
            self.total_words
        )

        print(
            "Contextual sets:",
            len(self.contextual_sets)
        )

        print(
            "Exponential subsets:",
            subset_count
        )

        print(
            "BPE context trees:",
            len(self.bpe_subsets)
        )

    # ==============================================
    # CAUSAL CONTEXT IDENTIFICATION
    # ==============================================

    def select_context(self, history):

        absolute_position = len(history)

        phase = (
            absolute_position % self.period
        )

        history = history[-self.context:]

        maximum = min(
            self.max_order,
            len(history)
        )

        # Most specific valid contextual set.

        for order in range(
            maximum,
            0,
            -1
        ):

            context = tuple(
                history[-order:]
            )

            if context in self.exponential_subsets:

                return context

        # Periodic contextual fallback.

        periodic = ("@phase", phase)

        if periodic in self.exponential_subsets:

            return periodic

        # Global contextual fallback.

        return ()

    # ==============================================
    # STABLE EXPONENTIAL FOLDING
    # ==============================================

    def exponential_fold(
        self,
        context,
        truncate=True
    ):

        scores = self.logarithmic_numbers.get(
            context, {}
        )

        subsets = self.exponential_subsets.get(
            context, {}
        )

        if not scores:

            return {}, {}

        maximum = max(
            scores.values()
        )

        weights = {
            word: math.exp(
                (score - maximum)
                / self.temperature
            )

            for word, score
            in scores.items()
        }

        total = sum(
            weights.values()
        )

        if total <= 0:

            return {}, {}

        subset_weights = {}

        # Fold probabilities within learned
        # exponential subsets.

        for index, subset in subsets.items():

            subset_weights[index] = sum(
                weights[word]
                for word in subset
            )

        retained_subsets = {}

        cumulative = 0.0

        # Subsets were partially sorted in training.
        # Retain whole intervals, not arbitrary words.

        for index, weight in (
            subset_weights.items()
        ):

            retained_subsets[index] = weight

            cumulative += weight / total

            if truncate:

                if cumulative >= self.top_p:

                    break

        retained_total = sum(
            retained_subsets.values()
        )

        if retained_total <= 0:

            return {}, {}

        subset_probabilities = {
            index: weight / retained_total

            for index, weight
            in retained_subsets.items()
        }

        word_probabilities = {}

        for index in retained_subsets:

            for word in subsets[index]:

                word_probabilities[word] = (
                    weights[word]
                    / retained_total
                )

        return (
            subset_probabilities,
            word_probabilities
        )

    # ==============================================
    # EXPONENTIAL SUBSET ACTIVATION
    # ==============================================

    def activate_subset(
        self,
        subset_probabilities
    ):

        if not subset_probabilities:

            return None

        indices = list(
            subset_probabilities
        )

        probabilities = [
            subset_probabilities[index]
            for index in indices
        ]

        return random.choices(
            indices,
            weights=probabilities,
            k=1
        )[0]

    # ==============================================
    # CAUSAL BPE PROBABILITY FOLDING
    # ==============================================

    def sample_bpe(
        self,
        context,
        index,
        probabilities
    ):

        structure = self.bpe_subsets[
            context
        ][index]

        tree = structure["tree"]

        terminals = structure["terminals"]

        prefix = ()

        trace = []

        while prefix in tree:

            options = {}

            for token, compatible in (
                tree[prefix].items()
            ):

                # Fold probability over the
                # compatible word subset.

                mass = sum(
                    probabilities.get(word, 0.0)
                    for word in compatible
                )

                if mass > 0:

                    options[token] = mass

            if not options:

                return None, trace

            total = sum(
                options.values()
            )

            tokens = list(options)

            weights = [
                options[token]
                for token in tokens
            ]

            selected = random.choices(
                tokens,
                weights=weights,
                k=1
            )[0]

            transition_probability = (
                options[selected] / total
            )

            if selected is END:

                compatible = terminals[prefix]

                terminal_weights = [
                    probabilities[word]
                    for word in compatible
                ]

                word = random.choices(
                    compatible,
                    weights=terminal_weights,
                    k=1
                )[0]

                return word, trace

            trace.append({
                "token":
                    self.tokenizer.id_to_token(
                        selected
                    ),

                "id":
                    selected,

                "probability":
                    transition_probability,

                "remaining":
                    len(tree[prefix][selected])
            })

            prefix += (selected,)

        return None, trace

    # ==============================================
    # PREDICTION
    # ==============================================

    def predict(self, history):

        context = self.select_context(
            history
        )

        subset_probs, word_probs = (
            self.exponential_fold(
                context,
                truncate=True
            )
        )

        index = self.activate_subset(
            subset_probs
        )

        if index is None:

            return None, {}

        word, trace = self.sample_bpe(
            context,
            index,
            word_probs
        )

        if word is None:

            return None, {}

        score = self.logarithmic_numbers[
            context
        ][word]

        lower, upper = (
            self.ordering.log_bounds(index)
        )

        diagnostics = {
            "context": context,

            "subset": index,

            "log_number": score,

            "lower": lower,

            "upper": upper,

            "subset_probability":
                subset_probs[index],

            "word_probability":
                word_probs[word],

            "context_words":
                len(
                    self.logarithmic_numbers[
                        context
                    ]
                ),

            "retained_words":
                len(word_probs),

            "retained_subsets":
                len(subset_probs),

            "bpe_trace": trace
        }

        return word, diagnostics

    # ==============================================
    # TEXT GENERATION
    # ==============================================

    def generate(
        self,
        prompt,
        length=GENERATE_LENGTH,
        debug=False
    ):

        history = words(prompt)

        generated = []

        for _ in range(length):

            word, info = self.predict(
                history
            )

            if word is None:

                break

            history.append(word)

            generated.append(word)

            print(
                word,
                end=" ",
                flush=True
            )

            if debug:

                print(
                    "\n"
                    f"Position={len(history)-1} "
                    f"Context={info['context']} "
                    f"Subset={info['subset']} "
                    f"ln(N)={info['log_number']:.6f} "
                    f"P={info['word_probability']:.6f}"
                )

                print(
                    f"  Interval="
                    f"[{info['lower']:.3f}, "
                    f"{info['upper']:.3f})"
                )

                print(
                    f"  Context words="
                    f"{info['context_words']} "
                    f"Retained="
                    f"{info['retained_words']} "
                    f"Subsets="
                    f"{info['retained_subsets']}"
                )

                for token in info["bpe_trace"]:

                    print(
                        f"  BPE={token['token']} "
                        f"P={token['probability']:.6f} "
                        f"Remaining={token['remaining']}"
                    )

        print()

        return " ".join(generated)

    # ==============================================
    # INSPECT LEARNED NUMBER ORDERING
    # ==============================================

    def inspect(self, prompt):

        context = self.select_context(
            words(prompt)
        )

        scores = self.logarithmic_numbers[
            context
        ]

        subsets = self.exponential_subsets[
            context
        ]

        probabilities, word_probs = (
            self.exponential_fold(
                context,
                truncate=False
            )
        )

        print("\nCONTEXT:", context)

        for index, subset in subsets.items():

            lower, upper = (
                self.ordering.log_bounds(index)
            )

            print(
                f"\nSUBSET {index} "
                f"| ln(N)=[{lower:.3f}, "
                f"{upper:.3f}) "
                f"| Words={len(subset)} "
                f"| P={probabilities[index]:.6f}"
            )

            for word in subset:

                print(
                    f"  {word:20s} "
                    f"ln(N)={scores[word]:.6f} "
                    f"P={word_probs[word]:.6f}"
                )

    # ==============================================
    # HELD-OUT CONTEXTUAL EVALUATION
    # ==============================================

    def evaluate(
        self,
        records,
        max_tests=5000
    ):

        tests = 0

        correct = 0

        context_hits = 0

        subset_hits = 0

        log_loss = 0.0

        progress = tqdm(
            total=max_tests,
            desc="Contextual evaluation"
        )

        for record in records:

            sequence = words(record)

            for t in range(1, len(sequence)):

                history = sequence[:t]

                actual = sequence[t]

                context = self.select_context(
                    history
                )

                _, full_probs = (
                    self.exponential_fold(
                        context,
                        truncate=False
                    )
                )

                _, retained_probs = (
                    self.exponential_fold(
                        context,
                        truncate=True
                    )
                )

                predicted = (
                    max(
                        full_probs,
                        key=full_probs.get
                    )

                    if full_probs

                    else None
                )

                correct += int(
                    predicted == actual
                )

                context_hits += int(
                    actual in full_probs
                )

                subset_hits += int(
                    actual in retained_probs
                )

                log_loss -= math.log(
                    max(
                        EPS,
                        full_probs.get(
                            actual, 0.0
                        )
                    )
                )

                tests += 1

                progress.update(1)

                if tests >= max_tests:

                    break

            if tests >= max_tests:

                break

        progress.close()

        if tests == 0:

            print("No validation events")

            return

        mean_loss = log_loss / tests

        print("\n" + "=" * 60)
        print("CONTEXTUAL VALIDATION")
        print("=" * 60)

        print("Tests:", tests)

        print(
            "Next-word accuracy:",
            f"{100 * correct / tests:.4f}%"
        )

        print(
            "Contextual set accuracy:",
            f"{100 * context_hits / tests:.4f}%"
        )

        print(
            "Exponential subset accuracy:",
            f"{100 * subset_hits / tests:.4f}%"
        )

        print(
            "Mean clipped log loss:",
            f"{mean_loss:.6f}"
        )

        print(
            "Clipped perplexity:",
            f"{math.exp(mean_loss):.6f}"
        )

    # ==============================================
    # SAVE TRAINED MODEL
    # ==============================================

    def save(self):

        state = self.__dict__.copy()

        state.pop("tokenizer", None)

        temporary = MODEL_FILE.with_suffix(
            ".tmp"
        )

        with open(temporary, "wb") as f:

            pickle.dump(
                state,
                f,
                protocol=pickle.HIGHEST_PROTOCOL
            )

        temporary.replace(MODEL_FILE)

        self.tokenizer.save(
            str(TOKENIZER_FILE)
        )

        print("\nSaved:", MODEL_FILE)

        print("Saved:", TOKENIZER_FILE)

    # ==============================================
    # LOAD TRAINED MODEL
    # ==============================================

    @classmethod
    def load(cls):

        if not MODEL_FILE.exists():

            raise FileNotFoundError(
                "Train the model first."
            )

        tokenizer = Tokenizer.from_file(
            str(TOKENIZER_FILE)
        )

        model = cls(tokenizer)

        # Only load trusted local model files.

        with open(MODEL_FILE, "rb") as f:

            state = pickle.load(f)

        model.__dict__.update(state)

        model.tokenizer = tokenizer

        return model


# ==================================================
# COMMAND LINE
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="POEC-BPE Language Model"
    )

    parser.add_argument("--train")

    parser.add_argument("--evaluate")

    parser.add_argument("--prompt")

    parser.add_argument("--inspect")

    parser.add_argument(
        "--interactive",
        action="store_true"
    )

    parser.add_argument(
        "--debug",
        action="store_true"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=MAX_RECORDS
    )

    parser.add_argument(
        "--vocab",
        type=int,
        default=VOCAB_SIZE
    )

    parser.add_argument(
        "--order",
        type=int,
        default=MAX_ORDER
    )

    parser.add_argument(
        "--context",
        type=int,
        default=CONTEXT
    )

    parser.add_argument(
        "--period",
        type=int,
        default=PERIOD
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=INTERVAL
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=TEMPERATURE
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=TOP_P
    )

    parser.add_argument(
        "--length",
        type=int,
        default=GENERATE_LENGTH
    )

    parser.add_argument(
        "--tests",
        type=int,
        default=5000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    random.seed(args.seed)

    if args.train:

        records = load_dataset(
            args.train,
            args.limit
        )

        random.shuffle(records)

        if len(records) >= 2:

            split = max(
                1,
                int(
                    len(records)
                    * (1.0 - VALIDATION_RATIO)
                )
            )

            training = records[:split]

            validation = records[split:]

        else:

            training = records

            validation = []

        print(
            "Training records:",
            len(training)
        )

        print(
            "Validation records:",
            len(validation)
        )

        tokenizer = train_tokenizer(
            training,
            args.vocab
        )

        model = ExponentialContextBPE(
            tokenizer=tokenizer,

            interval=args.interval,

            temperature=args.temperature,

            top_p=args.top_p,

            max_order=args.order,

            context=args.context,

            period=args.period
        )

        model.train(training)

        if validation:

            model.evaluate(
                validation,
                args.tests
            )

        model.save()

    else:

        model = ExponentialContextBPE.load()

        model.temperature = max(
            EPS,
            args.temperature
        )

        model.top_p = min(
            1.0,
            max(EPS, args.top_p)
        )

    if args.evaluate:

        records = load_dataset(
            args.evaluate,
            args.limit
        )

        model.evaluate(
            records,
            args.tests
        )

    if args.inspect:

        model.inspect(
            args.inspect
        )

    if args.prompt:

        print("\nPROMPT:", args.prompt)

        print("\nRESPONSE:")

        model.generate(
            args.prompt,
            args.length,
            args.debug
        )

    if args.interactive:

        print("\n" + "=" * 60)

        print("POEC-BPE")

        print("George Wagenknecht")

        print("Type exit to quit.")

        print("Type /inspect followed by context.")

        print("=" * 60)

        while True:

            try:

                prompt = input(
                    "\nYou: "
                ).strip()

            except (
                KeyboardInterrupt,
                EOFError
            ):

                break

            if prompt.lower() in (
                "exit",
                "quit"
            ):

                break

            if not prompt:

                continue

            if prompt.startswith("/inspect "):

                model.inspect(
                    prompt[9:]
                )

                continue

            print("\nPOEC-BPE: ", end="")

            model.generate(
                prompt,
                args.length,
                args.debug
            )


if __name__ == "__main__":

    main()
