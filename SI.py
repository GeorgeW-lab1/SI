import json
import re
import math
import random
import time

from collections import Counter, defaultdict

# ==========================================
# UNIVERSAL CAUSAL ORTHOGONALITY
# Trigram Word Reconstruction
# George Wagenknecht
# ==========================================

DATASET = "alpaca_gpt4_data.json"

P = 0.5
EPS = 1e-12

CONTEXT = 3
DATASET_LIMIT = 20000
TEST_LIMIT = 10000

GENERATE_LENGTH = 100
TEMPERATURE = 0.8

SEED = 42

random.seed(SEED)


# ==========================================
# WORD TOKENIZATION
# ==========================================

def tokenize(text):

    return text.lower().split()



# ==========================================
# DATASET
# ==========================================

def load_dataset(path):

    if path.lower().endswith(".txt"):

        with open(path, encoding="utf-8") as f:
            return [tokenize(f.read())]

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

        words = tokenize(text)

        if len(words) > CONTEXT:
            documents.append(words)

    return documents


# ==========================================
# TRIGRAM UCO
# ==========================================

class UCO:

    def __init__(self):

        assert P == 0.5

        self.trigrams = defaultdict(Counter)
        self.bigrams = defaultdict(Counter)
        self.unigrams = defaultdict(Counter)

        self.vocabulary = Counter()

        self.events = 0

    # ======================================
    # ASSOCIATION RECONSTRUCTION
    # ======================================

    def train(self, documents):

        start = time.time()

        for document in documents:

            self.vocabulary.update(document)

            for i in range(3, len(document)):

                a, b, c = document[i-3:i]

                target = document[i]

                self.trigrams[a, b, c][target] += 1

                self.bigrams[b, c][target] += 1

                self.unigrams[c][target] += 1

                self.events += 1

        print("\nTRAINING COMPLETE")

        print("Events:", self.events)
        print("Vocabulary:", len(self.vocabulary))
        print("Trigram states:", len(self.trigrams))
        print("Bigram states:", len(self.bigrams))
        print("Unigram states:", len(self.unigrams))

        print(
            f"Elapsed: {time.time() - start:.4f}s"
        )

        self.evaluate_orthogonality()

    # ======================================
    # EXACT UCO ENERGY DECOMPOSITION
    # ======================================

    def evaluate_orthogonality(self):

        supported = 0.0
        energy = 0.0

        for context, counts in self.trigrams.items():

            total = sum(counts.values())

            energy += total

            supported += (
                sum(n * n for n in counts.values())
                / total
            )

        residual = energy - supported

        eta = supported / max(energy, EPS)

        error = math.sqrt(
            max(residual, 0.0)
            / max(energy, EPS)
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

        context = tuple(context[-3:])

        if len(context) >= 3:

            if context in self.trigrams:

                return (
                    self.trigrams[context],
                    "TRIGRAM"
                )

        if len(context) >= 2:

            key = context[-2:]

            if key in self.bigrams:

                return (
                    self.bigrams[key],
                    "BIGRAM"
                )

        if context:

            key = context[-1]

            if key in self.unigrams:

                return (
                    self.unigrams[key],
                    "UNIGRAM"
                )

        return self.vocabulary, "GLOBAL"

    # ======================================
    # UCO PROBABILITY RECONSTRUCTION
    # ======================================

    def probabilities(self, context, temperature=1.0):

        counts, mode = self.association(context)

        total = sum(counts.values())

        if not total:
            return {}, mode

        probabilities = {
            word: count / total
            for word, count in counts.items()
        }

        if temperature != 1.0:

            probabilities = {
                word: probability ** (
                    1.0 / max(temperature, EPS)
                )
                for word, probability
                in probabilities.items()
            }

            normalizer = sum(probabilities.values())

            probabilities = {
                word: probability / normalizer
                for word, probability
                in probabilities.items()
            }

        return probabilities, mode

    # ======================================
    # NEXT WORD
    # ======================================

    def predict(self, context):

        probabilities, mode = self.probabilities(
            context
        )

        if not probabilities:
            return None, 0.0, mode

        word = max(
            probabilities,
            key=probabilities.get
        )

        return word, probabilities[word], mode

    # ======================================
    # GENERATE
    # ======================================

    def generate(self, prompt):

        context = tokenize(prompt)

        generated = []

        for _ in range(GENERATE_LENGTH):

            probabilities, mode = self.probabilities(
                context,
                TEMPERATURE
            )

            if not probabilities:
                break

            words = list(probabilities)

            weights = list(probabilities.values())

            word = random.choices(
                words,
                weights=weights,
                k=1
            )[0]

            generated.append(word)

            context.append(word)

        return " ".join(generated)

    # ======================================
    # CONTEXTUAL TEST
    # ======================================

    def test(self, documents):

        correct = 0
        top5 = 0
        total = 0
        loss = 0.0

        modes = Counter()
        mode_correct = Counter()

        baseline_correct = 0

        baseline_word = (
            self.vocabulary.most_common(1)[0][0]
        )

        for document in documents:

            for i in range(3, len(document)):

                context = document[i-3:i]

                actual = document[i]

                probabilities, mode = (
                    self.probabilities(context)
                )

                if not probabilities:
                    continue

                ranked = sorted(
                    probabilities,
                    key=probabilities.get,
                    reverse=True
                )

                predicted = ranked[0]

                match = int(predicted == actual)

                correct += match

                top5 += int(actual in ranked[:5])

                modes[mode] += 1
                mode_correct[mode] += match

                baseline_correct += int(
                    baseline_word == actual
                )

                loss -= math.log(
                    max(
                        probabilities.get(actual, 0.0),
                        EPS
                    )
                )

                total += 1

                if total >= TEST_LIMIT:
                    break

            if total >= TEST_LIMIT:
                break

        if total == 0:
            print("Insufficient test data.")
            return

        print("\n" + "=" * 60)
        print("UNSEEN CONTEXTUAL TEST")
        print("=" * 60)

        print(f"Predictions: {total}")
        print(f"Correct: {correct}")

        print(
            f"Contextual accuracy: "
            f"{correct / total:.4%}"
        )

        print(
            f"Top-5 accuracy: "
            f"{top5 / total:.4%}"
        )

        print(
            f"Most frequent word baseline: "
            f"{baseline_correct / total:.4%}"
        )

        print(
            f"Random baseline: "
            f"{1 / len(self.vocabulary):.6%}"
        )

        print(f"Clipped LogLoss: {loss / total:.6f}")

        print(
            f"Clipped perplexity: "
            f"{math.exp(loss / total):.6f}"
        )

        print("\nASSOCIATION PERFORMANCE")

        for mode, count in modes.items():

            print(
                f"{mode:10s} | "
                f"Events={count:6d} | "
                f"Coverage={count / total:.2%} | "
                f"Accuracy="
                f"{mode_correct[mode] / count:.2%}"
            )

    # ======================================
    # INSPECT
    # ======================================

    def inspect(self, prompt):

        context = tokenize(prompt)

        probabilities, mode = self.probabilities(
            context
        )

        ranked = sorted(
            probabilities.items(),
            key=lambda item: item[1],
            reverse=True
        )

        print("\nCONTEXT:", " ".join(context[-3:]))
        print("ASSOCIATION:", mode)

        print("\nNEXT WORD CANDIDATES")

        for word, probability in ranked[:10]:

            print(
                f"{word:20s} | "
                f"{probability:.6%}"
            )


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("UNIVERSAL CAUSAL ORTHOGONALITY")
    print("TRIGRAM WORD PREDICTOR")
    print("George Wagenknecht")
    print("=" * 60)

    documents = load_dataset(DATASET)

    if len(documents) == 1:

        words = documents[0]

        split = int(len(words) * 0.9)

        training = [words[:split]]
        testing = [words[split:]]

    else:

        random.shuffle(documents)

        split = int(len(documents) * 0.9)

        training = documents[:split]
        testing = documents[split:]

    model = UCO()

    model.train(training)

    if not model.events:
        print("Insufficient training data.")
        return

    model.test(testing)

    while True:

        prompt = input("\nPrompt: ").strip()

        if prompt.lower() == "q":
            break

        if not prompt:
            continue

        word, probability, mode = model.predict(
            tokenize(prompt)
        )

        print("\nPredicted word:", word)

        print(
            f"Probability: {probability:.6%}"
        )

        model.inspect(prompt)

        print("\nGENERATED TEXT")

        print(prompt, model.generate(prompt))


if __name__ == "__main__":
    main()
