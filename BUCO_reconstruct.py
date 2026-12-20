
import torch
import numpy as np
from collections import Counter, defaultdict

# ==========================================
# BOUNDED UNIVERSAL CAUSAL ORTHOGONALITY
# CHARACTER SENTENCE RECONSTRUCTION
# George Wagenknecht
# ==========================================

DATASET = "dataset.txt"

P = 0.5
LIMIT = 100
CONTEXT = 8

BEAM_WIDTH = 64
CANDIDATES = 16
PASSES = 5

EPS = 1e-8

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", DEVICE)


# ==========================================
# CHARACTER RECONSTRUCTION MODEL
# ==========================================

class BUCOText:

    def __init__(self):

        self.forward = defaultdict(Counter)
        self.backward = defaultdict(Counter)

        self.frequency = Counter()

        self.characters = []
        self.ids = {}

        self.cache = {}

    # ======================================
    # TRAIN CONTEXTUAL ASSOCIATIONS
    # ======================================

    def train(self, text):

        self.forward.clear()
        self.backward.clear()
        self.frequency.clear()
        self.cache.clear()

        self.frequency.update(text)

        if len(self.frequency) > LIMIT:

            raise ValueError(
                "Dataset contains more than "
                "100 distinct characters."
            )

        self.characters = sorted(
            self.frequency
        )

        self.ids = {
            char: i
            for i, char in enumerate(
                self.characters
            )
        }

        self.vocab = len(self.characters)

        if not self.vocab:
            raise ValueError("Empty dataset.")

        for i, char in enumerate(text):

            for length in range(
                1, CONTEXT + 1
            ):

                if i >= length:

                    left = text[
                        i-length:i
                    ]

                    self.forward[left][char] += 1

                if i + length < len(text):

                    right = text[
                        i+1:i+length+1
                    ]

                    self.backward[right][char] += 1

            if i % 100000 == 0:

                print(
                    f"Training {i:,}/{len(text):,}"
                )

        self.prior = self.vector(
            self.frequency
        )

        print("\nTraining complete")
        print("Characters:", self.vocab)
        print("Forward contexts:", len(self.forward))
        print("Backward contexts:", len(self.backward))

    # ======================================
    # BOUNDED CHARACTER DISTRIBUTION
    # ======================================

    def vector(self, counts):

        values = torch.tensor(
            [
                counts.get(char, 0) + 0.01
                for char in self.characters
            ],
            dtype=torch.float32,
            device=DEVICE
        )

        return values / values.sum()

    # ======================================
    # CONTEXT ASSOCIATION
    # ======================================

    def association(self, context, reverse=False):

        key = (context, reverse)

        if key in self.cache:

            return self.cache[key]

        table = (
            self.backward
            if reverse
            else self.forward
        )

        result = self.prior.clone()

        for length in range(
            1,
            min(CONTEXT, len(context)) + 1
        ):

            part = (
                context[:length]
                if reverse
                else context[-length:]
            )

            if "?" in part:
                continue

            counts = table.get(part)

            if not counts:
                continue

            support = sum(counts.values())

            weight = support / (support + 5.0)

            result = (
                (1.0 - weight) * result
                + weight * self.vector(counts)
            )

        if len(self.cache) >= 10000:
            self.cache.clear()

        self.cache[key] = result

        return result

    # ======================================
    # BIDIRECTIONAL CHARACTER EVIDENCE
    # ======================================

    def evidence(self, sentence, index):

        left = sentence[
            max(0, index-CONTEXT):index
        ]

        right = sentence[
            index+1:index+1+CONTEXT
        ]

        # Do not cross unknown characters.

        left = left.split("?")[-1]
        right = right.split("?")[0]

        forward = self.association(left)

        backward = self.association(
            right,
            reverse=True
        )

        # Fixed P = 0.5.
        # Combine evidence in log space.

        logits = (
            P * torch.log(forward + EPS)
            + (1.0 - P)
            * torch.log(backward + EPS)
        )

        return logits

    # ======================================
    # DISCRETE CHARACTER SELECTION
    # ======================================

    def candidates(self, sentence, index):

        logits = self.evidence(
            sentence,
            index
        )

        values, indices = torch.topk(
            logits,
            min(CANDIDATES, self.vocab)
        )

        return [
            (
                self.characters[i],
                float(score)
            )
            for i, score in zip(
                indices.cpu().tolist(),
                values.cpu().tolist()
            )
        ]

    # ======================================
    # COMPLETE SENTENCE SCORE
    # ======================================

    def score(self, sentence):

        total = 0.0

        for i, char in enumerate(sentence):

            if char not in self.ids:
                continue

            evidence = self.evidence(
                sentence, i
            )

            total += float(
                evidence[self.ids[char]]
            )

        return total / max(
            1, len(sentence)
        )

    # ======================================
    # ORTHOGONAL EVIDENCE DIAGNOSTICS
    # ======================================

    def orthogonality(self, sentence, index):

        left = sentence[
            max(0, index-CONTEXT):index
        ]

        right = sentence[
            index+1:index+1+CONTEXT
        ]

        forward = self.association(left)

        backward = self.association(
            right, reverse=True
        )

        A = torch.stack(
            [forward, backward],
            dim=1
        )

        y = torch.zeros(
            self.vocab,
            device=DEVICE
        )

        char = sentence[index]

        if char not in self.ids:
            return 0.0, 0.0

        y[self.ids[char]] = 1.0

        supported = (
            A @ torch.linalg.pinv(A) @ y
        )

        residual = y - supported

        eta = float(
            supported.square().sum()
        )

        orth = float(
            torch.dot(supported, residual)
        )

        return eta, orth

    # ======================================
    # BEAM RECONSTRUCTION
    # ======================================

    @torch.inference_mode()
    def reconstruct(self, sentence):

        missing = [
            i for i, char in enumerate(sentence)
            if char == "?"
        ]

        if not missing:
            return sentence

        beam = [(sentence, 0.0)]

        for step, index in enumerate(missing):

            expanded = []

            for current, score in beam:

                for char, value in self.candidates(
                    current, index
                ):

                    candidate = (
                        current[:index]
                        + char
                        + current[index+1:]
                    )

                    expanded.append(
                        (candidate, score + value)
                    )

            expanded.sort(
                key=lambda item: item[1],
                reverse=True
            )

            beam = expanded[:BEAM_WIDTH]

            print(
                f"Character={step+1:03d}/"
                f"{len(missing):03d} | "
                f"Candidate={beam[0][0]}"
            )

        # Rescore completed sentences.

        ranked = sorted(
            [
                (text, self.score(text))
                for text, _ in beam
            ],
            key=lambda item: item[1],
            reverse=True
        )

        result = ranked[0][0]

        # ==================================
        # BIDIRECTIONAL REFINEMENT
        # ==================================

        for iteration in range(PASSES):

            previous = result

            for index in missing:

                alternatives = []

                for char, _ in self.candidates(
                    result, index
                ):

                    candidate = (
                        result[:index]
                        + char
                        + result[index+1:]
                    )

                    alternatives.append(
                        (
                            candidate,
                            self.score(candidate)
                        )
                    )

                alternatives.append(
                    (result, self.score(result))
                )

                result = max(
                    alternatives,
                    key=lambda item: item[1]
                )[0]

            print(
                f"Refinement={iteration+1} | "
                f"{result}"
            )

            if result == previous:
                break

        print("\nORTHOGONAL EVIDENCE")

        for index in missing:

            eta, orth = self.orthogonality(
                result, index
            )

            print(
                f"Position={index:03d} | "
                f"Character={result[index]!r} | "
                f"Eta={eta:.6f} | "
                f"Orth={orth:.3e}"
            )

        return result


# ==========================================
# EXACT CHARACTER ACCURACY TEST
# ==========================================

def test(model, sentence, probability=0.30):

    rng = np.random.default_rng()

    damaged = "".join(
        "?"
        if char != " "
        and rng.random() < probability
        else char
        for char in sentence
    )

    reconstructed = model.reconstruct(
        damaged
    )

    missing = [
        i for i, char in enumerate(damaged)
        if char == "?"
    ]

    correct = sum(
        reconstructed[i] == sentence[i]
        for i in missing
    )

    accuracy = (
        100.0 * correct / len(missing)
        if missing
        else float("nan")
    )

    print("\nOriginal:     ", sentence)
    print("Damaged:      ", damaged)
    print("Reconstructed:", reconstructed)

    print(
        f"Exact character accuracy: "
        f"{accuracy:.2f}%"
    )


# ==========================================
# MAIN
# ==========================================

def main():

    with open(
        DATASET,
        "r",
        encoding="utf-8"
    ) as file:

        text = file.read()

    model = BUCOText()

    model.train(text)

    print("\nBUCO SENTENCE RECONSTRUCTION")
    print("George Wagenknecht")
    print("Use ? for missing characters.")
    print("Use /test followed by a sentence.")
    print("Use /quit to exit.")

    while True:

        sentence = input("\nInput: ")

        if sentence == "/quit":
            break

        if sentence.startswith("/test "):

            test(
                model,
                sentence[6:]
            )

            continue

        result = model.reconstruct(
            sentence
        )

        print("\nReconstructed:", result)


if __name__ == "__main__":
    main()
