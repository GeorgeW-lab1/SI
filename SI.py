import argparse
import math
import heapq
import json

from pathlib import Path
from itertools import count
from functools import lru_cache
from dataclasses import dataclass

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm


# ============================================================
# NEUROSCIENCE PARAMETERS
# ============================================================

@dataclass
class Neuroscience:

    resting_mv: float = -70.0
    threshold_mv: float = -52.0
    reset_mv: float = -59.0

    capacitance_pf: float = 500.0
    leak_ns: float = 25.0

    refractory_ms: float = 2.0

    ampa_ms: float = 2.0
    nmda_ms: float = 100.0
    gaba_ms: float = 10.0

    excitatory_mv: float = 0.0
    inhibitory_mv: float = -70.0

    ampa_ns: float = 0.104
    nmda_ns: float = 0.327
    gaba_ns: float = 1.25

    velocity: float = 1.0
    synaptic_delay_ms: float = 0.5

    population_gain: float = 100.0

    resistance_scale: float = 30.0
    latency_scale: float = 10.0

    @property
    def membrane_ms(self):

        return self.capacitance_pf / self.leak_ns


# ============================================================
# UNSTRUCTURED DATASET
# ============================================================

def words(text):

    return str(text).lower().split()


def flatten(value):

    if isinstance(value, str):
        yield value

    elif isinstance(value, dict):

        for item in value.values():
            yield from flatten(item)

    elif isinstance(value, list):

        for item in value:
            yield from flatten(item)


def load_dataset(path):

    path = Path(path)

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    if path.suffix.lower() == ".json":

        data = json.loads(text)

        return "\n".join(flatten(data))

    if path.suffix.lower() == ".jsonl":

        output = []

        for line in text.splitlines():

            if line.strip():

                output.extend(
                    flatten(json.loads(line))
                )

        return "\n".join(output)

    return text


# ============================================================
# INDIVIDUAL WORD SET GENERATOR
# ============================================================

def generate_word_sets(
    text,
    width=16,
    stride=8,
    limit=20000
):

    tokens = words(text)

    sets = []
    positions = []

    for i in range(0, len(tokens), stride):

        window = tokens[i:i + width]

        if len(window) < min(3, width):
            break

        sets.append(" ".join(window))
        positions.append(i)

        if len(sets) >= limit:
            break

    return sets, positions


# ============================================================
# NEURAL ASSOCIATION MODEL
# ============================================================

class NeuralAssociationAStar:

    def __init__(self):

        self.bio = Neuroscience()

        self.word_sets = []
        self.positions = []

        self.features = None
        self.graph = {}

        self.vectorizer = TfidfVectorizer(
            tokenizer=words,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 3),
            max_features=32768,
            norm="l2",
            dtype=np.float32
        )

    # ========================================================
    # DATASET FEATURE GENERATION
    # ========================================================

    def train(
        self,
        text,
        width=16,
        stride=8,
        limit=20000,
        neighbours=8,
        threshold=85.0
    ):

        self.word_sets, self.positions = (
            generate_word_sets(
                text,
                width,
                stride,
                limit
            )
        )

        if not self.word_sets:

            raise ValueError(
                "Dataset contains insufficient text"
            )

        print(
            f"Word sets: {len(self.word_sets):,}"
        )

        print("Generating contextual features...")

        self.features = (
            self.vectorizer.fit_transform(
                self.word_sets
            ).tocsr()
        )

        print(
            f"Feature matrix: {self.features.shape}"
        )

        self.graph = {
            i: {}
            for i in range(len(self.word_sets))
        }

        self.simulate.cache_clear()

        self.build_graph(
            neighbours,
            threshold
        )

    # ========================================================
    # DEGREE OF ASSOCIATION
    # ========================================================

    @staticmethod
    def angular(cosine):

        cosine = float(
            np.clip(cosine, -1.0, 1.0)
        )

        return math.degrees(
            math.acos(cosine)
        )

    def association(self, a, b):

        if a == b:
            return 0.0

        cosine = float(
            self.features[a]
            .multiply(self.features[b])
            .sum()
        )

        return self.angular(cosine)

    # ========================================================
    # CONDUCTANCE-BASED ACTIVATION
    # ========================================================

    @lru_cache(maxsize=4096)
    def simulate(self, similarity):

        p = self.bio

        voltage = p.resting_mv
        peak = voltage

        spikes = 0
        refractory = 0.0

        dt = 0.1
        duration = 100.0

        ampa = (
            p.ampa_ns
            * similarity
            * p.population_gain
        )

        nmda = (
            p.nmda_ns
            * similarity
            * p.population_gain
        )

        gaba = (
            p.gaba_ns
            * (1.0 - similarity)
            * p.population_gain
        )

        decay_a = math.exp(-dt / p.ampa_ms)
        decay_n = math.exp(-dt / p.nmda_ms)
        decay_g = math.exp(-dt / p.gaba_ms)

        for _ in range(int(duration / dt)):

            if refractory > 0:

                refractory -= dt
                voltage = p.reset_mv

            else:

                block = 1.0 / (
                    1.0
                    + math.exp(-0.062 * voltage)
                    / 3.57
                )

                leak_current = p.leak_ns * (
                    p.resting_mv - voltage
                )

                ampa_current = ampa * (
                    p.excitatory_mv - voltage
                )

                nmda_current = nmda * block * (
                    p.excitatory_mv - voltage
                )

                gaba_current = gaba * (
                    p.inhibitory_mv - voltage
                )

                current = (
                    leak_current
                    + ampa_current
                    + nmda_current
                    + gaba_current
                )

                voltage += (
                    current
                    / p.capacitance_pf
                    * dt
                )

                peak = max(peak, voltage)

                if voltage >= p.threshold_mv:

                    spikes += 1
                    voltage = p.reset_mv

                    refractory = p.refractory_ms

            ampa *= decay_a
            nmda *= decay_n
            gaba *= decay_g

        activation = (
            peak - p.resting_mv
        ) / (
            p.threshold_mv - p.resting_mv
        )

        activation = max(
            0.0, min(1.0, activation)
        )

        return (
            activation,
            peak,
            spikes * 1000.0 / duration
        )

    # ========================================================
    # NEUROSCIENCE WEIGHTED ASSOCIATION
    # ========================================================

    def neural_weight(self, a, b, angle):

        p = self.bio

        similarity = max(
            0.0, 1.0 - angle / 180.0
        )

        # Synthetic spatial separation.
        # Dataset distance is not anatomical distance.

        separation = abs(
            self.positions[a]
            - self.positions[b]
        )

        distance_mm = min(
            10.0,
            0.1 * math.log1p(separation)
        )

        delay = (
            distance_mm / p.velocity
            + p.synaptic_delay_ms
        )

        activation, voltage, firing = (
            self.simulate(
                round(similarity, 3)
            )
        )

        membrane = math.exp(
            -delay / p.membrane_ms
        )

        ampa = math.exp(-delay / p.ampa_ms)
        nmda = math.exp(-delay / p.nmda_ms)
        gaba = math.exp(-delay / p.gaba_ms)

        excitation = (
            p.ampa_ns * ampa
            + p.nmda_ns * nmda
        ) / (
            p.ampa_ns + p.nmda_ns
        )

        inhibition = (
            (1.0 - similarity) * gaba
        )

        efficacy = (
            similarity
            * activation
            * membrane
            * excitation
            / (1.0 + inhibition)
        )

        efficacy = max(
            1e-12, min(1.0, efficacy)
        )

        resistance = (
            -p.resistance_scale
            * math.log(efficacy)
        )

        latency = (
            p.latency_scale
            * delay / p.membrane_ms
        )

        cost = (
            angle
            + resistance
            + latency
        )

        return {
            "angle": angle,
            "similarity": similarity,
            "activation": activation,
            "voltage": voltage,
            "firing_hz": firing,
            "ampa": ampa,
            "nmda": nmda,
            "gaba": gaba,
            "delay": delay,
            "efficacy": efficacy,
            "cost": cost
        }

    # ========================================================
    # SPARSE ASSOCIATIVE CROSSLINKS
    # ========================================================

    def connect(self, a, b, threshold):

        if a == b:
            return

        if b in self.graph[a]:
            return

        angle = self.association(a, b)

        if angle > threshold:
            return

        edge = self.neural_weight(
            a, b, angle
        )

        self.graph[a][b] = edge
        self.graph[b][a] = edge

    def build_graph(
        self,
        neighbours,
        threshold
    ):

        size = len(self.word_sets)

        k = min(
            size,
            neighbours + 1
        )

        index = NearestNeighbors(
            n_neighbors=k,
            metric="cosine",
            algorithm="brute",
            n_jobs=-1
        )

        index.fit(self.features)

        batch = 256

        for start in tqdm(
            range(0, size, batch),
            desc="Neural crosslinks"
        ):

            end = min(start + batch, size)

            indices = index.kneighbors(
                self.features[start:end],
                return_distance=False
            )

            for offset, row in enumerate(indices):

                a = start + offset

                for b in row:

                    self.connect(
                        a,
                        int(b),
                        threshold
                    )

        # Preserve contextual adjacency.

        for a in range(size - 1):

            self.connect(
                a,
                a + 1,
                threshold
            )

        edges = sum(
            len(row)
            for row in self.graph.values()
        ) // 2

        print(f"Associative crosslinks: {edges:,}")

    # ========================================================
    # PROMPT TO WORD SET
    # ========================================================

    def identify(self, prompt):

        vector = self.vectorizer.transform(
            [prompt]
        )

        if vector.nnz == 0:

            raise ValueError(
                "Prompt contains no known features"
            )

        scores = (
            self.features @ vector.T
        ).toarray().ravel()

        index = int(np.argmax(scores))

        return index, float(scores[index])

    # ========================================================
    # A* HEURISTIC
    # ========================================================

    def heuristic(self, node, target):

        return self.association(
            node, target
        )

    # ========================================================
    # A* ASSOCIATIVE TRAVERSAL
    # ========================================================

    def search(self, start, target):

        serial = count()

        scores = {start: 0.0}
        parents = {}

        expanded = 0

        queue = [
            (
                self.heuristic(start, target),
                next(serial),
                0.0,
                start
            )
        ]

        heuristic_cache = {}

        while queue:

            f, _, g, current = (
                heapq.heappop(queue)
            )

            if g > scores.get(
                current, math.inf
            ):
                continue

            expanded += 1

            if current == target:

                path = [current]

                while current in parents:

                    current = parents[current]
                    path.append(current)

                return path[::-1], g, expanded

            for neighbour, edge in (
                self.graph[current].items()
            ):

                tentative = g + edge["cost"]

                if tentative >= scores.get(
                    neighbour, math.inf
                ):
                    continue

                scores[neighbour] = tentative
                parents[neighbour] = current

                if neighbour not in heuristic_cache:

                    heuristic_cache[neighbour] = (
                        self.heuristic(
                            neighbour,
                            target
                        )
                    )

                h = heuristic_cache[neighbour]

                heapq.heappush(
                    queue,
                    (
                        tentative + h,
                        next(serial),
                        tentative,
                        neighbour
                    )
                )

        return [], math.inf, expanded

    # ========================================================
    # CONTEXTUAL PROBABILITY ACTIVATION
    # ========================================================

    def probabilities(
        self,
        node,
        temperature=20.0
    ):

        if temperature <= 0:

            raise ValueError(
                "Temperature must be positive"
            )

        edges = self.graph[node]

        if not edges:
            return []

        ids = list(edges)

        logits = np.array([
            -edges[i]["cost"] / temperature
            for i in ids
        ])

        logits -= logits.max()

        probs = np.exp(logits)
        probs /= probs.sum()

        return sorted(
            zip(ids, probs),
            key=lambda x: x[1],
            reverse=True
        )

    # ========================================================
    # CONTEXTUAL PATH RECONSTRUCTION
    # ========================================================

    def reconstruct(self, path):

        output = []

        for node in path:

            tokens = words(
                self.word_sets[node]
            )

            overlap = 0

            for k in range(
                min(len(output), len(tokens)),
                0,
                -1
            ):

                if output[-k:] == tokens[:k]:

                    overlap = k
                    break

            output.extend(tokens[overlap:])

        return " ".join(output)

    # ========================================================
    # REPORT
    # ========================================================

    def report(self, prompt, destination):

        start, start_score = self.identify(
            prompt
        )

        target, target_score = self.identify(
            destination
        )

        print("\nSTART WORD SET")
        print(self.word_sets[start])
        print(f"Similarity: {start_score:.6f}")

        print("\nTARGET WORD SET")
        print(self.word_sets[target])
        print(f"Similarity: {target_score:.6f}")

        path, cost, expanded = self.search(
            start, target
        )

        if not path:

            print("\nNo associative path found.")
            return

        total_angle = 0.0
        total_delay = 0.0
        log_efficacy = 0.0

        print("\nNEURAL ASSOCIATIVE PATH")

        for step, node in enumerate(path):

            print(
                f"\n[{step:03d}] "
                f"{self.word_sets[node]}"
            )

            if step == 0:
                continue

            previous = path[step - 1]

            edge = self.graph[previous][node]

            total_angle += edge["angle"]
            total_delay += edge["delay"]

            log_efficacy += math.log(
                edge["efficacy"]
            )

            print(
                f"  Association : "
                f"{edge['angle']:.4f} degrees"
            )

            print(
                f"  Activation  : "
                f"{edge['activation']:.6f}"
            )

            print(
                f"  Voltage     : "
                f"{edge['voltage']:.4f} mV"
            )

            print(
                f"  Firing rate : "
                f"{edge['firing_hz']:.2f} Hz"
            )

            print(
                f"  NMDA        : "
                f"{edge['nmda']:.6f}"
            )

            print(
                f"  AMPA        : "
                f"{edge['ampa']:.6f}"
            )

            print(
                f"  Efficacy    : "
                f"{edge['efficacy']:.8f}"
            )

            print(
                f"  Neural cost : "
                f"{edge['cost']:.4f}"
            )

        print("\nRECONSTRUCTED CONTEXT")
        print(self.reconstruct(path))

        print("\nSUMMARY")

        print(
            f"Direct angle : "
            f"{self.association(start, target):.4f}"
        )

        print(
            f"Total angle  : {total_angle:.4f}"
        )

        print(
            f"Neural cost  : {cost:.4f}"
        )

        print(
            f"Delay        : {total_delay:.4f} ms"
        )

        print(
            f"Path efficacy: "
            f"{math.exp(log_efficacy):.8e}"
        )

        print(
            f"Expanded     : {expanded}"
        )

        print(
            f"Transitions  : {len(path) - 1}"
        )

        print("\nNEXT ASSOCIATIVE PROBABILITIES")

        for node, probability in (
            self.probabilities(target)[:5]
        ):

            print(
                f"{probability:.6f} | "
                f"{self.word_sets[node]}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset", default="alpaca_gpt4_data.json"
    )

    parser.add_argument(
        "--width",
        type=int,
        default=16
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=8
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20000
    )

    parser.add_argument(
        "--neighbours",
        type=int,
        default=8
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=85.0
    )

    parser.add_argument("--prompt")
    parser.add_argument("--target")

    args = parser.parse_args()

    if min(
        args.width,
        args.stride,
        args.limit,
        args.neighbours
    ) <= 0:

        parser.error(
            "Window and graph sizes must be positive"
        )

    text = load_dataset(args.dataset)

    model = NeuralAssociationAStar()

    model.train(
        text,
        width=args.width,
        stride=args.stride,
        limit=args.limit,
        neighbours=args.neighbours,
        threshold=args.threshold
    )

    if args.prompt and args.target:

        model.report(
            args.prompt,
            args.target
        )

        return

    print("\nNEURAL DEGREE ASSOCIATION A*")

    while True:

        try:

            prompt = input(
                "\nInput association: "
            ).strip()

            if prompt.lower() in (
                "exit", "quit"
            ):
                break

            target = input(
                "Target association: "
            ).strip()

            model.report(prompt, target)

        except ValueError as error:

            print(error)

        except (KeyboardInterrupt, EOFError):

            break


if __name__ == "__main__":
    main()
