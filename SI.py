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
    threshold_mv: float = -50.0
    reset_mv: float = -65.0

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
        self._bio_signature = None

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
            0.0, math.cos(math.radians(angle))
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
        self._bio_signature = tuple(vars(self.bio).items())

    # ========================================================
    # PROMPT TO WORD SET
    # ========================================================

    def refresh_neuroscience(self):
        signature = tuple(vars(self.bio).items())
        if signature == self._bio_signature:
            return
        self.simulate.cache_clear()
        for a, row in self.graph.items():
            for b in row:
                if a < b:
                    edge = self.neural_weight(a, b, row[b]["angle"])
                    self.graph[a][b] = self.graph[b][a] = edge
        self._bio_signature = signature

    def generate(self, prompt, length=128, temperature=20.0,
                 target=None, seed=None):
        if temperature <= 0 or length <= 0:
            raise ValueError("Temperature and length must be positive")
        self.refresh_neuroscience()
        current, _ = self.identify(prompt)
        rng = np.random.default_rng(seed)
        path = [current]
        visited = {current}
        self.last_trace = []
        goal = self.identify(target)[0] if target else None
        while len(words(self.reconstruct(path))) < length:
            if current == goal:
                break
            candidates = []
            for node, edge in self.graph[current].items():
                if node in visited:
                    continue
                remaining = 0.0
                if goal is not None:
                    # A* cost-to-go on the same neural graph.
                    _, remaining, _ = self.search(node, goal, blocked=visited)
                    if not math.isfinite(remaining):
                        continue
                candidates.append((node, edge, remaining))
            if not candidates:
                break
            logits = np.array([-(edge["cost"] + remaining) / temperature
                               for _, edge, remaining in candidates])
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            i = int(rng.choice(len(candidates), p=probs))
            node, edge, remaining = candidates[i]
            self.last_trace.append(dict(edge, source=current, target=node,
                                        probability=float(probs[i]),
                                        remaining_cost=remaining))
            current = node
            visited.add(node)
            path.append(node)
        return " ".join(words(self.reconstruct(path))[:length])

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

    def search(self, start, target, blocked=None):

        self.refresh_neuroscience()
        blocked = blocked or set()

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

                if neighbour in blocked:
                    continue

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

        self.refresh_neuroscience()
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

        path, cost, expanded = self.search(
            start, target
        )

        if not path:

            print("\nNo associative path found.")
            return

        total_angle = 0.0
        total_delay = 0.0
        log_efficacy = 0.0


        print("\nCONTEXT")
        print(self.reconstruct(path))



# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True
    )

    parser.add_argument(
        "--width",
        type=int,
        default=32
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=16
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20000
    )

    parser.add_argument(
        "--neighbours",
        type=int,
        default=16
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=95.0
    )

    parser.add_argument("--prompt")
    parser.add_argument("--target")
    parser.add_argument("--temperature", type=float, default=20.0)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--trace", action="store_true")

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

    def respond(prompt):
        print(model.generate(prompt, length=args.length,
                             temperature=args.temperature,
                             target=args.target, seed=args.seed))
        if args.trace:
            for edge in model.last_trace:
                print(edge)

    if args.prompt:
        respond(args.prompt)
        return

    print("\nNEURAL DEGREE ASSOCIATION A*")

    while True:

        try:

            prompt = input(
                "\nPrompt: "
            ).strip()

            if prompt.lower() in (
                "exit", "quit"
            ):
                break


            respond(prompt)

        except ValueError as error:

            print(error)

        except (KeyboardInterrupt, EOFError):

            break


if __name__ == "__main__":
    main()
