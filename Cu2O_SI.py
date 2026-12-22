import serial
import numpy as np
import sqlite3
import re
import time
import math
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

# ==========================================
# FAST COPPER OXIDE PROMPT PROCESSOR
# George Wagenknecht
# ==========================================

PORT = "COM6"
BAUD = 115200

DATASET = "xaa"
CACHE = "copper_memory.db"
OUTPUT = "final_generation.txt"

DATASET_LIMIT = 0
GENERATE_LENGTH = 256

# Number of candidates physically examined
# for each contextual selection.

CANDIDATES = 3

# Physical routing operations per trigram.

FEEDBACK_STEPS = 1

# Maximum new hardware measurements
# allowed per prompt.

PHYSICAL_BUDGET = 1000

PROMPT_WEIGHT = 3.0
PHYSICAL_WEIGHT = 4.0
FREQUENCY_WEIGHT = 1.0

REPETITION_PENALTY = 2.0
MAX_REPETITIONS = 2

VREF = 5.0
ADC_LEVELS = 1024
R_PULLUP = 35000.0

TIMEOUT = 5.0
EPS = 1e-12

# ==========================================
# PHYSICAL ROUTING SPACE
# ==========================================

PATHS = [
    (a, b)
    for a in range(5)
    for b in range(5)
    if a != b
]

PATH_COUNT = len(PATHS)

route_visits = np.zeros(PATH_COUNT)
route_response = np.zeros(PATH_COUNT)

hardware_reads = 0
cache_hits = 0

ser = None

# ==========================================
# TOKENIZATION
# ==========================================

def tokenize(text):

    return text.casefold().split()
        
    


# ==========================================
# LOAD DATASET
# ==========================================

path = Path(DATASET)

if not path.is_file():

    path = Path(
        input("Dataset path: ").strip('" ')
    )

if not path.is_file():

    raise SystemExit("Dataset not found.")

words = tokenize(
    path.read_text(
        encoding="utf-8",
        errors="replace"
    )
)

if DATASET_LIMIT > 0:

    words = words[:DATASET_LIMIT]

if len(words) < 3:

    raise SystemExit("Dataset is too small.")

# ==========================================
# FAST TRIGRAM INDEX
# ==========================================

frequency = Counter(
    zip(
        words,
        words[1:],
        words[2:]
    )
)

context_index = defaultdict(list)
word_index = defaultdict(list)
word_frequency = Counter(words)

for trigram in frequency:

    context_index[trigram[:2]].append(
        trigram
    )

    for word in set(trigram):

        word_index[word].append(
            trigram
        )

max_frequency = max(frequency.values())

print("\n===== DATASET READY =====")

print(f"Words: {len(words):,}")
print(f"Trigrams: {len(frequency):,}")
print(f"Vocabulary: {len(word_index):,}")

# ==========================================
# PERSISTENT PHYSICAL MEMORY
# ==========================================

db = sqlite3.connect(CACHE)

db.execute("""
CREATE TABLE IF NOT EXISTS physical_memory (
    trigram TEXT PRIMARY KEY,
    activity REAL,
    redistribution REAL,
    resistance REAL,
    score REAL
)
""")

db.commit()

memory = {}

for row in db.execute("""
    SELECT trigram, activity,
           redistribution, resistance, score
    FROM physical_memory
"""):

    memory[tuple(row[0].split())] = {
        "activity": row[1],
        "redistribution": row[2],
        "resistance": row[3],
        "score": row[4]
    }

print(
    f"Cached physical associations: "
    f"{len(memory):,}"
)

# ==========================================
# LAZY HARDWARE CONNECTION
# ==========================================

def connect():

    global ser

    if ser is not None:
        return

    print("\nConnecting to", PORT)

    ser = serial.Serial(
        PORT,
        BAUD,
        timeout=0.1
    )

    time.sleep(2)

    ser.reset_input_buffer()


def send(command):

    connect()

    ser.write(
        (command + "\n").encode("ascii")
    )

    ser.flush()


# ==========================================
# FAST PHYSICAL ACQUISITION
# ==========================================

def acquire(route):

    global hardware_reads

    source, sink = PATHS[route]

    send(f"ROUTE,{source},{sink}")

    measurements = {}

    active_scan = None

    deadline = time.monotonic() + TIMEOUT

    while time.monotonic() < deadline:

        line = ser.readline().decode(
            "ascii",
            errors="ignore"
        ).strip()

        parts = line.split(",")

        if len(parts) != 12:
            continue

        if parts[0] != "ROUTE":
            continue

        try:

            scan = int(parts[1])

            src = int(parts[2])
            dst = int(parts[3])

            index = int(parts[4])

            elapsed = int(parts[5])

            adc = np.array(
                parts[6:12],
                dtype=float
            )

        except ValueError:

            continue

        if src != source or dst != sink:
            continue

        if not 0 <= index < 8:
            continue

        if elapsed < 0:
            continue

        if not np.all(np.isfinite(adc)):
            continue

        if np.any(adc < 0) or np.any(adc > 1023):
            continue

        if scan != active_scan:

            measurements.clear()

            active_scan = scan

        measurements[index] = (
            elapsed,
            adc
        )

        if len(measurements) == 8:

            times = np.array([
                measurements[i][0]
                for i in range(8)
            ]) / 1e6

            voltage = np.array([
                measurements[i][1]
                for i in range(8)
            ]) * VREF / ADC_LEVELS

            if np.any(np.diff(times) <= 0):

                raise ValueError(
                    "Invalid hardware timing."
                )

            hardware_reads += 1

            return times, voltage

    raise TimeoutError(
        "No complete Arduino response."
    )


# ==========================================
# WORD TO PHYSICAL ELECTRODE
# ==========================================

def encode_word(word):

    digest = hashlib.blake2s(
        word.encode("utf-8"),
        digest_size=4
    ).digest()

    return (
        int.from_bytes(digest, "little")
        % PATH_COUNT
    )


# ==========================================
# PHYSICAL OBSERVATION
# ==========================================

def observe(route):

    source, sink = PATHS[route]

    times, voltage = acquire(route)

    # Nine differential accumulation rates.

    waveforms = (
        voltage[:, :3, None]
        - voltage[:, None, 3:]
    )

    x = times - times.mean()

    y = waveforms - waveforms.mean(axis=0)

    rates = np.tensordot(
        x,
        y,
        axes=(0, 0)
    ) / max(x @ x, EPS)

    activity = float(
        np.sqrt(
            np.mean(rates ** 2)
        )
    )

    redistribution = float(
        np.linalg.norm(
            voltage[-1] - voltage[0]
        )
    )

    final = voltage[-2:].mean(axis=0)

    amps = max(
        (VREF - final[source]) / R_PULLUP,
        0.0
    )

    difference = max(
        final[source] - final[sink],
        0.0
    )

    resistance = (
        difference / amps
        if amps > EPS
        else float("inf")
    )

    route_visits[route] += 1

    route_response[route] += (
        redistribution
        - route_response[route]
    ) / route_visits[route]

    return {
        "activity": activity,
        "redistribution": redistribution,
        "resistance": resistance,
        "voltage": final,
        "rates": rates
    }


# ==========================================
# ADAPTIVE ENERGY REDIRECTION
# ==========================================

def redirect(route, response):

    source, sink = PATHS[route]

    voltage = response["voltage"]

    candidates = [
        i
        for i, (a, b) in enumerate(PATHS)
        if (a == source or b == sink)
        and i != route
    ]

    def score(index):

        a, b = PATHS[index]

        gradient = abs(
            voltage[a] - voltage[b]
        )

        exploration = (
            0.05
            / np.sqrt(route_visits[index] + 1)
        )

        return (
            gradient
            + route_response[index]
            + exploration
        )

    return max(
        candidates,
        key=score
    )


# ==========================================
# ON-DEMAND PHYSICAL ASSOCIATION
# ==========================================

def physical_measure(trigram):

    global cache_hits

    if trigram in memory:

        cache_hits += 1

        return memory[trigram]

    routes = [
        encode_word(word)
        for word in trigram
    ]

    responses = []

    for route in routes:

        responses.append(
            observe(route)
        )

    current_route = routes[-1]

    for _ in range(FEEDBACK_STEPS):

        current_route = redirect(
            current_route,
            responses[-1]
        )

        responses.append(
            observe(current_route)
        )

    activity = float(np.mean([
        r["activity"]
        for r in responses
    ]))

    redistribution = float(np.mean([
        r["redistribution"]
        for r in responses
    ]))

    resistances = [
        r["resistance"]
        for r in responses
        if np.isfinite(r["resistance"])
    ]

    resistance = (
        float(np.median(resistances))
        if resistances
        else float("inf")
    )

    # Bounded physical response score.
    # No invented measurements.

    score = (
        0.5 * activity / (1.0 + activity)

        + 0.5 * redistribution
        / (1.0 + redistribution)
    )

    result = {
        "activity": activity,
        "redistribution": redistribution,
        "resistance": resistance,
        "score": score
    }

    memory[trigram] = result

    db.execute("""
        INSERT OR REPLACE INTO physical_memory
        VALUES (?, ?, ?, ?, ?)
    """, (
        " ".join(trigram),
        activity,
        redistribution,
        resistance,
        score
    ))

    db.commit()

    return result


# ==========================================
# PROMPT RELEVANCE
# ==========================================

def relevance(trigram, prompt_set):

    total = 0.0

    for word in trigram:

        if word in prompt_set:

            # Rare words carry more
            # contextual information.

            total += math.log1p(
                len(words)
                / word_frequency[word]
            )

    return total / 3.0


# ==========================================
# FAST DIGITAL CANDIDATE FILTER
# ==========================================

def preliminary_score(
    trigram,
    prompt_set,
    used
):

    frequency_score = (
        math.log1p(frequency[trigram])
        / math.log1p(max_frequency)
    )

    score = (

        PROMPT_WEIGHT
        * relevance(trigram, prompt_set)

        + FREQUENCY_WEIGHT
        * frequency_score
    )

    return score / (
        1.0
        + REPETITION_PENALTY
        * used[trigram]
    )


# ==========================================
# PHYSICAL CANDIDATE SELECTION
# ==========================================

def select(
    candidates,
    prompt_set,
    used,
    budget_start
):

    candidates = [
        t for t in candidates
        if used[t] < MAX_REPETITIONS
    ]

    if not candidates:

        return None

    # Examine only the strongest
    # contextual candidates.

    shortlist = sorted(
        candidates,
        key=lambda t: preliminary_score(
            t,
            prompt_set,
            used
        ),
        reverse=True
    )[:CANDIDATES]

    scored = []

    for trigram in shortlist:

        needed = 3 + FEEDBACK_STEPS

        remaining = (
            PHYSICAL_BUDGET
            - (hardware_reads - budget_start)
        )

        if trigram in memory:

            physical = physical_measure(
                trigram
            )

        elif remaining >= needed:

            physical = physical_measure(
                trigram
            )

        else:

            # Do not invent physical scores
            # when the hardware budget ends.

            continue

        score = (

            preliminary_score(
                trigram,
                prompt_set,
                used
            )

            + PHYSICAL_WEIGHT
            * physical["score"]
            / (
                1.0
                + REPETITION_PENALTY
                * used[trigram]
            )
        )

        scored.append(
            (score, trigram)
        )

    if not scored:

        return None

    return max(
        scored,
        key=lambda item: item[0]
    )[1]


# ==========================================
# PROMPT STARTING CONTEXT
# ==========================================

def starting_candidates(prompt):

    # Prefer exact prompt-ending context.

    if len(prompt) >= 2:

        context = tuple(prompt[-2:])

        exact = context_index.get(
            context, []
        )

        if exact:

            return exact

    candidates = set()

    # Search rare prompt words first.

    ordered = sorted(
        set(prompt),
        key=lambda word:
            word_frequency.get(word, 0)
    )

    for word in ordered:

        candidates.update(
            word_index.get(word, [])
        )

    return list(candidates)


# ==========================================
# LIVE PROMPT GENERATION
# ==========================================

def generate(prompt_text):

    started = time.perf_counter()

    budget_start = hardware_reads
    cache_start = cache_hits

    prompt = tokenize(prompt_text)

    if not prompt:

        return

    prompt_set = set(prompt)

    used = Counter()

    candidates = starting_candidates(
        prompt
    )

    if not candidates:

        print(
            "No matching dataset associations."
        )

        return

    start = select(
        candidates,
        prompt_set,
        used,
        budget_start
    )

    if start is None:

        print("No measured starting state.")

        return

    output = list(start)

    used[start] += 1

    exact_matches = 0
    stop_reason = "Length reached"

    print("\nResponse:\n")

    print(output)


    # ======================================
    # CONTEXTUAL PHYSICAL GENERATION
    # ======================================

    while len(output) < GENERATE_LENGTH:

        context = tuple(output[-2:])

        candidates = context_index.get(
            context,
            []
        )

        if not candidates:

            stop_reason = "Context exhausted"

            break

        selected = select(
            candidates,
            prompt_set,
            used,
            budget_start
        )

        if selected is None:

            stop_reason = (
                "Physical budget or "
                "associations exhausted"
            )

            break

        word = selected[2]

        output.append(word)

        used[selected] += 1

        exact_matches += 1

        print(
            word,
            end=" ",
            flush=True
        )

    # ======================================
    # FINALISE GENERATION
    # ======================================

    final = " ".join(output)

    final = (
        final[0].upper()
        + final[1:]
        + "."
    )

    Path(OUTPUT).write_text(
        final,
        encoding="utf-8"
    )

    elapsed = time.perf_counter() - started

    reads = hardware_reads - budget_start

    hits = cache_hits - cache_start

    print("\n\n===== FINAL GENERATION =====\n")

    print(final)

    print("\n===== PERFORMANCE =====")

    print(f"Words: {len(output)}")

    print(f"Hardware observations: {reads}")

    print(f"Physical cache hits: {hits}")

    print(f"Cached trigrams: {len(memory)}")

    print(f"Exact associations: {exact_matches}")

    print(f"Elapsed: {elapsed:.3f}s")

    print(
        f"Words/sec: "
        f"{len(output)/max(elapsed, EPS):.3f}"
    )

    print(f"Stop: {stop_reason}")

    print(f"Saved: {OUTPUT}")

    return final


# ==========================================
# INTERACTIVE PROMPT PROCESSOR
# ==========================================

print("\n===================================")
print(" FAST COPPER OXIDE PROMPT PROCESSOR")
print("===================================")

print("Ready for prompts.")
print("/exit  - Exit")
print("/stats - Physical memory statistics")
print("/clear - Clear physical memory")

try:

    while True:
        memory.clear()

        prompt = input("\nInput: ").strip()
	
        if not prompt:

            continue

        if prompt.lower() in (
            "/exit",
            "/quit"
        ):

            break

        if prompt.lower() == "/stats":

            print(
                "Physical memory:",
                len(memory)
            )

            print(
                "Hardware observations:",
                hardware_reads
            )

            print(
                "Cache hits:",
                cache_hits
            )

            continue

        if prompt.lower() == "/clear":

            memory.clear()

            db.execute(
                "DELETE FROM physical_memory"
            )

            db.commit()

            print("Physical memory cleared.")

            continue

        try:

            generate(prompt)
        except (
            serial.SerialException,
            TimeoutError,
            ValueError
        ) as exc:

            print("\nHardware error:", exc)

        finally:

            if ser is not None:

                try:

                    send("OFF")

                except serial.SerialException:

                    pass

except (
    KeyboardInterrupt,
    EOFError
):

    print("\nExiting.")

finally:

    if ser is not None:

        try:

            send("OFF")

        except serial.SerialException:

            pass

        ser.close()

    db.close()