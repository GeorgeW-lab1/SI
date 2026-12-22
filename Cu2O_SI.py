try:
    import serial
except ImportError:
    serial = None
import numpy as np
import sqlite3
import re
import time
import math
import hashlib
import json
import argparse

from pathlib import Path
from collections import Counter, defaultdict

# ==========================================
# FAST COPPER OXIDE PROMPT PROCESSOR
# George Wagenknecht
# ==========================================

PORT = "COM6"
BAUD = 115200

DATASET = "alpaca_gpt4_data.json"
CACHE = "copper_instruct_memory.db"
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

PHYSICAL_BUDGET = 40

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

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default=DATASET)
parser.add_argument("--prompt")
parser.add_argument("--text-only", action="store_true")
parser.add_argument("--length", type=int, default=GENERATE_LENGTH)
parser.add_argument("--budget", type=int, default=PHYSICAL_BUDGET)
args = parser.parse_args()
if args.length < 3 or args.budget < 0: parser.error("Invalid length or budget")
if serial is None and not args.text_only: parser.error("Install pyserial or use --text-only")
PHYSICAL_BUDGET = args.budget
path = Path(args.dataset)
if not path.is_file() and args.dataset == DATASET and Path("dataset.txt").is_file():
    path = Path("dataset.txt")
if not path.is_file():
    raise SystemExit(f"Dataset not found: {path}")
raw = path.read_text(encoding="utf-8-sig")
records = []
if raw.lstrip().startswith(("[", "{")):
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("data", [data])
    for item in data:
        if not isinstance(item, dict):
            continue
        question = str(item.get("instruction", "")) + " " + str(item.get("input", ""))
        answer = str(item.get("output", ""))
        if question.strip() and answer.strip():
            records.append((question.strip(), answer.strip()))
else:
    # Plain text is evidence, not labelled instruction supervision.
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", raw):
        if len(tokenize(sentence)) >= 3:
            records.append(("", sentence.strip()))
if not records:
    raise SystemExit("No usable records")
words = [w for _, answer in records for w in tokenize(answer)]
word_frequency = Counter(words)
frequency = Counter()
context_index = defaultdict(list)
word_index = defaultdict(list)
record_index = defaultdict(set)
record_terms = []
def terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))
for i, (question, answer) in enumerate(records):
    ts = terms(question + " " + answer)
    record_terms.append(ts)
    for w in ts:
        record_index[w].add(i)
    tokens = tokenize(answer)
    frequency.update(zip(tokens, tokens[1:], tokens[2:]))
max_frequency = max(frequency.values(), default=1)
for t in frequency:
    context_index[t[:2]].append(t)
    for w in set(t):
        word_index[w].append(t)
print(f"Dataset ready: {len(records):,} records, {len(frequency):,} trigrams")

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


# Generative instruction-conditioned language model.
STOP = set("a an the is are of to in and or what how why please can you me do does explain describe define summarize list give write about".split())
BOS, EOS = "<BOS>", "<EOS>"
NOVELTY_WEIGHT = 2.5
LOCAL_WEIGHT = 2.0
PHYSICAL_MIX = 0.35

def lex(text):
    return re.findall(r"[^\W_]+(?:['’-][^\W_]+)*|[^\w\s]", text.casefold())

# Learn sentence boundaries and variable-order transitions.
transitions = [defaultdict(Counter) for _ in range(5)]
source_ngrams = set()
record_tokens = []
for question, answer in records:
    sequences = [lex(x) for x in re.split(r"(?<=[.!?])\s+|\n+", answer) if x.strip()]
    record_tokens.append(sequences)
    for seq in sequences:
        padded = [BOS]*4 + seq + [EOS]
        for i in range(4, len(padded)):
            for n in range(1, 5):
                transitions[n][tuple(padded[i-n:i])][padded[i]] += 1
        source_ngrams.update(tuple(seq[i:i+6]) for i in range(len(seq)-5))

def render(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.!?;:%)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m:m[1]+m[2].upper(), text)

def generate(prompt_text):
    started = time.perf_counter()
    budget_start, cache_start = hardware_reads, cache_hits
    query = terms(prompt_text) - STOP
    ids = set().union(*(record_index.get(w, set()) for w in query))
    if not ids:
        print("No relevant dataset associations.")
        return
    weights = {w: math.log1p(len(records)/max(1,len(record_index[w]))) for w in query}
    def relevance(i):
        return sum(weights[w] for w in query & record_terms[i]) + sum(weights[w] for w in query & terms(records[i][0]))
    selected = sorted(ids, key=lambda i:(-relevance(i),i))[:32]
    local = [defaultdict(Counter) for _ in range(5)]
    for i in selected:
        for seq in record_tokens[i]:
            padded = [BOS]*4 + seq + [EOS]
            for j in range(4,len(padded)):
                for n in range(1,5):
                    local[n][tuple(padded[j-n:j])][padded[j]] += 1
    output, history = [], [BOS]*4
    used = Counter()
    sentences = 0
    copied = 0
    backoffs = 0
    physical_choices = 0
    target = min(args.length, 64 if prompt_text.lower().startswith(("define", "summarize", "summarise")) else args.length)
    while len(output) < target:
        scores = defaultdict(float)
        for n in range(1,5):
            key = tuple(history[-n:])
            for table, weight in ((transitions,1.0),(local,LOCAL_WEIGHT)):
                counts = table[n].get(key,{})
                total = sum(counts.values())
                for word,count in counts.items():
                    scores[word] += weight * n**1.5 * count/max(total,1)
        if not scores: break
        def rank(word):
            tri = tuple(history[-2:]+[word])
            value = math.log1p(scores[word])
            value += 0.4 * (word in query)
            value -= 1.5 * used[tri]
            if len(output)>=5 and tuple(output[-5:]+[word]) in source_ngrams:
                value -= NOVELTY_WEIGHT
            if word == EOS and len(output)<12: value -= 2.0
            return value
        candidates = sorted((w for w in scores if used[tuple(history[-2:]+[w])]<2),key=lambda w:(-rank(w),w))[:CANDIDATES]
        if not candidates: break
        ranked=[]
        for word in candidates:
            tri=tuple(history[-2:]+[word]); value=rank(word)
            if not args.text_only and all(t not in (BOS,EOS) for t in tri):
                if tri in memory or hardware_reads-budget_start+3+FEEDBACK_STEPS<=PHYSICAL_BUDGET:
                    value += PHYSICAL_MIX*physical_measure(tri)["score"]
                    physical_choices += 1
            ranked.append((value,word))
        word=max(ranked)[1]
        used[tuple(history[-2:]+[word])] += 1
        if word == EOS:
            sentences += 1
            if output and output[-1] not in ".!?": output.append(".")
            if sentences>=3 or len(output)>=target//2: break
            history=[BOS]*4
            continue
        if word not in transitions[2].get(tuple(history[-2:]),{}): backoffs+=1
        if len(output)>=5 and tuple(output[-5:]+[word]) in source_ngrams: copied+=1
        output.append(word); history.append(word)
    if not output:
        print("No continuation available."); return
    final=render(output)
    if final[-1] not in ".!?": final += "."
    Path(OUTPUT).write_text(final,encoding="utf-8")
    print("\nAssistant:\n"+final)
    print(f"\nTokens: {len(output)} | Novel six-token windows: {100*(1-copied/max(1,len(output)-5)):.1f}% | Backoffs: {backoffs}")
    print(f"Physical candidate scores: {physical_choices} | Hardware observations: {hardware_reads-budget_start} | Cache hits: {cache_hits-cache_start} | Elapsed: {time.perf_counter()-started:.3f}s")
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

        prompt = args.prompt if args.prompt is not None else input("\nInput: ").strip()
	
        if not prompt:
            if args.prompt is not None:
                break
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
            OSError,
            TimeoutError,
            ValueError
        ) as exc:

            print("\nHardware error:", exc)

        finally:

            if ser is not None:

                try:

                    send("OFF")

                except OSError:

                    pass
        if args.prompt is not None:
            break

except (
    KeyboardInterrupt,
    EOFError
):

    print("\nExiting.")

finally:

    if ser is not None:

        try:

            send("OFF")

        except OSError:

            pass

        ser.close()

    db.close()
