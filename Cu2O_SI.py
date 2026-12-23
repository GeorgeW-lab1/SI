
import time
import json
from collections import Counter, defaultdict
import math
import hashlib
import re
import threading
import queue
from pathlib import Path

import serial
import numpy as np
import cv2

# ==========================================
# COPPER OXIDE ASSOCIATIVE PIXEL ARRAY
# George Wagenknecht
# ==========================================

PORT = "COM6"
BAUD = 115200

ELECTRODES = 5
CHANNELS = 6
INTERVALS = 8

ROUTES = [
    (a, b)
    for a in range(ELECTRODES)
    for b in range(ELECTRODES)
    if a != b
]

HEIGHT = len(ROUTES)
WIDTH = CHANNELS * INTERVALS

DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 400

LEARNING_RATE = 0.25
PERSISTENCE = 0.98
CANCELLATION_GAIN = 1.0
STOP_THRESHOLD = 0.025
EPS = 1e-9

MEMORY_FILE = Path("copper_oxide_memory.npz")

# Explicit software-defined associations.
# These are not measured emotions.

OPPOSITES = {
    "love": "hate",
    "hate": "love",
    "trust": "distrust",
    "distrust": "trust",
    "hope": "despair",
    "despair": "hope",
    "joy": "sadness",
    "sadness": "joy",
    "alive": "dead",
    "dead": "alive",
    "start": "stop",
    "stop": "start",
    "accept": "reject",
    "reject": "accept",
    "remember": "forget",
    "forget": "remember",
}

memory = {}
baseline = None
noise = None

field = np.zeros((HEIGHT, WIDTH), np.float32)
physical = np.zeros_like(field)

commands = queue.Queue()
input_ready = threading.Event()

running = True
awake = False
last_word = ""
last_status = "INITIALISING"
activation = 0.0

# ==========================================
# SERIAL CONNECTION
# ==========================================
try:
    print("Connecting to", PORT)

    ser = serial.Serial(
        PORT,
        BAUD,
        timeout=0.25,
        write_timeout=2
    )

    time.sleep(2)
    ser.reset_input_buffer()
except:
    False
# ==========================================
# MEMORY
# ==========================================

def save_memory():

    np.savez_compressed(
        MEMORY_FILE,
        **memory
    )

    print("Saved associations:", len(memory))


def load_memory():

    if not MEMORY_FILE.exists():
        return

    with np.load(
        MEMORY_FILE,
        allow_pickle=False
    ) as data:

        for word in data.files:

            value = data[word]

            if value.shape == field.shape:
                memory[word] = value.copy()

    print("Loaded associations:", len(memory))


# ==========================================
# ELECTRICAL ROUTING
# ==========================================

def release():
    try:
        ser.write(b"OFF\n")
        ser.flush()
    except:
        False

def read_route(source, sink):
    try:
        ser.reset_input_buffer()

        command = f"ROUTE,{source},{sink}\n"

        ser.write(command.encode())
        ser.flush()
    except:
        False
    samples = np.full(
        (INTERVALS, CHANNELS),
        np.nan,
        dtype=np.float32
    )

    deadline = time.monotonic() + 5.0
    scan_id = None

    while time.monotonic() < deadline:

        line = ser.readline().decode(
            errors="ignore"
        ).strip()

        if not line:
            continue

        parts = line.split(",")

        if parts[0] == "ROUTE":

            if len(parts) != 12:
                continue

            try:

                sid = int(parts[1])
                a = int(parts[2])
                b = int(parts[3])
                t = int(parts[4])

                if a != source or b != sink:
                    continue

                if not 0 <= t < INTERVALS:
                    continue

                if scan_id is None:
                    scan_id = sid

                if sid != scan_id:
                    continue

                values = [
                    float(x)
                    for x in parts[6:12]
                ]

                samples[t] = values

            except ValueError:
                continue

        elif parts[0] == "DONE":

            if (
                len(parts) == 2
                and scan_id is not None
                and parts[1] == str(scan_id)
                and np.isfinite(samples).all()
            ):
                return samples.reshape(-1)

    raise TimeoutError(
        f"Incomplete route {source},{sink}"
    )


# ==========================================
# WORD-DEPENDENT EXCITATION
# ==========================================

def word_routes(word):

    digest = hashlib.sha256(
        word.encode("utf-8")
    ).digest()

    # Deterministic word-dependent scan order.

    seed = int.from_bytes(
        digest[:8],
        "little"
    )

    rng = np.random.default_rng(seed)

    return rng.permutation(HEIGHT)


def scan_array(word):

    result = np.zeros_like(field)

    for index in word_routes(word):

        source, sink = ROUTES[index]

        result[index] = read_route(
            source,
            sink
        )

    return result


# ==========================================
# BASELINE CALIBRATION
# ==========================================

def calibrate(count=4):

    global baseline, noise
    global last_status

    last_status = "CALIBRATING"

    frames = []

    for i in range(count):

        print(
            f"Calibration {i + 1}/{count}"
        )

        frames.append(
            scan_array("calibration")
        )

    frames = np.stack(frames)

    baseline = np.mean(
        frames,
        axis=0
    )

    noise = np.maximum(
        np.std(frames, axis=0),
        2.0
    )

    release()

    last_status = "READY"

    print("Calibration complete")


# ==========================================
# PHYSICAL RESPONSE
# ==========================================

def response(raw):

    delta = raw - baseline

    # Suppress fluctuations close to
    # the measured baseline noise.

    z = delta / noise

    signal = (
        np.sign(z)
        * np.maximum(np.abs(z) - 1.0, 0.0)
    )

    return np.tanh(signal / 4.0)


def rms(array):

    return float(
        np.sqrt(np.mean(array ** 2))
    )


def similarity(a, b):

    a = a.ravel()
    b = b.ravel()

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator < EPS:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


# ==========================================
# ASSOCIATIVE ACTIVATION
# ==========================================

def activate(word, verbose=True):

    global field, physical
    global awake, activation
    global last_word, last_status

    last_word = word
    last_status = "EXCITING"

    raw = scan_array(word)

    measured = response(raw)

    physical = measured.copy()

    # Learn persistent electrical signatures.

    if word in memory:

        memory[word] = (
            (1.0 - LEARNING_RATE)
            * memory[word]
            + LEARNING_RATE
            * measured
        )

    else:

        memory[word] = measured.copy()

    signature = memory[word]

    field *= PERSISTENCE

    before = rms(field)

    opposite = OPPOSITES.get(word)

    cancellation = 0.0

    if opposite in memory:

        # Cancel the previously learned
        # opposing electrical signature.

        opposing = memory[opposite]

        denominator = float(
            np.sum(opposing ** 2)
        )

        projection = max(
            0.0,
            float(np.sum(field * opposing))
            / max(denominator, EPS)
        )

        correction = (
            CANCELLATION_GAIN
            * projection
            * opposing
        )

        field -= correction

        cancellation = rms(correction)

        last_status = "CANCELLATION"

    else:

        field += signature

        last_status = "ASSOCIATION"

    field = np.clip(
        field,
        -1.0,
        1.0
    )

    activation = rms(field)

    awake = activation > STOP_THRESHOLD

    if not awake:

        release()

        last_status = "STOPPED"

    if verbose:
        print(
            f"Word={word:14s} "
            f"Physical={rms(measured):.5f} "
            f"Before={before:.5f} "
            f"Activation={activation:.5f} "
            f"Cancellation={cancellation:.5f} "
            f"State={last_status}"
        )

        # Find the closest learned physical response.

        matches = sorted(
            (
                (other, similarity(measured, value))
                for other, value in memory.items()
                if other != word
            ),
            key=lambda item: item[1],
            reverse=True
        )

        if matches:

            name, score = matches[0]

            print(
                f"Closest physical association: "
                f"{name} ({score:.4f})"
            )


# ==========================================
# DATASET SENTENCE TRAINING
# ==========================================

DATASET_FILE = Path("WizardLM_evol_instruct_V2_143k.json")
TRAIN_EPOCHS = 1
MAX_NEW_PHYSICAL_WORDS = 512  # 0 = scan every unknown word
MASS_COUNTS_FILE = Path("copper_dataset_counts.json")
TRIGRAM_FILE = Path("copper_trigrams.json")
PHYSICAL_WEIGHT = 0.35
TEMPERATURE = 0.8
GENERATE_LENGTH = 256
tri = defaultdict(Counter)
bi = defaultdict(Counter)
uni = Counter()
rng = np.random.default_rng()


def load_language():
    if TRIGRAM_FILE.exists():
        with TRIGRAM_FILE.open(encoding="utf-8") as f:
            data = json.load(f)
        tri.update({(a,b): Counter(c) for a,b,c in data["trigrams"]})
        bi.update({a: Counter(c) for a,c in data["bigrams"]})
        uni.update(data["unigrams"])


def generate(prompt):
    if not uni:
        print("Train first with /train")
        return
    context = ["<s>", "<s>"] + re.findall(r"[a-z]+", prompt.lower())
    output = []
    # Fixed measured field conditions the language distribution.
    measured_field = field.copy()
    for _ in range(GENERATE_LENGTH):

        a,b = context[-2:]
        candidates = tri.get((a,b)) or bi.get(b) or uni
        words = list(candidates)
        logits = np.array([math.log(candidates[w]) for w in words], dtype=float)
        for i,w in enumerate(words):
            if w in memory:
                logits[i] += PHYSICAL_WEIGHT * similarity(measured_field, memory[w])
        logits /= max(TEMPERATURE, EPS)
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        i = int(rng.choice(len(words), p=probabilities))
        w = words[i]

        output.append(w)
        context.append(w)
    print("Response:", " ".join(output) or "[end of sentence]")



def dataset_text(record):

    if isinstance(record, str):
        yield record

    elif isinstance(record, list):
        for item in record:
            yield from dataset_text(item)

    elif isinstance(record, dict):
        for key in (
            "instruction", "input", "output", "response",
            "prompt", "answer", "question", "text", "sentence",
            "conversations", "messages", "conversation",
            "value", "content", "data", "records", "sentences"
        ):
            if key in record:
                yield from dataset_text(record[key])


def dataset_sentences(filename):

    path = Path(filename)

    with path.open(encoding="utf-8-sig") as source:

        if path.suffix.lower() == ".json":
            records = json.load(source)
            texts = dataset_text(records)

        elif path.suffix.lower() == ".jsonl":
            texts = (
                text
                for line in source if line.strip()
                for text in dataset_text(json.loads(line))
            )

        else:
            texts = source

        for text in texts:
            for sentence in re.split(r"[.!?\n]+", text):
                sentence = sentence.strip()
                if sentence and re.search(r"[a-z]", sentence.lower()):
                    yield sentence


def train_dataset(filename=DATASET_FILE):
    global last_status, last_word, physical
    from tqdm import tqdm
    counts = Counter()
    pairs = Counter()
    new_tri = defaultdict(Counter)
    new_bi = defaultdict(Counter)
    new_uni = Counter()
    count = 0
    scanned = 0
    last_status = "MASS DATASET LEARNING"
    try:
        for epoch in range(TRAIN_EPOCHS):
            with tqdm(dataset_sentences(filename), desc="Reading dataset", unit="sentence") as progress:
                for sentence in progress:
                    if not running:
                        break
                    tokens = re.findall(r"[a-z]+", sentence.lower())
                    counts.update(tokens)
                    pairs.update(zip(tokens, tokens[1:]))
                    seq = ["<s>", "<s>"] + tokens
                    for a,b,c in zip(seq, seq[1:], seq[2:]):
                        new_tri[a,b][c] += 1
                        new_bi[b][c] += 1
                        new_uni[c] += 1
                    count += 1
        if not running:
            return
        tmp_lang = TRIGRAM_FILE.with_suffix(".tmp")
        with tmp_lang.open("w", encoding="utf-8") as out:
            json.dump({"trigrams": [[a,b,dict(c)] for (a,b),c in new_tri.items()],
                       "bigrams": [[a,dict(c)] for a,c in new_bi.items()],
                       "unigrams": dict(new_uni)}, out, separators=(",", ":"))
        tmp_lang.replace(TRIGRAM_FILE)
        tri.clear(); tri.update(new_tri)
        bi.clear(); bi.update(new_bi)
        uni.clear(); uni.update(new_uni)
        # Persist corpus associations separately from measured signatures.
        tmp = MASS_COUNTS_FILE.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as out:
            json.dump({"sentences": count, "words": dict(counts),
                       "pairs": [[a, b, n] for (a, b), n in pairs.items()]}, out)
        tmp.replace(MASS_COUNTS_FILE)
        unknown = [w for w, n in counts.most_common() if w not in memory]
        if MAX_NEW_PHYSICAL_WORDS:
            unknown = unknown[:MAX_NEW_PHYSICAL_WORDS]
        last_status = "PHYSICAL SIGNATURE LEARNING"
        with tqdm(unknown, desc="Physical signatures", unit="word") as progress:
            for word in progress:
                if not running:
                    break
                last_word = word
                measured = response(scan_array(word))
                physical = measured.copy()
                memory[word] = measured.copy()
                scanned += 1
                if scanned % 100 == 0:
                    save_memory()
        print(f"Sentences: {count:,} | Tokens: {sum(counts.values()):,} | Vocabulary: {len(counts):,}")
        print(f"New physical signatures: {scanned:,} | Total stored: {len(memory):,}")
        print(f"Corpus associations saved to {MASS_COUNTS_FILE}")
        last_status = "TRAINING COMPLETE" if running else "STOPPED"
    except (OSError, ValueError) as exc:
        print("Dataset error:", exc)
        last_status = "ERROR"
    finally:
        release()
        save_memory()


# ==========================================
# TEXT INPUT
# ==========================================

def input_worker():

    while running:

        if not input_ready.wait(timeout=0.1):
            continue
        if not running:
            break
        input_ready.clear()

        try:

            text = input("Words > ").strip()

            commands.put(text)

            if text.lower() == "/quit":
                break

        except EOFError:
            commands.put("/quit")
            break


# ==========================================
# ACQUISITION WORKER
# ==========================================

def acquisition_worker():

    global running, awake
    global activation, last_status

    try:
        try:
            calibrate()
        except:
            False
        while running:

            input_ready.set()

            while running:
                try:
                    text = commands.get(timeout=0.1)
                    break
                except queue.Empty:
                    continue

            if not running:
                break

            if text.lower() == "/train" or text.lower().startswith("/train "):

                filename = text[6:].strip().strip('"')
                train_dataset(filename or DATASET_FILE)
                continue

            text = text.lower()

            if text == "/quit":

                running = False
                break

            if text == "/off":

                release()
                field.fill(0)

                awake = False
                activation = 0.0
                last_status = "STOPPED"

                continue

            if text == "/save":

                save_memory()
                continue

            if text == "/calibrate":

                calibrate()
                continue

            words = re.findall(
                r"[a-z]+",
                text
            )

            for word in words:

                if not running:
                    break
                try:
                    activate(word, verbose=False)
                except:
                    False
            if words and running:
                generate(text)

    except Exception as exc:

        print("Acquisition error:", exc)

        last_status = "ERROR"
        running = False

    finally:

        release()
        save_memory()


# ==========================================
# PIXEL VISUALISATION
# ==========================================

def render_pixels(array):

    # Blue = negative response.
    # Orange = positive response.
    # Black = approximately zero.

    positive = np.maximum(array, 0)
    negative = np.maximum(-array, 0)

    image = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8
    )

    image[:, :, 0] = negative * 255

    image[:, :, 1] = (
        positive * 140
        + negative * 80
    )

    image[:, :, 2] = positive * 255

    return cv2.resize(
        image,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT),
        interpolation=cv2.INTER_NEAREST
    )


def label(image, text, y, colour):

    cv2.putText(
        image,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        colour,
        1,
        cv2.LINE_AA
    )


def display():

    physical_image = render_pixels(
        physical.copy()
    )

    association_image = render_pixels(
        field.copy()
    )

    canvas = np.zeros(
        (920, DISPLAY_WIDTH, 3),
        dtype=np.uint8
    )

    canvas[40:440] = physical_image
    canvas[480:880] = association_image

    label(
        canvas,
        "COPPER OXIDE - PHYSICAL RESPONSE",
        27,
        (230, 230, 230)
    )

    label(
        canvas,
        "ASSOCIATIVE ACTIVATION FIELD",
        467,
        (230, 230, 230)
    )

    colour = (
        (60, 255, 100)
        if awake
        else (80, 80, 255)
    )

    label(
        canvas,
        f"{last_status} | "
        f"Word: {last_word} | "
        f"Activation: {activation:.5f} | "
        f"Memory: {len(memory)}",
        906,
        colour
    )

    cv2.imshow(
        "Copper Oxide Associative Machine",
        canvas
    )


# ==========================================
# MAIN
# ==========================================

def main():

    global running

    load_memory()
    load_language()

    print("""
COPPER OXIDE ASSOCIATIVE MACHINE

Enter words or sentences to generate a trigram response.

Commands:
/train      Train from default dataset
/train PATH Train from a JSON, JSONL or text dataset
/off        Cancel and release electrodes
/save       Save learned associations
/calibrate  Recalibrate sensor baseline
/quit       Exit

ESC closes the display.
""")

    reader = threading.Thread(
        target=input_worker,
        daemon=True
    )

    acquisition = threading.Thread(
        target=acquisition_worker
    )

    reader.start()
    acquisition.start()

    try:

        while running:

            display()

            if cv2.waitKey(20) & 0xFF == 27:
                break

    except KeyboardInterrupt:
        pass

    finally:

        running = False

        acquisition.join()
        try:
            ser.close()
        except:
                False
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
