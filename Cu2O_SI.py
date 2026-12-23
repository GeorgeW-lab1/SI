
import time
import hashlib
import re
import argparse
import json
import joblib
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from pathlib import Path

import numpy as np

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



running = True
awake = False
last_word = ""
last_status = "INITIALISING"
activation = 0.0

# ==========================================
# SERIAL CONNECTION
# ==========================================

ser = None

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

    ser.write(b"OFF\n")
    ser.flush()


def read_route(source, sink):

    ser.reset_input_buffer()

    command = f"ROUTE,{source},{sink}\n"

    ser.write(command.encode())
    ser.flush()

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

def activate(word):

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
# TEXT INPUT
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

MODEL_FILE = Path("copper_instruction.joblib")
PIXELS = HEIGHT * WIDTH

def words(text):
    return re.findall(r"[a-z]+", str(text).lower())

def clean(text):
    return " ".join(words(text))

def load_records(filename, limit=143000):
    path = Path(filename)
    with path.open(encoding="utf-8-sig") as f:
        data = [json.loads(line) for line in f if line.strip()] if path.suffix.lower() == ".jsonl" else json.load(f)
    if isinstance(data, dict):
        data = next((data[k] for k in ("data", "train", "records") if k in data), [data])
    prompts, answers = [], []
    def add(q, a):
        if q and a and len(prompts) < limit:
            prompts.append(str(q)); answers.append(str(a))
    for item in tqdm(data, desc="Reading dataset"):
        if not isinstance(item, dict):
            continue
        messages = item.get("conversations") or item.get("messages") or []
        if messages:
            pending = ""
            for msg in messages:
                role = msg.get("from") or msg.get("role")
                value = msg.get("value") or msg.get("content") or ""
                if role in ("human", "user"):
                    pending = value
                elif role in ("gpt", "assistant") and pending:
                    add(pending, value); pending = ""
        else:
            q = item.get("instruction") or item.get("prompt") or item.get("question") or ""
            a = item.get("output") or item.get("response") or item.get("answer") or item.get("completion") or ""
            if q:
                add(f"{q} {item.get('input') or ''}".strip(), a)
        if len(prompts) >= limit:
            break
    if not prompts:
        raise ValueError("No usable instruction records")
    return prompts, answers

def train(filename, limit, features):
    prompts, answers = load_records(filename, limit)
    # Built-in preprocessing avoids pickling a __main__ function.
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[a-z]+\b", ngram_range=(1,3), max_features=features, sublinear_tf=True, dtype=np.float32, norm="l2")
    print("Learning word associations...", flush=True)
    matrix = vectorizer.fit_transform(prompts)
    joblib.dump(dict(vectorizer=vectorizer, matrix=matrix, prompts=prompts, answers=answers), MODEL_FILE, compress=3)
    print("Saved", MODEL_FILE, "matrix:", matrix.shape)

def encode_association(text):
    tokens = words(text)
    out = np.zeros(PIXELS, dtype=np.float32)
    for n in (1,2,3):
        for i in range(len(tokens)-n+1):
            token = " ".join(tokens[i:i+n])
            value = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")
            out[value % PIXELS] += n if value >> 63 else -n
    return out / max(float(np.linalg.norm(out)), EPS)

class CopperInstruction:
    def __init__(self, weight=0.1):
        self.weight = weight
        if not MODEL_FILE.exists():
            raise FileNotFoundError("Train the dataset first with --train")
        # Only load a model you created or trust.
        model = joblib.load(MODEL_FILE)
        self.vectorizer = model["vectorizer"]
        self.matrix = model["matrix"]
        self.prompts = model["prompts"]
        self.answers = model["answers"]
        print("Loaded instructions:", len(self.prompts))

    def respond(self, prompt, copper_field):
        query = self.vectorizer.transform([prompt])
        semantic = (self.matrix @ query.T).toarray().ravel()
        indices = np.flatnonzero(semantic > EPS)
        if not len(indices):
            return dict(answer="No matching instruction.", semantic=0., copper=0., score=0., matched="")
        indices = indices[np.argsort(semantic[indices])[-24:]]
        p = np.array(copper_field, dtype=np.float32, copy=True).ravel()
        if p.size != PIXELS:
            raise ValueError("Expected 960 pixels")
        p /= max(float(np.linalg.norm(p)), EPS)
        best = None
        for i in indices:
            c = float(p @ encode_association(self.prompts[i]))
            t = float(semantic[i])
            score = (1-self.weight)*t + self.weight*c
            if best is None or score > best["score"]:
                best = dict(answer=self.answers[i], matched=self.prompts[i], semantic=t, copper=c, score=score)
        return best

def main():
    global ser, cv2, awake, activation, last_status, running
    parser = argparse.ArgumentParser(description="Copper oxide associative instruction model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", metavar="DATASET")
    mode.add_argument("--generate", action="store_true")
    parser.add_argument("--port", default=PORT)
    parser.add_argument("--baud", type=int, default=BAUD)
    parser.add_argument("--calibration", type=int, default=4)
    parser.add_argument("--max-records", type=int, default=143000)
    parser.add_argument("--max-features", type=int, default=150000)
    parser.add_argument("--copper-weight", type=float, default=0.1)
    parser.add_argument("--text-only", action="store_true", help="Retrieve answers without hardware")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.copper_weight <= 1 or min(args.calibration,args.max_records,args.max_features)<1:
        parser.error("Invalid weight or count")
    if args.train:
        train(args.train,args.max_records,args.max_features)
        return
    model = CopperInstruction(0 if args.text_only else args.copper_weight)
    show = not (args.no_display or args.text_only)
    if show:
        import cv2
    if not args.text_only:
        import serial
        load_memory()
    try:
        if not args.text_only:
            print("Connecting to", args.port)
            ser = serial.Serial(args.port,args.baud,timeout=0.25,write_timeout=2)
            time.sleep(2)
            ser.reset_input_buffer()
            calibrate(args.calibration)
        print("Commands: /off /save /calibrate /quit")
        while running:
            if show:
                display()
                if cv2.waitKey(1) & 255 == 27: break
            text = input("\nYou > ").strip()
            if not text: continue
            command = text.lower()
            if command == "/quit": break
            if command == "/off":
                if ser is not None: release()
                field.fill(0); awake=False; activation=0.; last_status="STOPPED"
                continue
            if command == "/save":
                if ser is not None: save_memory()
                continue
            if command == "/calibrate":
                if ser is not None: calibrate(args.calibration)
                continue
            if ser is not None:
                for word in words(text):
                    activate(word)
                    if show:
                        display()
                        if cv2.waitKey(1) & 255 == 27:
                            running=False; break
                if not running: break
                if not awake:
                    print("Machine > [Association cancelled]"); continue
            result = model.respond(text, field)
            print("\nMachine >", result["answer"])
            print(f"Semantic={result['semantic']:.4f} Copper={result['copper']:.4f} Score={result['score']:.4f}")
    except (KeyboardInterrupt, EOFError):
        print("Stopping.")
    finally:
        if ser is not None:
            try: release()
            finally: ser.close()
            save_memory()
        if show: cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
