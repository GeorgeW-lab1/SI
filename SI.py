import random, json, os, re, math
from collections import defaultdict, Counter

# ---------- gate-level core ----------
class Gate:
    def __init__(self, name, fn, *inputs):
        self.name, self.fn, self.inputs = name, fn, inputs
    def out(self): return int(self.fn(*[i.out() for i in self.inputs]))

class Input:
    def __init__(self, name, value=0): self.name, self.value = name, value
    def out(self): return self.value

def AND(name, *i): return Gate(name, lambda *x: all(x), *i)
def OR(name, *i):  return Gate(name, lambda *x: any(x), *i)
def NOT(name, a):  return Gate(name, lambda x: not x, a)
def XOR(name, a, b):
    return OR(name, AND(name+"_1", a, NOT(name+"_n", b)),
                    AND(name+"_2", NOT(name+"_m", a), b))

class DFlipFlop:
    def __init__(self, name, q0=0): self.name, self.q, self.d = name, q0, None
    def out(self): return self.q
    def sample(self): return self.d.out()

class Circuit:
    def __init__(self, flops): self.flops = flops
    def clock(self):
        nxt = [f.sample() for f in self.flops]
        for f, v in zip(self.flops, nxt): f.q = v

class StepCounter:
    """2-bit gate-level counter; phase 0..3."""
    def __init__(self):
        self.en = Input("EN", 1)
        self.q0, self.q1 = DFlipFlop("Q0"), DFlipFlop("Q1")
        self.q0.d = XOR("d0", self.q0, self.en)
        self.q1.d = XOR("d1", self.q1, AND("carry", self.q0, self.en))
        self.c = Circuit([self.q0, self.q1])
    def tick(self):
        self.c.clock()
        return self.q1.q * 2 + self.q0.q

# ---------- curved-bit activation ----------
class CurvedBit:
    def __init__(self, phase=0.0):
        self.phase = phase

    def out(self):
        return (1.0 - math.cos(self.phase)) / 2.0

    @staticmethod
    def AND(a, b): return a * b
    @staticmethod
    def OR(a, b): return a + b - a * b
    @staticmethod
    def NOT(a): return 1.0 - a
    @staticmethod
    def XOR(a, b): return a + b - 2.0 * a * b


def curved_signature(text):
    bits = [(ord(ch) >> k) & 1 for ch in text for k in range(21)]
    if not bits:
        return 0.0
    # Smooth transitions between successive encoded bits.
    return sum(CurvedBit(math.pi * (a + b) / 2).out()
               for a, b in zip(bits, bits[1:] + bits[:1])) / len(bits)

# ---------- chat template ----------
PAD, USER, ASSIST, END = "\x02", "\x04", "\x05", "\x03"

SEED_PAIRS = [
    ("hello", "Hello! How can I help you today?"),
    ("hi", "Hi there! What would you like to talk about?"),
    ("who are you", "I am a tiny language model built on a simulated logic-gate counter."),
    ("what can you do", "I can chat in a limited way, using patterns learned from my training text."),
    ("tell me a story", "Once upon a time, a small circuit learned to count, and it never stopped."),
    ("thanks", "You're welcome!"),
]

def norm(s): return " ".join(s.split())
def words(s): return set(re.findall(r"[a-z0-9']+", s.lower()))

# ---------- dataset loading (Alpaca-compatible) ----------
def load_alpaca(path, limit=None):
    """Accepts a .json list or .jsonl of {instruction,input,output}
    (also {prompt,response}). Returns [(prompt, response)]."""
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    pairs = []
    for d in rows:
        instr = d.get("instruction") or d.get("prompt") or ""
        inp = d.get("input") or ""
        out = d.get("output") or d.get("response") or ""
        if not instr or not out:
            continue
        pairs.append((f"{instr} {inp}".strip() if inp else instr, out))
        if limit and len(pairs) >= limit:
            break
    return pairs

def load_pairs(jsonl="instruct.jsonl", alpaca="alpaca_gpt4_data.json", limit=5000000):
    pairs = list(SEED_PAIRS)
    if os.path.exists(jsonl):
        pairs += load_alpaca(jsonl)
    if os.path.exists(alpaca):
        pairs += load_alpaca(alpaca, limit)
    return pairs

# ---------- instruct language model ----------
class InstructLM:
    def __init__(self, order=5, curvature=1.0):
        self.curvature = curvature
        self.n = order
        self.table = defaultdict(Counter)
        self.pairs = []          # (prompt, response, prompt_wordset)

    def _train_text(self, text, weight=1):
        padded = PAD * self.n + text + END
        for i in range(len(padded) - self.n):
            self.table[padded[i:i+self.n]][padded[i+self.n]] += weight

    def pretrain(self, raw_text):
        self._train_text(norm(raw_text), weight=1)

    def finetune(self, pairs, weight=3):
        for p, r in pairs:
            p, r = norm(p), norm(r)
            self.pairs.append((p, r, words(p)))
            self._train_text(USER + p + ASSIST + r, weight)

    def _retrieve(self, prompt):
        pw = words(prompt)
        best, score = None, 0.0
        for p, r, qw in self.pairs:
            s = len(pw & qw) / (len(pw | qw) or 1)
            if s > score: best, score = (p, r), s
        return best if score > 0.15 else None

    def _sample(self, ctx, temp, phase=0):
        counts = self.table.get(ctx)
        while not counts and len(ctx) > 1:
            ctx = ctx[1:]
            counts = next((c for k, c in self.table.items() if k.endswith(ctx)), None)
        if not counts:
            counts = random.choice(list(self.table.values()))
        chars = list(counts)
        activation = CurvedBit(phase * math.pi / 2).out()
        context_bit = curved_signature(ctx)
        logits = []
        for ch in chars:
            candidate = curved_signature(ch)
            agreement = CurvedBit.NOT(CurvedBit.XOR(context_bit, candidate))
            gate = CurvedBit.OR(CurvedBit.AND(activation, agreement),
                                CurvedBit.AND(1.0 - activation, 1.0 - agreement))
            logits.append((math.log(counts[ch]) + self.curvature * gate) / max(temp, 1e-6))
        peak = max(logits)
        weights = [math.exp(v - peak) for v in logits]
        return random.choices(chars, weights)[0]

    def chat(self, prompt, max_chars=600, temp=0.7, seed_words=3):
        prompt = norm(prompt)
        hit = self._retrieve(prompt)
        seed = " ".join(hit[1].split()[:seed_words]) + " " if hit else ""
        out = PAD * self.n + USER + prompt + ASSIST + seed
        clock = StepCounter()
        reply = seed
        for _ in range(max_chars):
            phase = clock.tick()
            t = temp * (1.0 + 0.25 * CurvedBit(phase * math.pi / 2).out())
            ch = self._sample(out[-self.n:], t, phase)
            if ch in (END, USER, ASSIST):
                break
            out += ch
            reply += ch
        return reply.strip()

if __name__ == "__main__":
    lm = InstructLM(order=5)
    if os.path.exists("alpaca_gpt4_data.json"):
        lm.pretrain(open("alpaca_gpt4_data.json", encoding="utf-8").read())
    lm.finetune(load_pairs(), weight=3)
    print(f"Ready. {len(lm.pairs)} instruction pairs. Empty line to quit.")
    while True:
        u = input("USER: ").strip()
        if not u:
            break
        print("ASSISTANT:", lm.chat(u))
