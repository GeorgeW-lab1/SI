import random, json, os, re, math, argparse
from functools import lru_cache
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

# ---------- byte pair encoding ----------
class BPE:
    def __init__(self):
        self.tokens = {i: bytes([i]) for i in range(256)}
        self.merges = {}

    @staticmethod
    def pieces(text):
        return re.findall(r"\s+|[^\s]+", text)

    @staticmethod
    def merge(seq, pair, token):
        out = []
        i = 0
        while i < len(seq):
            if i+1 < len(seq) and (seq[i], seq[i+1]) == pair:
                out.append(token)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return tuple(out)

    def fit(self, texts, vocab=1024):
        freq = Counter(tuple(s.encode('utf-8')) for t in texts for s in self.pieces(t))
        while len(self.tokens) < vocab:
            counts = Counter()
            for seq, n in freq.items():
                for pair in zip(seq, seq[1:]):
                    counts[pair] += n
            if not counts:
                break
            pair, n = counts.most_common(1)[0]
            if n < 2:
                break
            token = len(self.tokens)
            self.tokens[token] = self.tokens[pair[0]] + self.tokens[pair[1]]
            self.merges[pair] = token
            updated = Counter()
            for seq, n in freq.items():
                updated[self.merge(seq, pair, token)] += n
            freq = updated
        self.encode_piece.cache_clear()

    @lru_cache(maxsize=65536)
    def encode_piece(self, piece):
        seq = tuple(piece.encode('utf-8'))
        while len(seq) > 1:
            pair = min(zip(seq, seq[1:]), key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            seq = self.merge(seq, pair, self.merges[pair])
        return seq

    def encode(self, text):
        return [i for piece in self.pieces(text) for i in self.encode_piece(piece)]

    def decode(self, ids):
        return b''.join(self.tokens[i] for i in ids if i >= 0).decode('utf-8', errors='replace')

PAD_ID, USER_ID, ASSIST_ID, END_ID = -1, -2, -3, -4

class InstructLM:
    def __init__(self, tokenizer, order=5, curvature=1.0):
        self.bpe = tokenizer
        self.n = order
        self.curvature = curvature
        self.table = defaultdict(Counter)
        self.pairs = []
        self.width = max(9, max(tokenizer.tokens).bit_length()+1)

    @lru_cache(maxsize=65536)
    def bits(self, token):
        value = token if token >= 0 else (1 << (self.width-1)) + (-token-1)
        bits = [(value >> k) & 1 for k in range(self.width)]
        return tuple(CurvedBit(math.pi*(a+b)/2).out() for a,b in zip(bits,bits[1:]+bits[:1]))

    def _train(self, ids, weight):
        history = [PAD_ID]*self.n
        for token in ids+[END_ID]:
            for k in range(self.n+1):
                self.table[tuple(history[-k:]) if k else ()][token] += weight
            history.append(token)

    def pretrain(self, raw_text):
        self._train(self.bpe.encode(norm(raw_text)), 1)

    def finetune(self, pairs, weight=3):
        for p,r in pairs:
            p,r = norm(p), norm(r)
            self.pairs.append((p,r,words(p)))
            self._train([USER_ID]+self.bpe.encode(p)+[ASSIST_ID]+self.bpe.encode(r),weight)

    def _retrieve(self, prompt):
        pw = words(prompt)
        best, score = None, .15
        for p,r,qw in self.pairs:
            s = len(pw & qw)/max(1,len(pw | qw))
            if s > score:
                best,score = r,s
        return best

    def _sample(self, ctx, temp, phase):
        counts = None
        for k in range(min(self.n,len(ctx)), -1,-1):
            row = self.table.get(tuple(ctx[-k:]) if k else (), {})
            counts = {i:c for i,c in row.items() if i >= 0 or i == END_ID}
            if counts:
                break
        if not counts:
            return END_ID
        vectors = [self.bits(i) for i in ctx] or [self.bits(PAD_ID)]
        context = [sum(col)/len(vectors) for col in zip(*vectors)]
        activation = CurvedBit(phase*math.pi/2).out()
        logits = []
        for token,c in counts.items():
            agreement = sum(CurvedBit.NOT(CurvedBit.XOR(a,b)) for a,b in zip(context,self.bits(token)))/self.width
            gate = CurvedBit.OR(CurvedBit.AND(activation,agreement),CurvedBit.AND(1-activation,1-agreement))
            logits.append((math.log(c)+self.curvature*gate)/max(temp,1e-6))
        peak = max(logits)
        return random.choices(list(counts),[math.exp(x-peak) for x in logits])[0]

    def chat(self,prompt,max_tokens=128,temp=.7,seed_words=3):
        prompt = norm(prompt)
        hit = self._retrieve(prompt)
        seed = self.bpe.encode(' '.join(hit.split()[:seed_words])) if hit and seed_words else []
        reply = seed[:max_tokens]
        ctx = [PAD_ID]*self.n+[USER_ID]+self.bpe.encode(prompt)+[ASSIST_ID]+reply
        clock = StepCounter()
        for _ in range(max_tokens-len(reply)):
            phase = clock.tick()
            t = temp*(1+.25*CurvedBit(phase*math.pi/2).out())
            token = self._sample(ctx[-self.n:],t,phase)
            if token == END_ID:
                break
            reply.append(token)
            ctx.append(token)
        return self.bpe.decode(reply).strip()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',default='alpaca_gpt4_data.json')
    parser.add_argument('--vocab',type=int,default=1024)
    parser.add_argument('--limit',type=int,default=10000)
    parser.add_argument('--order',type=int,default=5)
    parser.add_argument('--curvature',type=float,default=1.0)
    parser.add_argument('--temperature',type=float,default=.7)
    parser.add_argument('--max-tokens',type=int,default=128)
    parser.add_argument('--seed-words',type=int,default=3)
    args = parser.parse_args()
    if args.vocab < 256 or args.order < 1 or args.temperature <= 0:
        parser.error('vocab >= 256, order >= 1 and temperature > 0 required')
    pairs = load_pairs(alpaca=args.dataset,limit=args.limit)
    bpe = BPE()
    print('Training BPE...')
    bpe.fit((norm(t) for pair in pairs for t in pair),args.vocab)
    lm = InstructLM(bpe,args.order,args.curvature)
    lm.finetune(pairs)
    print(f'Ready: {len(bpe.tokens)} BPE tokens, {len(pairs)} instruction pairs')
    while True:
        try:
            u = input('USER: ').strip()
        except (EOFError,KeyboardInterrupt):
            break
        if not u:
            break
        print('ASSISTANT:',lm.chat(u,args.max_tokens,args.temperature,args.seed_words))
