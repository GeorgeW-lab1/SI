#!/usr/bin/env python3
"""
vocabpack_instruct.py  (BPE n-gram codec + instruction tuning data from Hugging Face)

Same pipeline as vocabpack.py (BPE -> sort by freq -> delta+varint position index -> n-gram generation),
but the corpus is an instruction dataset rendered with a chat template:

    <|user|>\n{instruction}\n<|assistant|>\n{response}\n<|end|>\n

Generation starts from the templated prompt and stops at <|end|>.

    pip install datasets
    python vocabpack_instruct.py --hf WizardLM/WizardLM_evol_instruct_V2_196k --max-examples 20000 \
        --vocab 4096 --order 6 --save wiz.pack --ask "Write a haiku about autumn"
    python vocabpack_instruct.py --load wiz.pack --chat

Notes
    * --hf accepts any HF dataset id. Handles both schemas:
        - {"conversations": [{"from": "human"/"gpt", "value": ...}, ...]}   (Evol-Instruct V2)
        - {"instruction": ..., "output": ...}                                (Evol-Instruct 70k and similar)
    * --max-examples 0 = use the entire split (slow in pure Python; start small).
    * --bias boosts tokens that appear in your prompt so the n-gram stays on topic.
"""
import re, math, struct, random, argparse
from collections import Counter, defaultdict

U, A, END = "<|user|>\n", "<|assistant|>\n", "<|end|>"

PRETOK = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+""")


# ---- dataset -> chat-formatted text -------------------------------------------
def format_example(row):
    if "conversations" in row and row["conversations"]:
        parts = []
        for turn in row["conversations"]:
            role = turn.get("from", turn.get("role", ""))
            val = (turn.get("value", turn.get("content", "")) or "").strip()
            if not val:
                continue
            if role in ("human", "user"):
                parts.append(f"{U}{val}\n")
            else:
                parts.append(f"{A}{val}\n{END}\n")
        return "".join(parts)
    ins = (row.get("instruction") or row.get("prompt") or "").strip()
    inp = (row.get("input") or "").strip()
    out = (row.get("output") or row.get("response") or "").strip()
    if not ins or not out:
        return ""
    if inp:
        ins = f"{ins}\n\n{inp}"
    return f"{U}{ins}\n{A}{out}\n{END}\n"


def load_hf_text(name, split="train", max_examples=20000):
    from datasets import load_dataset
    ds = load_dataset(name, split=split)
    if max_examples and len(ds) > max_examples:
        ds = ds.shuffle(seed=0).select(range(max_examples))
    return "".join(format_example(r) for r in ds)


# ---- byte-level BPE -----------------------------------------------------------
def merge_word(w, a, b, new):
    out, i, n = [], 0, len(w)
    while i < n:
        if i < n - 1 and w[i] == a and w[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(w[i])
            i += 1
    return out


class BPE:
    def __init__(self, merges):
        self.merges = [tuple(int(x) for x in m) for m in merges]
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.tok_bytes = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.tok_bytes.append(self.tok_bytes[a] + self.tok_bytes[b])
        self.cache = {}

    @property
    def size(self):
        return len(self.tok_bytes)

    @staticmethod
    def train(text, n_merges):
        if len(text) > 8_000_000:
            step = len(text) // 8
            text = "".join(text[i * step:i * step + 1_000_000] for i in range(8))
        counts = Counter(PRETOK.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]
        freq = list(counts.values())
        pc, where = defaultdict(int), defaultdict(set)
        for wi, w in enumerate(words):
            for p in zip(w, w[1:]):
                pc[p] += freq[wi]
                where[p].add(wi)
        merges = []
        for m in range(n_merges):
            if not pc:
                break
            best = max(pc, key=pc.get)
            if pc[best] < 2:
                break
            new = 256 + m
            merges.append(best)
            touched = set()
            for wi in list(where.pop(best, ())):
                w, f = words[wi], freq[wi]
                old_pairs = list(zip(w, w[1:]))
                for p in old_pairs:
                    pc[p] -= f
                touched.update(old_pairs)
                w = merge_word(w, best[0], best[1], new)
                words[wi] = w
                for p in zip(w, w[1:]):
                    pc[p] += f
                    where[p].add(wi)
                    touched.add(p)
            for p in touched:
                if pc.get(p, 0) <= 0:
                    pc.pop(p, None)
        return BPE(merges)

    def _encode_chunk(self, chunk):
        r = self.cache.get(chunk)
        if r is not None:
            return r
        w = list(chunk.encode("utf-8"))
        while len(w) > 1:
            best_rank, best = 1 << 30, None
            for p in zip(w, w[1:]):
                rk = self.rank.get(p, 1 << 30)
                if rk < best_rank:
                    best_rank, best = rk, p
            if best is None:
                break
            w = merge_word(w, best[0], best[1], 256 + best_rank)
        r = tuple(w)
        if len(self.cache) > 400_000:
            self.cache.clear()
        self.cache[chunk] = r
        return r

    def encode(self, text):
        ids = []
        for chunk in PRETOK.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        return b"".join(self.tok_bytes[i] for i in ids).decode("utf-8", errors="replace")


# ---- delta gaps + varint ------------------------------------------------------
def encode(positions):
    out, prev = bytearray(), 0
    for p in positions:
        d, prev = p - prev, p
        while d >= 0x80:
            out.append((d & 0x7F) | 0x80)
            d >>= 7
        out.append(d)
    return bytes(out)


def decode(blob):
    out, cur, shift, acc = [], 0, 0, 0
    for b in blob:
        cur |= (b & 0x7F) << shift
        if b & 0x80:
            shift += 7
        else:
            acc += cur
            out.append(acc)
            cur, shift = 0, 0
    return out


MAGIC = b"VPK3"


class PackedIndex:
    def __init__(self, bpe, vocab, blobs, n_tokens):
        self.bpe, self.vocab, self.blobs, self.n_tokens = bpe, vocab, blobs, n_tokens
        self.lookup = {t: i for i, t in enumerate(vocab)}

    @classmethod
    def build(cls, text, vocab_size=2048):
        bpe = BPE.train(text, max(0, vocab_size - 256))
        ids = bpe.encode(text)
        positions = {}
        for pos, tok in enumerate(ids):
            positions.setdefault(tok, []).append(pos)
        vocab = sorted(positions, key=lambda t: (-math.exp(math.log(len(positions[t]))), t))
        return cls(bpe, vocab, [encode(positions[t]) for t in vocab], len(ids))

    def reconstruct_ids(self):
        seq = [-1] * self.n_tokens
        for wid, blob in enumerate(self.blobs):
            for p in decode(blob):
                seq[p] = wid
        return seq

    def reconstruct_tokens(self):
        return [self.vocab[i] for i in self.reconstruct_ids()]

    def reconstruct_text(self):
        return self.bpe.decode(self.reconstruct_tokens())

    def save(self, path):
        with open(path, "wb") as f:
            f.write(MAGIC + struct.pack(">III", self.n_tokens, len(self.bpe.merges), len(self.vocab)))
            for a, b in self.bpe.merges:
                f.write(struct.pack(">II", a, b))
            for t, b in zip(self.vocab, self.blobs):
                f.write(struct.pack(">II", t, len(b)) + b)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            assert f.read(4) == MAGIC, "not a vocabpack (BPE) file"
            n_tokens, n_merges, n_vocab = struct.unpack(">III", f.read(12))
            merges = [struct.unpack(">II", f.read(8)) for _ in range(n_merges)]
            vocab, blobs = [], []
            for _ in range(n_vocab):
                t, bl = struct.unpack(">II", f.read(8))
                vocab.append(t)
                blobs.append(f.read(bl))
        return cls(BPE(merges), vocab, blobs, n_tokens)

    def packed_size(self):
        return sum(len(b) for b in self.blobs)


class InstructGenerator:
    def __init__(self, index, order=6):
        self.ix, self.order = index, max(1, order)
        self.seq = index.reconstruct_ids()
        self._cache = {}

    def _pos(self, wid):
        if wid not in self._cache:
            if len(self._cache) > 2000:
                self._cache.clear()
            self._cache[wid] = decode(self.ix.blobs[wid])
        return self._cache[wid]

    def _next_counts(self, ctx):
        n = len(self.seq)
        for order in range(min(self.order, len(ctx)), 0, -1):
            tail = ctx[-order:]
            # anchor on the rarest token in the context (blob size ~ frequency): far fewer candidates
            j = min(range(order), key=lambda i: len(self.ix.blobs[tail[i]]))
            counts = Counter()
            for p in self._pos(tail[j]):
                s = p - j
                e = s + order
                if s >= 0 and e < n and self.seq[s:e] == tail:
                    counts[self.seq[e]] += 1
            if counts:
                return counts
        return Counter()

    def respond(self, instruction, n=300, temperature=0.8, seed=None, bias=2.0):
        rng = random.Random(seed)
        prompt = f"{U}{instruction.strip()}\n{A}"
        ids = self.ix.bpe.encode(prompt)
        ctx = [self.ix.lookup[t] for t in ids if t in self.ix.lookup]
        topic = {self.ix.lookup[t] for t in self.ix.bpe.encode(instruction) if t in self.ix.lookup}
        resp = []
        for _ in range(n):
            counts = self._next_counts(ctx)
            if not counts:
                ctx = [rng.choice(self.seq)]
                continue
            cand, ws = zip(*counts.items())
            inv_t = 1.0 / max(temperature, 1e-6)
            ws = [(c ** inv_t) * (bias if w in topic else 1.0) for w, c in zip(cand, ws)]
            nxt = rng.choices(cand, weights=ws)[0]
            ctx.append(nxt)
            resp.append(self.ix.vocab[nxt])
            if END in self.ix.bpe.decode(resp[-16:]):
                break
        text = self.ix.bpe.decode(resp)
        return text.split(END)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", help="optional local text file already in chat format")
    ap.add_argument("--hf", default="WizardLM/WizardLM_evol_instruct_V2_196k")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-examples", type=int, default=20000)
    ap.add_argument("--save"), ap.add_argument("--load")
    ap.add_argument("--ask", default="")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--bias", type=float, default=2.0)
    a = ap.parse_args()

    if a.load:
        ix = PackedIndex.load(a.load)
    else:
        text = open(a.dataset, encoding="utf-8").read() if a.dataset else \
            load_hf_text(a.hf, a.split, a.max_examples)
        ix = PackedIndex.build(text, a.vocab)
        ok = ix.reconstruct_text() == text
        if a.save:
            ix.save(a.save)
        print(f"[ok] {len(text):,} chars -> {ix.n_tokens:,} BPE tokens "
              f"({len(text) / max(ix.n_tokens, 1):.2f} chars/token), {len(ix.vocab)} used of {ix.bpe.size}")
        print(f"     packed positions = {ix.packed_size():,} bytes (vs {ix.n_tokens * 4:,} as int32)")
        print(f"     exact text roundtrip: {ok}")

    gen = InstructGenerator(ix, a.order)
    if a.ask:
        print(gen.respond(a.ask, a.n, a.temp, a.seed, a.bias))
    if a.chat:
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q:
                print("bot>", gen.respond(q, a.n, a.temp, a.seed, a.bias))


if __name__ == "__main__":
    main()
