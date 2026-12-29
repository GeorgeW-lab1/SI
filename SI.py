"""CUDA-first curved-bit BPE instruct model.

Requires a CUDA-enabled PyTorch build and an NVIDIA CUDA-capable GPU.
File I/O, Unicode splitting and chat control are host operations.
BPE merge counting/application, corpus expansion, n-gram counts,
prompt matching, gates, activations and multinomial sampling use tensors.
Use --device cpu only for diagnostics; CUDA is required by default.
"""
import argparse
import json
import math
import os
import re
import time
from array import array

import torch

SEED_PAIRS = [
    ("hello", "Hello! How can I help you today?"),
    ("hi", "Hi there! What would you like to talk about?"),
    ("who are you", "I am a tiny language model built on a simulated logic-gate counter."),
    ("what can you do", "I can chat in a limited way, using patterns learned from my training text."),
    ("tell me a story", "Once upon a time, a small circuit learned to count, and it never stopped."),
    ("thanks", "You're welcome!"),
]


def norm(s):
    return " ".join(str(s).split())


def words(s):
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def _text(value):
    if isinstance(value, str):
        return norm(value)
    if isinstance(value, list):
        # Support text content blocks in message-style datasets.
        return norm(" ".join(
            str(block.get("text", "")) for block in value
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ))
    return ""


def _rows(value):
    if isinstance(value, list):
        yield from value
    elif isinstance(value, dict):
        for key in ("data", "train", "records", "examples", "items"):
            if isinstance(value.get(key), list):
                yield from value[key]
                return
        yield value
    else:
        raise ValueError("Expected a JSON array or object of training records.")


def _records(path):
    if str(path).lower().endswith(".jsonl"):
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    yield from _rows(json.loads(line))
        return
    with open(path, encoding="utf-8-sig") as f:
        try:
            value = json.load(f)
        except json.JSONDecodeError:
            # Also accept JSON Lines stored under a .json extension.
            f.seek(0)
            for line in f:
                if line.strip():
                    yield from _rows(json.loads(line))
            return
    yield from _rows(value)


def _row_pairs(row):
    if not isinstance(row, dict):
        return

    # Alpaca, WizardLM instruction/output, and prompt/response records.
    prompt = next((_text(row.get(k)) for k in ("instruction", "prompt", "question")
                   if _text(row.get(k))), "")
    response = next((_text(row.get(k)) for k in ("output", "response", "answer", "completion")
                     if _text(row.get(k))), "")
    if prompt and response:
        extra = _text(row.get("input"))
        yield norm(prompt + " " + extra), response
        return

    # ShareGPT/WizardLM conversations and OpenAI-style messages.
    messages = row.get("conversations") or row.get("messages") or row.get("conversation")
    if not isinstance(messages, list):
        return

    pending = []
    for turn in messages:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or turn.get("role") or turn.get("speaker") or "").lower()
        body = _text(turn.get("value")) or _text(turn.get("content")) or _text(turn.get("text"))
        if not body:
            continue
        if role in ("human", "user", "instruction", "prompter"):
            pending.append(body)
        elif role in ("gpt", "assistant", "bot", "model") and pending:
            yield norm(" ".join(pending)), body
            pending.clear()


def resolve_dataset(dataset):
    # Relative paths work both from the terminal directory and the script directory.
    paths = [os.path.abspath(os.path.expanduser(dataset))]
    if not os.path.isabs(dataset):
        paths.append(os.path.abspath(os.path.join(os.path.dirname(__file__), dataset)))
    for path in dict.fromkeys(paths):
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Dataset not found. Checked:\n  " + "\n  ".join(dict.fromkeys(paths))
        + "\nPass the full file path with --dataset."
    )


def load_pairs(dataset, limit, demo=False):
    if demo:
        print("Explicit demo mode: six built-in instruction pairs.")
        return list(SEED_PAIRS)

    path = resolve_dataset(dataset)
    print("Dataset:", path)
    pairs = []
    scanned = skipped = 0
    example_keys = []
    for row in _records(path):
        scanned += 1
        if not example_keys and isinstance(row, dict):
            example_keys = sorted(map(str, row.keys()))
        found = list(_row_pairs(row))
        if not found:
            skipped += 1
        for p, r in found:
            pairs.append((p, r))
            if len(pairs) >= limit:
                break
        if len(pairs) >= limit:
            break

    if not pairs:
        raise ValueError(
            f"No usable instruction pairs in {path}. Scanned {scanned:,} records. "
            f"Example keys: {example_keys}. Expected instruction/output, "
            "prompt/response, or conversations/messages."
        )
    print(f"Dataset loader: {len(pairs):,} pairs from {scanned:,} records "
          f"({skipped:,} unrecognized or empty records).")
    return pairs


def tensor(data, device):
    if isinstance(data, array):
        if not len(data):
            return torch.empty(0, dtype=torch.long, device=device)
        return torch.frombuffer(data, dtype=torch.int64).to(device=device, copy=True)
    return torch.as_tensor(data, dtype=torch.long, device=device)


class CurvedBit:
    @staticmethod
    def out(phase):
        return (1 - torch.cos(phase)) * 0.5

    @staticmethod
    def AND(a, b):
        return a * b

    @staticmethod
    def OR(a, b):
        return a + b - a * b

    @staticmethod
    def NOT(a):
        return 1 - a

    @staticmethod
    def XOR(a, b):
        return a + b - 2 * a * b


class StepCounter:
    """Two-bit synchronous ripple-carry counter, held on the device."""
    def __init__(self, device):
        self.q = torch.zeros(2, device=device, dtype=torch.float32)

    def tick(self):
        q0, q1 = self.q.unbind()
        one = torch.ones_like(q0)
        self.q = torch.stack((CurvedBit.XOR(q0, one),
                              CurvedBit.XOR(q1, CurvedBit.AND(q0, one))))
        return self.q[0] + 2 * self.q[1]


def merge_mask(ids, groups, candidates, replacements):
    """Merge non-overlapping adjacent pairs, independently per group.

    candidates[i] marks the edge i -> i+1. Consecutive marked edges
    can overlap (e.g. a a a); keep the first, third, fifth, ...
    """
    if ids.numel() < 2:
        return ids, groups
    pos = torch.arange(candidates.numel(), device=ids.device)
    last_false = torch.cummax(
        torch.where(candidates, -torch.ones_like(pos), pos), dim=0
    ).values
    chosen = candidates & (((pos - last_false) % 2) == 1)
    new = ids.clone()
    new[:-1] = torch.where(chosen, replacements, ids[:-1])
    keep = torch.ones_like(ids, dtype=torch.bool)
    keep[1:] = ~chosen
    return new[keep], groups[keep]


class CudaBPE:
    def __init__(self, device, target_vocab):
        self.device = device
        self.base = target_vocab
        self.tokens = [bytes([i]) for i in range(256)]
        self.merges = []
        self.piece_to_id = {}
        self.piece_ids = None
        self.piece_offsets = None

    @staticmethod
    def pieces(text):
        return re.findall(r"\s+|[^\s]+", text)

    def _flatten(self, pieces):
        # Bytes and Unicode preprocessing necessarily start on the host.
        raw = [p.encode("utf-8") for p in pieces]
        lengths = tensor([len(p) for p in raw], self.device)
        raw_bytes = bytearray(b"".join(raw))
        ids = (torch.frombuffer(raw_bytes, dtype=torch.uint8)
               .to(device=self.device, dtype=torch.long)
               if raw_bytes else torch.empty(0, dtype=torch.long, device=self.device))
        groups = torch.repeat_interleave(
            torch.arange(len(raw), device=self.device), lengths,
            output_size=ids.numel()
        )
        return ids, groups

    def fit(self, texts, min_frequency=2):
        # Deduplicate text pieces on the host; count all occurrences on CUDA.
        occurrences = array("q")
        for text in texts:
            for piece in self.pieces(text):
                occurrences.append(self.piece_to_id.setdefault(piece, len(self.piece_to_id)))
        pieces = list(self.piece_to_id)
        weights = torch.bincount(tensor(occurrences, self.device), minlength=len(pieces))
        del occurrences
        ids, groups = self._flatten(pieces)
        print(f"BPE: {len(pieces):,} distinct pieces; {ids.numel():,} bytes")
        while len(self.tokens) < self.base and ids.numel() > 1:
            valid = groups[:-1] == groups[1:]
            keys = (ids[:-1] * self.base + ids[1:])[valid]
            if not keys.numel():
                break
            uniq, inv = torch.unique(keys, sorted=True, return_inverse=True)
            counts = torch.zeros_like(uniq)
            counts.scatter_add_(0, inv, weights[groups[:-1][valid]])
            best = counts.argmax()
            key, count = torch.stack((uniq[best], counts[best])).tolist()
            if count < min_frequency:
                break
            a, b = divmod(key, self.base)
            new_id = len(self.tokens)
            self.tokens.append(self.tokens[a] + self.tokens[b])
            self.merges.append((a, b, new_id))
            chosen = valid & (ids[:-1] == a) & (ids[1:] == b)
            ids, groups = merge_mask(
                ids, groups, chosen, torch.full_like(ids[:-1], new_id)
            )
            if new_id % 250 == 0:
                print(f"  vocabulary {new_id + 1:,}/{self.base:,}", flush=True)

        self.vocab = len(self.tokens)
        self.PAD, self.USER, self.ASSIST, self.END = range(self.vocab, self.vocab + 4)
        self.size = self.vocab + 4

        # Store the final learned encoding of every training piece on-device.
        lengths = torch.bincount(groups, minlength=len(pieces))
        lengths = torch.cat((lengths, torch.ones(4, dtype=torch.long, device=self.device)))
        self.piece_offsets = torch.cat((torch.zeros(1, dtype=torch.long, device=self.device),
                                       lengths.cumsum(0)))
        self.piece_ids = torch.cat((ids, tensor(range(self.vocab, self.size), self.device)))
        self.special_pieces = list(range(len(pieces), len(pieces) + 4))

        # Sparse merge lookup table for new prompts. Lowest merge ID = highest priority.
        if self.merges:
            m = tensor(self.merges, self.device)
            keys = m[:, 0] * self.base + m[:, 1]
            self.merge_keys, perm = keys.sort()
            self.merge_ids = m[:, 2][perm]
        else:
            self.merge_keys = torch.empty(0, dtype=torch.long, device=self.device)
            self.merge_ids = self.merge_keys
        print(f"BPE ready: {self.vocab:,} learned/base tokens + 4 control tokens.")

    def expand(self, piece_indices):
        """GPU CSR gather: convert training piece identifiers into BPE IDs."""
        p = tensor(piece_indices, self.device)
        if not p.numel():
            return p
        starts = self.piece_offsets[p]
        lens = self.piece_offsets[p + 1] - starts
        ends = lens.cumsum(0)
        total = int(ends[-1].item())
        row = torch.repeat_interleave(
            torch.arange(p.numel(), device=self.device), lens, output_size=total
        )
        within = torch.arange(total, device=self.device) - (ends - lens)[row]
        return self.piece_ids[starts[row] + within]

    def encode(self, text):
        """Apply learned BPE merges on-device, including unseen Unicode text."""
        pieces = self.pieces(text)
        if not pieces:
            return torch.empty(0, dtype=torch.long, device=self.device)
        if all(p in self.piece_to_id for p in pieces):
            return self.expand([self.piece_to_id[p] for p in pieces])
        ids, groups = self._flatten(pieces)
        if not self.merge_keys.numel():
            return ids
        sentinel = self.base
        while ids.numel() > 1:
            keys = ids[:-1] * self.base + ids[1:]
            idx = torch.searchsorted(self.merge_keys, keys)
            safe = idx.clamp(max=self.merge_keys.numel() - 1)
            valid = ((idx < self.merge_keys.numel()) &
                     (self.merge_keys[safe] == keys) &
                     (groups[:-1] == groups[1:]))
            ranks = torch.where(valid, self.merge_ids[safe], sentinel)
            if not bool(valid.any().item()):
                break
            best = torch.full((len(pieces),), sentinel, device=self.device, dtype=torch.long)
            best.scatter_reduce_(0, groups[:-1], ranks, reduce="amin", include_self=True)
            chosen = valid & (ranks == best[groups[:-1]])
            ids, groups = merge_mask(ids, groups, chosen, ranks)
        return ids

    def decode(self, ids):
        return b"".join(self.tokens[i] for i in ids.tolist()
                        if 0 <= i < self.vocab).decode("utf-8", errors="replace")


class SparsePromptIndex:
    """Original word-set Jaccard retrieval with GPU scoring."""
    def __init__(self, pairs, device):
        self.device = device
        self.word_ids = {}
        flat, lengths = array("q"), array("q")
        self.answers = []
        for p, r in pairs:
            pw = words(p)
            for w in pw:
                flat.append(self.word_ids.setdefault(w, len(self.word_ids)))
            lengths.append(len(pw))
            self.answers.append(r)
        self.terms = tensor(flat, device)
        self.lengths = tensor(lengths, device)
        self.rows = torch.repeat_interleave(
            torch.arange(len(pairs), device=device), self.lengths,
            output_size=len(flat)
        )

    def retrieve(self, prompt):
        pw = words(prompt)
        if not pw:
            return None
        ids = [self.word_ids[w] for w in pw if w in self.word_ids]
        if not ids:
            return None
        mask = torch.zeros(len(self.word_ids), dtype=torch.bool, device=self.device)
        mask[tensor(ids, self.device)] = True
        matches = torch.zeros_like(self.lengths)
        matches.scatter_add_(0, self.rows, mask[self.terms].long())
        scores = matches.float() / (self.lengths + len(pw) - matches).clamp_min(1)
        best = scores.argmax()
        if float(scores[best].item()) <= 0.15:
            return None
        return self.answers[int(best.item())]


class SparseContexts:
    """Exact suffix trie and compact count tables; no context hashes.

    At order k an edge (suffix_row, older_token) uniquely identifies
    a k-token context. Edges and count keys are sorted CUDA int64s.
    Memory grows with observed contexts, not vocab**order.
    """
    def __init__(self, tokenizer, order):
        self.bpe, self.order = tokenizer, order
        self.device, self.size = tokenizer.device, tokenizer.size
        self.edges, self.rows = [], []

    def fit(self, pairs):
        b = self.bpe
        pp, pu, pa, pe = b.special_pieces
        # Only piece identifiers are assembled in Python; token expansion is GPU.
        pieces = array("q")
        for prompt, answer in pairs:
            pieces.extend([pp] * self.order + [pu])
            pieces.extend(b.piece_to_id[p] for p in b.pieces(prompt))
            pieces.append(pa)
            pieces.extend(b.piece_to_id[p] for p in b.pieces(answer))
            pieces.append(pe)
        stream = b.expand(pieces)
        del pieces
        positions = (stream != b.PAD).nonzero(as_tuple=True)[0]
        targets = stream[positions]
        row = torch.zeros_like(targets)
        nrows = 1
        allow = (targets < b.vocab) | (targets == b.END)
        print(f"Training: {targets.numel():,} token events")
        for k in range(self.order + 1):
            if k:
                # Add the next older token to the exact suffix identifier.
                older = stream[positions - k]
                if nrows > (2**63 - 1) // self.size:
                    raise OverflowError("Context keys exceed 64-bit range.")
                keys = row * self.size + older
                edges, row = torch.unique(keys, sorted=True, return_inverse=True)
                self.edges.append(edges)
                nrows = edges.numel()
                del keys, older
            if nrows > (2**63 - 1) // self.size:
                raise OverflowError("Count keys exceed 64-bit range.")
            keys = row[allow] * self.size + targets[allow]
            unique, counts = torch.unique(keys, sorted=True, return_counts=True)
            row_ids = torch.div(unique, self.size, rounding_mode="floor")
            cols = unique.remainder(self.size)
            lengths = torch.bincount(row_ids, minlength=nrows)
            offsets = torch.cat((torch.zeros(1, dtype=torch.long, device=self.device),
                                 lengths.cumsum(0)))
            # The original instruction weight is 3 for every training event.
            self.rows.append((offsets, cols, (counts.float() * 3).log()))
            print(f"  order {k}: {nrows:,} contexts; {cols.numel():,} transitions", flush=True)
            del keys, unique, counts, row_ids, lengths

    def candidates(self, ctx):
        row = torch.zeros((), dtype=torch.long, device=self.device)
        best = self._row(0, row)
        for k, edges in enumerate(self.edges, 1):
            if k > ctx.numel() or not edges.numel():
                break
            key = row * self.size + ctx[-k]
            idx = torch.searchsorted(edges, key)
            safe = idx.clamp(max=edges.numel() - 1)
            if not bool(((idx < edges.numel()) & (edges[safe] == key)).item()):
                break
            row = idx
            candidate = self._row(k, row)
            if candidate[0].numel():
                best = candidate
        return best

    def _row(self, order, row):
        offsets, cols, logs = self.rows[order]
        # Sparse tensor slicing requires host-side scalar bounds in PyTorch.
        lo, hi = offsets[row + torch.arange(2, device=self.device)].tolist()
        return cols[lo:hi], logs[lo:hi]


class MarkovianReason:
    """Constant-size device memory; confidence is not factual verification."""
    def __init__(self, device, retention=0.9, threshold=0.6):
        self.device = device
        self.retention = retention
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.memory = torch.zeros((), device=self.device)
        self.events = 0
        self.verification = None

    def observe(self, probability):
        self.memory.mul_(self.retention).add_(probability, alpha=1-self.retention)
        self.events += 1
        # New generated material has not been independently verified.
        self.verification = None

    def report(self):
        m = float(self.memory.item())
        accepted = m >= self.threshold
        status = ('persistent confidence; unverified' if accepted else
                  'below acceptance threshold')
        if self.verification is not None:
            status += '; external report: ' + ('supported' if self.verification else 'rejected')
        return f'MMR | memory={m:.6f} | accepted={int(accepted)} | events={self.events} | {status}'


class InstructLM:
    def __init__(self, bpe, order=5, curvature=1.7):
        self.bpe = bpe
        self.n = order
        self.curvature = curvature
        self.device = bpe.device
        # Keep the original special-token high-bit convention.
        width = max(9, (bpe.vocab - 1).bit_length() + 1)
        ids = torch.arange(bpe.size, device=self.device, dtype=torch.long)
        values = torch.where(ids < bpe.vocab, ids, (1 << (width - 1)) + ids - bpe.vocab)
        shifts = torch.arange(width, device=self.device)
        bits = ((values[:, None] >> shifts) & 1).float()
        self.bits = CurvedBit.out((bits + bits.roll(-1, dims=1)) * (math.pi / 2))
        self.table = SparseContexts(bpe, order)
        self.reason = MarkovianReason(self.device)

    def finetune(self, pairs):
        self.table.fit(pairs)
        self.index = SparsePromptIndex(pairs, self.device)

    def _sample(self, ctx, temp, phase):
        candidates, log_counts = self.table.candidates(ctx)
        if not candidates.numel():
            return torch.full((1,), self.bpe.END, dtype=torch.long, device=self.device)
        context = self.bits[ctx].mean(dim=0)
        candidate_bits = self.bits[candidates]
        activation = CurvedBit.out(phase * (math.pi / 2))
        agree = CurvedBit.NOT(CurvedBit.XOR(context, candidate_bits)).mean(dim=1)
        gate = CurvedBit.OR(CurvedBit.AND(activation, agree),
                            CurvedBit.AND(1 - activation, 1 - agree))
        t = temp * (1 + 0.25 * activation)
        logits = (log_counts + self.curvature * gate) / t
        probs = torch.softmax(logits, dim=0)
        selected = torch.multinomial(probs, 1)
        self.reason.observe(probs[selected].squeeze(0))
        return candidates[selected]

    @torch.no_grad()
    def chat(self, prompt, max_tokens=512, temp=0.7, seed_words=3):
        b = self.bpe
        self.reason.verification = None
        prompt = norm(prompt)
        hit = self.index.retrieve(prompt) if seed_words else None
        seed = b.encode(" ".join(hit.split()[:seed_words])) if hit else tensor([], self.device)
        seed = seed[:max_tokens]
        reply = torch.empty(max_tokens, dtype=torch.long, device=self.device)
        length = seed.numel()
        reply[:length] = seed
        ctx = torch.cat((torch.full((self.n,), b.PAD, device=self.device, dtype=torch.long),
                         tensor([b.USER], self.device), b.encode(prompt),
                         tensor([b.ASSIST], self.device), seed))[-self.n:]
        clock = StepCounter(self.device)
        while length < max_tokens:
            phase = clock.tick()
            token = self._sample(ctx, temp, phase)
            if int(token.item()) == b.END:
                break
            reply[length:length+1] = token
            length += 1
            ctx = torch.cat((ctx[1:], token))
        return b.decode(reply[:length])


@torch.no_grad()
def self_test(device):
    # Repeated equal-symbol merges must not overlap or cross piece boundaries.
    ids = tensor([97, 97, 97, 97, 97, 97, 97], device)
    groups = tensor([0, 0, 0, 0, 0, 1, 1], device)
    valid = groups[:-1] == groups[1:]
    merged, g = merge_mask(ids, groups, valid, torch.full_like(ids[:-1], 256))
    assert merged.tolist() == [256, 256, 97, 256]
    assert g.tolist() == [0, 0, 0, 1]
    clock = StepCounter(device)
    assert [int(clock.tick().item()) for _ in range(4)] == [1, 2, 3, 0]
    bpe = CudaBPE(device, 320)
    bpe.fit(t for pair in SEED_PAIRS for t in pair)
    for sample in ("hello", "hello café 🌍", "aaaaaa", "  X\nY"):
        assert bpe.decode(bpe.encode(sample)) == sample
    model = InstructLM(bpe, 5, 1.7)
    model.finetune(SEED_PAIRS)
    assert model.bits.device == device or model.bits.device.type == device.type
    assert model.index.retrieve("hello") == SEED_PAIRS[0][1]
    # Verify exact order-five counts against a separate host reference.
    from collections import Counter
    expected = Counter()
    for prompt, answer in SEED_PAIRS:
        ids = ([bpe.PAD] * 5 + [bpe.USER] + bpe.encode(prompt).tolist()
               + [bpe.ASSIST] + bpe.encode(answer).tolist() + [bpe.END])
        for i in range(5, len(ids)):
            if ids[i] < bpe.vocab or ids[i] == bpe.END:
                expected[(tuple(ids[i-5:i]), ids[i])] += 3
    for context, _ in expected:
        cols, logs = model.table.candidates(tensor(context, device))
        actual = dict(zip(cols.tolist(), logs.exp().round().long().tolist()))
        want = {t: n for (c, t), n in expected.items() if c == context}
        assert actual == want, (context, actual, want)
    print("Sample:", model.chat("hello", max_tokens=32))
    reason = MarkovianReason(device, 0.9, 0.6)
    for _ in range(20):
        reason.observe(torch.tensor(0.8, device=device))
    assert abs(reason.memory.item() - 0.8*(1-0.9**20)) < 1e-6
    reason.reset()
    assert reason.memory.item() == 0
    print("Self-test passed on", device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="alpaca_gpt4_data.json")
    p.add_argument("--vocab", type=int, default=18000)
    p.add_argument("--limit", type=int, default=1000000)
    p.add_argument("--order", type=int, default=5)
    p.add_argument("--curvature", type=float, default=1.7)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--seed-words", type=int, default=3)
    p.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu for diagnostics")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", help="Generate once and exit")
    p.add_argument("--demo", action="store_true", help="Use built-in demo pairs only")
    p.add_argument("--inspect-dataset", action="store_true", help="Check dataset loading without training")
    p.add_argument("--self-test", action="store_true", help="Test small BPE, gates and context model")
    p.add_argument("--retention", type=float, default=0.9)
    p.add_argument("--threshold", type=float, default=0.6)
    args = p.parse_args()
    if not (0 <= args.retention < 1 and 0 < args.threshold <= 1):
        p.error("Require 0 <= retention < 1 and 0 < threshold <= 1")
    if (args.vocab < 256 or args.vocab > 1000000 or args.order < 1 or
        args.temperature <= 0 or args.max_tokens < 1 or args.limit < 1 or
        args.seed_words < 0 or not math.isfinite(args.curvature) or
        not math.isfinite(args.temperature)):
        p.error("Invalid vocabulary, order, temperature, curvature or token/record limit.")
    if args.inspect_dataset:
        try:
            pairs = load_pairs(args.dataset, args.limit, args.demo)
        except (OSError, ValueError, UnicodeError) as e:
            p.error(str(e))
        print(f"Dataset check passed: {len(pairs):,} instruction pairs.")
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            p.error("CUDA is not available. Install a CUDA-enabled PyTorch build and NVIDIA driver.")
        print("CUDA:", torch.cuda.get_device_name(device))
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "cpu":
        print("CPU diagnostic mode (not CUDA).")
    else:
        p.error("Choose cuda or cpu.")
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    if args.self_test:
        self_test(device)
        return
    try:
        pairs = load_pairs(args.dataset, args.limit, args.demo)
    except (OSError, ValueError, UnicodeError) as e:
        p.error(str(e))
    print(f"Loaded {len(pairs):,} instruction pairs.")
    try:
        with torch.no_grad():
            bpe = CudaBPE(device, args.vocab)
            bpe.fit(t for pair in pairs for t in pair)
            model = InstructLM(bpe, args.order, args.curvature)
            model.finetune(pairs)
            model.reason = MarkovianReason(device, args.retention, args.threshold)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            print(f"GPU peak allocation: {torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB")
        print(f"Ready in {time.perf_counter()-start:.2f}s.")
        def answer(prompt):
            t0 = time.perf_counter()
            result = model.chat(prompt, args.max_tokens, args.temperature, args.seed_words)
            print("ASSISTANT:", result)
            print(model.reason.report())
            print(f"Generation time: {time.perf_counter()-t0:.3f}s")
        if args.prompt is not None:
            answer(args.prompt)
            return
        while True:
            try:
                prompt = input("USER: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt:
                break
            if prompt == "/reason":
                print(model.reason.report())
                continue
            if prompt == "/resetreason":
                model.reason.reset()
                print(model.reason.report())
                continue
            if prompt in ("/verify 0", "/verify 1"):
                model.reason.verification = prompt.endswith("1")
                print(model.reason.report())
                continue
            answer(prompt)
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("CUDA memory exhausted. Reduce --limit, --order or --vocab and retry.")


if __name__ == "__main__":
    main()
