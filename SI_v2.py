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
import os

# Prevent the multiprocess ResourceTracker shutdown traceback on Python 3.12.
os.environ.setdefault("MULTIPROCESSING_START_METHOD", "spawn")

import re
import math
import struct
import random
import argparse
from collections import Counter, defaultdict

U, A, END = "<|user|>\n", "<|assistant|>\n", "<|end|>"

PRETOK = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+"""
)

def disable_broken_resource_tracker():
    """
    Python 3.12 + multiprocess can raise this during interpreter shutdown:

        AttributeError: '_thread.RLock' object has no attribute '_recursion_count'

    The error comes from multiprocess.resource_tracker.ResourceTracker.__del__,
    not from vocabpack_instruct.py. Disable only that cleanup hook.
    """
    try:
        import multiprocess.resource_tracker as resource_tracker
        resource_tracker.ResourceTracker.__del__ = lambda self: None
    except Exception:
        pass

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


# ---- UTF-8-safe byte-level BPE -------------------------------------------------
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


def is_valid_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def utf8_merge_is_safe(left: bytes, right: bytes) -> bool:
    """
    A byte-pair merge is safe when it cannot create or preserve a partial
    multi-byte UTF-8 sequence. We require both sides to be complete UTF-8
    strings, or the combined pair to be a complete UTF-8 string.
    """
    if is_valid_utf8(left) and is_valid_utf8(right):
        return True
    return is_valid_utf8(left + right)


class BPE:
    def __init__(self, merges):
        self.merges = [tuple(int(x) for x in m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}

        self.tok_bytes = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.tok_bytes.append(self.tok_bytes[a] + self.tok_bytes[b])

        self.cache = {}

    @property
    def size(self):
        return len(self.tok_bytes)

    @staticmethod
    def train(text, n_merges):
        # Training on a representative sample keeps memory and time manageable.
        if len(text) > 8_000_000:
            step = len(text) // 8
            text = "".join(
                text[i * step:i * step + 1_000_000]
                for i in range(8)
            )

        counts = Counter(PRETOK.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]
        freq = list(counts.values())

        pair_counts = defaultdict(int)
        pair_locations = defaultdict(set)

        for word_index, word in enumerate(words):
            word_frequency = freq[word_index]
            for pair in zip(word, word[1:]):
                pair_counts[pair] += word_frequency
                pair_locations[pair].add(word_index)

        merges = []

        for merge_number in range(n_merges):
            if not pair_counts:
                break

            # Select the most frequent pair whose resulting bytes remain UTF-8 safe.
            best = None
            best_count = 0

            for pair, count in pair_counts.items():
                if count <= best_count:
                    continue

                left = BPE._bytes_for_token(pair[0], merges)
                right = BPE._bytes_for_token(pair[1], merges)

                if not utf8_merge_is_safe(left, right):
                    continue

                best = pair
                best_count = count

            if best is None or best_count < 2:
                break

            new_token = 256 + merge_number
            merges.append(best)

            touched = set()

            for word_index in list(pair_locations.pop(best, ())):
                word = words[word_index]
                frequency = freq[word_index]

                old_pairs = list(zip(word, word[1:]))
                for pair in old_pairs:
                    pair_counts[pair] -= frequency
                touched.update(old_pairs)

                word = merge_word(word, best[0], best[1], new_token)
                words[word_index] = word

                for pair in zip(word, word[1:]):
                    pair_counts[pair] += frequency
                    pair_locations[pair].add(word_index)
                    touched.add(pair)

            for pair in touched:
                if pair_counts.get(pair, 0) <= 0:
                    pair_counts.pop(pair, None)

        return BPE(merges)

    @staticmethod
    def _bytes_for_token(token_id, merges):
        if token_id < 256:
            return bytes([token_id])

        a, b = merges[token_id - 256]
        return BPE._bytes_for_token(a, merges) + BPE._bytes_for_token(b, merges)

    def _encode_chunk(self, chunk):
        cached = self.cache.get(chunk)
        if cached is not None:
            return cached

        tokens = list(chunk.encode("utf-8"))

        while len(tokens) > 1:
            best_rank = 1 << 30
            best_pair = None

            for pair in zip(tokens, tokens[1:]):
                rank = self.rank.get(pair, 1 << 30)
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            tokens = merge_word(
                tokens,
                best_pair[0],
                best_pair[1],
                256 + best_rank,
            )

        result = tuple(tokens)

        if len(self.cache) > 400_000:
            self.cache.clear()

        self.cache[chunk] = result
        return result

    def encode(self, text):
        ids = []
        for chunk in PRETOK.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        data = b"".join(self.tok_bytes[token_id] for token_id in ids)

        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "BPE decode produced invalid UTF-8. "
                "This indicates a merge crossed a UTF-8 character boundary."
            ) from exc


# ---- delta gaps + varint -------------------------------------------------------
def encode_positions(positions):
    output = bytearray()
    previous = 0

    for position in positions:
        delta = position - previous
        previous = position

        while delta >= 0x80:
            output.append((delta & 0x7F) | 0x80)
            delta >>= 7

        output.append(delta)

    return bytes(output)


def decode_positions(blob):
    positions = []
    current = 0
    shift = 0
    accumulated = 0

    for byte in blob:
        current |= (byte & 0x7F) << shift

        if byte & 0x80:
            shift += 7
        else:
            accumulated += current
            positions.append(accumulated)
            current = 0
            shift = 0

    return positions


MAGIC = b"VPK3"


class PackedIndex:
    def __init__(self, bpe, vocab, blobs, n_tokens):
        self.bpe = bpe
        self.vocab = vocab
        self.blobs = blobs
        self.n_tokens = n_tokens
        self.lookup = {token: index for index, token in enumerate(vocab)}

    @classmethod
    def build(cls, text, vocab_size=2048):
        bpe = BPE.train(text, max(0, vocab_size - 256))
        ids = bpe.encode(text)

        positions = {}
        for position, token in enumerate(ids):
            positions.setdefault(token, []).append(position)

        vocab = sorted(
            positions,
            key=lambda token: (-len(positions[token]), token),
        )

        return cls(
            bpe,
            vocab,
            [encode_positions(positions[token]) for token in vocab],
            len(ids),
        )

    def reconstruct_ids(self):
        sequence = [-1] * self.n_tokens

        for vocab_index, blob in enumerate(self.blobs):
            for position in decode_positions(blob):
                sequence[position] = vocab_index

        return sequence

    def reconstruct_tokens(self):
        return [self.vocab[index] for index in self.reconstruct_ids()]

    def reconstruct_text(self):
        return self.bpe.decode(self.reconstruct_tokens())

    def save(self, path):
        with open(path, "wb") as file:
            file.write(
                MAGIC
                + struct.pack(
                    ">III",
                    self.n_tokens,
                    len(self.bpe.merges),
                    len(self.vocab),
                )
            )

            for a, b in self.bpe.merges:
                file.write(struct.pack(">II", a, b))

            for token, blob in zip(self.vocab, self.blobs):
                file.write(struct.pack(">II", token, len(blob)) + blob)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as file:
            if file.read(4) != MAGIC:
                raise ValueError("not a vocabpack (BPE) file")

            n_tokens, n_merges, n_vocab = struct.unpack(">III", file.read(12))

            merges = [
                struct.unpack(">II", file.read(8))
                for _ in range(n_merges)
            ]

            vocab = []
            blobs = []

            for _ in range(n_vocab):
                token, blob_length = struct.unpack(">II", file.read(8))
                vocab.append(token)
                blobs.append(file.read(blob_length))

        return cls(BPE(merges), vocab, blobs, n_tokens)

    def packed_size(self):
        return sum(len(blob) for blob in self.blobs)


class InstructGenerator:
    def __init__(self, index, order=6):
        self.index = index
        self.order = max(1, order)
        self.sequence = index.reconstruct_ids()
        self._position_cache = {}

    def _positions(self, vocab_index):
        if vocab_index not in self._position_cache:
            if len(self._position_cache) > 2000:
                self._position_cache.clear()

            self._position_cache[vocab_index] = decode_positions(
                self.index.blobs[vocab_index]
            )

        return self._position_cache[vocab_index]

    def _next_counts(self, context):
        sequence_length = len(self.sequence)

        for order in range(min(self.order, len(context)), 0, -1):
            tail = context[-order:]

            # Anchor on the rarest context token; its position list is smallest.
            anchor = min(
                range(order),
                key=lambda i: len(self.index.blobs[tail[i]]),
            )

            counts = Counter()

            for position in self._positions(tail[anchor]):
                start = position - anchor
                end = start + order

                if start >= 0 and end < sequence_length:
                    if self.sequence[start:end] == tail:
                        counts[self.sequence[end]] += 1

            if counts:
                return counts

        return Counter()

    def respond(
        self,
        instruction,
        n=300,
        temperature=0.8,
        seed=None,
        bias=2.0,
    ):
        rng = random.Random(seed)

        prompt = f"{U}{instruction.strip()}\n{A}"
        prompt_ids = self.index.bpe.encode(prompt)

        context = [
            self.index.lookup[token]
            for token in prompt_ids
            if token in self.index.lookup
        ]

        topic = {
            self.index.lookup[token]
            for token in self.index.bpe.encode(instruction)
            if token in self.index.lookup
        }

        response_tokens = []

        for _ in range(n):
            counts = self._next_counts(context)

            if not counts:
                context = [rng.choice(self.sequence)]
                continue

            candidates, raw_counts = zip(*counts.items())

            inverse_temperature = 1.0 / max(temperature, 1e-6)
            weights = [
                (count ** inverse_temperature)
                * (bias if candidate in topic else 1.0)
                for candidate, count in zip(candidates, raw_counts)
            ]

            next_token = rng.choices(candidates, weights=weights)[0]

            context.append(next_token)
            response_tokens.append(self.index.vocab[next_token])

            recent_text = self.index.bpe.decode(response_tokens[-16:])
            if END in recent_text:
                break

        text = self.index.bpe.decode(response_tokens)
        return text.split(END)[0].strip()

def load_hf_text(name, split="train", max_examples=20000):
    from datasets import load_dataset

    disable_broken_resource_tracker()

    ds = load_dataset(name, split=split)

    if max_examples and len(ds) > max_examples:
        ds = ds.shuffle(seed=0).select(range(max_examples))

    return "".join(format_example(r) for r in ds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset",
        nargs="?",
        help="optional local text file already in chat format",
    )
    parser.add_argument(
        "--hf",
        default="WizardLM/WizardLM_evol_instruct_V2_196k",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-examples", type=int, default=20000)
    parser.add_argument("--save")
    parser.add_argument("--load")
    parser.add_argument("--ask", default="")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--n", type=int, default=900)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--bias", type=float, default=2.0)

    args = parser.parse_args()

    if args.load:
        index = PackedIndex.load(args.load)
    else:
        if args.dataset:
            with open(args.dataset, encoding="utf-8") as file:
                text = file.read()
        else:
            text = load_hf_text(
                args.hf,
                args.split,
                args.max_examples,
            )

        index = PackedIndex.build(text, args.vocab)

        roundtrip_ok = index.reconstruct_text() == text

        if args.save:
            index.save(args.save)

        print(
            f"[ok] {len(text):,} chars -> {index.n_tokens:,} BPE tokens "
            f"({len(text) / max(index.n_tokens, 1):.2f} chars/token), "
            f"{len(index.vocab)} used of {index.bpe.size}"
        )
        print(
            f"     packed positions = {index.packed_size():,} bytes "
            f"(vs {index.n_tokens * 4:,} as int32)"
        )
        print(f"     exact text roundtrip: {roundtrip_ok}")

    generator = InstructGenerator(index, args.order)

    if args.ask:
        print(
            generator.respond(
                args.ask,
                args.n,
                args.temp,
                args.seed,
                args.bias,
            )
        )

    if args.chat:
        while True:
            try:
                question = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if question:
                print("bot>", generator.respond(question))


if __name__ == "__main__":
    main()
