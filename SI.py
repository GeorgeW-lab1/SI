
import argparse
import json
import math
import random
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer, models, trainers
from tokenizers import pre_tokenizers, decoders
from tqdm import tqdm


PAD = "<PAD>"
UNK = "<UNK>"
BOS = "<BOS>"
EOS = "<EOS>"
INST = "<INST>"
RESP = "<RESP>"

SPECIAL = [PAD, UNK, BOS, EOS, INST, RESP]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_alpaca(path):

    with open(path, encoding="utf-8-sig") as f:
        if path.endswith(".jsonl"):
            data = [
                json.loads(x)
                for x in f if x.strip()
            ]
        else:
            data = json.load(f)

    if isinstance(data, dict):
        data = data.get("data", data.get("train", [data]))

    records = []

    for row in data:

        if not isinstance(row, dict):
            continue

        q = str(row.get("instruction", ""))
        extra = str(row.get("input", ""))

        if extra.strip():
            q += "\n" + extra

        a = str(row.get("output", row.get("response", "")))

        if q.strip() and a.strip():
            records.append((q, a))

    return records


def build_tokenizer(records, raw, vocab_size):

    tokenizer = Tokenizer(
        models.BPE(unk_token=UNK)
    )

    tokenizer.pre_tokenizer = (
        pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )
    )

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )

    def iterator():

        for q, a in records:
            yield q
            yield a

        for i in range(0, len(raw), 65536):
            yield raw[i:i+65536]

    tokenizer.train_from_iterator(
        iterator(),
        trainer=trainer
    )

    return tokenizer


def encode(tokenizer, text):
    return tokenizer.encode(text).ids


def frequency_offsets(tokenizer, records, raw):

    vocab = tokenizer.get_vocab_size()

    a = torch.full((vocab,), 0.1)
    u = torch.full((vocab,), 0.1)

    print("Measuring Alpaca frequencies...")

    for q, response in tqdm(records):

        ids = encode(tokenizer, response)

        for idx, count in Counter(ids).items():
            a[idx] += count

    print("Measuring unstructured frequencies...")

    for start in tqdm(range(0, len(raw), 65536)):

        ids = encode(
            tokenizer,
            raw[start:start+65536]
        )

        for idx, count in Counter(ids).items():
            u[idx] += count

    pa = a / a.sum()
    pu = u / u.sum()

    offset = torch.tanh(
        torch.log(pu / pa) / 3.0
    )

    for token in SPECIAL:
        offset[tokenizer.token_to_id(token)] = 0

    return offset


class InstructionDataset(Dataset):

    def __init__(
        self,
        records,
        tokenizer,
        length=256,
        instruction_length=96
    ):

        self.records = records
        self.tokenizer = tokenizer
        self.length = length
        self.instruction_length = instruction_length

        self.pad = tokenizer.token_to_id(PAD)
        self.bos = tokenizer.token_to_id(BOS)
        self.eos = tokenizer.token_to_id(EOS)
        self.inst = tokenizer.token_to_id(INST)
        self.resp = tokenizer.token_to_id(RESP)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        q, a = self.records[index]

        qids = encode(
            self.tokenizer, q
        )[:self.instruction_length]

        aids = encode(
            self.tokenizer, a
        )

        prefix = [
            self.bos,
            self.inst
        ] + qids + [self.resp]

        available = self.length - len(prefix)

        truncated = len(aids) >= available

        if truncated:
            answer = aids[:available]
        else:
            answer = aids + [self.eos]

        seq = prefix + answer

        labels = (
            [-100] * len(prefix) + answer
        )

        padding = self.length - len(seq)

        seq += [self.pad] * padding
        labels += [-100] * padding

        instruction = qids + [
            self.pad
        ] * (
            self.instruction_length - len(qids)
        )

        return (
            torch.tensor(seq[:-1]),
            torch.tensor(labels[1:]),
            torch.tensor(instruction)
        )


class RawDataset(Dataset):

    def __init__(
        self,
        raw,
        tokenizer,
        length=256,
        instruction_length=96
    ):

        self.ids = encode(tokenizer, raw)
        self.length = length
        self.instruction_length = instruction_length
        self.pad = tokenizer.token_to_id(PAD)

    def __len__(self):

        return max(
            0,
            (len(self.ids) - 1) // self.length
        )

    def __getitem__(self, index):

        start = index * self.length

        seq = self.ids[
            start:start+self.length+1
        ]

        return (
            torch.tensor(seq[:-1]),
            torch.tensor(seq[1:]),
            torch.full(
                (self.instruction_length,),
                self.pad,
                dtype=torch.long
            )
        )


class FrequencyInstructionModel(nn.Module):

    def __init__(
        self,
        vocab,
        pad,
        offset,
        dim=192,
        heads=6,
        layers=4,
        length=256,
        instruction_length=96
    ):

        super().__init__()

        self.pad = pad
        self.length = length
        self.instruction_length = instruction_length

        self.config = dict(
            vocab=vocab,
            pad=pad,
            dim=dim,
            heads=heads,
            layers=layers,
            length=length,
            instruction_length=instruction_length
        )

        self.embedding = nn.Embedding(
            vocab, dim, padding_idx=pad
        )

        self.position = nn.Embedding(
            length, dim
        )

        self.instruction_position = nn.Embedding(
            instruction_length, dim
        )

        # Bidirectional instruction encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True
        )

        self.instruction_encoder = (
            nn.TransformerEncoder(
                encoder_layer,
                num_layers=2,
                enable_nested_tensor=False
            )
        )

        # Causal decoder with instruction cross-attention
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=layers
        )

        self.correlation_gate = nn.Linear(
            dim, vocab
        )

        self.context_gate = nn.Linear(
            dim, 1
        )

        self.output = nn.Linear(
            dim, vocab, bias=False
        )

        self.norm = nn.LayerNorm(dim)

        # Tie input and output embeddings
        self.output.weight = self.embedding.weight

        # Frequency offset measured from actual corpora
        self.register_buffer(
            "frequency_offset",
            offset.clone()
        )

        # Learned modulation strength
        self.alpha = nn.Parameter(
            torch.tensor(1.0)
        )

        self.null_instruction = nn.Parameter(
            torch.zeros(1, 1, dim)
        )

    def encode_instruction(self, instruction):

        batch, size = instruction.shape

        mask = instruction.eq(self.pad)

        pos = torch.arange(
            size, device=instruction.device
        )

        x = (
            self.embedding(instruction) +
            self.instruction_position(pos)[None]
        )

        # Raw-text training has no instruction.
        # Supply a learned null instruction to avoid NaNs.
        null = self.null_instruction.expand(
            batch, -1, -1
        )

        x = torch.cat([null, x], dim=1)

        null_mask = torch.zeros(
            batch, 1,
            dtype=torch.bool,
            device=x.device
        )

        mask = torch.cat(
            [null_mask, mask],
            dim=1
        )

        memory = self.instruction_encoder(
            x,
            src_key_padding_mask=mask
        )

        valid = (~mask).unsqueeze(-1)

        pooled = (
            (memory * valid).sum(dim=1) /
            valid.sum(dim=1).clamp_min(1)
        )

        return memory, mask, pooled

    def forward(
        self,
        tokens,
        instruction,
        modulation=1.0
    ):

        batch, length = tokens.shape

        memory, memory_mask, intent = (
            self.encode_instruction(instruction)
        )

        pos = torch.arange(
            length, device=tokens.device
        )

        x = (
            self.embedding(tokens) +
            self.position(pos)[None]
        )

        causal = torch.triu(
            torch.ones(
                length, length,
                dtype=torch.bool,
                device=tokens.device
            ),
            diagonal=1
        )

        h = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tokens.eq(self.pad),
            memory_key_padding_mask=memory_mask
        )

        h = self.norm(h)

        # Learn instruction-to-vocabulary correlation.
        correlation = torch.sigmoid(
            self.correlation_gate(intent)
        )

        # Weakly correlated vocabulary.
        noncorrelation = 1.0 - correlation

        # Instruction-conditioned frequency offset.
        offset = (
            noncorrelation *
            self.frequency_offset[None]
        )

        # Dynamically modulate every decoder position.
        carrier = torch.sigmoid(
            self.context_gate(h)
        )

        strength = F.softplus(self.alpha)

        signal = (
            strength *
            modulation *
            carrier *
            offset[:, None, :]
        )

        logits = self.output(h) + signal

        return logits


def train_stage(
    model,
    dataset,
    epochs,
    batch_size,
    lr,
    stage
):

    if len(dataset) == 0:
        print("Skipping empty dataset:", stage)
        return

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.01
    )

    model.train()

    for epoch in range(epochs):

        total = 0.0
        steps = 0

        progress = tqdm(
            loader,
            desc=f"{stage} {epoch+1}/{epochs}"
        )

        for x, y, instruction in progress:

            x = x.to(DEVICE)
            y = y.to(DEVICE)
            instruction = instruction.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x, instruction)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=-100
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total += loss.item()
            steps += 1

            progress.set_postfix(
                loss=f"{total / steps:.4f}",
                alpha=f"{F.softplus(model.alpha).item():.3f}"
            )


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt,
    max_new=180,
    min_new=32,
    temperature=0.7,
    top_k=40,
    modulation=1.0
):

    model.eval()

    pad = tokenizer.token_to_id(PAD)
    eos = tokenizer.token_to_id(EOS)
    bos = tokenizer.token_to_id(BOS)
    inst = tokenizer.token_to_id(INST)
    resp = tokenizer.token_to_id(RESP)
    unk = tokenizer.token_to_id(UNK)

    qids = encode(
        tokenizer, prompt
    )[:model.instruction_length]

    instruction = qids + [
        pad
    ] * (
        model.instruction_length - len(qids)
    )

    instruction = torch.tensor(
        [instruction],
        device=DEVICE
    )

    prefix = [bos, inst] + qids + [resp]

    generated = []

    for step in range(max_new):

        seq = (
            prefix + generated
        )[-model.length:]

        x = torch.tensor(
            [seq], device=DEVICE
        )

        logits = model(
            x,
            instruction,
            modulation=modulation
        )[0, -1].clone()

        # Suppress control tokens.
        for idx in [pad, bos, inst, resp, unk]:
            logits[idx] = -torch.inf

        # Prevent premature termination.
        if step < min_new:
            logits[eos] = -torch.inf

        # Repetition penalty
        for idx in set(generated[-48:]):

            if logits[idx] > 0:
                logits[idx] /= 1.15
            else:
                logits[idx] *= 1.15

        # Block repeated trigrams.
        if len(generated) >= 2:

            pair = generated[-2:]

            for i in range(len(generated)-2):

                if generated[i:i+2] == pair:
                    logits[generated[i+2]] = -torch.inf

        logits /= max(temperature, 0.01)

        k = min(top_k, logits.numel())

        values, indices = torch.topk(
            logits, k
        )

        probs = torch.softmax(
            values, dim=-1
        )

        idx = indices[
            torch.multinomial(probs, 1)
        ].item()

        if idx == eos:
            break

        generated.append(idx)

    return tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()


def save_model(model, tokenizer, path):

    torch.save(
        {
            "config": model.config,
            "state": model.state_dict(),
            "tokenizer": tokenizer.to_str()
        },
        path
    )

    print("Saved model:", path)


def load_model(path):

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    tokenizer = Tokenizer.from_str(
        checkpoint["tokenizer"]
    )

    model = FrequencyInstructionModel(
        **checkpoint["config"],
        offset=checkpoint["state"]["frequency_offset"]
    )

    model.load_state_dict(
        checkpoint["state"]
    )

    return model.to(DEVICE), tokenizer


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--alpaca")
    parser.add_argument("--raw")
    parser.add_argument("--save", default="instruction.pt")
    parser.add_argument("--load")

    parser.add_argument("--vocab", type=int, default=16000)
    parser.add_argument("--dim", type=int, default=192)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--length", type=int, default=256)

    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--pretrain", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)

    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--modulation", type=float, default=1.0)

    parser.add_argument("--min-new", type=int, default=32)
    parser.add_argument("--max-new", type=int, default=180)
    parser.add_argument("--top-k", type=int, default=40)

    args = parser.parse_args()

    print("Device:", DEVICE)

    if args.length < 100:
        parser.error("--length must be at least 100")

    if args.dim % args.heads:
        parser.error("--dim must be divisible by --heads")

    if args.top_k < 1:
        parser.error("--top-k must be positive")

    if args.load:

        model, tokenizer = load_model(args.load)

    else:

        if not args.alpaca or not args.raw:
            parser.error("Supply --alpaca and --raw")

        records = load_alpaca(args.alpaca)

        if not records:
            raise ValueError("No valid instruction pairs.")

        with open(
            args.raw,
            encoding="utf-8-sig"
        ) as f:
            raw = f.read()

        if not raw.strip():
            raise ValueError("Raw corpus is empty.")

        print("Instructions:", len(records))
        print("Building BPE tokenizer...")

        tokenizer = build_tokenizer(
            records,
            raw,
            args.vocab
        )

        offset = frequency_offsets(
            tokenizer,
            records,
            raw
        )

        model = FrequencyInstructionModel(
            vocab=tokenizer.get_vocab_size(),
            pad=tokenizer.token_to_id(PAD),
            offset=offset,
            dim=args.dim,
            heads=args.heads,
            layers=args.layers,
            length=args.length
        ).to(DEVICE)

        parameters = sum(
            p.numel()
            for p in model.parameters()
        )

        print(f"Parameters: {parameters:,}")

        # Stage 1:
        # Learn language and knowledge from raw text.
        raw_dataset = RawDataset(
            raw,
            tokenizer,
            length=args.length
        )

        train_stage(
            model,
            raw_dataset,
            args.pretrain,
            args.batch,
            args.lr,
            "Raw pretraining"
        )

        # Stage 2:
        # Learn to interpret and execute instructions.
        instruction_dataset = InstructionDataset(
            records,
            tokenizer,
            length=args.length
        )

        train_stage(
            model,
            instruction_dataset,
            args.epochs,
            args.batch,
            args.lr * 0.5,
            "Instruction training"
        )

        save_model(
            model,
            tokenizer,
            args.save
        )

    print("\nFREQUENCY INSTRUCTION MODEL")
    print("Enter an instruction. Type exit to quit.\n")

    while True:

        try:
            prompt = input("Instruction> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if prompt.lower() == "exit":
            break

        if not prompt:
            continue

        answer = generate(
            model,
            tokenizer,
            prompt,
            max_new=args.max_new,
            min_new=args.min_new,
            temperature=args.temperature,
            top_k=args.top_k,
            modulation=args.modulation
        )

        print("Response:", answer)
        print()


if __name__ == "__main__":
    main()
