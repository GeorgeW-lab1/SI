
import argparse
import json
import math
import random
import re
from collections import Counter

import torch
from torch import nn
import torch.nn.functional as F


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PAD = 0
UNK = 1
BOS = 2
EOS = 3


def words(text):
    # Exclude numbers and symbols.
    return re.findall(r"[a-z]+", str(text).lower())


def load_dataset(path, limit):
    with open(path, encoding="utf-8-sig") as f:
        if path.endswith(".jsonl"):
            data = [json.loads(x) for x in f if x.strip()]
        else:
            data = json.load(f)

    if isinstance(data, dict):
        data = data.get("data", data.get("train", [data]))

    records = []

    for row in data:
        q = row.get("instruction", row.get("prompt", ""))
        q += " " + str(row.get("input", ""))
        a = row.get("output", row.get("response", ""))

        q, a = words(q), words(a)

        if q and a:
            records.append((q, a))

        if len(records) >= limit:
            break

    return records


def build_vocab(records, maximum):
    counts = Counter()

    for q, a in records:
        counts.update(q)
        counts.update(a)

    vocab = ["<pad>", "<unk>", "<bos>", "<eos>"]
    vocab += [w for w, _ in counts.most_common(maximum - 4)]

    return vocab, {w: i for i, w in enumerate(vocab)}


def encode(tokens, stoi):
    return [stoi.get(w, UNK) for w in tokens]


class NALM(nn.Module):

    def __init__(self, vocab, width=96):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab, width, padding_idx=PAD
        )

        self.trigram = nn.Sequential(
            nn.Linear(width * 3, width),
            nn.GELU(),
            nn.LayerNorm(width)
        )

        self.context = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU()
        )

        self.semantic = nn.Linear(width * 2, width)
        self.readout = nn.Linear(width, vocab)

        self.axiom = nn.Linear(width, width)

    def forward(self, instruction, trigram,
                N=100.0, alpha=0.8):

        # Instruction semantics.
        emb = self.embedding(instruction)
        mask = (instruction != PAD).unsqueeze(-1)

        q = (emb * mask).sum(1)
        q = q / mask.sum(1).clamp_min(1)
        q = self.context(q)

        # Three-word local context.
        t = self.embedding(trigram).flatten(1)
        t = self.trigram(t)

        # Combined semantic state.
        h = torch.tanh(
            self.semantic(torch.cat([q, t], dim=-1))
        )

        base_logits = self.readout(h)

        # Candidate semantic compatibility.
        candidate = F.normalize(
            self.embedding.weight, dim=-1
        )

        state = F.normalize(h, dim=-1)

        similarity = state @ candidate.T

        # e = semantic incompatibility.
        e = (1.0 - similarity) / 2.0

        # Trainable axiomatic constraint strength.
        axiom_state = F.normalize(
            self.axiom(h), dim=-1
        )

        axiom = torch.sigmoid(
            4.0 * (axiom_state @ candidate.T)
        )

        # A = N^(-e * alpha * axiom)
        penalty = (
            math.log(max(1.0, N))
            * e
            * alpha
            * axiom
        )

        # Equivalent to multiplying probability
        # by inverse exponential association.
        logits = base_logits - penalty

        return logits, e, axiom


def make_examples(records, stoi, qsize=64):
    examples = []

    for q, a in records:

        q = encode(q, stoi)[:qsize]
        q += [PAD] * (qsize - len(q))

        response = [BOS] * 3
        response += encode(a, stoi)
        response += [EOS]

        for i in range(3, len(response)):
            examples.append((
                q,
                response[i-3:i],
                response[i]
            ))

    return examples


def batches(examples, batch_size):
    random.shuffle(examples)

    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]

        q, t, y = zip(*batch)

        yield (
            torch.tensor(q, device=DEVICE),
            torch.tensor(t, device=DEVICE),
            torch.tensor(y, device=DEVICE)
        )


def train(args):

    records = load_dataset(args.dataset, args.limit)

    if not records:
        raise ValueError("No usable instruction records.")

    vocab, stoi = build_vocab(records, args.vocab)

    examples = make_examples(records, stoi)

    model = NALM(len(vocab), args.width).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr
    )

    print("Device:", DEVICE)
    print("Vocabulary:", len(vocab))
    print("Training examples:", len(examples))

    for epoch in range(args.epochs):

        model.train()
        loss_sum = 0.0
        correct = 0
        count = 0
        steps = 0

        # Increase axiomatic restriction over training.
        fraction = (epoch + 1) / args.epochs
        N = math.exp(math.log(args.N) * fraction)

        for q, t, y in batches(examples, args.batch):

            logits, e, axiom = model(
                q, t, N, args.alpha
            )

            prediction_loss = F.cross_entropy(
                logits, y
            )

            # Correct response words should remain
            # semantically compatible.
            semantic_loss = e.gather(
                1, y.unsqueeze(1)
            ).mean()

            # Train a constraint to be weaker for
            # correct words than sampled alternatives.
            negative = torch.randint(
                0, len(vocab), y.shape,
                device=DEVICE
            )

            valid = negative != y

            positive_a = axiom.gather(
                1, y.unsqueeze(1)
            ).squeeze(1)

            negative_a = axiom.gather(
                1, negative.unsqueeze(1)
            ).squeeze(1)

            constraint_loss = (
                positive_a.mean()
                + ((1 - negative_a) * valid).sum()
                / valid.sum().clamp_min(1)
            )

            loss = (
                prediction_loss
                + 0.15 * semantic_loss
                + 0.05 * constraint_loss
            )

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            loss_sum += loss.item()
            correct += (
                logits.argmax(-1) == y
            ).sum().item()

            count += y.numel()
            steps += 1

        print(
            f"Epoch {epoch+1}/{args.epochs} "
            f"N={N:.2f} "
            f"Loss={loss_sum/max(steps,1):.4f} "
            f"Accuracy={correct/max(count,1):.2%}"
        )

    torch.save({
        "model": model.state_dict(),
        "vocab": vocab,
        "width": args.width
    }, args.model)

    print("Saved:", args.model)


@torch.no_grad()
def generate(model, prompt, vocab, args):

    stoi = {w: i for i, w in enumerate(vocab)}

    q = encode(words(prompt), stoi)[:64]
    q += [PAD] * (64 - len(q))

    q = torch.tensor(
        [q], device=DEVICE
    )

    history = [BOS] * 3
    output = []

    model.eval()

    for step in range(args.tokens):

        t = torch.tensor(
            [history[-3:]], device=DEVICE
        )

        logits, e, axiom = model(
            q, t, args.N, args.alpha
        )

        logits = logits[0].clone()

        # Prevent unknown words and control tokens.
        logits[PAD] = -torch.inf
        logits[UNK] = -torch.inf
        logits[BOS] = -torch.inf

        # Prevent premature termination.
        if step < args.minimum:
            logits[EOS] = -torch.inf

        # Discourage repetition.
        for token, count in Counter(output).items():
            logits[token] -= 0.5 * count

        logits /= max(args.temperature, 0.001)

        k = min(40, len(vocab))
        values, indices = torch.topk(logits, k)

        probs = F.softmax(values, dim=-1)

        selected = torch.multinomial(probs, 1)
        token = indices[selected].item()

        if token == EOS:
            break

        history.append(token)
        output.append(token)

    return " ".join(vocab[i] for i in output)


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--dataset")
    p.add_argument("--train", action="store_true")
    p.add_argument("--model", default="nalm.pt")

    p.add_argument("--N", type=float, default=100)
    p.add_argument("--alpha", type=float, default=0.8)

    p.add_argument("--limit", type=int, default=3000)
    p.add_argument("--vocab", type=int, default=8000)
    p.add_argument("--width", type=int, default=96)

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)

    p.add_argument("--tokens", type=int, default=1000)
    p.add_argument("--minimum", type=int, default=15)
    p.add_argument("--temperature", type=float, default=0.7)

    args = p.parse_args()

    if args.N < 1 or not 0 <= args.alpha <= 1:
        p.error("N must be >= 1 and alpha between 0 and 1.")

    if args.train:
        if not args.dataset:
            p.error("--train requires --dataset")
        train(args)

    checkpoint = torch.load(
        args.model,
        map_location=DEVICE,
        weights_only=True
    )

    vocab = checkpoint["vocab"]

    model = NALM(
        len(vocab), checkpoint["width"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model"])

    print(f"N={args.N} | Axiomation={args.alpha}")

    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if prompt.lower() in ("exit", "quit"):
            break

        if prompt:
            print("Response:", generate(
                model, prompt, vocab, args
            ))


if __name__ == "__main__":
    main()
