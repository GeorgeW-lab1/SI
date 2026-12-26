
import argparse
import json
import math
from pathlib import Path
from collections import defaultdict, Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# ============================================================
# DATASET LOADER
# ============================================================

def load_records(path):

    path = Path(path)

    if path.suffix.lower() == ".json":

        data = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        if isinstance(data, dict):
            data = data.get("data", [data])

    elif path.suffix.lower() == ".jsonl":

        with path.open(encoding="utf-8-sig") as f:
            data = [
                json.loads(line)
                for line in f
                if line.strip()
            ]

    else:

        data = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

    for row in data:

        if isinstance(row, str):

            if row.strip():
                yield "", row.strip()

            continue

        if not isinstance(row, dict):
            continue

        prompt = (
            row.get("instruction")
            or row.get("prompt")
            or row.get("question")
            or ""
        )

        extra = row.get("input") or ""

        answer = (
            row.get("output")
            or row.get("response")
            or row.get("answer")
            or row.get("completion")
            or row.get("text")
            or ""
        )

        prompt = f"{prompt} {extra}".strip()

        if isinstance(answer, str) and answer.strip():
            yield prompt, answer.strip()


# ============================================================
# CONSTRAINED HYPOTHETICAL INFERENCE LANGUAGE MODEL
# ============================================================

class CHILLM(nn.Module):

    def __init__(self, vocab_size, width=64):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, width
        )

        self.inference = nn.GRU(
            width,
            width,
            batch_first=True
        )

        self.output = nn.Linear(
            width, vocab_size
        )

        self.rules = defaultdict(set)

        self.vocab = []
        self.ids = {}

    def forward(self, x):

        x = self.embedding(x)

        x, _ = self.inference(x)

        return self.output(x[:, -1])

    def admissible(self, context):

        # Prescribed trigram inference rule.

        if len(context) >= 2:

            key = tuple(context[-2:])

            if key in self.rules:
                return sorted(self.rules[key])

        # Prescribed unigram backoff rule.

        if context:

            key = (context[-1],)

            if key in self.rules:
                return sorted(self.rules[key])

        # No applicable rule: terminate.

        return [self.ids["<eos>"]]

    def distribution(
        self,
        context,
        temperature=1.0,
        freedom=1.0
    ):

        device = self.embedding.weight.device

        x = torch.tensor(
            [context],
            dtype=torch.long,
            device=device
        )

        logits = self(x)[0]

        allowed = self.admissible(context)

        ids = torch.tensor(
            allowed,
            device=device
        )

        logits = logits[ids] / max(
            temperature, 1e-6
        )

        p = F.softmax(logits, dim=-1)

        # Uniform probability maximises entropy
        # within the prescribed inference rules.

        uniform = torch.ones_like(p) / len(allowed)

        freedom = max(
            0.0, min(1.0, freedom)
        )

        p = (
            (1.0 - freedom) * p
            + freedom * uniform
        )

        return ids, p

    @torch.no_grad()
    def generate(
        self,
        prompt,
        length=128,
        temperature=1.0,
        freedom=1.0
    ):

        self.eval()

        context = [
            self.ids.get(
                w, self.ids["<unk>"]
            )
            for w in prompt.lower().split()
        ]

        if not context:
            context = [self.ids["<bos>"]]

        output = []

        entropy_history = []
        sense_history = []

        original_context = set(context)

        for _ in range(length):

            ids, p = self.distribution(
                context[-32:],
                temperature,
                freedom
            )

            entropy = -(
                p * p.clamp_min(1e-12).log()
            ).sum()

            phi = (
                entropy.item() / math.log(len(ids))
                if len(ids) > 1
                else 0.0
            )

            # Lexical coherence proxy.

            sense = sum(
                prob.item()
                for token, prob in zip(ids, p)
                if token.item() in original_context
            )

            index = torch.multinomial(
                p, 1
            ).item()

            token = ids[index].item()

            word = self.vocab[token]

            if word == "<eos>":
                break

            context.append(token)

            # Do not display dataset boundary tokens.

            if word in (
                "<bos>",
                "<answer>",
                "<unk>"
            ):
                continue

            output.append(word)

            entropy_history.append(phi)
            sense_history.append(sense)

        count = max(
            1, len(entropy_history)
        )

        return {
            "text": " ".join(output),

            "inference_freedom":
                sum(entropy_history) / count,

            "sense_proxy":
                sum(sense_history) / count
        }


# ============================================================
# PRETRAINING
# ============================================================

def pretrain(
    path,
    model_path,
    epochs=3,
    width=64,
    beta=0.5,
    lam=0.2
):

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    records = list(load_records(path))

    if not records:
        raise ValueError(
            "No usable training records"
        )

    sequences = []
    vocabulary = set()

    # Parse dataset without learning raw JSON syntax.

    for prompt, answer in tqdm(
        records,
        desc="Parsing dataset"
    ):

        prompt_words = prompt.lower().split()

        answer_words = answer.lower().split()

        sequence = (
            ["<bos>", "<bos>"]
            + prompt_words
            + ["<answer>"]
            + answer_words
            + ["<eos>"]
        )

        sequences.append(sequence)

        vocabulary.update(sequence)

    special = [
        "<bos>",
        "<eos>",
        "<unk>",
        "<answer>"
    ]

    vocab = special + sorted(
        vocabulary - set(special)
    )

    ids = {
        w: i
        for i, w in enumerate(vocab)
    }

    model = CHILLM(
        len(vocab), width
    ).to(device)

    model.vocab = vocab
    model.ids = ids

    observations = defaultdict(Counter)

    # Construct independent inference rules
    # for each dataset record.

    for sequence in tqdm(
        sequences,
        desc="Building inference rules"
    ):

        tokens = [
            ids[w]
            for w in sequence
        ]

        for i in range(2, len(tokens)):

            a, b, c = tokens[i-2:i+1]

            model.rules[(a, b)].add(c)

            model.rules[(b,)].add(c)

            observations[(a, b)][c] += 1

    print("Records:", len(records))
    print("Vocabulary:", len(vocab))
    print("Inference rules:", len(model.rules))
    print("Training contexts:", len(observations))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    # Original training algorithm.

    for epoch in range(epochs):

        model.train()

        progress = tqdm(
            observations.items(),
            desc=f"Epoch {epoch + 1}"
        )

        for context, counts in progress:

            x = torch.tensor(
                [context],
                device=device
            )

            allowed = sorted(counts)

            allowed_ids = torch.tensor(
                allowed,
                device=device
            )

            logits = model(x)[0][allowed_ids]

            logp = F.log_softmax(
                logits,
                dim=-1
            )

            p = logp.exp()

            target = torch.tensor(
                [
                    counts[t]
                    for t in allowed
                ],
                dtype=torch.float32,
                device=device
            )

            target /= target.sum()

            prediction_loss = -(
                target * logp
            ).sum()

            # Normalised hypothetical inference freedom.

            entropy = -(p * logp).sum()

            phi = (
                entropy / math.log(len(allowed))
                if len(allowed) > 1
                else entropy * 0
            )

            # Differentiable lexical coherence proxy.

            overlap = torch.tensor(
                [
                    float(t in context)
                    for t in allowed
                ],
                device=device
            )

            sense = (p * overlap).sum()

            # Original constrained hypothetical
            # inference objective.

            loss = (
                prediction_loss
                + lam * sense
                - beta * phi
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                sense=f"{sense.item():.4f}",
                freedom=f"{phi.item():.4f}"
            )

    # Save model.

    torch.save(
        {
            "weights": model.state_dict(),

            "vocab": vocab,

            "rules": {
                k: sorted(v)
                for k, v in model.rules.items()
            },

            "width": width
        },
        model_path
    )

    print("Saved:", model_path)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(path):

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    data = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model = CHILLM(
        len(data["vocab"]),
        data["width"]
    ).to(device)

    model.load_state_dict(
        data["weights"]
    )

    model.vocab = data["vocab"]

    model.ids = {
        w: i
        for i, w in enumerate(model.vocab)
    }

    model.rules = defaultdict(
        set,
        {
            k: set(v)
            for k, v in data["rules"].items()
        }
    )

    return model


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="CHI-LLM"
    )

    parser.add_argument(
        "--train"
    )

    parser.add_argument(
        "--model",
        default="chi.pt"
    )

    parser.add_argument(
        "--prompt"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3
    )

    parser.add_argument(
        "--width",
        type=int,
        default=64
    )

    parser.add_argument(
        "--length",
        type=int,
        default=128
    )

    parser.add_argument(
        "--freedom",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--lam",
        type=float,
        default=0.2
    )

    args = parser.parse_args()

    if args.train:

        pretrain(
            args.train,
            args.model,
            args.epochs,
            args.width,
            args.beta,
            args.lam
        )

        return

    model = load_model(args.model)

    def respond(prompt):

        result = model.generate(
            prompt,
            args.length,
            args.temperature,
            args.freedom
        )

        print(
            "\nAssistant:",
            result["text"]
        )

        print(
            "Inference freedom:",
            f'{result["inference_freedom"]:.6f}'
        )

        print(
            "Sense proxy:",
            f'{result["sense_proxy"]:.6f}'
        )

    if args.prompt:

        respond(args.prompt)

    else:

        while True:

            prompt = input(
                "\nYou: "
            ).strip()

            if prompt.lower() in (
                "exit", "quit"
            ):
                break

            respond(prompt)


if __name__ == "__main__":
    main()
