
import argparse
import json
import math
import random

from pathlib import Path
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

KB_LEN = 99 # use -1 for unlimited

BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
ANSWER = "<answer>"


# ============================================================
# DATASET LOADER
# ============================================================

def words(text):
    return str(text).lower().split()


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

    for row in data[:KB_LEN]:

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
# CUDA DEVICE
# ============================================================

def cuda_device():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable. "
            "Install CUDA-enabled PyTorch."
        )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0")

    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)

    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0)
            .total_memory / 1024**3,
            2
        ),
        "GB"
    )

    return device


# ============================================================
# CHI INSTRUCT LANGUAGE MODEL
# ============================================================

class CHILLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        width=64,
        context=32
    ):

        super().__init__()

        self.width = width
        self.context = context

        self.embedding = nn.Embedding(
            vocab_size,
            width
        )

        self.inference = nn.GRU(
            width,
            width,
            batch_first=True
        )

        self.output = nn.Linear(
            width,
            vocab_size
        )

        self.rules = defaultdict(set)

        self.starts = defaultdict(Counter)

        self.prompt_frequency = Counter()

        self.vocab = []
        self.ids = {}

    @property
    def device(self):

        return self.embedding.weight.device

    def encode(self, text):

        return [
            self.ids.get(w, self.ids[UNK])
            for w in words(text)
        ]

    def forward(self, x):

        x = self.embedding(x)

        x, _ = self.inference(x)

        return self.output(x[:, -1])

    # --------------------------------------------------------
    # Instruction encoding
    # --------------------------------------------------------

    def prompt_state(self, prompt):

        sequence = (
            [self.ids[BOS]]
            + prompt[-self.context:]
            + [self.ids[ANSWER]]
        )

        x = torch.tensor(
            [sequence],
            dtype=torch.long,
            device=self.device
        )

        x = self.embedding(x)

        _, hidden = self.inference(x)

        return hidden

    # --------------------------------------------------------
    # Response encoding
    # --------------------------------------------------------

    def answer_state(self, context, hidden):

        x = torch.tensor(
            [context],
            dtype=torch.long,
            device=self.device
        )

        x = self.embedding(x)

        x, _ = self.inference(x, hidden)

        return x[:, -1]

    # --------------------------------------------------------
    # Candidate-only neural projection
    # --------------------------------------------------------

    def candidate_logits(self, state, allowed):

        ids = torch.tensor(
            allowed,
            dtype=torch.long,
            device=self.device
        )

        weights = self.output.weight[ids]

        bias = self.output.bias[ids]

        logits = F.linear(
            state,
            weights,
            bias
        )[0]

        return ids, logits

    # --------------------------------------------------------
    # Prescribed inference rules
    # --------------------------------------------------------

    def admissible(self, context):

        if len(context) >= 2:

            key = tuple(context[-2:])

            if key in self.rules:
                return sorted(self.rules[key])

        if context:

            key = (context[-1],)

            if key in self.rules:
                return sorted(self.rules[key])

        return [self.ids[EOS]]

    # --------------------------------------------------------
    # Instruction-conditioned starting candidates
    # --------------------------------------------------------

    def instruction_starts(self, prompt):

        scores = Counter()

        for token in set(prompt):

            if token == self.ids[UNK]:
                continue

            frequency = self.prompt_frequency[token]

            weight = 1.0 / math.sqrt(
                max(1, frequency)
            )

            for candidate, count in self.starts.get(
                token, {}
            ).items():

                scores[candidate] += count * weight

        return scores

    # --------------------------------------------------------
    # Hypothetical inference distribution
    # --------------------------------------------------------

    def distribution(
        self,
        prompt,
        context,
        hidden,
        temperature=1.0,
        freedom=1.0,
        first=False
    ):

        allowed = self.admissible(context)

        scores = Counter()

        if first:

            scores = self.instruction_starts(prompt)

            matched = [
                token
                for token in allowed
                if token in scores
            ]

            if matched:
                allowed = matched

        state = self.answer_state(
            context[-self.context:],
            hidden
        )

        ids, logits = self.candidate_logits(
            state,
            allowed
        )

        if first and scores:

            prior = torch.tensor(
                [
                    math.log1p(scores.get(t, 0))
                    for t in allowed
                ],
                dtype=torch.float32,
                device=self.device
            )

            logits = logits + prior

        logits = logits / max(
            temperature, 1e-6
        )

        p = F.softmax(
            logits,
            dim=-1
        )

        uniform = torch.ones_like(p) / len(allowed)

        freedom = max(
            0.0,
            min(1.0, freedom)
        )

        p = (
            (1.0 - freedom) * p
            + freedom * uniform
        )

        return ids, p

    # --------------------------------------------------------
    # Generate instruction response
    # --------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt,
        length=128,
        temperature=1.0,
        freedom=1.0
    ):

        self.eval()

        prompt_ids = self.encode(prompt)

        hidden = self.prompt_state(prompt_ids)

        context = [
            self.ids[BOS],
            self.ids[ANSWER]
        ]

        original_context = set(prompt_ids)

        output = []

        entropy_history = []
        sense_history = []

        for step in range(length):

            ids, p = self.distribution(
                prompt_ids,
                context,
                hidden,
                temperature,
                freedom,
                first=(step == 0)
            )

            entropy = -(
                p * p.clamp_min(1e-12).log()
            ).sum()

            phi = (
                entropy.item() / math.log(len(ids))
                if len(ids) > 1
                else 0.0
            )

            sense = sum(
                probability.item()
                for token, probability in zip(ids, p)
                if token.item() in original_context
            )

            index = torch.multinomial(
                p,
                1
            ).item()

            token = ids[index].item()

            word = self.vocab[token]

            if word == EOS:
                break

            context.append(token)

            if word in (BOS, ANSWER, UNK):
                continue

            output.append(word)

            entropy_history.append(phi)

            sense_history.append(sense)

        count = max(
            1,
            len(entropy_history)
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
    lam=0.2,
    context=32,
    limit=0
):

    device = cuda_device()

    records = list(load_records(path))

    if limit > 0:
        records = records[:limit]

    if not records:

        raise ValueError(
            "No usable training records"
        )

    special = [
        BOS,
        EOS,
        UNK,
        ANSWER
    ]

    vocabulary = set()

    # --------------------------------------------------------
    # Build vocabulary
    # --------------------------------------------------------

    for prompt, answer in tqdm(
        records,
        desc="Building vocabulary"
    ):

        vocabulary.update(words(prompt))

        vocabulary.update(words(answer))

    vocab = special + sorted(
        vocabulary - set(special)
    )

    ids = {
        w: i
        for i, w in enumerate(vocab)
    }

    model = CHILLM(
        len(vocab),
        width,
        context
    ).to(device)

    model.vocab = vocab

    model.ids = ids

    encoded_records = []

    # --------------------------------------------------------
    # Build instruction and response rules
    # --------------------------------------------------------

    for prompt, answer in tqdm(
        records,
        desc="Building instruction rules"
    ):

        prompt_ids = model.encode(prompt)

        answer_ids = model.encode(answer)

        if not answer_ids:
            continue

        sequence = (
            [ids[BOS], ids[ANSWER]]
            + answer_ids
            + [ids[EOS]]
        )

        encoded_records.append(
            (prompt_ids, sequence)
        )

        first_token = answer_ids[0]

        for token in set(prompt_ids):

            model.starts[token][first_token] += 1

            model.prompt_frequency[token] += 1

        for i in range(2, len(sequence)):

            a, b, c = sequence[i-2:i+1]

            model.rules[(a, b)].add(c)

            model.rules[(b,)].add(c)

    if not encoded_records:

        raise ValueError(
            "No usable responses"
        )

    print("\nTraining configuration")

    print("Records:", len(encoded_records))

    print("Vocabulary:", len(vocab))

    print("Inference rules:", len(model.rules))

    print(
        "Instruction associations:",
        len(model.starts)
    )

    print("Width:", width)

    print("Context:", context)

    print("Beta:", beta)

    print("Lambda:", lam)

    print(
        "Parameters:",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    candidate_cache = {}

    # --------------------------------------------------------
    # CUDA training
    # --------------------------------------------------------

    for epoch in range(epochs):

        model.train()

        random.shuffle(encoded_records)

        progress = tqdm(
            encoded_records,
            desc=f"Epoch {epoch + 1}/{epochs}"
        )

        for prompt_ids, sequence in progress:

            optimizer.zero_grad()

            hidden = model.prompt_state(
                prompt_ids
            )

            response_input = torch.tensor(
                [sequence[:-1]],
                dtype=torch.long,
                device=device
            )

            embedded = model.embedding(
                response_input
            )

            states, _ = model.inference(
                embedded,
                hidden
            )

            losses = []

            senses = []

            freedoms = []

            # Train exclusively on response tokens.

            for i in range(2, len(sequence)):

                key = tuple(sequence[i-2:i])

                if key not in candidate_cache:

                    allowed = sorted(
                        model.rules[key]
                    )

                    allowed_ids = torch.tensor(
                        allowed,
                        dtype=torch.long,
                        device=device
                    )

                    lookup = {
                        token: j
                        for j, token in enumerate(allowed)
                    }

                    overlap = torch.tensor(
                        [
                            float(t in key)
                            for t in allowed
                        ],
                        dtype=torch.float32,
                        device=device
                    )

                    candidate_cache[key] = (
                        allowed,
                        allowed_ids,
                        lookup,
                        overlap
                    )

                (
                    allowed,
                    allowed_ids,
                    lookup,
                    overlap
                ) = candidate_cache[key]

                target_token = sequence[i]

                state = states[0, i-1]

                logits = F.linear(
                    state,
                    model.output.weight[allowed_ids],
                    model.output.bias[allowed_ids]
                )

                logp = F.log_softmax(
                    logits,
                    dim=-1
                )

                p = logp.exp()

                prediction_loss = -logp[
                    lookup[target_token]
                ]

                # Hypothetical inference freedom.

                entropy = -(p * logp).sum()

                phi = (
                    entropy / math.log(len(allowed))
                    if len(allowed) > 1
                    else entropy * 0
                )

                # Lexical sense proxy.

                sense = (p * overlap).sum()

                # Original CHI mathematical objective.

                loss = (
                    prediction_loss
                    + lam * sense
                    - beta * phi
                )

                losses.append(loss)

                senses.append(sense.detach())

                freedoms.append(phi.detach())

            if not losses:
                continue

            total_loss = torch.stack(
                losses
            ).mean()

            total_loss.backward()

            optimizer.step()

            mean_sense = torch.stack(
                senses
            ).mean()

            mean_freedom = torch.stack(
                freedoms
            ).mean()

            progress.set_postfix(
                loss=f"{total_loss.item():.4f}",
                sense=f"{mean_sense.item():.4f}",
                freedom=f"{mean_freedom.item():.4f}"
            )

    # --------------------------------------------------------
    # Save complete instruction checkpoint
    # --------------------------------------------------------

    torch.save(
        {
            "weights": model.state_dict(),

            "vocab": vocab,

            "rules": {
                k: sorted(v)
                for k, v in model.rules.items()
            },

            "starts": {
                k: dict(v)
                for k, v in model.starts.items()
            },

            "prompt_frequency":
                dict(model.prompt_frequency),

            "width": width,

            "context": context
        },
        model_path
    )

    print("\nSaved:", model_path)


# ============================================================
# BACKWARD-COMPATIBLE MODEL LOADER
# ============================================================

def load_model(path):

    device = cuda_device()

    data = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model = CHILLM(
        len(data["vocab"]),
        data["width"],
        data.get("context", 32)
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

    # --------------------------------------------------------
    # FIX: Prevent KeyError for older checkpoints.
    # --------------------------------------------------------

    model.starts = defaultdict(
        Counter,
        {
            k: Counter(v)
            for k, v in data.get(
                "starts", {}
            ).items()
        }
    )

    model.prompt_frequency = Counter(
        data.get(
            "prompt_frequency", {}
        )
    )

    if "starts" not in data:

        print(
            "\nWARNING: Legacy checkpoint detected."
        )

        print(
            "Instruction associations are missing."
        )

        print(
            "Retrain for proper instruction conditioning."
        )

    if ANSWER not in model.ids:

        raise RuntimeError(
            "Checkpoint lacks the <answer> token. "
            "Retrain using CHI-Instruct."
        )

    model.eval()

    print("\nLoaded:", path)

    print("Vocabulary:", len(model.vocab))

    print("Inference rules:", len(model.rules))

    print(
        "Instruction associations:",
        len(model.starts)
    )

    return model


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="CUDA CHI-Instruct"
    )

    parser.add_argument(
        "--train"
    )

    parser.add_argument(
        "--model",
        default="chi_instruct.pt"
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
        "--context",
        type=int,
        default=32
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

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.train:

        pretrain(
            args.train,
            args.model,
            args.epochs,
            args.width,
            args.beta,
            args.lam,
            args.context,
            args.limit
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

        print("\nCHI-Instruct ready.")

        print("Type exit to quit.")

        while True:

            prompt = input("\nYou: ").strip()

            if prompt.lower() in (
                "exit",
                "quit"
            ):
                break

            if prompt:
                respond(prompt)


if __name__ == "__main__":
    main()
