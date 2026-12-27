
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


BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
ANSWER = "<answer>"


# ============================================================
# DATASET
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

    for row in data:

        if isinstance(row, str):

            if row.strip():
                yield "", row.strip()

            continue

        if not isinstance(row, dict):
            continue

        instruction = (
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

        instruction = (
            f"{instruction} {extra}".strip()
        )

        if isinstance(answer, str) and answer.strip():

            yield instruction, answer.strip()


# ============================================================
# CUDA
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
# EPISTEMOLOGICAL PROTECTION
#
# X = Independent inference
# Y = Alternative inference
# Z = External interpreter
#
# No explicit interpreter has majority authority.
# ============================================================

class EpistemicProtection(nn.Module):

    def __init__(
        self,
        authority=0.35,
        sensitivity=4.0,
        transpose_weight=0.15,
        epsilon=1e-12
    ):

        super().__init__()

        self.authority = min(
            0.49,
            max(0.0, authority)
        )

        self.sensitivity = max(
            0.0, sensitivity
        )

        self.transpose_weight = max(
            0.0, transpose_weight
        )

        self.epsilon = epsilon

    def normalize(self, p):

        p = p.float().clamp_min(0)

        return p / p.sum().clamp_min(
            self.epsilon
        )

    def entropy(self, p):

        return -(
            p * p.clamp_min(
                self.epsilon
            ).log()
        ).sum()

    def divergence(self, p, q):

        p = self.normalize(p)
        q = self.normalize(q)

        m = 0.5 * (p + q)

        lp = p.clamp_min(self.epsilon).log()
        lq = q.clamp_min(self.epsilon).log()
        lm = m.clamp_min(self.epsilon).log()

        return (
            0.5 * (
                (p * (lp - lm)).sum()
                + (q * (lq - lm)).sum()
            )
        ).clamp_min(0)

    def forward(
        self,
        independent,
        interpreter=None,
        transpose=None
    ):

        x = self.normalize(independent)

        zero = x.new_tensor(0.0)

        dependency = zero
        authority = zero
        transpose_error = zero

        if interpreter is None:

            protected = x

        else:

            z = self.normalize(interpreter)

            # Counterfactual disagreement.

            dependency = self.divergence(
                x, z
            )

            # Limit interpreter authority.

            authority = (
                self.authority
                * torch.exp(
                    -self.sensitivity
                    * dependency
                )
            )

            # Transposed association consistency.

            if transpose is not None:

                reverse = self.normalize(
                    transpose
                )

                transpose_error = (
                    self.divergence(
                        z, reverse
                    )
                )

                authority = (
                    authority
                    * torch.exp(
                        -self.transpose_weight
                        * transpose_error
                    )
                )

            authority = authority.clamp(
                0.0, 0.49
            )

            # Protected mixture.

            protected = (
                (1.0 - authority) * x
                + authority * z
            )

        protected = self.normalize(
            protected
        )

        # Actual change caused by the interpreter.

        counterfactual = self.divergence(
            x, protected
        )

        # Difference between independent and
        # protected winning candidates.

        decision_changed = (
            x.argmax() != protected.argmax()
        ).float()

        uncertainty = self.entropy(
            protected
        )

        return protected, {
            "dependency": dependency,
            "authority": authority,
            "independence": 1.0 - authority,
            "transpose_error": transpose_error,
            "counterfactual": counterfactual,
            "decision_changed": decision_changed,
            "uncertainty": uncertainty
        }


# ============================================================
# CHI-INSTRUCT PROTECTED MODEL
# ============================================================

class CHILLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        width=64,
        context=32,
        authority=0.35,
        sensitivity=4.0,
        transpose_weight=0.15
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

        self.protection = EpistemicProtection(
            authority,
            sensitivity,
            transpose_weight
        )

        # Forward association rules.

        self.rules = defaultdict(set)

        self.rule_counts = defaultdict(Counter)

        # Reverse association rules.

        self.reverse_rules = defaultdict(Counter)

        self.reverse_totals = Counter()

        # Compatibility metadata.
        # Never used for instruction retrieval.

        self.starts = defaultdict(Counter)

        self.prompt_frequency = Counter()

        self.vocab = []
        self.ids = {}

        self.last_protection = {}

        self.rule_cache = {}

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

    # ========================================================
    # DIRECT PROMPT CONDITIONING
    # ========================================================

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

        _, hidden = self.inference(
            self.embedding(x)
        )

        return hidden

    # ========================================================
    # RESPONSE STATE
    # ========================================================

    def answer_state(self, context, hidden):

        x = torch.tensor(
            [context],
            dtype=torch.long,
            device=self.device
        )

        x, _ = self.inference(
            self.embedding(x),
            hidden
        )

        return x[:, -1]

    # ========================================================
    # STRUCTURAL TOKEN PROTECTION
    # ========================================================

    def valid_logits(self, logits):

        logits = logits.float().clone()

        logits[..., self.ids[BOS]] = -torch.inf
        logits[..., self.ids[ANSWER]] = -torch.inf
        logits[..., self.ids[UNK]] = -torch.inf

        return logits

    # ========================================================
    # ADMISSIBLE RULES
    #
    # Rules provide evidence, not absolute permission.
    # ========================================================

    def admissible_key(self, context):

        if len(context) >= 2:

            key = tuple(context[-2:])

            if key in self.rules:
                return key

        if context:

            key = (context[-1],)

            if key in self.rules:
                return key

        return None

    def admissible(self, context):

        key = self.admissible_key(
            context
        )

        if key is None:
            return []

        return sorted(self.rules[key])

    # ========================================================
    # BUILD FORWARD AND REVERSE EVIDENCE
    # ========================================================

    def rule_evidence(self, context):

        key = self.admissible_key(
            context
        )

        if key is None:

            return None

        if key in self.rule_cache:

            return self.rule_cache[key]

        excluded = {
            self.ids[BOS],
            self.ids[ANSWER],
            self.ids[UNK]
        }

        allowed = [
            t for t in sorted(self.rules[key])
            if t not in excluded
        ]

        if not allowed:

            return None

        forward_values = [
            float(
                self.rule_counts[key].get(t, 1)
            )
            for t in allowed
        ]

        reverse_values = []

        for token in allowed:

            reverse_count = (
                self.reverse_rules
                .get(token, {})
                .get(key, 0)
            )

            reverse_total = (
                self.reverse_totals.get(
                    (token, len(key)),
                    0
                )
            )

            # P(previous context | candidate)

            reverse_probability = (
                reverse_count / reverse_total
                if reverse_total > 0
                else 0.0
            )

            reverse_values.append(
                reverse_probability
            )

        allowed_ids = torch.tensor(
            allowed,
            dtype=torch.long,
            device=self.device
        )

        forward = torch.tensor(
            forward_values,
            dtype=torch.float32,
            device=self.device
        )

        forward /= forward.sum()

        reverse = torch.tensor(
            reverse_values,
            dtype=torch.float32,
            device=self.device
        )

        if reverse.sum().item() > 0:

            reverse /= reverse.sum()

        else:

            reverse = None

        evidence = (
            allowed_ids,
            forward,
            reverse
        )

        self.rule_cache[key] = evidence

        return evidence

    # ========================================================
    # INDEPENDENT AND INTERPRETED DISTRIBUTIONS
    # ========================================================

    def protected_distribution(
        self,
        logits,
        context,
        temperature=1.0,
        freedom=0.0
    ):

        logits = self.valid_logits(
            logits
        )

        logits = (
            logits
            / max(temperature, 1e-6)
        )

        # X: Independent neural inference.

        independent = F.softmax(
            logits,
            dim=-1
        )

        evidence = self.rule_evidence(
            context
        )

        interpreter = None
        transpose = None

        if evidence is not None:

            allowed, forward, reverse = (
                evidence
            )

            # Z: Empirical forward interpreter.

            interpreter = torch.zeros_like(
                independent
            )

            interpreter[allowed] = forward

            # Transposed conditional distribution.

            if reverse is not None:

                transpose = torch.zeros_like(
                    independent
                )

                transpose[allowed] = reverse

        protected, diagnostics = (
            self.protection(
                independent,
                interpreter,
                transpose
            )
        )

        # Inference freedom is applied only to
        # valid vocabulary tokens.

        freedom = max(
            0.0,
            min(1.0, freedom)
        )

        if freedom > 0:

            valid = torch.isfinite(
                logits
            ).float()

            uniform = valid / valid.sum()

            protected = (
                (1.0 - freedom) * protected
                + freedom * uniform
            )

        protected = (
            self.protection.normalize(
                protected
            )
        )

        return (
            independent,
            protected,
            diagnostics
        )

    # ========================================================
    # GENERATION DISTRIBUTION
    # ========================================================

    def distribution(
        self,
        prompt,
        context,
        hidden,
        temperature=1.0,
        freedom=0.1,
        first=False
    ):

        state = self.answer_state(
            context,
            hidden
        )

        logits = self.output(state)[0]

        independent, protected, diagnostics = (
            self.protected_distribution(
                logits,
                context,
                temperature,
                freedom
            )
        )

        self.last_protection = {
            k: v.detach().item()
            for k, v in diagnostics.items()
        }

        ids = torch.arange(
            len(self.vocab),
            device=self.device
        )

        return ids, protected

    # ========================================================
    # GENERATE DIRECTLY FROM ACTUAL USER PROMPT
    # ========================================================

    @torch.no_grad()
    def generate(
        self,
        prompt,
        length=128,
        temperature=0.7,
        freedom=0.02,
        top_p=0.95,
        debug=False
    ):

        self.eval()

        prompt_ids = self.encode(
            prompt
        )

        hidden = self.prompt_state(
            prompt_ids
        )

        context = [
            self.ids[BOS],
            self.ids[ANSWER]
        ]

        # Consume the response prefix once.

        prefix = torch.tensor(
            [context],
            dtype=torch.long,
            device=self.device
        )

        states, hidden = self.inference(
            self.embedding(prefix),
            hidden
        )

        state = states[:, -1]

        original_context = sorted(
            set(prompt_ids)
            - {
                self.ids[BOS],
                self.ids[EOS],
                self.ids[UNK],
                self.ids[ANSWER]
            }
        )

        prompt_tensor = torch.tensor(
            original_context,
            dtype=torch.long,
            device=self.device
        )

        output = []

        entropy_history = []
        sense_history = []

        protection_history = defaultdict(list)

        top_p = max(
            1e-6,
            min(1.0, top_p)
        )

        for step in range(length):

            logits = self.output(state)[0]

            independent, p, diagnostics = (
                self.protected_distribution(
                    logits,
                    context,
                    temperature,
                    freedom
                )
            )

            # Measure entropy before nucleus filtering.

            entropy = (
                self.protection.entropy(p)
            )

            valid_count = max(
                2,
                len(self.vocab) - 3
            )

            phi = (
                entropy.item()
                / math.log(valid_count)
            )

            if prompt_tensor.numel() > 0:

                sense = p[
                    prompt_tensor
                ].sum().item()

            else:

                sense = 0.0

            # Nucleus sampling.

            if top_p < 1.0:

                sorted_p, sorted_ids = (
                    torch.sort(
                        p,
                        descending=True
                    )
                )

                cumulative = torch.cumsum(
                    sorted_p,
                    dim=0
                )

                remove = (
                    cumulative - sorted_p
                ) >= top_p

                sorted_p = (
                    sorted_p.masked_fill(
                        remove,
                        0.0
                    )
                )

                sorted_p /= sorted_p.sum()

                selected = torch.multinomial(
                    sorted_p,
                    1
                )

                token = sorted_ids[
                    selected
                ].item()

            else:

                token = torch.multinomial(
                    p,
                    1
                ).item()

            word = self.vocab[token]

            # Record epistemological diagnostics.

            self.last_protection = {
                k: v.detach().item()
                for k, v in diagnostics.items()
            }

            for key, value in (
                self.last_protection.items()
            ):

                protection_history[key].append(
                    value
                )

            entropy_history.append(phi)
            sense_history.append(sense)

            if debug:

                x_word = self.vocab[
                    independent.argmax().item()
                ]

                z_word = self.vocab[
                    p.argmax().item()
                ]

                print(
                    f"\nStep={step + 1:03d}"
                    f" X={x_word!r}"
                    f" Protected={z_word!r}"
                    f" Selected={word!r}"
                    f" Authority="
                    f"{self.last_protection['authority']:.6f}"
                    f" Dependency="
                    f"{self.last_protection['dependency']:.6f}"
                    f" Transpose="
                    f"{self.last_protection['transpose_error']:.6f}"
                )

            if word == EOS:

                break

            context.append(token)

            if word not in (
                BOS, ANSWER, UNK
            ):

                output.append(word)

            # Incremental GRU inference.
            # Avoid replaying the entire response.

            x = torch.tensor(
                [[token]],
                dtype=torch.long,
                device=self.device
            )

            states, hidden = self.inference(
                self.embedding(x),
                hidden
            )

            state = states[:, -1]

        def mean(values):

            return (
                sum(values) / max(1, len(values))
            )

        result = {
            "text": " ".join(output),

            "inference_freedom":
                mean(entropy_history),

            "sense_proxy":
                mean(sense_history)
        }

        for key, values in (
            protection_history.items()
        ):

            result[key] = mean(values)

        return result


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
    limit=99,
    authority=0.35,
    sensitivity=4.0,
    transpose_weight=0.15,
    protection_weight=0.25,
    chunk_size=128,
    learning_rate=0.001
):

    device = cuda_device()

    records = []

    for record in load_records(path):

        records.append(record)

        if limit > 0 and len(records) >= limit:

            break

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

    # ========================================================
    # VOCABULARY
    # ========================================================

    for instruction, answer in tqdm(
        records,
        desc="Building vocabulary"
    ):

        vocabulary.update(
            words(instruction)
        )

        vocabulary.update(
            words(answer)
        )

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
        context,
        authority,
        sensitivity,
        transpose_weight
    ).to(device)

    model.vocab = vocab
    model.ids = ids

    encoded_records = []

    # ========================================================
    # BUILD FORWARD AND TRANSPOSED RELATIONS
    # ========================================================

    for instruction, answer in tqdm(
        records,
        desc="Building protected associations"
    ):

        instruction_ids = model.encode(
            instruction
        )

        answer_ids = model.encode(
            answer
        )

        if not answer_ids:

            continue

        sequence = (
            [ids[BOS], ids[ANSWER]]
            + answer_ids
            + [ids[EOS]]
        )

        encoded_records.append(
            (instruction_ids, sequence)
        )

        # Retained compatibility metadata.

        first_token = answer_ids[0]

        for token in set(instruction_ids):

            model.starts[token][
                first_token
            ] += 1

            model.prompt_frequency[
                token
            ] += 1

        for i in range(2, len(sequence)):

            a, b, c = sequence[i-2:i+1]

            for key in (
                (a, b),
                (b,)
            ):

                # Forward relation:
                # R: context -> candidate

                model.rules[key].add(c)

                model.rule_counts[key][c] += 1

                # Transposed relation:
                # R^T: candidate -> context

                model.reverse_rules[c][key] += 1

                model.reverse_totals[
                    (c, len(key))
                ] += 1

    if not encoded_records:

        raise ValueError(
            "No usable responses"
        )

    print("\nTraining configuration")

    print("Records:", len(encoded_records))
    print("Vocabulary:", len(vocab))
    print("Forward rules:", len(model.rules))
    print("Reverse rules:", len(model.reverse_rules))
    print("Width:", width)
    print("Context:", context)
    print("Beta:", beta)
    print("Lambda:", lam)

    print(
        "Maximum interpreter authority:",
        model.protection.authority
    )

    print(
        "Protection sensitivity:",
        sensitivity
    )

    print(
        "Parameters:",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    chunk_size = max(
        1, chunk_size
    )

    # ========================================================
    # CUDA TRAINING
    # ========================================================

    for epoch in range(epochs):

        model.train()

        random.shuffle(
            encoded_records
        )

        progress = tqdm(
            encoded_records,
            desc=f"Epoch {epoch + 1}/{epochs}"
        )

        for instruction_ids, sequence in progress:

            optimizer.zero_grad(
                set_to_none=True
            )

            # Dataset instruction conditioning.

            hidden = model.prompt_state(
                instruction_ids
            )

            response_input = torch.tensor(
                [sequence[:-1]],
                dtype=torch.long,
                device=device
            )

            states, _ = model.inference(
                model.embedding(
                    response_input
                ),
                hidden
            )

            # Position i-1 predicts token i.

            states = states[0, 1:]

            targets = torch.tensor(
                sequence[2:],
                dtype=torch.long,
                device=device
            )

            token_count = targets.numel()

            if token_count == 0:

                continue

            metrics = defaultdict(float)

            # Chunk output projection to limit VRAM.

            for start in range(
                0,
                token_count,
                chunk_size
            ):

                end = min(
                    start + chunk_size,
                    token_count
                )

                chunk_states = states[
                    start:end
                ]

                chunk_targets = targets[
                    start:end
                ]

                chunk_logits = (
                    model.valid_logits(
                        model.output(
                            chunk_states
                        )
                    )
                )

                # Independent full-vocabulary loss.
                # No interpreter is required.

                independent_loss = (
                    F.cross_entropy(
                        chunk_logits,
                        chunk_targets,
                        reduction="sum"
                    )
                )

                protected_losses = []
                senses = []
                freedoms = []
                dependencies = []
                authorities = []
                transposes = []

                for local_i in range(
                    end - start
                ):

                    global_i = (
                        start + local_i + 2
                    )

                    key = tuple(
                        sequence[
                            global_i-2:global_i
                        ]
                    )

                    target_token = (
                        sequence[global_i]
                    )

                    logits = chunk_logits[
                        local_i
                    ]

                    independent, protected, diag = (
                        model.protected_distribution(
                            logits,
                            key,
                            temperature=1.0,
                            freedom=0.0
                        )
                    )

                    # Protected prediction loss.

                    protected_loss = -(
                        protected[target_token]
                        .clamp_min(1e-12)
                        .log()
                    )

                    # Original lexical repetition
                    # sense proxy.

                    overlap = [
                        t for t in set(key)
                        if t not in (
                            ids[BOS],
                            ids[ANSWER],
                            ids[UNK]
                        )
                    ]

                    if overlap:

                        sense = independent[
                            overlap
                        ].sum()

                    else:

                        sense = (
                            independent.new_tensor(
                                0.0
                            )
                        )

                    # Freedom is normalized over
                    # observed admissible candidates.

                    evidence = (
                        model.rule_evidence(key)
                    )

                    if evidence is not None:

                        allowed = evidence[0]

                        local_p = F.softmax(
                            logits[allowed],
                            dim=-1
                        )

                        local_entropy = (
                            model.protection.entropy(
                                local_p
                            )
                        )

                        phi = (
                            local_entropy
                            / math.log(
                                len(allowed)
                            )
                            if len(allowed) > 1
                            else local_entropy * 0
                        )

                    else:

                        phi = (
                            independent.new_tensor(
                                0.0
                            )
                        )

                    protected_losses.append(
                        protected_loss
                    )

                    senses.append(sense)
                    freedoms.append(phi)

                    dependencies.append(
                        diag["dependency"].detach()
                    )

                    authorities.append(
                        diag["authority"].detach()
                    )

                    transposes.append(
                        diag["transpose_error"].detach()
                    )

                protected_sum = torch.stack(
                    protected_losses
                ).sum()

                sense_sum = torch.stack(
                    senses
                ).sum()

                freedom_sum = torch.stack(
                    freedoms
                ).sum()

                # ============================================
                # PROTECTED CHI OBJECTIVE
                #
                # L = independent prediction
                #   + protected prediction
                #   + lexical repetition penalty
                #   - inference freedom
                # ============================================

                loss = (
                    independent_loss
                    + protection_weight
                    * protected_sum
                    + lam * sense_sum
                    - beta * freedom_sum
                ) / token_count

                loss.backward(
                    retain_graph=(
                        end < token_count
                    )
                )

                metrics["loss"] += (
                    loss.detach().item()
                )

                metrics["sense"] += (
                    sense_sum.detach().item()
                    / token_count
                )

                metrics["freedom"] += (
                    freedom_sum.detach().item()
                    / token_count
                )

                metrics["dependency"] += (
                    torch.stack(dependencies)
                    .sum().item()
                    / token_count
                )

                metrics["authority"] += (
                    torch.stack(authorities)
                    .sum().item()
                    / token_count
                )

                metrics["transpose"] += (
                    torch.stack(transposes)
                    .sum().item()
                    / token_count
                )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            progress.set_postfix(
                loss=f"{metrics['loss']:.4f}",
                sense=f"{metrics['sense']:.4f}",
                freedom=f"{metrics['freedom']:.4f}",
                dependency=f"{metrics['dependency']:.4f}",
                authority=f"{metrics['authority']:.4f}",
                transpose=f"{metrics['transpose']:.4f}"
            )

    # ========================================================
    # SAVE PROTECTED MODEL
    # ========================================================

    torch.save(
        {
            "weights": model.state_dict(),

            "vocab": vocab,

            "rules": {
                k: sorted(v)
                for k, v in model.rules.items()
            },

            "rule_counts": {
                k: dict(v)
                for k, v in model.rule_counts.items()
            },

            "reverse_rules": {
                k: dict(v)
                for k, v in model.reverse_rules.items()
            },

            "reverse_totals":
                dict(model.reverse_totals),

            "starts": {
                k: dict(v)
                for k, v in model.starts.items()
            },

            "prompt_frequency":
                dict(model.prompt_frequency),

            "width": width,

            "context": context,

            "authority":
                model.protection.authority,

            "sensitivity":
                model.protection.sensitivity,

            "transpose_weight":
                model.protection.transpose_weight,

            "architecture":
                "CHI-Instruct-Protected",

            "generation":
                "direct_prompt",

            "full_vocabulary_training":
                True
        },
        model_path
    )

    print("\nSaved:", model_path)


# ============================================================
# BACKWARD-COMPATIBLE LOADER
# ============================================================

def load_model(
    path,
    authority=None,
    sensitivity=None,
    transpose_weight=None
):

    device = cuda_device()

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if ANSWER not in data["vocab"]:

        raise RuntimeError(
            "Checkpoint lacks <answer>. "
            "Retrain using CHI-Protected."
        )

    model = CHILLM(
        len(data["vocab"]),
        data["width"],
        data.get("context", 32),

        data.get("authority", 0.35)
        if authority is None
        else authority,

        data.get("sensitivity", 4.0)
        if sensitivity is None
        else sensitivity,

        data.get("transpose_weight", 0.15)
        if transpose_weight is None
        else transpose_weight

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
            for k, v in data.get(
                "rules", {}
            ).items()
        }
    )

    model.rule_counts = defaultdict(
        Counter,
        {
            k: Counter(v)
            for k, v in data.get(
                "rule_counts", {}
            ).items()
        }
    )

    model.reverse_rules = defaultdict(
        Counter,
        {
            k: Counter(v)
            for k, v in data.get(
                "reverse_rules", {}
            ).items()
        }
    )

    model.reverse_totals = Counter(
        data.get("reverse_totals", {})
    )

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

    if not data.get(
        "full_vocabulary_training", False
    ):

        print(
            "\nWARNING: Legacy checkpoint."
        )

        print(
            "The independent output distribution "
            "was not trained with full-vocabulary loss."
        )

        print(
            "Retraining is strongly recommended."
        )

    if not model.reverse_rules:

        print(
            "WARNING: No empirical reverse associations."
        )

        print(
            "Transpose verification will be unavailable."
        )

    model.eval()

    print("\nLoaded:", path)

    print(
        "Vocabulary:",
        len(model.vocab)
    )

    print(
        "Forward rules:",
        len(model.rules)
    )

    print(
        "Reverse rules:",
        len(model.reverse_rules)
    )

    print(
        "Maximum interpreter authority:",
        model.protection.authority
    )

    print(
        "Generation: Protected direct prompt"
    )

    return model


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "CUDA CHI-Instruct "
            "with Epistemological Protection"
        )
    )

    parser.add_argument("--train")

    parser.add_argument(
        "--model",
        default="chi_protected.pt"
    )

    parser.add_argument("--prompt")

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
        default=0.02
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95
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
        default=299
    )

    parser.add_argument(
        "--authority",
        type=float,
        default=None
    )

    parser.add_argument(
        "--sensitivity",
        type=float,
        default=None
    )

    parser.add_argument(
        "--transpose-weight",
        type=float,
        default=None
    )

    parser.add_argument(
        "--protection-weight",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--debug",
        action="store_true"
    )

    args = parser.parse_args()

    if args.train:

        pretrain(
            path=args.train,
            model_path=args.model,
            epochs=args.epochs,
            width=args.width,
            beta=args.beta,
            lam=args.lam,
            context=args.context,
            limit=args.limit,

            authority=(
                0.35
                if args.authority is None
                else args.authority
            ),

            sensitivity=(
                4.0
                if args.sensitivity is None
                else args.sensitivity
            ),

            transpose_weight=(
                0.15
                if args.transpose_weight is None
                else args.transpose_weight
            ),

            protection_weight=(
                args.protection_weight
            ),

            chunk_size=args.chunk_size,

            learning_rate=args.lr
        )

        return

    model = load_model(
        args.model,
        args.authority,
        args.sensitivity,
        args.transpose_weight
    )

    def respond(prompt):

        result = model.generate(
            prompt,
            length=args.length,
            temperature=args.temperature,
            freedom=args.freedom,
            top_p=args.top_p,
            debug=args.debug
        )

        print(
            "\nAssistant:",
            result["text"]
        )

        print(
            "\nEPISTEMOLOGICAL DIAGNOSTICS"
        )

        print("-" * 48)

        diagnostics = [
            (
                "Inference freedom",
                "inference_freedom"
            ),
            (
                "Sense proxy",
                "sense_proxy"
            ),
            (
                "Interpreter dependency",
                "dependency"
            ),
            (
                "Interpreter authority",
                "authority"
            ),
            (
                "Independent influence",
                "independence"
            ),
            (
                "Transpose disagreement",
                "transpose_error"
            ),
            (
                "Counterfactual divergence",
                "counterfactual"
            ),
            (
                "Decision change rate",
                "decision_changed"
            ),
            (
                "Uncertainty",
                "uncertainty"
            )
        ]

        for label, key in diagnostics:

            print(
                f"{label:30s}: "
                f"{result.get(key, 0.0):.6f}"
            )

        print("-" * 48)

    if args.prompt:

        respond(args.prompt)

    else:

        print(
            "\nCHI-Instruct Protected ready."
        )

        print(
            "Direct prompt generation."
        )

        print(
            "Bounded interpreter authority."
        )

        print(
            "Type exit to quit."
        )

        while True:

            prompt = input(
                "\nYou: "
            ).strip()

            if prompt.lower() in (
                "exit",
                "quit"
            ):

                break

            if prompt:

                respond(prompt)


if __name__ == "__main__":

    main()
