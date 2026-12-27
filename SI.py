"""
VPD-LLM: Verbatim Propensity Deduction + Instruction Frequency Comb.
Python 3.10+, PyTorch 2.x, tqdm. Run --help for commands.
This is an experimental word-level model, trained from scratch.
"""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>", "<answer>"]
PAD, BOS, EOS, UNK, ANSWER = range(len(SPECIAL))


def words(text):
    return str(text).lower().split()


def records(path, limit=0):
    """Alpaca, WizardLM, prompt/response, question/answer and JSONL."""
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as f:
            data = [json.loads(line) for line in f if line]
    else:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            data = data.get("data", data.get("records", [data]))
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list or JSONL records.")
    result, seen = [], set()
    for row in data:
        if not isinstance(row, dict):
            continue
        def field(*keys):
            return next((row[k] for k in keys
                         if isinstance(row.get(k), str) and row[k]), "")
        prompt = field("instruction", "prompt", "question")
        extra = field("input")
        answer = field("output", "response", "answer", "completion")
        if extra:
            prompt = (prompt + " " + extra)
        # Common ShareGPT / WizardLM conversation format.
        if not (prompt and answer):
            turns = row.get("conversations", row.get("messages", []))
            if isinstance(turns, list):
                previous = []
                for turn in turns:
                    if not isinstance(turn, dict):
                        continue
                    role = turn.get("role", turn.get("from", ""))
                    content = turn.get("content", turn.get("value", ""))
                    if not isinstance(content, str):
                        continue
                    if role in ("user", "human"):
                        previous.append(content)
                    elif role in ("assistant", "gpt") and previous:
                        prompt, answer = " ".join(previous), content
                        break
        pair = (" ".join(words(prompt)), " ".join(words(answer)))
        if all(pair) and pair not in seen:
            seen.add(pair)
            result.append(pair)
            if limit and len(result) >= limit:
                break
    if len(result) < 2:
        raise ValueError("Need at least two usable instruction/answer records.")
    return result


def split_records(rows, fraction, seed):
    # Keep identical prompts out of both partitions.
    groups = defaultdict(list)
    for p, a in rows:
        groups[p].append((p, a))
    keys = list(groups)
    if len(keys) < 2:
        raise ValueError("Need at least two distinct prompts for validation.")
    rng = random.Random(seed)
    rng.shuffle(keys)
    n = max(1, min(len(keys) - 1, round(len(keys) * fraction)))
    train = [r for k in keys[n:] for r in groups[k]]
    valid = [r for k in keys[:n] for r in groups[k]]
    rng.shuffle(train)
    return train, valid


class WordTokenizer:
    def __init__(self, vocab):
        self.vocab = list(vocab)
        self.ids = {w: i for i, w in enumerate(self.vocab)}

    @classmethod
    def fit(cls, rows, max_vocab):
        counts = Counter()
        for p, a in rows:
            counts.update(words(p))
            counts.update(words(a))
        common = [w for w, _ in counts.most_common() if w not in SPECIAL]
        return cls(SPECIAL + common[:max_vocab - len(SPECIAL)])

    def encode(self, text):
        return [self.ids.get(w, UNK) if w not in SPECIAL else UNK
                for w in words(text)]

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids
                        if i not in (PAD, BOS, EOS, ANSWER))


def causal_labels(sequence, n):
    """At index t, predict seq[t+1]; label if its ending n-gram
    has already appeared entirely in seq[:t+1]. No future leakage."""
    known = set()
    out = []
    for t in range(len(sequence) - 1):
        if t + 1 >= n:
            gram = tuple(sequence[t + 1 - n:t + 1])
            if min(gram) >= len(SPECIAL):
                known.add(gram)
        candidate = tuple(sequence[max(0, t + 2 - n):t + 2])
        out.append(float(len(candidate) == n and candidate in known))
    return out


class InstructDataset(Dataset):
    def __init__(self, rows, tokenizer, context, ngram):
        self.rows, self.tok = rows, tokenizer
        self.context, self.ngram = context, ngram

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        p, a = self.rows[index]
        prompt = self.tok.encode(p)[:self.context // 2]
        prefix = [BOS] + prompt + [ANSWER]
        # Reserve a position for EOS only when the answer fits.
        remaining = self.context + 1 - len(prefix)
        answer = self.tok.encode(a)
        tail = (answer + [EOS])[:remaining]
        seq = prefix + tail
        x = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:], dtype=torch.long)
        # No loss on instruction or separator; answer/EOS only.
        y[:len(prefix) - 1] = -100
        p_mask = torch.zeros_like(x, dtype=torch.bool)
        p_mask[1:len(prefix) - 1] = True
        copy = torch.tensor(causal_labels(seq, self.ngram))
        # Exclude n-grams containing special/unknown tokens from detector loss.
        eligible = torch.tensor([
            t + 2 >= self.ngram and
            min(seq[max(0, t + 2-self.ngram):t + 2]) >= len(SPECIAL)
            for t in range(len(x))
        ], dtype=torch.bool)
        eligible &= y.ne(-100)
        return x, y, p_mask, copy, eligible


def collate(rows):
    return tuple(nn.utils.rnn.pad_sequence(
        [r[i] for r in rows], batch_first=True, padding_value=pad
    ) for i, pad in enumerate((PAD, -100, False, 0., False)))


class Subsetifier(nn.Module):
    """Learned channel gates and reduced-dimensional projection."""
    def __init__(self, width, subset_width):
        super().__init__()
        self.select = nn.Linear(width, subset_width)
        self.project = nn.Linear(width, subset_width)

    def forward(self, x):
        return self.project(x) * torch.sigmoid(self.select(x))


class VerbatimDeduction(nn.Module):
    def __init__(self, width, subset_width):
        super().__init__()
        self.input_subset = Subsetifier(width, subset_width)
        self.midstate_subset = Subsetifier(width, subset_width)
        self.neurons = nn.Sequential(nn.Linear(3 * subset_width, width),
                                     nn.GELU(), nn.Linear(width, width))
        self.detector = nn.Linear(width, 1)
        self.deduction = nn.Linear(width, width)

    def forward(self, x, h, prompt_mask, strength):
        sx = self.input_subset(x)
        mask = prompt_mask.unsqueeze(-1).to(sx.dtype)
        # A causal prompt-only subset, reused at every response position.
        sx = (sx * mask).cumsum(1) / mask.cumsum(1).clamp_min(1)
        sh = self.midstate_subset(h)
        features = self.neurons(torch.cat((sx, sh, sx * sh), dim=-1))
        logit = self.detector(features).squeeze(-1)
        p = logit.sigmoid()
        deduction = self.deduction(features).sigmoid()
        corrected = h * (1 - strength * p.unsqueeze(-1) * deduction)
        return corrected, logit


class CombIndexBuilder:
    """Incremental instruction-only keyword co-occurrence index.

    An instruction contributes all of its known word types to every
    occupied source channel. Answers and held-out records are never
    indexed. CPU accumulation avoids huge pairwise vocab matrices.
    """
    def __init__(self, tokenizer, bins):
        self.tok = tokenizer
        self.bins = bins
        self.vocab = len(tokenizer.vocab)
        self.counts = torch.zeros(bins, self.vocab, dtype=torch.float32)
        self.documents = torch.zeros(self.vocab, dtype=torch.float32)
        self.total = 0

    @staticmethod
    def channel(token, bins):
        return (token * 2654435761) % bins

    def add(self, rows):
        indices, doc_ids = [], []
        def flush():
            if indices:
                ix = torch.tensor(indices, dtype=torch.long)
                self.counts.view(-1).index_add_(
                    0, ix, torch.ones(ix.numel(), dtype=torch.float32))
                indices.clear()
            if doc_ids:
                ix = torch.tensor(doc_ids, dtype=torch.long)
                self.documents.index_add_(
                    0, ix, torch.ones(ix.numel(), dtype=torch.float32))
                doc_ids.clear()
        for prompt, _answer in rows:
            ids = sorted({i for i in self.tok.encode(prompt)
                          if i >= len(SPECIAL)})
            self.total += 1
            if not ids:
                continue
            doc_ids.extend(ids)
            occupied = {self.channel(i, self.bins) for i in ids}
            for channel in occupied:
                base = channel * self.vocab
                indices.extend(base + i for i in ids)
            if len(indices) >= 262144:
                flush()
        flush()

    @torch.no_grad()
    def install(self, comb):
        # Conditional token probabilities for each keyword channel.
        rows = self.counts / self.counts.sum(1, keepdim=True).clamp_min(1)
        global_prob = self.documents / self.documents.sum().clamp_min(1)
        idf = torch.log((1 + self.total) / (1 + self.documents)) + 1
        idf.masked_fill_(self.documents.eq(0), 0)
        comb.associations.copy_(rows)
        comb.global_prob.copy_(global_prob)
        comb.idf.copy_(idf)


class InstructionFrequencyComb(nn.Module):
    """Discrete spectral frequency comb with equally spaced FFT teeth.

    The prompt's IDF-weighted keyword occupancy forms a channel signal.
    A periodic spectral mask retains harmonics 0, spacing, 2*spacing...
    The filtered signal is inverse transformed and blended with the
    original keyword signal before querying the instruction index.
    """
    def __init__(self, vocab_size, bins=128, spacing=4, echo=0.5):
        super().__init__()
        self.bins, self.spacing, self.echo = bins, spacing, echo
        self.register_buffer("associations", torch.zeros(bins, vocab_size))
        self.register_buffer("global_prob", torch.zeros(vocab_size))
        self.register_buffer("idf", torch.zeros(vocab_size))
        channel = (torch.arange(vocab_size) * 2654435761) % bins
        self.register_buffer("channel", channel, persistent=False)
        frequencies = torch.arange(bins // 2 + 1)
        self.register_buffer("teeth", frequencies.remainder(spacing).eq(0),
                             persistent=False)

    def distribution(self, tokens, prompt_mask):
        # Only supplied prompt keywords are eligible, never answer tokens.
        weights = self.idf[tokens] * prompt_mask.to(self.idf.dtype)
        query = torch.zeros(tokens.shape[0], self.bins, device=tokens.device,
                            dtype=torch.float32)
        query.scatter_add_(1, self.channel[tokens], weights.float())
        total = query.sum(1, keepdim=True)
        query = query / total.clamp_min(1e-8)

        spectrum = torch.fft.rfft(query, dim=-1)
        filtered = torch.fft.irfft(spectrum * self.teeth, n=self.bins, dim=-1)
        filtered = filtered.clamp_min(0)
        filtered = filtered / filtered.sum(1, keepdim=True).clamp_min(1e-8)
        comb = (1 - self.echo) * query + self.echo * filtered

        prior = comb @ self.associations.float()
        mass = prior.sum(1, keepdim=True)
        prior = prior / mass.clamp_min(1e-8)
        valid = (total > 0) & (mass > 0)
        # If no known keyword matches, the comb has no contextual effect.
        return torch.where(valid, prior, self.global_prob.unsqueeze(0)), valid

    def bias(self, tokens, prompt_mask, strength=0.35):
        """Log-space injection equals a normalized multiplicative
        correction of the LLM's floating-point token probabilities.
        """
        prior, valid = self.distribution(tokens, prompt_mask)
        base = self.global_prob.unsqueeze(0).float()
        # Background smoothing and bounded log-lift limit rare-word spikes.
        smoothed = 0.9 * prior + 0.1 * base
        lift = (torch.log(smoothed.clamp_min(1e-9)) -
                torch.log(base.clamp_min(1e-9))).clamp(-4, 4)
        # Do not alter EOS, unknown tokens, or words with no corpus evidence.
        lift = torch.where((base > 0) & valid, lift, torch.zeros_like(lift))
        return strength * lift


class VPDLLM(nn.Module):
    def __init__(self, vocab_size, width=128, layers=4, heads=4,
                 context=256, subset_width=64, max_arrays=8, dropout=0.1,
                 comb_bins=128, comb_spacing=4, comb_echo=0.5):
        super().__init__()
        self.context, self.max_arrays = context, max_arrays
        self.active_arrays = 1
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.position = nn.Embedding(context, width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, width * 4, dropout,
                                        activation="gelu", batch_first=True,
                                        norm_first=True)
            for _ in range(layers)
        ])
        self.pae = nn.ModuleList([
            VerbatimDeduction(width, subset_width) for _ in range(max_arrays)
        ])
        self.mixture = nn.Linear(width, max_arrays)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)
        self.frequency_comb = InstructionFrequencyComb(
            vocab_size, comb_bins, comb_spacing, comb_echo)
        self.register_buffer("causal_mask", torch.ones(
            context, context, dtype=torch.bool).triu(1), persistent=False)

    def expand_epoch(self, epoch):
        self.active_arrays = min(epoch + 1, self.max_arrays)

    def forward(self, tokens, prompt_mask, strength=0.25,
                comb_bias=None, response_mask=None):
        length = tokens.size(1)
        if length > self.context:
            raise ValueError("Context window exceeded.")
        x = self.embedding(tokens)
        h = x + self.position(torch.arange(length, device=tokens.device))
        # Right padding cannot affect earlier non-padding tokens.
        for layer in self.layers:
            h = layer(h, src_mask=self.causal_mask[:length, :length])
        weights = self.mixture(h)[..., :self.active_arrays].float().softmax(-1)
        states, logits = [], []
        for branch in self.pae[:self.active_arrays]:
            state, logit = branch(x, h, prompt_mask, strength)
            states.append(state)
            logits.append(logit)
        branch_logits = torch.stack(logits, -1).float()
        propensity = (branch_logits.sigmoid() * weights).sum(-1)
        h = (torch.stack(states, -2) * weights.to(h.dtype).unsqueeze(-1)).sum(-2)
        logits = self.output(self.norm(h))
        if comb_bias is not None:
            # All prompt words are available only after the answer separator.
            # Keep earlier logits strictly causal and untouched.
            if response_mask is None:
                response_mask = tokens.eq(ANSWER).cumsum(1).gt(0)
            logits = logits.float() + (comb_bias.unsqueeze(1) *
                                       response_mask.unsqueeze(-1))
        return logits, propensity, branch_logits

    @torch.inference_mode()
    def generate(self, tokenizer, prompt, length=128, temperature=0.2,
                 top_p=0.9, strength=0.25, comb_strength=0.35):
        self.eval()
        device = self.embedding.weight.device
        prefix = [BOS] + tokenizer.encode(prompt)[:self.context // 2] + [ANSWER]
        tokens = torch.tensor([prefix], device=device)
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        mask[:, 1:-1] = True
        scores = []
        # Hotwire the real prompt's comb once; preserve it when the
        # autoregressive context window slides beyond the original prompt.
        comb_bias = self.frequency_comb.bias(tokens, mask, comb_strength)
        for _ in range(length):
            response = torch.arange(tokens.size(1), device=device).unsqueeze(0)
            response = response >= len(prefix) - 1
            logits, p, _ = self(tokens[:, -self.context:],
                               mask[:, -self.context:], strength,
                               comb_bias, response[:, -self.context:])
            scores.append(p[0, -1].item())
            last = logits[0, -1].float()
            last[[PAD, BOS, UNK, ANSWER]] = -torch.inf
            if temperature == 0:
                nxt = last.argmax().view(1, 1)
            else:
                probs = (last / temperature).softmax(-1)
                sorted_p, order = probs.sort(descending=True)
                remove = sorted_p.cumsum(-1) - sorted_p >= top_p
                sorted_p = sorted_p.masked_fill(remove, 0)
                nxt = order[torch.multinomial(sorted_p, 1)].view(1, 1)
            tokens = torch.cat((tokens, nxt), dim=1)
            mask = F.pad(mask, (0, 1), value=False)
            if nxt.item() == EOS:
                break
        generated = tokens[0, len(prefix):].tolist()
        return tokenizer.decode(generated), generated, scores


class Metrics:
    def __init__(self):
        self.totals = Counter()

    def add(self, logits, y, p, labels, eligible, lm_sum, aux_sum):
        t = self.totals
        valid = y.ne(-100)
        negative = eligible & labels.eq(0)
        positive = eligible & labels.eq(1)
        with torch.no_grad():
            # Collect scalars in one GPU-to-CPU transfer.
            values = torch.stack([
                valid.sum(), (logits.argmax(-1).eq(y) & valid).sum(),
                lm_sum.detach(), eligible.sum(), labels[eligible].sum(),
                p[eligible].sum(), negative.sum(), p[negative].sum(),
                positive.sum(), p[positive].sum(), aux_sum.detach()
            ]).float().cpu().tolist()
        t.update(dict(zip(("tokens","correct","lm","eligible","overlap",
                           "p","negative","p_negative","positive",
                           "p_positive","aux"), values)))

    def summary(self):
        t = self.totals
        def rate(a, b):
            return t[a] / t[b] if t[b] else None
        lm = rate("lm", "tokens")
        return {
            "loss": lm, "ppl": math.exp(min(lm, 30)) if lm is not None else None,
            "token_acc": rate("correct", "tokens"),
            "overlap": rate("overlap", "eligible"),
            "propensity": rate("p", "eligible"),
            "p_no_overlap": rate("p_negative", "negative"),
            "p_overlap": rate("p_positive", "positive"),
            "detector_bce": rate("aux", "eligible"),
        }


def run_epoch(model, loader, device, args, optimizer=None, strength=None,
              comb_strength=None):
    training = optimizer is not None
    model.train(training)
    metrics = Metrics()
    strength = args.strength if strength is None else strength
    comb_strength = args.comb_strength if comb_strength is None else comb_strength
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, y, pm, labels, eligible in tqdm(loader, desc="train" if training else "valid"):
            x, y, pm, labels, eligible = [v.to(device, non_blocking=True)
                                          for v in (x, y, pm, labels, eligible)]
            comb_bias = model.frequency_comb.bias(x, pm, comb_strength)
            logits, p, branches = model(x, pm, strength, comb_bias)
            lm_sum = F.cross_entropy(logits.flatten(0, 1), y.flatten(),
                                     ignore_index=-100, reduction="sum")
            lm = lm_sum / y.ne(-100).sum().clamp_min(1)
            # Both the mixture and each independently expanded branch learn.
            # No empty-mask mean or NaN when a batch contains no eligible n-grams.
            target = labels.unsqueeze(-1).expand_as(branches)
            branch_bce = F.binary_cross_entropy_with_logits(
                branches, target, reduction="none").mean(-1)
            mix_bce = F.binary_cross_entropy(
                p.clamp(1e-6, 1 - 1e-6), labels, reduction="none")
            aux_sum = (((mix_bce + branch_bce) * 0.5) * eligible).sum()
            aux = aux_sum / eligible.sum().clamp_min(1)
            loss = lm + args.aux_weight * aux
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            metrics.add(logits, y, p, labels, eligible, lm_sum, aux_sum)
    return metrics.summary()


def show_metrics(name, metrics):
    print(name + " | " + " | ".join(
        f"{k}={v:.5f}" if v is not None else f"{k}=N/A"
        for k, v in metrics.items()))


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; install a CUDA-enabled PyTorch build.")
    return torch.device(name)


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
    train_rows, valid_rows = split_records(records(args.dataset, args.limit),
                                            args.validation, args.seed)
    tokenizer = WordTokenizer.fit(train_rows, args.vocab)
    train_ds = InstructDataset(train_rows, tokenizer, args.context, args.ngram)
    valid_ds = InstructDataset(valid_rows, tokenizer, args.context, args.ngram)
    config = dict(vocab_size=len(tokenizer.vocab), width=args.width,
                  layers=args.layers, heads=args.heads, context=args.context,
                  subset_width=args.subset_width, max_arrays=args.arrays,
                  dropout=args.dropout, comb_bins=args.comb_bins,
                  comb_spacing=args.comb_spacing, comb_echo=args.comb_echo)
    model = VPDLLM(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    comb_builder = CombIndexBuilder(tokenizer, args.comb_bins)
    def loader(ds, shuffle=False):
        return DataLoader(ds, batch_size=args.batch, shuffle=shuffle,
                          collate_fn=collate, num_workers=0,
                          pin_memory=device.type == "cuda")
    val_loader = loader(valid_ds)
    print(f"Device: {device} | Vocabulary: {len(tokenizer.vocab)} | "
          f"Train: {len(train_ds)} | Validation: {len(valid_ds)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    checkpoint = Path(args.model)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    previous = 0
    for epoch in range(args.epochs):
        # Nested, growing epoch data: each new portion is distinct.
        fraction = args.start_fraction + (1 - args.start_fraction) * (
            epoch / max(1, args.epochs - 1))
        if args.epochs == 1:
            fraction = 1.0
        count = min(len(train_ds), max(1, math.ceil(len(train_ds) * fraction)))
        model.expand_epoch(epoch)
        print(f"\nEpoch {epoch + 1}/{args.epochs} | arrays={model.active_arrays} | "
              f"records={count} | new={count - previous}")
        # Index the extra instruction portion exactly once. All active
        # prior instructions remain represented in the spectral comb.
        comb_builder.add(train_rows[previous:count])
        comb_builder.install(model.frequency_comb)
        previous = count
        print(f"Comb: {args.comb_bins} bins | spacing={args.comb_spacing} | "
              f"indexed instructions={comb_builder.total} | "
              f"strength={args.comb_strength}")
        tr = run_epoch(model, loader(Subset(train_ds, range(count)), True),
                       device, args, optimizer)
        va = run_epoch(model, val_loader, device, args)
        show_metrics("TRAIN", tr)
        show_metrics("VALID", va)
        if args.ablation:
            show_metrics("VALID WITHOUT DEDUCTION",
                         run_epoch(model, val_loader, device, args, strength=0))
            show_metrics("VALID WITHOUT FREQUENCY COMB",
                         run_epoch(model, val_loader, device, args, comb_strength=0))
        if va["loss"] is None or not math.isfinite(va["loss"]):
            raise RuntimeError("Invalid validation loss; checkpoint not saved.")
        # Save only after a completed, finite validation pass.
        temp = checkpoint.with_name(checkpoint.name + ".tmp")
        torch.save({
            "model": model.state_dict(), "config": config,
            "vocab": tokenizer.vocab, "active_arrays": model.active_arrays,
            "epoch": epoch + 1, "strength": args.strength,
            "ngram": args.ngram, "validation": va,
            "comb_strength": args.comb_strength,
        }, temp)
        temp.replace(checkpoint)
        print(f"Saved: {checkpoint}")


def generation_report(prefix, output, scores, n):
    # Compare actual output n-grams to prior prompt and generated text.
    stream = prefix + output
    labels = causal_labels(stream, n)
    start = len(prefix) - 1
    checks = []
    for i, val in enumerate(labels[start:]):
        t = start + i
        gram = stream[max(0, t+2-n):t+2]
        if len(gram) == n and min(gram) >= len(SPECIAL):
            checks.append((val, scores[i]))
    if not checks:
        print("No eligible generated n-grams.")
        return
    novel = [p for v, p in checks if not v]
    print(f"Actual causal overlap: {sum(v for v,p in checks)/len(checks):.4f}")
    print(f"Mean predicted propensity: {sum(p for v,p in checks)/len(checks):.4f}")
    print("Propensity without overlap: " +
          (f"{sum(novel)/len(novel):.4f}" if novel else "N/A"))


def infer(args):
    device = get_device(args.device)
    ck = torch.load(args.model, map_location=device, weights_only=True)
    model = VPDLLM(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.active_arrays = ck["active_arrays"]
    tok = WordTokenizer(ck["vocab"])
    strength = ck["strength"] if args.strength is None else args.strength
    comb_strength = ck.get("comb_strength", 0.35) if args.comb_strength is None else args.comb_strength
    print(f"Device: {device} | Arrays: {model.active_arrays} | "
          f"Deduction: {strength} | Comb: {comb_strength}")
    def respond(prompt):
        answer, ids, scores = model.generate(tok, prompt, args.length,
                                            args.temperature, args.top_p, strength, comb_strength)
        print("Assistant:", answer)
        if args.metrics:
            prefix = [BOS] + tok.encode(prompt)[:model.context // 2] + [ANSWER]
            generation_report(prefix, ids, scores, ck["ngram"])
            with torch.no_grad():
                pt = torch.tensor([prefix], device=device)
                pm = torch.zeros_like(pt, dtype=torch.bool)
                pm[:, 1:-1] = True
                prior, valid = model.frequency_comb.distribution(pt, pm)
                if bool(valid.item()):
                    values, indices = prior[0].topk(min(8, len(tok.vocab)))
                    print("Frequency comb associations: " + ", ".join(
                        f"{tok.vocab[i]}={v:.4f}"
                        for i, v in zip(indices.tolist(), values.tolist()) if v > 0))
                else:
                    print("Frequency comb: no indexed prompt keywords")
    if args.prompt is not None:
        respond(args.prompt)
        return
    while True:
        try:
            prompt = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() in ("/exit", "/quit"):
            break
        if prompt:
            respond(prompt)


def self_test():
    # Known repeat: the final 5,6,7 triple already exists in causal history.
    assert causal_labels([BOS,5,6,7,5,6,7], 3)[-1] == 1
    assert causal_labels([BOS,5,6,7], 3)[-1] == 0
    assert causal_labels([BOS,5,6,UNK,5,6,UNK], 3)[-1] == 0
    rows = [("what is water", "water is a liquid"),
            ("repeat these words", "repeat these words again")]
    tok = WordTokenizer.fit(rows, 64)
    ds = InstructDataset(rows, tok, 16, 3)
    x,y,pm,labels,eligible = collate([ds[0],ds[1]])
    model = VPDLLM(len(tok.vocab), 16, 1, 2, 16, 8, 3, 0)
    model.expand_epoch(1)
    builder = CombIndexBuilder(tok, model.frequency_comb.bins)
    builder.add(rows[:1])
    builder.add(rows[1:])
    builder.install(model.frequency_comb)
    prior, valid = model.frequency_comb.distribution(x, pm)
    assert valid.all() and torch.allclose(prior.sum(1), torch.ones(len(rows)))
    bias = model.frequency_comb.bias(x, pm)
    assert torch.isfinite(bias).all()
    missing = model.frequency_comb.bias(x, torch.zeros_like(pm))
    assert torch.equal(missing, torch.zeros_like(missing))
    assert torch.equal(model.frequency_comb.bias(x, pm, 0), torch.zeros_like(bias))
    logits,p,b = model(x,pm,comb_bias=bias)
    assert logits.shape[:2] == x.shape and b.shape[-1] == 2
    loss = F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
    loss.backward()
    assert model.pae[1].detector.weight.grad is not None
    model.eval()
    changed = x.clone()
    changed[:, -1] = 5
    with torch.no_grad():
        z1,_,_ = model(x,pm)
        z2,_,_ = model(changed,pm)
    assert torch.allclose(z1[:,:-1],z2[:,:-1],atol=1e-5)
    reply,ids,scores = model.generate(tok,"what is water",length=3)
    assert len(ids) == len(scores)
    print("Self-test passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True)
    t.add_argument("--model", default="vpd_comb.pt")
    t.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--width", type=int, default=128)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--context", type=int, default=256)
    t.add_argument("--subset-width", type=int, default=64)
    t.add_argument("--arrays", type=int, default=8)
    t.add_argument("--vocab", type=int, default=16000)
    t.add_argument("--ngram", type=int, default=5)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--strength", type=float, default=0.25)
    t.add_argument("--aux-weight", type=float, default=0.2)
    t.add_argument("--validation", type=float, default=0.05)
    t.add_argument("--start-fraction", type=float, default=0.125)
    t.add_argument("--seed", type=int, default=1234)
    t.add_argument("--comb-bins", type=int, default=128)
    t.add_argument("--comb-spacing", type=int, default=8)
    t.add_argument("--comb-echo", type=float, default=0.9)
    t.add_argument("--comb-strength", type=float, default=0.35)
    t.add_argument("--ablation", action="store_true")
    g = sub.add_parser("generate")
    g.add_argument("--model", default="vpd_comb.pt")
    g.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    g.add_argument("--prompt")
    g.add_argument("--length", type=int, default=256)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-p", type=float, default=0.9)
    g.add_argument("--strength", type=float)
    g.add_argument("--comb-strength", type=float)
    g.add_argument("--metrics", action="store_true")
    sub.add_parser("self-test")
    args = p.parse_args()
    if args.mode == "train":
        if min(args.epochs,args.batch,args.width,args.heads,args.layers,
               args.subset_width,args.arrays) < 1 or args.context < 8:
            p.error("Positive model/training dimensions and context >= 8 required.")
        if args.width % args.heads or args.vocab <= len(SPECIAL):
            p.error("width must divide by heads; vocab must exceed special tokens.")
        if not (2 <= args.ngram <= args.context and 0 < args.validation < 1
                and 0 < args.start_fraction <= 1 and 0 <= args.strength <= 1
                and 0 <= args.dropout < 1 and args.aux_weight >= 0
                and args.lr > 0 and args.limit >= 0
                and 4 <= args.comb_bins <= 2048
                and 1 <= args.comb_spacing <= args.comb_bins // 2
                and args.comb_bins % args.comb_spacing == 0
                and 0 <= args.comb_echo <= 1 and 0 <= args.comb_strength <= 2):
            p.error("Invalid training settings.")
        train(args)
    elif args.mode == "generate":
        if not (args.length > 0 and args.temperature >= 0 and 0 < args.top_p <= 1
                and (args.strength is None or 0 <= args.strength <= 1)
                and (args.comb_strength is None or 0 <= args.comb_strength <= 2)):
            p.error("Invalid generation settings.")
        infer(args)
    else:
        self_test()


if __name__ == "__main__":
    main()
