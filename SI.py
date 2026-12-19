"""Minimal Alpaca instruction LLM: BPE + GRU + train + generate."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

# Settings
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "alpaca_gpt4_data.json"
CHECKPOINT = ROOT / "alpaca_minimal.pt"
SAMPLES = 52000
EPOCHS = 8
BATCH = 16
WIDTH = 128
CONTEXT = 256
VOCAB = 4000
MAX_NEW = 96
TEMPERATURE = 0.7
RETRAIN = False  # True: train again from scratch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PAD, UNK, BOS, EOS, SEP = range(5)
SPECIAL = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SEP>"]


def load_data():
    with DATASET.open(encoding="utf-8-sig") as f:
        data = json.load(f)
    rows = []
    for r in data:
        if not isinstance(r, dict):
            continue
        q, a, extra = r.get("instruction"), r.get("output"), r.get("input", "")
        if not isinstance(q, str) or not isinstance(a, str) or not q.strip() or not a.strip():
            continue
        if isinstance(extra, str) and extra.strip():
            q += "\nInput: " + extra.strip()
        rows.append((q.strip(), a.strip()))
        if len(rows) >= SAMPLES:
            break
    if not rows:
        raise ValueError("No valid Alpaca instruction/output records")
    return rows


class LLM(nn.Module):
    def __init__(self, vocab, width):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width, padding_idx=PAD)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.out = nn.Linear(width, vocab)

    def forward(self, x, state=None):
        h, state = self.gru(self.embedding(x), state)
        return self.out(h), state


def prompt_ids(tok, text, context):
    return tok.encode(text).ids[:context // 2 - 2]


def pack(tok, q, a, context):
    q = prompt_ids(tok, q, context)
    a = tok.encode(a).ids
    room = context - len(q) - 2
    seq = [BOS] + q + [SEP] + a[:room]
    if len(a) <= room:
        seq.append(EOS)
    x, y = seq[:-1], seq[1:]
    y[:len(q) + 1] = [-100] * (len(q) + 1)
    pad = context - len(x)
    return x + [PAD] * pad, y + [-100] * pad


def train():
    rows = load_data()
    tok = Tokenizer(models.BPE(unk_token=SPECIAL[UNK]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        (text for row in rows for text in row),
        trainer=trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=SPECIAL,
                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
    )
    model = LLM(tok.get_vocab_size(), WIDTH).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)

    def collate(batch):
        pairs = [pack(tok, q, a, CONTEXT) for q, a in batch]
        return torch.tensor([x for x, _ in pairs]), torch.tensor([y for _, y in pairs])

    loader = DataLoader(rows, batch_size=BATCH, shuffle=True, collate_fn=collate)
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}/{EPOCHS} | loss={total / len(loader):.4f}", flush=True)
        torch.save(dict(model=model.state_dict(), tokenizer=tok.to_str(),
                        width=WIDTH, context=CONTEXT), CHECKPOINT)
    return model, tok, CONTEXT


@torch.no_grad()
def generate(model, tok, text, context):
    model.eval()
    ids = [BOS] + prompt_ids(tok, text, context) + [SEP]
    logits, state = model(torch.tensor([ids], device=DEVICE))
    output = []
    for _ in range(min(MAX_NEW, context - len(ids))):
        z = logits[:, -1].float().clone()
        z[:, [PAD, UNK, BOS, SEP]] = -torch.inf
        token = (torch.multinomial((z / TEMPERATURE).softmax(-1), 1)
                 if TEMPERATURE > 0 else z.argmax(-1, keepdim=True))
        if token.item() == EOS:
            break
        output.append(token.item())
        logits, state = model(token, state)
    return tok.decode(output)


def main():
    if TEMPERATURE < 0 or not 8 <= CONTEXT or min(SAMPLES, EPOCHS, BATCH, WIDTH, MAX_NEW) < 1:
        raise ValueError("Invalid settings")
    print("Device:", DEVICE)
    if RETRAIN or not CHECKPOINT.is_file():
        model, tok, context = train()
    else:
        ck = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
        tok = Tokenizer.from_str(ck["tokenizer"])
        model = LLM(tok.get_vocab_size(), ck["width"]).to(DEVICE)
        model.load_state_dict(ck["model"])
        context = ck["context"]
    while True:
        try:
            text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("exit", "quit", "/exit"):
            break
        if text:
            print("LLM>", generate(model, tok, text, context))


if __name__ == "__main__":
    main()
