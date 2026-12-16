import argparse
import time
import json
import math
import random
import re
from collections import Counter, defaultdict

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

PAD, UNK, BOS, EOS, SEP = range(5)
SPECIAL = ['<PAD>', '<UNK>', '<BOS>', '<EOS>', '<SEP>']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def words(text):
    return str(text).lower().split()


def features(text):
    w = words(text)
    return {" ".join(w[i:i + 5]) for i in range(len(w) - 4)} if len(w) >= 5 else set(w)


def conversation_pairs(row):
    turns = row.get("conversations") or row.get("messages")
    if isinstance(turns, list):
        history = []
        pending = False
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("from", turn.get("role", ""))).lower()
            value = turn.get("value", turn.get("content", ""))
            if not isinstance(value, str) or not value.strip():
                continue
            value = value.strip()
            if role in ("human", "user"):
                history.append("User: " + value)
                pending = True
            elif role in ("gpt", "assistant", "bot"):
                if pending:
                    yield "\n".join(history) + "\nAssistant:", value
                history.append("Assistant: " + value)
                pending = False
            elif role == "system":
                history.append("System: " + value)
        return
    q = next((str(row[k]) for k in ("instruction","prompt","question","query","user") if row.get(k)), "")
    q = (q + " " + str(row.get("input") or "")).strip()
    a = next((str(row[k]) for k in ("output","response","answer","completion","text","assistant") if row.get(k)), "")
    yield ("User: " + q + "\nAssistant:" if q else ""), a


def load_dataset(path, limit):
    with open(path, encoding="utf-8-sig") as f:
        data = (json.loads(line) for line in f if line.strip()) if path.lower().endswith(".jsonl") else json.load(f)
        if isinstance(data, dict):
            data = data.get("data", data.get("train", [data]))
        pairs, seen = [], set()
        for row in data:
            if not isinstance(row, dict):
                continue
            for q, a in conversation_pairs(row):
                if words(q) and words(a) and (q, a) not in seen:
                    pairs.append((q, a))
                    seen.add((q, a))
                if limit and len(pairs) >= limit:
                    break
            if limit and len(pairs) >= limit:
                break
    if len(pairs) < 2:
        raise ValueError("Need at least two valid instruction/response examples")
    print(f"Loaded {len(pairs):,} instruction/response pairs", flush=True)
    return pairs


class AssociationGenerator:
    def __init__(self, pairs, alpha, threshold):
        self.pairs = pairs
        self.alpha = alpha
        self.threshold = threshold
        self.contexts = [features(q) for q, a in pairs]
        self.index = defaultdict(list)
        for i, context in enumerate(self.contexts):
            for feature in context:
                self.index[feature].append(i)

    def count(self, i):
        context = self.contexts[i]
        candidates = Counter()
        for feature in context:
            candidates.update(self.index[feature])
        candidates.pop(i, None)
        return sum(inter / (len(context) + len(self.contexts[j]) - inter) >= self.threshold
                   for j, inter in candidates.items())

    def generate(self):
        rows = []
        for i, (q, a) in enumerate(self.pairs):
            N = self.count(i)
            rows.append(dict(instruction=q, response=a, e=math.e, N=N))
            if (i + 1) % 1000 == 0:
                print(f'Associations: {i+1}/{len(self.pairs)}', flush=True)
        max_N = max(r['N'] for r in rows)
        for r in rows:
            # Shift growth scores to prevent overflow; floor prevents underflow.
            x = math.exp(max(-60.0, self.alpha * (r['N'] - max_N)))
            r['x'] = x
            r['weight'] = math.exp(math.log(x))
        rows = sorted(rows, key=lambda r: (r['weight'], r['N']))
        mean = sum(r['weight'] for r in rows) / len(rows)
        for r in rows:
            r['train_weight'] = r['weight'] / mean
        return rows


class Vocabulary:
    def __init__(self, pairs=None, size=15000, tokenizer_json=None):
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
        if tokenizer_json is None:
            self.tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL[UNK]))
            self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            self.tokenizer.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=size, min_frequency=2, special_tokens=SPECIAL,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
            self.tokenizer.train_from_iterator(
                (text for q, a in pairs for text in (q, a)), trainer=trainer,
                length=2*len(pairs))
        else:
            self.tokenizer = Tokenizer.from_str(tokenizer_json)
        self.tokens = [self.tokenizer.id_to_token(i) for i in range(self.tokenizer.get_vocab_size())]
        if self.tokens[:len(SPECIAL)] != SPECIAL:
            raise ValueError('Invalid BPE special token IDs')

    def encode(self, text):
        return self.tokenizer.encode(str(text), add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def serialize(self):
        return self.tokenizer.to_str()


class InstructionDataset(Dataset):
    def __init__(self, rows, vocab, context):
        self.rows, self.vocab, self.context = rows, vocab, context

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        q = self.vocab.encode(r['instruction'])[-(self.context//2):]
        a = self.vocab.encode(r['response'])
        available = self.context - len(q) - 2
        # Do not teach premature EOS on truncated responses.
        seq = [BOS] + q + [SEP] + a[:available]
        if len(a) <= available:
            seq.append(EOS)
        x, y = seq[:-1], seq[1:]
        y[:len(q)+1] = [-100]*(len(q)+1)
        pad = self.context-len(x)
        return (torch.tensor(x+[PAD]*pad), torch.tensor(y+[-100]*pad),
                torch.tensor(r.get('train_weight', 1.0), dtype=torch.float32))


class Model(nn.Module):
    def __init__(self, vocab, width, layers, candidates=4):
        super().__init__()
        self.K = candidates
        self.embedding = nn.Embedding(vocab, width, padding_idx=PAD)
        self.context = nn.GRU(width, width, layers, batch_first=True)
        self.constructor = nn.Linear(width, candidates * width)
        self.selector = nn.Linear(width, 1)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab)

    def forward(self, x, hidden=None):
        h, hidden = self.context(self.embedding(x), hidden)
        B,T,D = h.shape
        candidates = self.constructor(h).reshape(B,T,self.K,D).tanh()
        probabilities = self.selector(candidates).softmax(dim=2)
        solution = (candidates * probabilities).sum(dim=2)
        return self.output(self.norm(h + solution)), hidden


@torch.no_grad()
def validate(model, loader):
    model.eval()
    loss = correct = count = 0
    for x,y,_ in loader:
        x,y = x.to(DEVICE),y.to(DEVICE)
        z,_ = model(x)
        loss += F.cross_entropy(z.flatten(0,1), y.flatten(), ignore_index=-100, reduction='sum').item()
        mask = y.ne(-100)
        correct += ((z.argmax(-1)==y)&mask).sum().item()
        count += mask.sum().item()
    if count == 0:
        raise RuntimeError("Validation contains no target tokens; epoch not counted.")
    return loss/count, correct/count


def train(args):
    pairs = load_dataset(args.dataset, args.limit)
    random.shuffle(pairs)
    split = max(1,min(len(pairs)-1,int(.9*len(pairs))))
    train_pairs, test_pairs = pairs[:split], pairs[split:]
    rows = AssociationGenerator(train_pairs,args.axiom,args.threshold).generate()
    print('Device:',DEVICE,'Training:',len(rows),'Validation:',len(test_pairs))
    print('N min/max:',min(r['N'] for r in rows),max(r['N'] for r in rows))
    print('Weight min/max:',rows[0]['weight'],rows[-1]['weight'])
    if args.export:
        with open(args.export,'w',encoding='utf-8') as f:
            json.dump(rows,f,indent=2)
    vocab = Vocabulary(train_pairs,args.vocab)
    test_rows = [dict(instruction=q,response=a) for q,a in test_pairs]
    loader = DataLoader(InstructionDataset(rows,vocab,args.context),batch_size=args.batch,shuffle=True)
    test = DataLoader(InstructionDataset(test_rows,vocab,args.context),batch_size=args.batch)
    model = Model(len(vocab.tokens),args.width,args.layers).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr)
    # Baseline validation is not a trained epoch.
    best_val, best_acc = validate(model, test)
    if not all(map(math.isfinite, (best_val, best_acc))):
        raise RuntimeError('Invalid baseline validation')
    trained_epochs = 0
    best_val, best_acc = float('inf'), 0.0
    parameters = sum(p.numel() for p in model.parameters())
    print(f'Fixed parameters: {parameters:,} | Train batches: {len(loader)} | Validation batches: {len(test)}')

    while trained_epochs < args.epochs:
        started = time.perf_counter()
        model.train()
        total = 0.0
        for step,(x,y,w) in enumerate(loader,1):
            x,y,w = x.to(DEVICE),y.to(DEVICE),w.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            z,_ = model(x)
            losses = F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction='none').view_as(y)
            per_example = losses.sum(1)/y.ne(-100).sum(1).clamp_min(1)
            loss = (per_example*w).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            total += loss.item()
            if step%25==0:
                print(f'Pending epoch {trained_epochs+1} | Batch {step}/{len(loader)} | Loss {total/step:.4f}',flush=True)
        val,acc = validate(model,test)
        if not all(map(math.isfinite, (val, acc, total))):
            raise RuntimeError('Nonfinite training or validation; epoch not counted')
        trained_epochs += 1
        improved = val < best_val
        if improved:
            best_val, best_acc = val, acc
        checkpoint = dict(model=model.state_dict(), tokens=vocab.tokens, tokenizer_json=vocab.serialize(),
                          width=args.width, layers=args.layers, context=args.context,
                          architecture='association_puzzle_bpe', axiom=args.axiom,
                          validated_epochs=trained_epochs, validation_accuracy=acc,
                          validation_loss=val)
        torch.save(checkpoint, args.model + '.latest')
        if improved:
            torch.save(checkpoint, args.model)
        print(f'Validated epoch {trained_epochs}/{args.epochs} | train={total/len(loader):.4f} | val={val:.4f} | accuracy={acc:.2%} | best-loss checkpoint={improved} | seconds={time.perf_counter()-started:.2f}', flush=True)
    print(f'Finished: {trained_epochs} validated epochs. Best validation loss: {best_val:.4f}')
    return load_model(args.model)


def load_model(path):
    c = torch.load(path,map_location=DEVICE,weights_only=True)
    if c.get('architecture') != 'association_puzzle_bpe':
        raise ValueError('Incompatible checkpoint; retrain with the BPE tokenizer first.')
    vocab = Vocabulary(tokenizer_json=c['tokenizer_json'])
    model = Model(len(vocab.tokens),c['width'],c['layers']).to(DEVICE)
    model.load_state_dict(c['model'])
    return model.eval(),vocab,c['context']


@torch.no_grad()
def generate(model,vocab,context,prompt,max_tokens,temperature,
             shift_start=.75, shift_strength=.85):
    model.eval()
    instruction = prompt if prompt.rstrip().endswith("Assistant:") else "User: " + prompt + "\nAssistant:"
    ids = [BOS]+vocab.encode(instruction)[-(context//2):]+[SEP]
    z,h = model(torch.tensor([ids],device=DEVICE))
    result = []
    for step in range(max_tokens):
        progress = step / max(1, max_tokens-1)
        u = max(0.0, min(1.0, (progress-shift_start)/(1.0-shift_start)))
        weight = shift_strength * u*u*(3.0-2.0*u)
        logits = z[:,-1,:].clone()
        if weight > 0:
            # Replay the instruction and recent response as a fresh context.
            # Predict an appendage, rather than copying instruction tokens.
            room = max(0, context-len(ids))
            recent = result[-room:] if room else []
            anchor_z,_ = model(torch.tensor([ids+recent],device=DEVICE))
            logits = (1.0-weight)*logits + weight*anchor_z[:,-1,:]
        logits[:,[PAD,UNK,BOS,SEP]] = -float('inf')
        token = logits.argmax(-1,keepdim=True) if temperature==0 else torch.multinomial(torch.softmax(logits/temperature,dim=-1),1)
        if token.item()==EOS:
            break
        result.append(token.item())
        z,h = model(token,h)
    return vocab.decode(result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',action='store_true')
    p.add_argument('--dataset', default='WizardLM_evol_instruct_V2_143k.json')
    p.add_argument('--model',default='euler_puzzle_bpe.pt')
    p.add_argument('--export')
    p.add_argument('--prompt')
    for name,default in [('limit',100000),('width',390),('layers',2),('vocab',15000),('context',128),('batch',16),('epochs',1),('tokens',1000),('seed',42)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('axiom',.01),('threshold',.1),('lr',.001),('temperature',.8)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--shift-start',type=float,default=.1)
    p.add_argument('--shift-strength',type=float,default=.55)
    a=p.parse_args()
    if not 0 <= a.shift_start < 1 or not 0 <= a.shift_strength <= 1:
        p.error('Invalid instruction shift parameters')
    if not all(math.isfinite(v) for v in (a.axiom,a.threshold,a.lr,a.temperature)) or a.axiom<0 or not 0<a.threshold<=1 or a.lr<=0 or a.temperature<0:
        p.error('Invalid numeric parameter')
    if min(a.width,a.layers,a.batch,a.epochs,a.tokens)<1 or a.context<8 or a.vocab<261 or a.limit<0:
        p.error('Invalid dimensions')
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.train and not a.dataset:
        p.error('--train requires --dataset')
    model,vocab,context=train(a) if a.train else load_model(a.model)
    if a.prompt:
        print('Response:',generate(model,vocab,context,a.prompt,a.tokens,a.temperature,a.shift_start,a.shift_strength))
        return
    while True:
        try:
            q=input('Instruction> ').strip()
        except (EOFError,KeyboardInterrupt):
            break
        if q.lower() in ('exit','quit'):
            break
        if q:
            print('Response:',generate(model,vocab,context,q,a.tokens,a.temperature,a.shift_start,a.shift_strength))


if __name__=='__main__':
    main()
