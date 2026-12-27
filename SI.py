
import argparse
import csv
import os
import statistics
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
# CHI-INSTRUCT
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

        # Retained for checkpoint compatibility.
        # Not used to retrieve instructions.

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

    # ========================================================
    # INSTRUCTION / PROMPT ENCODING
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

        x = self.embedding(x)

        x, _ = self.inference(
            x,
            hidden
        )

        return x[:, -1]

    # ========================================================
    # CANDIDATE PROJECTION
    # ========================================================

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

    # ========================================================
    # PRESCRIBED INFERENCE RULES
    # ========================================================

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

    # ========================================================
    # PROMPT-CONDITIONED DISTRIBUTION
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

        allowed = self.admissible(context)

        # The hidden state comes exclusively from
        # the actual user prompt.
        #
        # No stored instruction retrieval.
        # No nearest-instruction matching.
        # No instruction-start lookup.

        state = self.answer_state(
            context,
            hidden
        )

        ids, logits = self.candidate_logits(
            state,
            allowed
        )

        logits = logits / max(
            temperature,
            1e-6
        )

        p = F.softmax(
            logits,
            dim=-1
        )

        # Maximum entropy over admissible rules.

        uniform = (
            torch.ones_like(p) / len(allowed)
        )

        freedom = max(
            0.0,
            min(1.0, freedom)
        )

        p = (
            (1.0 - freedom) * p
            + freedom * uniform
        )

        return ids, p

    # ========================================================
    # GENERATE FROM USER PROMPT
    # ========================================================

    @torch.no_grad()
    def generate(
        self,
        prompt,
        length=128,
        temperature=1.0,
        freedom=0.1
    ):

        self.eval()

        # Encode actual user input.

        prompt_ids = self.encode(prompt)

        hidden = self.prompt_state(
            prompt_ids
        )

        # Start a new response.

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

def verbatim_subset(generated, reference):
    a, b = words(generated), words(reference)
    score = total = 0.0
    for n, weight in ((1, .2), (2, .3), (3, .5)):
        x = Counter(tuple(a[i:i+n]) for i in range(len(a)-n+1))
        y = Counter(tuple(b[i:i+n]) for i in range(len(b)-n+1))
        size = sum(x.values()) + sum(y.values())
        if size:
            score += weight * 2 * sum((x & y).values()) / size
            total += weight
    return score / total if total else 0.0



# ============================================================
# EPOCHAL PERIODIC ARRAY EXPANSION
# ============================================================

def ngrams(text, n):
    w = words(text)
    return set(zip(*(w[i:] for i in range(n))))


def no_overlap(a, b, n):
    return not (ngrams(a, n) & ngrams(b, n))


def split_records(records, fraction, seed):
    # Split normalized prompts, and remove exact response duplicates
    # from training if their answer appears in validation.
    unique = {}
    for p, a in records:
        if words(p) and words(a):
            unique[(tuple(words(p)), tuple(words(a)))] = (p, a)
    rows = list(unique.values())
    groups = sorted({tuple(words(p)) for p, _ in rows})
    if len(groups) < 4:
        raise ValueError("Need at least four distinct nonempty prompts.")
    rng = random.Random(seed)
    rng.shuffle(groups)
    count = min(len(groups)-2, max(2, round(len(groups)*fraction)))
    held = set(groups[:count])
    val = [(p,a) for p,a in rows if tuple(words(p)) in held]
    answers = {tuple(words(a)) for _,a in val}
    train = [(p,a) for p,a in rows if tuple(words(p)) not in held
             and tuple(words(a)) not in answers]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def schedule(total, epochs, initial, increment):
    # Disjoint slices. No padding or cycling back to old rows.
    if initial == 0:
        if increment:
            initial = increment
        else:
            initial = math.ceil(total / epochs)
    increment = increment or initial
    start = 0
    for e in range(epochs):
        end = min(total, start + (initial if e == 0 else increment))
        if end <= start:
            break
        yield start, end
        start = end


def make_branch(rows, args, device):
    special = [BOS, EOS, UNK, ANSWER]
    vocab = special + sorted({w for p,a in rows for w in words(p)+words(a)}
                             - set(special))
    model = CHILLM(len(vocab), args.width, args.context).to(device)
    model.vocab = vocab
    model.ids = {w:i for i,w in enumerate(vocab)}
    encoded = []
    for p,a in rows:
        seq = [model.ids[BOS], model.ids[ANSWER]] + model.encode(a) + [model.ids[EOS]]
        encoded.append((model.encode(p), seq))
        for i in range(2,len(seq)):
            x,y,z = seq[i-2:i+1]
            model.rules[(x,y)].add(z)
            model.rules[(y,)].add(z)
    return model, encoded


def train_branch(model, rows, encoded, args, rng):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # Caches belong ONLY to this increment.
    cache = {}
    losses = []
    mixed_steps = 0
    zero_steps = 0
    for repeat in range(args.passes):
        order = list(range(len(rows)))
        rng.shuffle(order)
        model.train()
        progress = tqdm(order, desc=f"Branch pass {repeat+1}/{args.passes}")
        for idx in progress:
            p,a = rows[idx]
            instruction,seq = encoded[idx]
            x = torch.tensor([seq[:-1]], device=model.device)
            embedded = model.embedding(x)
            states,_ = model.inference(embedded, model.prompt_state(instruction))
            negative = None
            for _ in range(min(32, len(rows)*2)):
                j = rng.randrange(len(rows))
                if (encoded[j][0] != instruction and encoded[j][1] != seq
                        and no_overlap(rows[j][0],a,args.overlap_n)):
                    negative = j
                    break
            wrong_states = None
            if negative is not None:
                wrong_states,_ = model.inference(
                    embedded, model.prompt_state(encoded[negative][0]))
            preds, wrongs, senses, freedoms = [], [], [], []
            for i in range(2,len(seq)):
                key = tuple(seq[i-2:i])
                if key not in cache:
                    allowed = sorted(model.rules[key])
                    # Singleton rules give no discriminative gradient.
                    # Add a small set of alternate tokens for training only.
                    alternatives = sorted(set(model.rules.get((key[-1],), ())) - set(allowed))
                    if len(alternatives) > args.extra_candidates:
                        alternatives = rng.sample(alternatives,args.extra_candidates)
                    allowed = sorted(set(allowed) | set(alternatives))
                    if len(allowed) < 2 and args.extra_candidates:
                        pool = [t for t in range(len(model.vocab)) if t not in allowed
                                and t not in (model.ids[BOS],model.ids[ANSWER],model.ids[UNK])]
                        allowed += rng.sample(pool,min(args.extra_candidates,len(pool)))
                    ids = torch.tensor(allowed,device=model.device)
                    lookup = {t:k for k,t in enumerate(allowed)}
                    overlap = torch.tensor([float(t in key) for t in allowed],
                                           device=model.device)
                    cache[key] = ids,lookup,overlap
                ids,lookup,overlap = cache[key]
                target = lookup[seq[i]]
                w = model.output.weight[ids]
                b = model.output.bias[ids]
                logp = F.log_softmax(F.linear(states[0,i-1],w,b),dim=-1)
                probs = logp.exp()
                preds.append(-logp[target])
                senses.append((probs*overlap).sum())
                entropy = -(probs*logp).sum()
                freedoms.append(entropy/math.log(len(ids)) if len(ids)>1 else entropy*0)
                if wrong_states is not None:
                    wrongs.append(-F.log_softmax(F.linear(wrong_states[0,i-1],w,b),dim=-1)[target])
            pos = torch.stack(preds).mean()
            zero = no_overlap(p,a,args.overlap_n)
            zero_steps += int(zero)
            emphasis = 1 + args.zero_weight * float(zero)
            loss = emphasis*pos + args.lam*torch.stack(senses).mean() - args.beta*torch.stack(freedoms).mean()
            if wrongs:
                mixed_steps += 1
                similarity = verbatim_subset(a, rows[negative][1])
                mix = (1-similarity)*F.relu(args.margin+pos-torch.stack(wrongs).mean())
                loss = loss + args.mix_weight*mix
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            losses.append(loss.item())
            if len(losses)%20 == 0:
                progress.set_postfix(loss=f"{statistics.mean(losses[-20:]):.4f}")
    return statistics.mean(losses), mixed_steps/len(losses), zero_steps/len(losses)


@torch.no_grad()
def make_bank(model, encoded, args, seed):
    # Post-training numerical states from THIS branch only.
    # Uniformly sample prompt records; keep up to bank_steps answer
    # prefix states per sampled record, including BOS/ANSWER.
    model.eval()
    rng = random.Random(seed)
    selected = rng.sample(range(len(encoded)),min(args.bank_records,len(encoded)))
    states = []
    for i in selected:
        p,seq = encoded[i]
        h = model.prompt_state(p)
        states.append(h[0,0])
        x = torch.tensor([seq[:-1]],device=model.device)
        s,_ = model.inference(model.embedding(x),h)
        slots = list(range(1,len(seq)-1))
        for j in rng.sample(slots,min(len(slots),args.bank_steps)):
            states.append(s[0,j])
    return F.normalize(torch.stack(states).float(),dim=-1)


class PAE:
    def __init__(self, branches, threshold=.9999, unrestricted=False):
        self.branches = branches
        self.threshold = threshold
        self.unrestricted = unrestricted

    @torch.no_grad()
    def generate(self,prompt,length=128,temperature=.2,freedom=0,greedy=True):
        # All arrays participate. Their probabilities are mixed on the
        # common word space, but their own GRU, vocabulary and rules stay distinct.
        active = []
        tokens = words(prompt)
        for model,bank in self.branches:
            model.eval()
            p = model.encode(prompt)
            known = sum(w in model.ids and w not in (UNK,BOS,EOS,ANSWER)
                        for w in tokens)/max(1,len(tokens))
            h = model.prompt_state(p)
            x = torch.tensor([[model.ids[BOS],model.ids[ANSWER]]],device=model.device)
            s,h_next = model.inference(model.embedding(x),h)
            # Compare input and pre-decision response states with the branch bank.
            active.append(dict(model=model,bank=bank,weight=.05+known,
                               history=[model.ids[BOS],model.ids[ANSWER]],
                               state=s[0,-1],hidden=h_next,query=h[0,0]))
        maximum = -1.0
        output = []
        contribution = [0.0]*len(active)
        for step in range(length):
            mixture = defaultdict(float)
            total_weight = 0.0
            for k,branch in enumerate(active):
                if branch is None:
                    continue
                model = branch['model']
                bank = branch['bank']
                state = branch['state']
                # Compare only pre-decision states, never target-fed states.
                q = torch.stack([branch['query'],state]) if step==0 else state[None,:]
                sim = (F.normalize(q.float(),dim=-1) @ bank.T).max().item()
                maximum = max(maximum,sim)
                if self.unrestricted:
                    allowed = [i for i in range(len(model.vocab))
                               if i not in (model.ids[BOS],model.ids[ANSWER],model.ids[UNK])]
                else:
                    allowed = [i for i in model.admissible(branch['history'])
                               if i not in (model.ids[BOS],model.ids[ANSWER],model.ids[UNK])]
                if not allowed:
                    continue
                ids = torch.tensor(allowed,device=model.device)
                logits = F.linear(state,model.output.weight[ids],model.output.bias[ids])
                p = F.softmax(logits/max(temperature,1e-6),dim=-1)
                p = (1-freedom)*p+freedom/len(allowed)
                weight = branch['weight']
                total_weight += weight
                contribution[k] += weight
                for i,prob in zip(allowed,p.tolist()):
                    mixture[model.vocab[i]] += prob*weight
            if not mixture:
                break
            options = sorted(mixture)
            probs = [mixture[w]/total_weight for w in options]
            if greedy:
                word = options[max(range(len(options)),key=lambda i:probs[i])]
            else:
                word = random.choices(options,weights=probs,k=1)[0]
            if word == EOS:
                break
            output.append(word)
            # A branch unable to encode this emitted word cannot provide a
            # faithful representation of the subsequent prefix.
            for k,branch in enumerate(active):
                if branch is None:
                    continue
                model = branch['model']
                if word not in model.ids:
                    active[k] = None
                    continue
                token = model.ids[word]
                branch['history'].append(token)
                x = torch.tensor([[token]],device=model.device)
                s,h = model.inference(model.embedding(x),branch['hidden'])
                branch['state'],branch['hidden'] = s[0,-1],h
        return dict(text=" ".join(output),max_state_cosine=min(1.0,maximum),
                    novel_midstates=maximum<self.threshold,
                    branch_contribution=contribution)


def fixed_benchmark(records,args):
    # Choose fixed swapped prompts and answer foils BEFORE any training.
    # Both prompt/reference pairs must satisfy the lexical condition.
    rng = random.Random(args.seed+101)
    items = []
    order = list(records)
    rng.shuffle(order)
    for p,a in order:
        if not no_overlap(p,a,args.overlap_n):
            continue
        pool = [(q,b) for q,b in records if words(q)!=words(p)
                and words(b)!=words(a) and no_overlap(q,a,args.overlap_n)]
        if not pool:
            continue
        selected = rng.sample(pool,min(args.negatives,len(pool)))
        # Unique reference texts, including the true answer exactly once.
        foils = list(dict.fromkeys(b for _,b in selected))
        items.append((p,a,selected[0][0],foils))
        if len(items)>=args.eval_limit:
            break
    return items


def aggregate(results):
    count = len(results)
    def mean(key):
        return statistics.mean(x[key] for x in results) if count else None
    correct = mean('correct_hit')
    mixed = mean('mixed_hit')
    return dict(samples=count,propensity=correct,mixed_propensity=mixed,
                delta_propensity=correct-mixed if count else None,
                rank_accuracy=mean('rank_win'),mean_verbatim=mean('verbatim'),
                mixing_gap=mean('gap'),mean_max_state_cosine=mean('max_cosine'),
                chance_rank_baseline=mean('chance'))


def evaluate(pae,benchmark,args):
    results = []
    for p,a,q,foils in tqdm(benchmark,desc="Fixed non-verbatim benchmark"):
        g = pae.generate(p,args.length,args.temperature,0)
        m = pae.generate(q,args.length,args.temperature,0)
        def score(text):
            v = verbatim_subset(text,a)
            wrong = max(verbatim_subset(text,b) for b in foils)
            return v, v-wrong
        v,gap = score(g['text'])
        mv,mgap = score(m['text'])
        results.append(dict(correct_hit=float(v>=args.score_threshold and gap>0),
                            mixed_hit=float(mv>=args.score_threshold and mgap>0),
                            rank_win=float(gap>0),verbatim=v,gap=gap,
                            max_cosine=max(g['max_state_cosine'],m['max_state_cosine']),
                            chance=1/(1+len(foils)),
                            novel=g['novel_midstates'] and m['novel_midstates']))
    novel = [r for r in results if r['novel']]
    return dict(input_only=aggregate(results),joint_novel=aggregate(novel),
                novelty_coverage=len(novel)/len(results) if results else None)


def pack_branch(model,bank,size,loss):
    return dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()},
                vocab=model.vocab,width=model.width,context=model.context,
                rules={k:sorted(v) for k,v in model.rules.items()},
                bank=bank.detach().cpu(),records=size,loss=loss)


def unpack_branch(data,device):
    model = CHILLM(len(data['vocab']),data['width'],data['context']).to(device)
    model.load_state_dict(data['weights'])
    model.vocab = data['vocab']
    model.ids = {w:i for i,w in enumerate(model.vocab)}
    model.rules = defaultdict(set,{k:set(v) for k,v in data['rules'].items()})
    model.eval()
    return model,data['bank'].to(device)


def save_checkpoint(path,data):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    torch.save(data,tmp)
    os.replace(tmp,path)


def flatten(metrics):
    return {f'{group}_{k}':v for group in ('input_only','joint_novel')
            for k,v in metrics[group].items()} | {'novelty_coverage':metrics['novelty_coverage']}


def main():
    ap = argparse.ArgumentParser(description="CHI-Instruct: epochal PAE and measured non-verbatim propensity")
    ap.add_argument('--train')
    ap.add_argument('--test')
    ap.add_argument('--prompt')
    ap.add_argument('--model',default='chi_epochal_pae.pt')
    ap.add_argument('--csv',default='chi_epochal_pae_metrics.csv')
    ap.add_argument('--epochs',type=int,default=10)
    ap.add_argument('--initial',type=int,default=0,help='First increment; 0 chooses automatically')
    ap.add_argument('--increment',type=int,default=0,help='New records per subsequent epoch')
    ap.add_argument('--passes',type=int,default=1,help='Training passes within each new branch')
    ap.add_argument('--width',type=int,default=64)
    ap.add_argument('--context',type=int,default=32)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--beta',type=float,default=.5)
    ap.add_argument('--lam',type=float,default=.2)
    ap.add_argument('--mix-weight',type=float,default=2)
    ap.add_argument('--margin',type=float,default=.3)
    ap.add_argument('--zero-weight',type=float,default=1)
    ap.add_argument('--extra-candidates',type=int,default=8)
    ap.add_argument('--validation',type=float,default=.1)
    ap.add_argument('--overlap-n',type=int,default=1,help='1 = no shared words; 2 = no shared bigrams')
    ap.add_argument('--score-threshold',type=float,default=.2)
    ap.add_argument('--state-threshold',type=float,default=.9999)
    ap.add_argument('--bank-records',type=int,default=128)
    ap.add_argument('--bank-steps',type=int,default=8)
    ap.add_argument('--eval-limit',type=int,default=128)
    ap.add_argument('--negatives',type=int,default=4)
    ap.add_argument('--length',type=int,default=128)
    ap.add_argument('--temperature',type=float,default=.2)
    ap.add_argument('--freedom',type=float,default=0)
    ap.add_argument('--unrestricted',action='store_true',help='Allow full vocabulary at generation instead of CHI rules')
    ap.add_argument('--sample',action='store_true',help='Sample for interactive generation; evaluation stays greedy')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    args = ap.parse_args()
    for k in ('epochs','passes','width','context','overlap_n','bank_records','bank_steps','eval_limit','negatives','length'):
        if getattr(args,k)<1:
            ap.error(k+' must be positive')
    if min(args.initial,args.increment,args.extra_candidates,args.limit)<0:
        ap.error('record and candidate counts cannot be negative')
    if not 0<args.validation<1 or not 0<args.score_threshold<=1 or not 0<args.state_threshold<=1:
        ap.error('invalid validation or score/state threshold')
    if args.temperature<=0 or not 0<=args.freedom<=1 or min(args.lr,args.zero_weight,args.mix_weight,args.margin)<0 or args.lr==0:
        ap.error('invalid optimizer or sampling settings')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = cuda_device() if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else torch.device('cpu')
    print("Device:",device)
    if args.train:
        rows = list(load_records(args.train))
        if args.limit:
            rows = rows[:args.limit]
        train,val = split_records(rows,args.validation,args.seed)
        benchmark = fixed_benchmark(val,args)
        if not benchmark:
            raise ValueError("No eligible validation pairs. Increase dataset/validation or use --overlap-n 2.")
        slices = list(schedule(len(train),args.epochs,args.initial,args.increment))
        if not slices:
            raise ValueError("No training records after leakage-safe split")
        print(f"Train pool={len(train)} | held-out={len(val)} | fixed benchmark={len(benchmark)}")
        branches,packed,history = [],[],[]
        best = -float('inf')
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True,exist_ok=True)
        with csv_path.open('w',newline='',encoding='utf-8') as f:
            writer = None
            for epoch,(start,end) in enumerate(slices,1):
                shard = train[start:end]
                print(f"Epoch {epoch}: new={len(shard)} cumulative={end} PAE branches={epoch}")
                # Independent initialization; no weight cloning or retraining older arrays.
                torch.manual_seed(args.seed+epoch)
                model,encoded = make_branch(shard,args,device)
                loss,mix_coverage,zero_coverage = train_branch(model,shard,encoded,args,random.Random(args.seed+epoch))
                bank = make_bank(model,encoded,args,args.seed+epoch)
                branches.append((model,bank))
                packed.append(pack_branch(model,bank,len(shard),loss))
                pae = PAE(branches,args.state_threshold,args.unrestricted)
                metrics = evaluate(pae,benchmark,args)
                fresh_metrics = metrics if epoch==1 else evaluate(
                    PAE([(model,bank)],args.state_threshold,args.unrestricted),benchmark,args)
                row = dict(epoch=epoch,new_records=len(shard),cumulative_records=end,
                           pae_arrays=len(branches),train_loss=loss,
                           train_mixing_coverage=mix_coverage,
                           train_zero_overlap_coverage=zero_coverage,**flatten(metrics))
                row.update({'new_branch_'+k:v for k,v in flatten(fresh_metrics).items()})
                history.append(row)
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(json.dumps(row,indent=2))
                checkpoint = dict(architecture='CHI-Epochal-PAE',branches=packed,
                                  epoch=epoch,history=history,settings=vars(args))
                save_checkpoint(args.model,checkpoint)
                gap = metrics['joint_novel']['delta_propensity']
                # Always preserve the latest cumulative ensemble. A separate
                # best checkpoint is optional evidence of validation performance.
                if gap is not None and gap>best:
                    best = gap
                    path = Path(args.model)
                    save_checkpoint(path.with_name(path.stem+'.best'+path.suffix),checkpoint)
        print(f"Finished: {len(branches)} arrays, {slices[-1][1]} unique training records.")
        if slices[-1][1]<len(train):
            print(f"Unused training records: {len(train)-slices[-1][1]}; increase --epochs/--increment.")
        print("Latest ensemble:",args.model,"Metrics:",args.csv)
        return
    data = torch.load(args.model,map_location='cpu',weights_only=True)
    if data.get('architecture')!='CHI-Epochal-PAE':
        raise ValueError("Retrain to create an epochal PAE checkpoint.")
    # Keep the experiment's definition fixed unless explicitly overridden.
    import sys
    for k in ('overlap_n','score_threshold','state_threshold','unrestricted','seed','eval_limit','negatives','length','temperature'):
        flag = '--'+k.replace('_','-')
        if not any(s==flag or s.startswith(flag+'=') for s in sys.argv[1:]):
            setattr(args,k,data['settings'].get(k,getattr(args,k)))
    branches = [unpack_branch(b,device) for b in data['branches']]
    pae = PAE(branches,args.state_threshold,args.unrestricted)
    if args.test:
        benchmark = fixed_benchmark(list(load_records(args.test)),args)
        if not benchmark:
            raise ValueError("No eligible benchmark pairs.")
        print(json.dumps(evaluate(pae,benchmark,args),indent=2))
        return
    def respond(prompt):
        result = pae.generate(prompt,args.length,args.temperature,args.freedom,not args.sample)
        print("Assistant:",result['text'])
        print("Max hidden-state cosine:",result['max_state_cosine'])
        print("Novel relative to state banks:",result['novel_midstates'])
    if args.prompt is not None:
        respond(args.prompt)
    else:
        while True:
            try:
                p = input("You: ").strip()
            except (EOFError,KeyboardInterrupt):
                break
            if p.lower() in ('exit','quit'):
                break
            if p:
                respond(p)


if __name__ == '__main__':
    main()
