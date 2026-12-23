"""Intrinsic XOR-reset neural language model — George Wagenknecht."""
import argparse
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
KB_LIMIT = 9999
class Network(nn.Module):
    def __init__(self, vocab, context=4, width=128, depth=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.input = nn.Linear(context*width, width)
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))
        self.output = nn.Linear(width, vocab)

    def forward(self, ids):
        x = self.input(self.embedding(ids).flatten(1)).tanh()
        patterns = [x]
        for layer in self.layers:
            x = layer(x).tanh()
            patterns.append(x)
        return self.output(x), patterns

    @torch.no_grad()
    def randomise(self, optimizer):
        for layer in [self.input, *self.layers]:
            layer.reset_parameters()
            for parameter in layer.parameters():
                optimizer.state.pop(parameter, None)

@torch.no_grad()
def detect_xor(patterns, threshold=1., support=2, chunk=256):
    # Within-layer, distinct neuron triples; signs encode binary patterns.
    tested = 0
    found = {}
    for layer, h in enumerate(patterns):
        n, d = h.shape
        if n < 4*support or d < 3:
            continue
        x = torch.where(h > 0, 1., -1.)
        i, j = torch.triu_indices(d, d, offset=1, device=h.device)
        for a, b in zip(i.split(chunk), j.split(chunk)):
            u, v = x[:, a], x[:, b]
            valid = torch.ones(len(a), dtype=torch.bool, device=h.device)
            for sa, sb in ((1,1),(1,-1),(-1,1),(-1,-1)):
                valid &= ((u == sa) & (v == sb)).sum(0) >= support
            a,b,u,v = a[valid],b[valid],u[:,valid],v[:,valid]
            if not len(a): continue
            agreement = (1 - (u*v).T @ x / n) / 2
            rows = torch.arange(len(a),device=h.device)
            agreement[rows,a] = -1
            agreement[rows,b] = -1
            tested += len(a)*(d-2)
            hits = (agreement >= threshold-1e-7).nonzero()
            if len(hits):
                found.setdefault(layer, set()).update(hits[:,1].unique().tolist())
    return found,tested

@torch.no_grad()
def purge(model, optimizer, inputs, args):
    resets = checks = 0
    for attempt in range(args.retries+1):
        _, patterns = model(inputs)
        hits, tested = detect_xor(patterns,args.xor_threshold,args.support)
        checks += tested
        if not hits:
            return resets,checks
        if attempt == args.retries:
            raise RuntimeError('XOR remains after retry limit; batch not accepted')
        # Collect every implicated output neuron before changing any weights.
        for index, neurons in hits.items():
            layer = [model.input, *model.layers][index]
            rows = torch.tensor(sorted(neurons),device=layer.weight.device)
            bound = layer.in_features ** -0.5
            layer.weight[rows] = torch.empty_like(layer.weight[rows]).uniform_(-bound,bound)
            layer.bias[rows] = torch.empty_like(layer.bias[rows]).uniform_(-bound,bound)
            for param in (layer.weight,layer.bias):
                for value in optimizer.state.get(param,{}).values():
                    if torch.is_tensor(value) and value.shape == param.shape:
                        value[rows] = 0
            resets += len(neurons)
    raise AssertionError('unreachable')

@torch.no_grad()
def generate(model, vocab, lookup, prompt, context, length, device, temperature=1.0):
    model.eval()
    history = [lookup.get(w,0) for w in prompt.lower().split()]
    result = []
    for _ in range(length):
        x = torch.tensor([([0]*context+history)[-context:]],device=device)
        logits,_ = model(x)
        logits[:,0] = -torch.inf
        token = torch.multinomial((logits/temperature).softmax(-1),1).item()
        history.append(token); result.append(vocab[token])
        print(vocab[token],end=' ',flush=True)
    print()
    return ' '.join(result)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train'); p.add_argument('--prompt'); p.add_argument('--model', default='xor_context.pt')
    for name, default in [('context',4),('width',128),('depth',3),('epochs',3),('batch',128),('length',100),('seed',42)]:
        p.add_argument('--'+name,type=int,default=default)
    for name, default in [('xor-threshold',1.),('lr',.001)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--retries',type=int,default=100)
    p.add_argument('--support',type=int,default=2)
    p.add_argument('--context-steps',type=int,default=2)
    p.add_argument('--temperature',type=float,default=1.0)
    p.add_argument('--interactive',action='store_true')
    a=p.parse_args(); torch.manual_seed(a.seed)
    if a.context_steps<1 or a.temperature<=0: p.error('Invalid context steps or temperature')
    if min(a.context,a.width,a.depth,a.batch,a.epochs)<1 or not .5 < a.xor_threshold <= 1 or a.retries<0 or a.support<1 or a.lr<=0: p.error('Invalid hyperparameters')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if a.train:
        text=Path(a.train).read_text(encoding='utf-8').lower().split()[:KB_LIMIT]
        split=int(len(text)*.95)
        if split<=a.context: p.error('Dataset too short')
        vocab=['[UNK]']+sorted(set(text[:split])-{'[UNK]'})
        lookup={w:i for i,w in enumerate(vocab)}
        if len(vocab)<2: p.error("Empty vocabulary")
        ids=torch.tensor([lookup.get(w,0) for w in text],dtype=torch.long)
        cfg=dict(vocab=len(vocab),context=a.context,width=a.width,depth=a.depth)
        model=Network(**cfg).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
        train=ids[:split].unfold(0,a.context+1,1)
        val=ids[split:].unfold(0,a.context+1,1) if len(ids)-split>a.context else None
        for epoch in range(a.epochs):
            model.train(); sums=torch.zeros(2,device=device); count=0; resets=0; checks=0
            for ix in torch.arange(len(train)).split(a.batch):
                b=train[ix].to(device)
                r,t=purge(model,opt,b[:,:-1],a); resets+=r; checks+=t
                for step in range(a.context_steps):
                    logits,_=model(b[:,:-1]); loss=F.cross_entropy(logits,b[:,-1])
                    opt.zero_grad(); loss.backward(); opt.step()
                    r,t=purge(model,opt,b[:,:-1],a); resets+=r; checks+=t
                with torch.no_grad():
                    logits,_=model(b[:,:-1]); ce=F.cross_entropy(logits,b[:,-1])
                    sums+=torch.stack([ce,(logits.argmax(1)==b[:,-1]).float().mean()])*len(b); count+=len(b)
                print(f'Windows {count}/{len(train)} | resets={resets} | checked={checks}',end='\r',flush=True)
            print()
            ce,acc=(sums/count).tolist()
            print(f'Epoch {epoch+1} CE={ce:.5f} accuracy={acc:.2%} resets={resets} final-scan triples={checks} XOR=0 at each accepted batch scan')
            if val is not None:
                model.eval(); total=correct=0; nll=0.
                with torch.no_grad():
                    for b in val.split(a.batch):
                        b=b.to(device); z,_=model(b[:,:-1]); nll+=F.cross_entropy(z,b[:,-1],reduction='sum').item(); correct+=(z.argmax(1)==b[:,-1]).sum().item(); total+=len(b)
                print(f'  Held-out accuracy={correct/total:.2%} logloss={nll/total:.5f}')
        torch.save(dict(config=cfg,vocab=vocab,state=model.state_dict()),a.model)
    else:
        state=torch.load(a.model,map_location=device,weights_only=True); cfg=state['config']; vocab=state['vocab']; lookup={w:i for i,w in enumerate(vocab)}; model=Network(**cfg).to(device); model.load_state_dict(state['state'])
    model.eval()
    def respond(prompt):
        return generate(model,vocab,lookup,prompt,cfg['context'],a.length,device,a.temperature)
    if a.prompt is not None: respond(a.prompt)
    if a.interactive or (not a.train and a.prompt is None):
        while True:
            try: prompt=input('You: ')
            except (EOFError,KeyboardInterrupt): break
            if prompt.lower()=='exit': break
            respond(prompt)

if __name__=='__main__': main()
