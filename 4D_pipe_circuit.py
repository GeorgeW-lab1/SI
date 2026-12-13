import argparse, math, re
from collections import Counter
import torch
from torch import nn
import torch.nn.functional as F

PAD, UNK, BOS, EOS, SEP = '<pad>', '<unk>', '<bos>', '<eos>', '<sep>'
def words(s): return re.findall(r'\S+', s)
def trigrams(s):
    w=[BOS,BOS]+words(s)+[EOS]
    return [' '.join(w[i:i+3]) for i in range(len(w)-2)]

def bits(w): return [float(1-((b>>k)&1)) for b in w.encode('utf-8') for k in range(7,-1,-1)]

def binary_table(vocab):
    seq=[bits(w) for w in vocab]; n=max(map(len,seq))+1
    a=torch.zeros(len(seq),n,2)
    for i,b in enumerate(seq):
        a[i,:len(b),0]=torch.tensor(b); a[i,:len(b),1]=1
    return a

class Pipe4D(nn.Module):
    def __init__(self,vocab,shape=(4,4,4,32)):
        super().__init__(); self.vocab=vocab; self.ids={w:i for i,w in enumerate(vocab)}; self.shape=tuple(shape); n=math.prod(shape)
        self.register_buffer('wire_bits',binary_table(vocab),persistent=False)
        self.inject=nn.Linear(self.wire_bits.shape[1]*2,n)
        self.routes=nn.Parameter(torch.randn(8,*shape)*.1)
        self.threshold=nn.Parameter(torch.zeros(shape)); self.readout=nn.Linear(n,len(vocab)); self.context=nn.Linear(n,n)
        self.successors={}
        for i,t in enumerate(vocab[5:],5):
            self.successors.setdefault(tuple(t.split()[:2]),[]).append(i)
    def encode(self,s): return [self.ids.get(w,1) for w in trigrams(s)]
    @staticmethod
    def hard(x):
        p=torch.sigmoid(x); return (p>=.5).to(p.dtype)+ (p-p.detach())
    def step(self,trigram,state,context):
        b=trigram.shape[0]; x=self.inject(self.wire_bits[trigram].flatten(1)).reshape(b,*self.shape)
        # U dynamically gates routing using retained prompt context.
        u=self.hard(context+x)
        acc=x+context+state*.5
        for d in range(4):
            for j,shift in enumerate((-1,1)):
                mask=self.hard(self.routes[2*d+j]); signal=torch.roll(state,shift,d+1)
                # Nonperiodic pipes: no wraparound connection.
                boundary=torch.ones_like(signal); sl=[slice(None)]*5; sl[d+1]=0 if shift==1 else -1; boundary[tuple(sl)]=0
                gate=u if d==3 else 1
                acc=acc+signal*boundary*mask*gate
        state=self.hard(acc-self.threshold-2)
        return self.readout(state.flatten(1)),state
    def forward(self,ids):
        b,t=ids.shape; state=self.threshold.new_zeros((b,*self.shape)); ctx=state; outputs=[]; 
        for i in range(t):
            logits,state=self.step(ids[:,i],state,ctx)
            # Capture the prompt field at the separator and retain it.
            capture=(ids[:,i]==4).reshape(b,1,1,1,1)
            ctx=torch.where(capture,self.hard(self.context(state.flatten(1))).reshape_as(state),ctx)
            logits=torch.where(capture.reshape(b,1), self.readout(self.hard(state+ctx-.5).flatten(1)), logits)
            outputs.append(logits)
        return torch.stack(outputs,1)
    @torch.no_grad()
    def generate(self,prompt,max_new_tokens=100,temperature=.7,top_k=40,min_new_tokens=30):
        self.eval(); device=self.threshold.device
        state=self.threshold.new_zeros((1,*self.shape)); ctx=state; out=[]
        for token in [2]+self.encode(prompt)+[4]:
            logits,state=self.step(torch.tensor([token],device=device),state,ctx)
            if token==4:
                ctx=self.hard(self.context(state.flatten(1))).reshape_as(state)
                logits=self.readout(self.hard(state+ctx-.5).flatten(1))
        tail=(BOS,BOS)
        minimum=min(max(0,min_new_tokens),max_new_tokens)
        # Determine which overlapping paths can survive the minimum length.
        viable=[set(self.successors)]
        for _ in range(minimum):
            viable.append({key for key, ids in self.successors.items()
                if any(self.vocab[i].split()[-1]!=EOS and
                       tuple(self.vocab[i].split()[1:]) in viable[-1]
                       for i in ids)})
        for _ in range(max_new_tokens):
            remaining=max(0,minimum-len(out))
            allowed=self.successors.get(tail,[])
            if remaining:
                non_eos=[i for i in allowed if self.vocab[i].split()[-1]!=EOS]
                long_paths=[i for i in non_eos if tuple(self.vocab[i].split()[1:]) in viable[remaining-1]]
                allowed=long_paths or non_eos
                if not allowed:
                    # A pruned vocabulary can disconnect the graph. Restart
                    # the trigram segment without resetting the circuit state.
                    tail=(BOS,BOS)
                    allowed=[i for i in self.successors.get(tail,[]) if self.vocab[i].split()[-1]!=EOS]
            if not allowed: break
            idx=torch.tensor(allowed,device=device); scores=logits[0,idx]
            if temperature<=0: token=int(idx[scores.argmax()])
            else:
                val,pos=scores.topk(min(max(1,top_k),len(allowed)))
                token=int(idx[pos[torch.multinomial((val/temperature).softmax(0),1)]])
            tri=self.vocab[token].split(); word=tri[-1]
            if word==EOS: break
            out.append(word); tail=tuple(tri[1:])
            logits,state=self.step(torch.tensor([token],device=device),state,ctx)
        return ' '.join(out)
    def save(self,path): torch.save({'format':'pipe4d-trigram-v1','vocab':self.vocab,'shape':self.shape,'weights':self.state_dict()},path)
    @classmethod
    def load(cls,path,device='cpu'):
        c=torch.load(path,map_location=device,weights_only=True); 
        if c.get('format')!='pipe4d-trigram-v1': raise ValueError('Retrain: incompatible word-token checkpoint')
        m=cls(c['vocab'],c['shape']).to(device); m.load_state_dict(c['weights']); return m
    def plot(self,path):
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        mask=(self.routes.detach().cpu()>=0).float().mean(dim=-1); fig=plt.figure(); ax=fig.add_subplot(projection='3d'); X,Y,Z=self.shape[:3]
        for x in range(X):
            for y in range(Y):
                for z in range(Z):
                    for d,p in enumerate((x,y,z)):
                        if p+1<self.shape[d] and mask[2*d+1,x,y,z]>=.5:
                            q=[x,y,z]; q[d]+=1; ax.plot([x,q[0]],[y,q[1]],[z,q[2]],linewidth=2)
                    ax.scatter(x,y,z,s=8+30*float(mask[6:,x,y,z].mean()))
        ax.set(xlabel='X',ylabel='Y',zlabel='Z',title='Learned pipes; U projected'); fig.savefig(path,dpi=160); plt.close(fig)

def dataset(limit):
    from datasets import load_dataset
    from itertools import islice
    ds=load_dataset('yahma/alpaca-cleaned',split='train',streaming=True)
    return [(r['instruction']+' '+r.get('input',''),r['output']) for r in (islice(ds,limit) if limit else ds)]

def train(model,rows,epochs,batch,device,max_len):
    from tqdm import tqdm
    examples=[]
    for q,a in rows:
        p=[2]+model.encode(q)[:max_len//2]+[4]; s=p+model.encode(a)[:max_len-len(p)]+[3]; y=s[1:]; y[:len(p)-1]=[-100]*(len(p)-1); examples.append((s[:-1],y))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for ep in range(epochs):
        model.train(); total=0; count=0
        for ids in tqdm(torch.randperm(len(examples)).split(batch),desc=f'Epoch {ep+1}'):
            items=[examples[int(i)] for i in ids]; n=max(len(x) for x,y in items); x=torch.tensor([x+[0]*(n-len(x)) for x,y in items],device=device); y=torch.tensor([y+[-100]*(n-len(y)) for x,y in items],device=device)
            opt.zero_grad(); logits=model(x); loss=F.cross_entropy(logits.flatten(0,1),y.flatten()); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); total+=float(loss); count+=1
        print('Training loss:',total/max(count,1),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--load'); p.add_argument('--save',default='pipe4d_trigrams.pt'); p.add_argument('--ask'); p.add_argument('--max-examples',type=int,default=1000); p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch',type=int,default=4); p.add_argument('--max-len',type=int,default=960); p.add_argument('--vocab',type=int,default=8000); p.add_argument('--words',type=int,default=1000); p.add_argument('--temp',type=float,default=.7); p.add_argument('--device',default='auto'); p.add_argument('--plot'); p.add_argument('--min-words',type=int,default=30); p.add_argument('--demo',action='store_true'); a=p.parse_args(); device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if a.load: model=Pipe4D.load(a.load,device)
    else:
        print('Loading dataset...',flush=True); rows=[('What is electricity?','Electricity is the movement of electric charge.'),('What is intelligence?','Intelligence is the ability to learn.')] * 8 if a.demo else dataset(a.max_examples)
        c=Counter(w for q,r in rows for w in trigrams(q)+trigrams(r)); vocab=[PAD,UNK,BOS,EOS,SEP]+[w for w,_ in c.most_common(a.vocab) if w not in (PAD,UNK,BOS,EOS,SEP)]; model=Pipe4D(vocab).to(device); train(model,rows,a.epochs,a.batch,device,a.max_len); model.save(a.save)
    if a.plot: model.plot(a.plot)
    if a.ask is not None: print(model.generate(a.ask,a.words,a.temp,min_new_tokens=a.min_words)); return
    while True:
        try: q=input('Prompt> ')
        except (EOFError,KeyboardInterrupt): break
        if q=='/quit': break
        print('Response:',model.generate(q,a.words,a.temp,min_new_tokens=a.min_words))
if __name__=='__main__': main()
