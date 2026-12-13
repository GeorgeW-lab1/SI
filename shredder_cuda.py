import argparse, json, math, random, re
from collections import Counter, defaultdict
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

def load(path):
    with open(path, encoding='utf-8-sig') as f:
        if path.endswith('.jsonl'): data=[json.loads(l) for l in f if l.strip()]
        elif path.endswith('.json'): data=json.load(f)
        else: data=[l.rstrip('\n') for l in f if l.strip()]
    if isinstance(data,dict): data=data.get('data',data.get('train',[data]))
    for r in data:
        if isinstance(r,str): yield '',r; continue
        if not isinstance(r,dict): continue
        q=next((str(r[k]) for k in ('instruction','prompt','question','query') if r.get(k)), '')
        if r.get('input'): q+=' '+str(r['input'])
        a=next((r[k] for k in ('output','response','answer','completion','text') if isinstance(r.get(k),str) and r[k].strip()),'')
        if a: yield q,a

def features(s): return Counter(re.findall(r'\w+',s.casefold()))
def cosine(a,b):
    d=math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
    return sum(v*b.get(k,0) for k,v in a.items())/d if d else 0.

class MAR:
    def __init__(self,rows,vocab=4096,seed=42,gain=1.5,cap=.8):
        self.rng=random.Random(seed); self.gain=gain; self.cap=cap
        rows=[(q,a) for q,a in rows if a.strip()]
        if len(rows)<2: raise ValueError('Need at least two dataset responses')
        self.rng.shuffle(rows)
        n=min(len(rows)-1,max(1,len(rows)//10))
        self.test=rows[:n]; self.train=rows[n:]; self.pool=[]
        self.bpe=Tokenizer(models.BPE())
        self.bpe.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.bpe.decoder=decoders.ByteLevel()
        self.bpe.train_from_iterator((s for q,a in self.train for s in (q,a) if s),trainer=trainers.BpeTrainer(vocab_size=max(256,vocab),initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=True))
        self.rows=[]; self.index=defaultdict(list); self.df=Counter()
        for i,(q,a) in enumerate(self.train):
            f=features(q)+features(a); self.rows.append((f,self.encode(a),a))
            for w in f: self.index[w].append(i); self.df[w]+=1
        self.steer=1.; self.bpe_ok=True
    def encode(self,s): return self.bpe.encode(s).ids
    def decode(self,ids): return self.bpe.decode(ids,skip_special_tokens=False)
    def retrieve(self,prompt,k=32,expansion=None):
        anchors=features(prompt)
        scores=Counter(); selected=[]; covered=set()
        weights={w:math.log(1+len(self.rows)/(1+self.df[w])) for w in anchors}
        for w in anchors:
            for i in self.index.get(w,[]):
                scores[i]+=weights[w]/math.sqrt(sum(self.rows[i][0].values()))
        if not scores: return []
        # Reserve evidence for each original anchor before adding branches.
        for w in sorted(anchors,key=lambda w:-weights[w]):
            if w in covered: continue
            ids=self.index.get(w,[])
            if ids:
                i=max(ids,key=lambda i:scores[i])
                if i not in selected: selected.append(i)
                covered.update(self.rows[i][0])
        if expansion:
            for w,v in expansion.items():
                for i in self.index.get(w,[]):
                    scores[i]+=v/math.sqrt(sum(self.rows[i][0].values()))
        for i,_ in scores.most_common(k):
            if i not in selected and len(selected)<max(k,len(anchors)): selected.append(i)
        return [(self.rows[i],scores[i]) for i in selected]
    def generate(self,prompt,limit=160,randomise=True):
        anchors=features(prompt); docs=self.retrieve(prompt)
        if not docs: return 'No matching dataset context found.'
        if not self.bpe_ok: return docs[0][0][2]
        h=[-1,-1,-1]; seen=Counter(); expansion=Counter(); coverage=set()
        tables=None; radius=0.; projection=0.
        for step in range(limit):
            if step%12==0:
                out=self.decode(h[3:]); generated=features(out)
                coverage=set(anchors)&set(generated)
                projection=cosine(anchors,generated)
                # Keep the prompt permanently active; grow only through evidence.
                radius=min(.65,step/max(1,limit)*.8)*self.steer
                if step and projection<.08 and not coverage: radius*=.25
                evidence=Counter()
                for (_,_,text),weight in docs:
                    for w,n in features(text).items():
                        if w not in anchors and len(w)>2:
                            evidence[w]+=weight*min(n,3)*math.log(1+len(self.rows)/(1+self.df[w]))
                expansion=Counter({w:radius*v/max(1e-9,max(evidence.values(),default=1)) for w,v in evidence.most_common(24)})
                docs=self.retrieve(prompt,expansion=expansion)
                tables=[defaultdict(Counter) for _ in range(4)]
                for (f,ids,text),weight in docs:
                    missing=set(anchors)-coverage
                    weight*=1+2*len(missing&set(f))/max(1,len(missing))
                    seq=[-1,-1,-1]+ids+[-2]
                    for i in range(3,len(seq)):
                        for n in range(4): tables[n][tuple(seq[i-n:i])][seq[i]]+=weight
            candidates=Counter()
            for n in (3,2,1,0):
                counts=tables[n].get(tuple(h[-n:]) if n else (),{})
                for w,c in counts.items():
                    if seen[tuple(h[-2:]+[w])]<2: candidates[w]=c
                if candidates: break
            if not candidates: break
            ranked=candidates.most_common(2); chosen=ranked[0][0]
            if randomise and len(ranked)==2:
                (a,x),(b,y)=ranked; gap=math.log(x/y)
                alpha=min(self.cap,max(.001,gap/2*self.gain))*self.steer*(.2+radius)
                if -2 not in (a,b) and not any(ch.isdigit() for ch in self.decode([a])+self.decode([b])):
                    if math.log(y)+self.rng.uniform(-alpha,alpha)>math.log(x)+self.rng.uniform(-alpha,alpha): chosen=b
            if chosen==-2: break
            seen[tuple(h[-2:]+[chosen])]+=1; h.append(chosen)
        out=self.decode(h[3:])
        if not out.strip() or '\ufffd' in out: out=docs[0][0][2]
        self.last_trace=(len(set(anchors)&set(features(out))),len(anchors),radius,cosine(anchors,features(out)),list(expansion)[:8])
        return out
    def spot(self,limit=160):
        if not self.pool:
            self.pool=list(range(len(self.test))); self.rng.shuffle(self.pool)
        i=self.pool.pop(); q,a=self.test[i]
        ids=self.encode(a); reconstructed=self.decode(ids)
        exact=reconstructed==a
        projection=cosine(Counter(ids),Counter(self.encode(reconstructed)))
        ratio=len(a.encode('utf-8'))/max(1,len(ids))
        self.bpe_ok=exact and projection>=1-1e-9
        print(f'[BPE] sample={i} exact={exact} projection={projection:.4f} bytes/token={ratio:.3f}')
        if not self.bpe_ok:
            self.steer=0.; print('[STEER] BPE failure: verbatim fallback'); return
        if not q or not self.retrieve(q):
            print('[STEER] No held-out prompt match; generation check skipped'); return
        # Compare deterministic and randomised outputs on the same held-out prompt.
        baseline=self.generate(q,limit,False); trial=self.generate(q,limit,True)
        ref=features(a); b=cosine(ref,features(baseline)); t=cosine(ref,features(trial))
        if t+0.02<b: self.steer=max(.05,self.steer*.8)
        elif t>b+.02: self.steer=min(1.,self.steer+.05)
        print(f'[STEER] baseline={b:.4f} trial={t:.4f} randomisation={self.steer:.3f}')

def main():
    p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('--tokens',type=int,default=160); p.add_argument('--vocab',type=int,default=4096); p.add_argument('--gain',type=float,default=1.5); p.add_argument('--max-alpha',type=float,default=.8); p.add_argument('--seed',type=int,default=42); p.add_argument('--checks',type=int,default=3); a=p.parse_args()
    if a.tokens<1 or a.gain<0 or a.max_alpha<0 or a.checks<0: p.error('Invalid parameters')
    m=MAR(list(load(a.dataset)),a.vocab,a.seed,a.gain,a.max_alpha)
    print(f'Train={len(m.train)} held-out={len(m.test)} BPE vocabulary={m.bpe.get_vocab_size()}')
    for _ in range(a.checks): m.spot(a.tokens)
    while True:
        try: q=input('Prompt> ').strip()
        except (EOFError,KeyboardInterrupt): break
        if q=='/quit': break
        if q=='/check': m.spot(a.tokens); continue
        if q.startswith('/encode '): print(json.dumps(m.encode(q[8:]))); continue
        if q.startswith('/decode '):
            try: print(m.decode(json.loads(q[8:])))
            except Exception as e: print(e)
            continue
        if q:
            m.spot(a.tokens); print('Response:',m.generate(q,a.tokens))
            if hasattr(m,'last_trace'):
                hit,total,radius,proj,branches=m.last_trace
                print(f'[CONTEXT] coverage={hit}/{total} radius={radius:.3f} projection={proj:.3f} branches={branches}')
if __name__=='__main__': main()
