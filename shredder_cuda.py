import argparse, json, re, math, random
from collections import Counter, defaultdict

TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:['’-][^\W\d_]+)*|[^\w\s]", re.UNICODE)
END = '<END>'
START = '<START>'
def tokenize(s): return TOKEN.findall(s)
def features(s): return Counter(t.lower() for t in tokenize(s) if t.isalnum())
def load(path):
    with open(path, encoding='utf-8-sig') as f:
        if path.endswith('.jsonl'): data = [json.loads(l) for l in f if l.strip()]
        elif path.endswith('.json'): data = json.load(f)
        else: data = [l.strip() for l in f if l.strip()]
    if isinstance(data, dict): data = data.get('data', data.get('train', [data]))
    for row in data:
        if isinstance(row, str): yield '', row; continue
        if not isinstance(row, dict): continue
        q = next((str(row[k]) for k in ('instruction','prompt','question','query') if row.get(k)), '')
        if row.get('input'): q += ' ' + str(row['input'])
        a = next((row[k] for k in ('output','response','answer','completion','text') if isinstance(row.get(k), str) and row[k].strip()), '')
        if a: yield q, a

class MAR:
    def __init__(self, rows, gain=1.5, cap=.5, seed=42):
        self.rows = [(features(q or a), tokenize(a)) for q,a in rows if tokenize(a)]
        if not self.rows: raise ValueError('Dataset contains no usable responses')
        self.index = defaultdict(list)
        self.df = Counter()
        for i,(f,_) in enumerate(self.rows):
            for w in f: self.index[w].append(i); self.df[w]+=1
        self.gain, self.cap, self.rng = gain, cap, random.Random(seed)
    def retrieve(self,prompt,k=32):
        q=features(prompt); scores=Counter()
        for w,n in q.items():
            idf=math.log(1+len(self.rows)/(1+self.df[w]))
            for i in self.index.get(w,[]):
                f=self.rows[i][0]; scores[i]+=idf*min(n,f[w])/math.sqrt(max(1,sum(f.values())))
        if not scores: return []
        return [(self.rows[i][1], s) for i,s in scores.most_common(k)]
    def generate(self,prompt,limit=160):
        docs=self.retrieve(prompt)
        if not docs: return 'No matching dataset context found.', 0, 0
        tables=[defaultdict(Counter) for _ in range(3)]
        for words,weight in docs:
            seq=[START,START]+words+[END]
            for i in range(2,len(seq)):
                for n in range(3): tables[n][tuple(seq[i-n:i])][seq[i]]+=weight
        history=[START,START]; seen=Counter(); flips=0; alpha_sum=0.; steps=0
        for _ in range(limit):
            candidates={}
            for n in (2,1,0):
                counts=tables[n].get(tuple(history[-n:]) if n else (),{})
                total=sum(counts.values())
                for w,c in counts.items():
                    if w==END and len(history)<5: continue
                    if w==history[-1] and w!=END: continue
                    if seen[tuple(history[-2:]+[w])] >= 1: continue
                    candidates[w]=candidates.get(w,0)+(0.85 if n==2 else .12 if n==1 else .03)*c/total
            if not candidates: break
            ranked=sorted(candidates,key=candidates.get,reverse=True)
            chosen=ranked[0]
            if len(ranked)>1:
                a,b=ranked[:2]; gap=math.log(candidates[a])-math.log(candidates[b]); alpha=min(self.cap,max(1e-9,gap/2*self.gain))
                if not any(re.search(r'\d',w) for w in (a,b)) and END not in (a,b):
                    alpha_sum+=alpha; steps+=1
                    if math.log(candidates[b])+self.rng.uniform(-alpha,alpha)>math.log(candidates[a])+self.rng.uniform(-alpha,alpha): chosen=b; flips+=1
            if chosen==END: break
            seen[tuple(history[-2:]+[chosen])]+=1; history.append(chosen)
        words=history[2:]
        if not words: words=docs[0][0][:limit]
        text=' '.join(words); text=re.sub(r'\s+([,.!?;:%)\]])',r'\1',text); text=re.sub(r'([(\[])\s+',r'\1',text)
        if text and text[-1] not in '.!?': text+='.'
        return text,flips,alpha_sum/max(1,steps)

def main():
    p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('--tokens',type=int,default=160); p.add_argument('--gain',type=float,default=1.5); p.add_argument('--max-alpha',type=float,default=.8); p.add_argument('--seed',type=int,default=42); args=p.parse_args()
    if args.tokens<1 or args.gain<0 or args.max_alpha<0: p.error('Invalid generation parameters')
    model=MAR(load(args.dataset),args.gain,args.max_alpha,args.seed)
    print(f'Indexed {len(model.rows):,} responses. /quit to exit.')
    while True:
        try: prompt=input('Prompt> ').strip()
        except (EOFError,KeyboardInterrupt): break
        if prompt=='/quit': break
        if prompt.startswith('/encode '): print(prompt[8:].encode('utf-8').hex()); continue
        if prompt.startswith('/decode '):
            try: print(bytes.fromhex(prompt[8:]).decode('utf-8'))
            except ValueError as e: print(e)
            continue
        if not prompt: continue
        answer,flips,alpha=model.generate(prompt,args.tokens); print('Response:',answer);
if __name__=='__main__': main()
