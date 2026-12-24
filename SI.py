import argparse, json, math, pickle
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from tqdm import tqdm

class TILR:
    def __init__(self):
        self.ids = {}
        self.tokens = []
        self.edges = defaultdict(Counter)
        self.starts = defaultdict(Counter)
        self.freq = Counter()

    @staticmethod
    def words(text):
        return str(text).lower().split()

    def index(self, t):
        if t not in self.ids:
            self.ids[t] = len(self.tokens)
            self.tokens.append(t)
        return self.ids[t]

    def train(self, prompt, answer):
        w = ['<bos>', '<bos>'] + self.words(answer) + ['<eos>']
        seq = [self.index(tuple(w[i:i+3])) for i in range(len(w)-2)]
        self.freq.update(seq)
        for a,b in zip(seq, seq[1:]):
            self.edges[a][b] += 1
        for word in set(self.words(prompt)):
            self.starts[word][seq[0]] += 1

    def expand(self, roots, context, horizon, width, beam, weight):
        # Layered directed graph, including a virtual source and sink.
        arcs = []
        def add(a,b,s): arcs.append((a,b,s))
        for i,c in roots:
            add((-1,-1),(0,i), math.log(c))
        layer = {i: math.log(c) for i,c in roots}
        for h in range(horizon):
            nxt = {}
            pending = []
            for i,score in layer.items():
                if self.tokens[i][-1] == '<eos>' or not self.edges[i]:
                    add((h,i),(-2,-2),0.)
                    continue
                total = sum(self.edges[i].values())
                for j,c in self.edges[i].most_common(width):
                    s = math.log(c/total) + weight * len(set(self.tokens[j]) & context)/3
                    pending.append((i,j,s))
                    nxt[j] = max(nxt.get(j,-math.inf),score+s)
            layer = dict(sorted(nxt.items(),key=lambda p:p[1],reverse=True)[:beam])
            for i,j,s in pending:
                if j in layer: add((h,i),(h+1,j),s)
            if not layer: break
        else:
            for i in layer: add((horizon,i),(-2,-2),0.)
        nodes = {n:k for k,n in enumerate(dict.fromkeys(n for a,b,s in arcs for n in (a,b)))}
        if (-2,-2) not in nodes: return []
        rows,cols,vals = [],[],[]
        for k,(a,b,s) in enumerate(arcs):
            rows.extend([nodes[a],nodes[b]]); cols.extend([k,k]); vals.extend([1,-1])
        A = coo_matrix((vals,(rows,cols)),shape=(len(nodes),len(arcs))).tocsr()
        rhs = np.zeros(len(nodes)); rhs[nodes[(-1,-1)]]=1; rhs[nodes[(-2,-2)]]=-1
        result = linprog([-s for a,b,s in arcs], A_eq=A,b_eq=rhs,bounds=(0,1),method='highs')
        if not result.success: return []
        path=[]; node=(-1,-1)
        while node != (-2,-2):
            options=[(result.x[k],b) for k,(a,b,s) in enumerate(arcs) if a==node and result.x[k]>1e-8]
            if not options: break
            node=max(options)[1]
            if node[0]>=0: path.append(node[1])
        return path

    def generate(self,prompt,length=128,horizon=6,width=8,beam=64,weight=1.5):
        context=set(self.words(prompt)); scores=Counter()
        for w in context: scores.update(self.starts.get(w,{}))
        if not scores:
            scores.update({i:c for i,c in self.freq.items() if self.tokens[i][:2]==('<bos>','<bos>')})
        roots=scores.most_common(width)
        if not roots: return ''
        total=sum(c for i,c in roots); roots=[(i,c/total) for i,c in roots]
        output=[]; current=None
        for step in range(length):
            path=self.expand(roots,context,horizon,width,beam,weight)
            if not path: break
            if current is None:
                current=path[0]; output.extend(w for w in self.tokens[current] if w not in ('<bos>','<eos>'))
            elif len(path)>1:
                current=path[1]; word=self.tokens[current][-1]
                if word=='<eos>': break
                output.append(word)
            else: break
            if self.tokens[current][-1]=='<eos>': break
            roots=[(current,1.)]
        return ' '.join(output)

def records(path):
    p=Path(path)
    if p.suffix=='.jsonl':
        data=(json.loads(l) for l in p.open(encoding='utf8') if l.strip())
    elif p.suffix=='.json':
        data=json.loads(p.read_text(encoding='utf8'))
        if isinstance(data,dict): data=data.get('data',[data])
    else:
        for line in p.read_text(encoding='utf8').splitlines():
            if line.strip(): yield line,line
        return
    for r in data:
        if isinstance(r,str): yield r,r; continue
        if not isinstance(r,dict): continue
        if 'conversations' in r:
            prompt=''
            for m in r['conversations']:
                role=m.get('from',m.get('role','')); value=m.get('value',m.get('content',''))
                if role in ('human','user'): prompt=value
                elif role in ('gpt','assistant') and prompt and value: yield prompt,value
        else:
            q=r.get('instruction',r.get('prompt',r.get('question','')))
            a=r.get('output',r.get('response',r.get('answer',r.get('text',''))))
            if a: yield str(q)+' '+str(r.get('input','')),a

def main():
    p=argparse.ArgumentParser(); p.add_argument('--train'); p.add_argument('--prompt'); p.add_argument('--model',default='tilr.pkl'); p.add_argument('--length',type=int,default=128); p.add_argument('--horizon',type=int,default=6); p.add_argument('--width',type=int,default=8); p.add_argument('--beam',type=int,default=64); p.add_argument('--weight',type=float,default=1.5); p.add_argument('--limit',type=int,default=143000); a=p.parse_args()
    if min(a.length,a.horizon,a.width,a.beam,a.limit)<1: p.error('sizes must be positive')
    if a.train:
        from itertools import islice
        m=TILR()
        for q,r in tqdm(islice(records(a.train),a.limit),desc='Pretraining',unit='record'): m.train(q,r)
        if not m.tokens: raise ValueError('No usable records')
        with open(a.model,'wb') as f: pickle.dump(m,f)
        print('Indexed trigrams:',len(m.tokens))
    else:
        with open(a.model,'rb') as f: m=pickle.load(f)
    if a.prompt is not None: print('Assistant:',m.generate(a.prompt,a.length,a.horizon,a.width,a.beam,a.weight))
if __name__=='__main__': main()
