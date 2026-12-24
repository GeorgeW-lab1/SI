"""PAE-LLM: indexed trigram statistical language model."""
import argparse, json, math, pickle, random
from collections import Counter, defaultdict
from pathlib import Path
from tqdm import tqdm

BOS, EOS = '<bos>', '<eos>'

def words(s):
    return str(s).lower().split()

def records(path):
    p = Path(path)
    if p.suffix == '.jsonl':
        data = [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
    elif p.suffix == '.json':
        data = json.loads(p.read_text(encoding='utf8'))
        if isinstance(data, dict): data = data.get('data', [data])
    else:
        data = p.read_text(encoding='utf8').splitlines()
    for row in data:
        if isinstance(row, str):
            if row.strip(): yield '', row
            continue
        if not isinstance(row, dict): continue
        prompt = row.get('instruction', row.get('prompt', row.get('question', '')))
        answer = row.get('output', row.get('response', row.get('answer', row.get('text', ''))))
        if row.get('input'): prompt = str(prompt) + ' ' + str(row['input'])
        if not answer and row.get('conversations'):
            for msg in row['conversations']:
                role = msg.get('from', msg.get('role'))
                value = msg.get('value', msg.get('content', ''))
                if role in ('human', 'user'): prompt = value
                elif role in ('gpt', 'assistant') and value: yield prompt, value
            continue
        if answer: yield prompt, answer

class PAE:
    def __init__(self):
        self.ids = {}
        self.tokens = []
        self.edges = defaultdict(Counter)
        self.associations = defaultdict(Counter)

    def index(self, token):
        if token not in self.ids:
            self.ids[token] = len(self.tokens)
            self.tokens.append(token)
        return self.ids[token]

    def train(self, prompt, answer):
        seq = [BOS, BOS] + words(answer) + [EOS]
        context = set(words(prompt))
        for a,b,c in zip(seq,seq[1:],seq[2:]):
            j = self.index((a,b,c))
            self.edges[a,b][j] += 1
            for w in context: self.associations[w][j] += 1

    def candidates(self, prompt, prefix, width, weight=2.0):
        pair = tuple(([BOS,BOS] + prefix)[-2:])
        counts = self.edges.get(pair, {})
        if not counts: return {}
        context = set(words(prompt))
        scores = Counter()
        for j,c in counts.items():
            affinity = sum(self.associations.get(w, {}).get(j,0) for w in context)
            scores[j] = c * (1 + weight * math.log1p(affinity / c))
        chosen = scores.most_common(width)
        total = sum(v for _,v in chosen)
        return {j:v/total for j,v in chosen}

    @staticmethod
    def distribution(scores, temperature):
        if not scores: return {}
        if temperature == 0: return {max(scores,key=scores.get):1.0}
        logs = {j:math.log(v) for j,v in scores.items() if v>0}
        peak = max(logs.values())
        values = {j:math.exp((v-peak)/temperature) for j,v in logs.items()}
        total = sum(values.values())
        return {j:v/total for j,v in values.items()}

    def mixture(self, prompt, prefix, K=8, P=4, width=4, cap=256, persistence=1.0, temperature=0.8):
        mass, support = Counter(), Counter()
        cache = {}
        for k in range(K):
            for r in range(P):
                w = min(cap,width+k*P+r)
                if w not in cache: cache[w] = self.candidates(prompt,prefix,w)
                p = cache[w]
                mass.update(p)
                support.update(p.keys())
        n = K*P
        scores = {j:v/n*(1+persistence*support[j]/n) for j,v in mass.items()}
        return self.distribution(scores,temperature)

    def _decode(self, probability, length, rng):
        prefix = []
        for _ in range(length):
            p = probability(prefix)
            if not p: break
            j = rng.choices(list(p),weights=list(p.values()))[0]
            word = self.tokens[j][-1]
            if word == EOS: break
            prefix.append(word)
        return ' '.join(prefix)

    def generate(self,prompt,length=128,width=4,temperature=0.8,seed=None):
        return self._decode(lambda prefix:self.distribution(self.candidates(prompt,prefix,width),temperature),length,random.Random(seed))

    def generate_overload(self,prompt,length=128,seed=None,**config):
        return self._decode(lambda prefix:self.mixture(prompt,prefix,**config),length,random.Random(seed))

    def evaluate(self, data, **config):
        hits = count = 0
        loss = 0.0
        for prompt,answer in data:
            prefix = []
            for word in words(answer)+[EOS]:
                p = self.mixture(prompt,prefix,**config)
                j = self.ids.get(tuple(([BOS,BOS]+prefix)[-2:]+[word]))
                hits += bool(p) and max(p,key=p.get)==j
                loss -= math.log(max(1e-12,p.get(j,0)))
                count += 1
                prefix.append(word)
        return {'tokens':count,'contextual_accuracy':hits/max(1,count),'mean_log_loss_clipped':loss/max(1,count)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train'); p.add_argument('--test'); p.add_argument('--prompt')
    p.add_argument('--model',default='pae.pkl'); p.add_argument('--baseline',action='store_true')
    for name,default in [('periods',80),('phases',40),('width',40),('cap',256),('length',128)]: p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--temperature',type=float,default=.8); p.add_argument('--persistence',type=float,default=1.0); p.add_argument('--seed',type=int)
    a=p.parse_args()
    if min(a.periods,a.phases,a.width,a.cap,a.length)<1 or a.temperature<0 or a.persistence<0: p.error('Invalid configuration')
    if a.train:
        model=PAE()
        for prompt,answer in tqdm(records(a.train),desc='Training'): model.train(prompt,answer)
        if not model.tokens: p.error('No usable training records')
        with open(a.model,'wb') as f: pickle.dump(model,f)
        print('Trigrams:',len(model.tokens))
    else:
        with open(a.model,'rb') as f: model=pickle.load(f)
    config=dict(K=a.periods,P=a.phases,width=a.width,cap=a.cap,persistence=a.persistence,temperature=a.temperature)
    if a.test: print(json.dumps(model.evaluate(records(a.test),**config),indent=2))
    if a.prompt is not None:
        result=model.generate(a.prompt,a.length,a.width,a.temperature,a.seed) if a.baseline else model.generate_overload(a.prompt,a.length,a.seed,**config)
        print('Assistant:',result)

if __name__=='__main__': main()
