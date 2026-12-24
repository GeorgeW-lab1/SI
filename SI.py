"""PAE-LLM: indexed trigram statistical language model."""
import argparse, json, math, pickle, random, heapq
from collections import deque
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

class ReadingPromise:
    """Account for every scheduled array before releasing probabilities."""
    def __init__(self, total):
        if total < 1:
            raise ValueError('Empty reading schedule')
        self.total = total
        self.remaining = total
        self.mass = Counter()
        self.support = Counter()

    @property
    def exhausted(self):
        return self.remaining == 0

    @property
    def completed(self):
        return self.total - self.remaining

    def read(self, probabilities, repetitions=1):
        if not 1 <= repetitions <= self.remaining:
            raise RuntimeError('Invalid reading obligation')
        for j, p in probabilities.items():
            self.mass[j] += p * repetitions
            self.support[j] += repetitions
        self.remaining -= repetitions

    def resolve(self, persistence):
        if not self.exhausted:
            raise RuntimeError('Reading promise not exhausted')
        return {j: v / self.total * (1 + persistence * self.support[j] / self.total)
                for j, v in self.mass.items()}


class PAE:
    def __init__(self):
        self.ids = {}
        self.tokens = []
        self.edges = defaultdict(Counter)
        self.associations = defaultdict(Counter)
        self.reference = defaultdict(Counter)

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

    def train_reference(self, filename):
        self.reference = defaultdict(Counter)
        for _, text in tqdm(records(filename), desc='Reference probabilities'):
            seq = [BOS, BOS] + words(text) + [EOS]
            for a, b, c in zip(seq, seq[1:], seq[2:]):
                self.reference[a, b][c] += 1

    def modal_probability(self, prompt, prefix):
        pair = tuple(([BOS, BOS] + prefix)[-2:])
        counts = self.edges.get(pair, {})
        observed = getattr(self, 'reference', {}).get(pair, {})
        ref = {j: observed.get(self.tokens[j][-1], 0) for j in counts}
        selected = ref if sum(ref.values()) else counts
        total = sum(selected.values())
        return {j: c / total for j, c in selected.items()} if total else {}

    def align_cache(self, cached, modal, alignment):
        scores = {j: math.exp((1-alignment)*math.log(max(1e-12,p))
                             + alignment*math.log(max(1e-12,modal.get(j,0))))
                  for j,p in cached.items() if p > 0}
        total = sum(scores.values())
        return {j:v/total for j,v in scores.items()} if total else {}

    @staticmethod
    def array_schedule(K, P, width, cap):
        return Counter(min(cap, width+k*P+r) for k in range(K) for r in range(P))

    def array_mixture(self, prompt, prefix, K=80, P=40, width=40, cap=256,
                persistence=1.0, temperature=0.8, alignment=0.75, debug=False):
        modal = self.modal_probability(prompt, prefix)
        schedule = self.array_schedule(K,P,width,cap)
        promise = ReadingPromise(K*P)
        ranked = list(self.candidates(prompt,prefix,max(schedule)).items())
        cache = {}
        for w, repetitions in schedule.items():
            # Equivalent arrays share a cache; each scheduled read is accounted for.
            key = min(w, len(ranked))
            if key not in cache:
                chosen = ranked[:key]
                total = sum(v for _,v in chosen)
                cache[key] = {j:v/total for j,v in chosen} if total else {}
            aligned = self.align_cache(cache[key],modal,alignment)
            coverage = (1-alignment) + alignment*sum(modal.get(j,0) for j in aligned)
            promise.read({j:p*coverage for j,p in aligned.items()},repetitions)
        scores = promise.resolve(persistence)
        scores = self.align_cache(scores,modal,alignment)
        probabilities = self.distribution(scores,temperature)
        if debug:
            print(f'Reading: {promise.completed}/{promise.total} | Remaining: {promise.remaining}'
                  f' | Exhausted: {promise.exhausted} | Cache: {len(cache)}'
                  f' | Candidates: {len(probabilities)}')
        return probabilities

    def mixture(self, prompt, prefix, depth=4, nodes=512, threshold=0.01,
                step_cost=0.1, path_weight=1.0, **config):
        # Exhaust the bounded correlation graph before shortest-path selection.
        cfg = dict(config, temperature=1.0, debug=False)
        debug = config.get('debug', False)
        root = tuple(([BOS, BOS] + prefix)[-2:])
        graph = {}
        pending = deque([(root, 0)])
        seen = {root}
        goals = set()
        context = set(words(prompt))
        truncated = 0
        while pending:
            pair, level = pending.popleft()
            probs = self.array_mixture(prompt, list(pair), **cfg)
            edges = []
            for j, prob in probs.items():
                if prob < threshold and level != 0:
                    continue
                word = self.tokens[j][-1]
                nxt = (pair[-1], word)
                cost = -math.log(min(1.0, prob)) + step_cost
                edges.append((nxt, cost, j))
                if word == EOS or (word in context and level > 0):
                    goals.add(nxt)
                elif nxt not in seen:
                    if level + 1 < depth and len(seen) < nodes:
                        seen.add(nxt)
                        pending.append((nxt, level + 1))
                    else:
                        truncated += 1
            graph[pair] = edges
        # Reverse Dijkstra computes minimum remaining cost to any goal.
        reverse = defaultdict(list)
        for src, edges in graph.items():
            for dst, cost, _ in edges:
                reverse[dst].append((src, cost))
        dist = {g: 0.0 for g in goals}
        heap = [(0.0, g) for g in goals]
        heapq.heapify(heap)
        while heap:
            d, v = heapq.heappop(heap)
            if d != dist[v]:
                continue
            for u, cost in reverse[v]:
                nd = d + cost
                if nd < dist.get(u, math.inf):
                    dist[u] = nd
                    heapq.heappush(heap, (nd, u))
        routes = [(j, cost + dist[dst]) for dst, cost, j in graph[root] if dst in dist]
        if routes:
            best = min(c for _, c in routes)
            scores = {j: math.exp(-path_weight * (c-best)) for j,c in routes}
        else:
            # No reachable target in the bounded graph: use original mixture.
            scores = {j: math.exp(-cost) for _,cost,j in graph[root]}
        if debug:
            print(f'Sense exhaustion: {len(graph)}/{len(seen)} | Pending: {len(pending)}'
                  f' | Boundary exclusions: {truncated} | Goals: {len(goals)}'
                  f' | Routes: {len(routes)} | Fallback: {not bool(routes)}')
        return self.distribution(scores, config.get('temperature', .8))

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
    p.add_argument('--reference')
    p.add_argument('--alignment',type=float,default=.75)
    p.add_argument('--debug',action='store_true')
    p.add_argument('--interactive',action='store_true')
    p.add_argument('--depth',type=int,default=4)
    p.add_argument('--nodes',type=int,default=512)
    p.add_argument('--threshold',type=float,default=.01)
    p.add_argument('--step-cost',type=float,default=.1)
    p.add_argument('--path-weight',type=float,default=1.)
    a=p.parse_args()
    if min(a.depth,a.nodes)<1 or not 0<=a.threshold<=1 or not math.isfinite(a.step_cost) or a.step_cost<=0 or not math.isfinite(a.path_weight) or a.path_weight<=0: p.error('Invalid sense search configuration')
    if not 0 <= a.alignment <= 1 or not all(map(math.isfinite,[a.temperature,a.persistence])):
        p.error('Invalid probability configuration')
    if min(a.periods,a.phases,a.width,a.cap,a.length)<1 or a.temperature<0 or a.persistence<0: p.error('Invalid configuration')
    if a.train:
        model=PAE()
        for prompt,answer in tqdm(records(a.train),desc='Training'): model.train(prompt,answer)
        if not model.tokens: p.error('No usable training records')
        with open(a.model,'wb') as f: pickle.dump(model,f)
        print('Trigrams:',len(model.tokens))
    else:
        with open(a.model,'rb') as f: model=pickle.load(f)
    if a.reference:
        model.train_reference(a.reference)
        with open(a.model,'wb') as f: pickle.dump(model,f)
    config=dict(depth=a.depth,nodes=a.nodes,threshold=a.threshold,step_cost=a.step_cost,path_weight=a.path_weight,alignment=a.alignment,debug=a.debug,K=a.periods,P=a.phases,width=a.width,cap=a.cap,persistence=a.persistence,temperature=a.temperature)
    if a.test: print(json.dumps(model.evaluate(records(a.test),**config),indent=2))
    def respond(prompt):
        return model.generate(prompt,a.length,a.width,a.temperature,a.seed) if a.baseline else model.generate_overload(prompt,a.length,a.seed,**config)
    if a.prompt is not None:
        print('Assistant:',respond(a.prompt))
    if a.interactive:
        while True:
            try: prompt = input('User: ').strip()
            except (EOFError, KeyboardInterrupt): break
            if prompt.lower() in ('exit','quit'): break
            if prompt: print('Assistant:',respond(prompt))

if __name__=='__main__': main()
