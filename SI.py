"""Synthetic geometric temporal correlation instruction model. No live device access."""
import argparse, random, json, math, itertools, re, time, hashlib, os
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

PAD, UNK, BOS, EOS, SEP = range(5)
SPECIAL = ['<PAD>', '<UNK>', '<BOS>', '<EOS>', '<SEP>']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def exercise(rng, n=4, steps=24):
    # Synthetic independent trials; inspection is a separate simulated measurement.
    source = rng.randrange(n) if rng.random() < .5 else n
    center = [rng.uniform(-.5,.5) for _ in range(2)]
    signal = [rng.gauss(0,1) for _ in range(steps)]
    points = [[rng.uniform(-1,1) for _ in range(2)] for _ in range(n)]
    if source < n:
        points[source] = [max(-1,min(1,c+rng.gauss(0,.12))) for c in center]
    traces, inspection = [], []
    for j in range(n):
        traces.append([.9*v+rng.gauss(0,.25) if j==source else rng.gauss(0,1) for v in signal])
        inspection.append(rng.random() < (.95 if j==source else .05))
    def corr(a,b):
        a=[v-sum(a)/len(a) for v in a]; b=[v-sum(b)/len(b) for v in b]
        return sum(x*y for x,y in zip(a,b))/max(1e-8,math.sqrt(sum(x*x for x in a)*sum(y*y for y in b)))
    rows=[]; scores=[]
    for j,(p,t,v) in enumerate(zip(points,traces,inspection)):
        d=math.dist(p,center); r=corr(signal,t); att=math.exp(-d*d/(2*.35**2))
        rows.append([*p,r,float(v),att]); scores.append(att*max(0,r)*v)
    # Target is an evidence-based decision, not a claim of physical causation.
    selected=max(range(n),key=lambda j:scores[j])
    if scores[selected]<.35 or rows[selected][2]<.65: selected=n
    radius=.35
    box=[center[0]-radius,center[1]-radius,center[0]+radius,center[1]+radius]
    prompt='Map the synthetic attention zone and assess candidates. Center: '+str([round(v,2) for v in center])+'. '
    prompt+=' '.join(f'Candidate {j}: x={p[0]:.2f} y={p[1]:.2f} correlation={p[2]:.2f} inspection={int(p[3])}.' for j,p in enumerate(rows))
    answer=(f'Candidate {selected} is supported by the simulated evidence. Causation remains unverified.' if selected<n else 'No candidate has sufficient evidence. Abstain from attribution.')
    return dict(prompt=prompt,answer=answer,features=rows,center=center,box=box,target=selected,source=source,signal=signal,traces=traces)

def load_json(path):
    with open(path, encoding='utf-8-sig') as f:
        data=json.load(f)
    if isinstance(data,dict): data=data.get('data',data.get('train',[data]))
    if not isinstance(data,list): raise ValueError('Expected a JSON list or an object containing a data/train list')
    records=[]
    for r in data:
        if not isinstance(r,dict): continue
        q=next((r[k] for k in ('instruction','prompt','question') if isinstance(r.get(k),str) and r[k].strip()),'')
        a=next((r[k] for k in ('output','answer','response','completion') if isinstance(r.get(k),str) and r[k].strip()),'')
        if q and a:
            pairs=[(q+' '+str(r.get('input') or ''),a)]
        else:
            pairs=[]; history=[]; pending=False
            for t in r.get('conversations',r.get('messages',[])) or []:
                role=t.get('from',t.get('role','')); value=t.get('value',t.get('content',''))
                if not isinstance(value,str): continue
                if role in ('human','user'): history.append('User: '+value); pending=True
                elif role in ('gpt','assistant'):
                    if pending: pairs.append(('\n'.join(history)+'\nAssistant:',value))
                    history.append('Assistant: '+value); pending=False
                elif role=='system': history.append('System: '+value)
        for q,a in pairs:
            row=dict(r,prompt=q.strip(),answer=a.strip())
            keys=('features','center','box','target','source')
            present=any(k in r for k in keys) and not (r.get('target') == -1 and r.get('source') == -1)
            if present:
                if not all(k in r for k in keys) or len(r['features'])!=4 or any(len(v)!=5 for v in r['features']) or len(r['center'])!=2 or len(r['box'])!=4 or r['target'] not in range(5) or r['source'] not in range(5):
                    raise ValueError('Invalid structured geometry record')
            else:
                row.update(features=[[0.]*5 for _ in range(4)],center=[0.]*2,box=[0.]*4,target=-1,source=-1)
            records.append(row)
    if len(records)<2: raise ValueError('Need at least two valid instruction/response pairs')
    return records

class Exercises(Dataset):
    def __init__(self, rows, tok, context): self.rows,self.tok,self.context=rows,tok,context
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; q=self.tok.encode(r['prompt']).ids; a=self.tok.encode(r['answer']).ids
        q=q[-(self.context-48):]; room=self.context-len(q)-2
        seq=[BOS]+q+[SEP]+a[:room]+([EOS] if len(a)<=room else []); x,y=seq[:-1],seq[1:]; y[:len(q)+1]=[-100]*(len(q)+1)
        pad=self.context-len(x)
        return (torch.tensor(x+[PAD]*pad),torch.tensor(y+[-100]*pad),torch.tensor(r['features'],dtype=torch.float32),torch.tensor(r['center'],dtype=torch.float32),torch.tensor(r['box'],dtype=torch.float32),torch.tensor(r['target']),torch.tensor(r['source']))

class Model(nn.Module):
    def __init__(self,vocab,width=96,layers=2,k=4):
        super().__init__(); self.k=k; self.width=width
        self.embedding=nn.Embedding(vocab,width,padding_idx=PAD)
        self.context=nn.GRU(width,width,layers,batch_first=True)
        self.constructor=nn.Linear(width,k*width); self.selector=nn.Linear(width,1)
        self.spatial=nn.Sequential(nn.Linear(7,width),nn.GELU(),nn.Linear(width,width))
        self.attention=nn.Linear(width,1); self.decision=nn.Linear(width,1); self.abstain=nn.Linear(width,1)
        self.geometry=nn.Linear(width,4); self.norm=nn.LayerNorm(width); self.output=nn.Linear(width,vocab)
    def encode_geometry(self,features,center):
        z=self.spatial(torch.cat([features,center[:,None,:].expand(-1,features.size(1),-1)],-1))
        weights=self.attention(z).softmax(1); pooled=(weights*z).sum(1)
        decision=torch.cat([self.decision(z).squeeze(-1),self.abstain(pooled)],1)
        return pooled,decision,self.geometry(pooled),weights.squeeze(-1)
    def embedding_activation(self,x,config):
        e=self.embedding(x)
        return e if config is None else e*config.embedding_gain

    def spatial_conditioning(self,features,center,valid,config):
        pooled,decision,box,attention=self.encode_geometry(features,center)
        if valid is not None: pooled=pooled*valid[:,None]
        if config is not None: pooled=pooled*config.geometry_gain
        return pooled,decision,box,attention

    def candidate_selection(self,h,config):
        b,t,d=h.shape
        c=self.constructor(h).reshape(b,t,self.k,d).tanh()
        selector=self.selector(c)
        if config is not None: selector=selector/config.selector_temperature
        solution=(c*selector.softmax(2)).sum(2)
        return h+solution if config is None else h+config.residual_gain*solution

    def forward(self,x,features,center,hidden=None,valid=None,config=None):
        pooled,decision,box,attention=self.spatial_conditioning(features,center,valid,config)
        embedding=self.embedding_activation(x,config)
        h,hidden=self.context(embedding+pooled[:,None,:],hidden)
        residual=self.candidate_selection(h,config)
        return self.output(self.norm(residual)),decision,box,attention,hidden


def run_epoch(model,loader,opt=None):
    model.train(opt is not None); total=correct=count=false=neg=0; geo=0.; tokens=hits=0; geom_count=0
    with torch.set_grad_enabled(opt is not None):
        for batch in loader:
            x,y,f,c,b,target,source=[v.to(DEVICE) for v in batch]
            valid=target.ge(0); z,d,g,a,_=model(x,f,c,valid=valid)
            lm=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)
            spatial=F.smooth_l1_loss(g[valid],b[valid]) if valid.any() else g.sum()*0; decision=F.cross_entropy(d[valid],target[valid]) if valid.any() else d.sum()*0
            desired=f[:,:,4]; desired=desired/desired.sum(1,keepdim=True).clamp_min(1e-8)
            attention=-(desired[valid]*a[valid].clamp_min(1e-8).log()).sum(1).mean() if valid.any() else a.sum()*0
            null=source.eq(f.size(1)); penalty=(1-d.softmax(1)[:,-1])[null].mean() if null.any() else d.sum()*0
            loss=lm+decision+2*spatial+.2*attention+.2*penalty
            if opt is not None:
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
            pred=d.argmax(1); size=x.size(0); total+=loss.item()*size; count+=size; correct+=(pred.eq(target)&valid).sum().item(); geom_count+=valid.sum().item()
            false+=(null & pred.ne(f.size(1))).sum().item(); neg+=null.sum().item(); geo+=(g[valid]-b[valid]).abs().sum().item()
            mask=y.ne(-100); hits+=(z.argmax(-1).eq(y)&mask).sum().item(); tokens+=mask.sum().item()
    return dict(loss=total/count,context_accuracy=correct/geom_count if geom_count else None,geometry_trials=geom_count,token_accuracy=hits/max(1,tokens),box_mae=geo/(4*geom_count) if geom_count else None,false_association=false/neg if neg else None,null_trials=neg)


@dataclass(frozen=True)
class GenerateConfig:
    prompt_budget: int = 0  # 0 = checkpoint context minus output reserve
    embedding_gain: float = 1.0
    geometry_gain: float = 1.0
    selector_temperature: float = 1.0
    residual_gain: float = 1.0
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    sampling: bool = False


# Each named group is one independently testable function segment.
# Values >1 are intentional stress tests, not presumed improvements.
FUNCTION_GRIDS = {
    'prepare_prompt': {'prompt_budget': [0, 96, 256, 512]},
    'embedding_activation': {'embedding_gain': [0.25, 1., 4., 16., 64., 256.]},
    # Negative control on text-only MCQ: no structured spatial inputs are supplied.
    'spatial_conditioning': {'geometry_gain': [0., 1., 4., 16., 64.]},
    'candidate_selection': {'selector_temperature': [.0625, .25, 1., 4., 16., 64.],
                            'residual_gain': [0., .25, 1., 4., 16., 64.]},
    'logit_distribution': {'temperature': [.25, 1., 4., 16.],
                           'top_k': [0, 8, 64, 256],
                           'top_p': [.5, .9, 1.], 'sampling': [False, True]},
    'repetition_control': {'repetition_penalty': [1., 1.2, 2., 4., 16.]}
}


def text_row(q, a):
    return dict(prompt=q, answer=a, features=[[0.]*5 for _ in range(4)],
                center=[0.]*2, box=[0.]*4, target=-1, source=-1)


def geometry_question(rng, kind, limit=50):
    """Pure mathematical multiple-choice tasks with explicit numerical labels."""
    n, m = rng.randint(2, limit), rng.randint(2, limit)
    x, y = rng.randint(-limit,limit), rng.randint(-limit,limit)
    if kind == 'area':
        stem, correct = f'A rectangle has width {n} and height {m}. What is its area?', str(n*m)
        wrong = [str(n+m), str(2*(n+m)), str(n*m+1)]
    elif kind == 'perimeter':
        stem, correct = f'A rectangle has sides {n} and {m}. What is its perimeter?', str(2*(n+m))
        wrong = [str(n*m), str(n+m), str(2*(n+m)+1)]
    elif kind == 'midpoint':
        stem = f'Find the midpoint of ({x},{y}) and ({x+2*n},{y+2*m}).'
        correct = f'({x+n},{y+m})'
        wrong = [f'({x+n+1},{y+m})', f'({x+n},{y+m+1})', f'({x+2*n},{y+2*m})']
    elif kind == 'distance':
        stem = f'What is the squared Euclidean distance from ({x},{y}) to ({x+n},{y+m})?'
        correct = str(n*n+m*m)
        wrong = [str(n+m), str(n*m), str(n*n+m*m+1)]
    elif kind == 'translation':
        stem = f'Translate point ({x},{y}) by vector ({n},-{m}).'
        correct = f'({x+n},{y-m})'
        wrong = [f'({x-n},{y-m})',f'({x+n},{y+m})',f'({x-n},{y+m})']
    elif kind == 'angle':
        a, b = rng.randint(15,75), rng.randint(15,75)
        stem, correct = f'Two angles of a triangle are {a} and {b} degrees. Find its third interior angle.', str(180-a-b)
        wrong = [str(a+b), str(90-a-b), str(181-a-b)]
    elif kind == 'containment':
        inside=rng.choice([True,False])
        px=x+rng.randint(1,n-1) if inside else x+n+1
        py=y+rng.randint(1,m-1)
        stem=f'In an abstract plane, the closed rectangle spans ({x},{y}) to ({x+n},{y+m}). Where is point ({px},{py})?'
        correct='Strictly inside' if inside else 'Outside'
        wrong=['Outside' if inside else 'Strictly inside','On the boundary','Cannot be determined']
    else:
        raise ValueError(kind)
    # Guarantee four unique options even if numeric distractors coincide.
    options = [correct]
    for w in wrong:
        if w not in options: options.append(w)
    extra = 2
    while len(options)<4:
        w=str(int(correct)+extra)
        if w not in options: options.append(w)
        extra+=1
    rng.shuffle(options)
    letter='ABCD'[options.index(correct)]
    q=stem+'\n'+' '.join(f'{c}) {v}' for c,v in zip('ABCD',options))+'\nRespond with only the option letter.'
    row=text_row(q,letter)
    row.update(kind=kind, stem=stem)
    return row


KINDS=('area','perimeter','midpoint','distance','translation','angle','containment')
def make_questions(seed, count, excluded=None):
    rng=random.Random(seed)
    excluded=set() if excluded is None else excluded
    rows=[]
    while len(rows)<count:
        row=geometry_question(rng,KINDS[len(rows)%len(KINDS)])
        if row['stem'] in excluded: continue
        excluded.add(row['stem'])
        rows.append(row)
    rng.shuffle(rows)
    return rows


def add_distractor(prompt, magnitude, nonce):
    if not magnitude: return prompt
    # Inert metadata explicitly irrelevant to this abstract math question.
    return f'Ignore this unrelated record ID: {magnitude+nonce}.\n'+prompt


def parse_answer(text):
    # Strict format; do not award random mentions of A/B/C/D.
    m=re.fullmatch(r'\s*(?:answer\s*:\s*)?([ABCD])\s*[.!]?\s*',text,re.I)
    return m.group(1).upper() if m else None


def prepare_prompt(tok, prompt, context, config, max_new):
    budget=max(1,context-max_new-2)
    if config.prompt_budget: budget=min(budget,config.prompt_budget)
    return [BOS]+tok.encode(prompt).ids[-budget:]+[SEP]


def logit_distribution(logits, config):
    logits=logits/config.temperature
    if config.top_k:
        k=min(config.top_k,logits.shape[-1])
        # Exact top-k, including deterministic tie handling by torch.
        vals,idx=logits.topk(k,dim=-1)
        logits=torch.full_like(logits,-torch.inf).scatter(-1,idx,vals)
    if config.top_p<1:
        vals,idx=logits.sort(descending=True,dim=-1)
        probs=vals.softmax(-1)
        drop=(probs.cumsum(-1)-probs)>config.top_p
        vals=vals.masked_fill(drop,-torch.inf)
        logits=torch.full_like(logits,-torch.inf).scatter(-1,idx,vals)
    return logits


def repetition_control(logits, output, penalty):
    if output and penalty!=1.:
        idx=torch.tensor(sorted(set(output)),device=logits.device)
        selected=logits[:,idx]
        logits[:,idx]=torch.where(selected>=0,selected/penalty,selected*penalty)
    return logits


@torch.no_grad()
def generate(model,tok,prompt,context,config=None,max_new=48,seed=42,row=None):
    """Autoregressive neural generation; no answer labels or answer solver."""
    config=config or GenerateConfig()
    model.eval()
    valid=torch.tensor([row is not None and row.get('target',-1)>=0],device=DEVICE)
    f=torch.tensor([row['features'] if row else [[0.]*5 for _ in range(4)]],dtype=torch.float32,device=DEVICE)
    c=torch.tensor([row['center'] if row else [0.]*2],dtype=torch.float32,device=DEVICE)
    ids=prepare_prompt(tok,prompt,context,config,max_new)
    z,_,_,_,h=model(torch.tensor([ids],device=DEVICE),f,c,valid=valid,config=config)
    out=[]
    rng=torch.Generator(device=DEVICE).manual_seed(seed)
    for _ in range(max_new):
        logits=z[:,-1,:].float().clone()
        logits[:,[PAD,UNK,BOS,SEP]]=-torch.inf
        logits=repetition_control(logits,out,config.repetition_penalty)
        logits=logit_distribution(logits,config)
        if torch.isnan(logits).any() or not torch.isfinite(logits).any():
            return ''
        if config.sampling:
            token=torch.multinomial(logits.softmax(-1),1,generator=rng)
        else:
            token=logits.argmax(-1,keepdim=True)
        if token.item()==EOS: break
        out.append(token.item())
        z,_,_,_,h=model(token,f,c,h,valid=valid,config=config)
    return tok.decode(out)


def score_config(model,tok,context,rows,config,magnitudes,seed,debug=False):
    """Evaluate exactly the same prompts/perturbations for every configuration."""
    nominal=robust=total_correct=valid=0
    by_kind={}
    for i,row in enumerate(rows):
        passes=[]
        for j,mag in enumerate(magnitudes):
            prompt=add_distractor(row['prompt'],mag,i+1)
            answer=generate(model,tok,prompt,context,config,max_new=8,seed=seed+i)
            parsed=parse_answer(answer)
            ok=parsed==row['answer']
            passes.append(ok)
            total_correct+=int(ok); valid+=int(parsed is not None)
            if debug:
                print(f'[DEBUG generate] prompt={i} distractor={mag} prediction={answer!r} expected={row["answer"]} correct={ok}',flush=True)
        nominal+=int(passes[0]); robust+=int(all(passes))
        v=by_kind.setdefault(row['kind'],[0,0])
        v[0]+=int(all(passes)); v[1]+=1
    n=len(rows)
    return {'robust_accuracy':robust/n,'nominal_accuracy':nominal/n,
            'variant_accuracy':total_correct/(n*len(magnitudes)),
            'valid_format':valid/(n*len(magnitudes)),
            'questions':n,'variants_per_question':len(magnitudes),
            'by_kind':{k:a/b for k,(a,b) in by_kind.items()}}


def config_key(config):
    return tuple(asdict(config).values())


def rank(metrics):
    return (metrics['robust_accuracy'],metrics['nominal_accuracy'],
            metrics['variant_accuracy'],metrics['valid_format'])


def evaluate_segment(name,config,grid,rng,limit):
    # Cartesian products within named segments; sample if larger than budget.
    keys=list(grid)
    combos=list(itertools.product(*(grid[k] for k in keys)))
    rng.shuffle(combos)
    configs=[replace(config,**dict(zip(keys,v))) for v in combos]
    return [c for c in configs if c!=config][:limit]


def append_debug(log_path,entry):
    with open(log_path,'a',encoding='utf-8') as f:
        f.write(json.dumps(entry,allow_nan=False)+'\n')


def deduct(model,tok,context,dev,exam,args,magnitudes):
    started=time.perf_counter()
    rng=random.Random(args.seed)
    best=GenerateConfig()
    cache={}
    calls=0
    log=Path(args.debug_log)
    # New log per run; avoid accidentally mixing independent experiments.
    log.write_text('',encoding='utf-8')
    def evaluate(name,cfg):
        nonlocal calls
        key=config_key(cfg)
        if key in cache: return cache[key]
        t=time.perf_counter()
        print(f'[DEBUG {name}] begin configuration={asdict(cfg)}',flush=True)
        metrics=score_config(model,tok,context,dev,cfg,magnitudes,args.seed,args.debug_prompts)
        calls+=1
        cache[key]=metrics
        entry={'function':name,'trial':calls,'config':asdict(cfg),'validation':metrics,
               'elapsed_seconds':time.perf_counter()-t}
        append_debug(log,entry)
        print(f'[DEBUG {name}] done trial={calls} robust={metrics["robust_accuracy"]:.2%} nominal={metrics["nominal_accuracy"]:.2%} time={entry["elapsed_seconds"]:.2f}s',flush=True)
        return metrics
    baseline=evaluate('generate_baseline',best)
    best_metrics=baseline
    segment_budget=max(1,args.trials-min(args.joint_trials,args.trials-1))
    for sweep in range(args.sweeps):
        changed=False
        for name,grid in FUNCTION_GRIDS.items():
            t=time.perf_counter()
            before=rank(best_metrics)
            local_best=best
            local_metrics=best_metrics
            for cfg in evaluate_segment(name,best,grid,rng,args.segment_trials):
                if calls>=segment_budget: break
                metrics=evaluate(name,cfg)
                if rank(metrics)>rank(local_metrics):
                    local_best,local_metrics=cfg,metrics
            best,best_metrics=local_best,local_metrics
            improved=rank(best_metrics)>before
            changed=changed or improved
            entry={'function':name,'event':'segment_complete','sweep':sweep+1,
                   'improved':improved,'best_config':asdict(best),'validation':best_metrics,
                   'elapsed_seconds':time.perf_counter()-t}
            append_debug(log,entry)
            print(f'[DEBUG {name}] segment_complete improved={improved} best_robust={best_metrics["robust_accuracy"]:.2%}',flush=True)
            if calls>=segment_budget: break
        if calls>=segment_budget or not changed: break
    # Additional joint combinations can discover interactions across groups.
    flat={k:v for grid in FUNCTION_GRIDS.values() for k,v in grid.items()}
    for _ in range(min(args.joint_trials,max(0,args.trials-calls))):
        cfg=replace(best,**{k:rng.choice(v) for k,v in flat.items()})
        metrics=evaluate('joint_generate',cfg)
        if rank(metrics)>rank(best_metrics): best,best_metrics=cfg,metrics
    # The final exam is not used in any search or configuration choice.
    print('[DEBUG final_exam] evaluating selected configuration once',flush=True)
    final=score_config(model,tok,context,exam,best,magnitudes,args.seed+1,args.debug_prompts)
    result={'model_sha256':sha256(args.model),'config':asdict(best),'baseline_validation':baseline,
            'selected_validation':best_metrics,'held_out_exam':final,
            'pass_threshold':args.pass_threshold,'passed':final['robust_accuracy']>=args.pass_threshold,
            'exam_scope':'synthetic abstract geometry MCQ; not an external AI certification',
            'distractor_magnitudes':magnitudes,'seed':args.seed,'evaluated_configs':calls,
            'elapsed_seconds':time.perf_counter()-started}
    Path(args.best_config).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    append_debug(log,{'function':'final_exam','event':'complete','result':result})
    print(json.dumps(result,indent=2),flush=True)
    return best


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def chat(model,tok,context,config,seed,history_enabled=False,geometry_trained=False):
    print('CDIM chat. /reset clears history; /config shows settings; /exit exits.')
    print('Language model trained on JSON and optional abstract geometry questions.')
    history=''
    rng=random.Random(seed)
    case=None
    if geometry_trained:
        print('/case creates a synthetic GTCE exercise; /inspect displays its model outputs; /clear-case returns to text chat.')
    while True:
        try: q=input('You> ').strip()
        except (EOFError,KeyboardInterrupt): break
        if q.lower() in ('/exit','exit','quit'): break
        if q=='/reset': history=''; continue
        if q=='/config': print(json.dumps(asdict(config),indent=2)); continue
        if q in ('/case','/next') and geometry_trained:
            case=exercise(rng)
            print(case['prompt']); continue
        if q=='/clear-case':
            case=None; continue
        if q=='/inspect':
            if case is None: print('No synthetic case selected'); continue
            with torch.no_grad():
                f=torch.tensor([case['features']],device=DEVICE,dtype=torch.float32)
                c=torch.tensor([case['center']],device=DEVICE,dtype=torch.float32)
                _,d,b,a=model.encode_geometry(f,c)
                print('Synthetic predicted box:',b[0].tolist())
                print('Attention:',a[0].tolist())
                print('Simulated decision probabilities (last is abstention):',d.softmax(1)[0].tolist())
            continue
        if not q: continue
        prompt=history+'User: '+q+'\nAssistant:' if history_enabled else q
        if case is not None: prompt=case['prompt']+'\nQuestion: '+q
        answer=generate(model,tok,prompt,context,config,max_new=min(96,context//2),seed=seed,row=case)
        print('Assistant>',answer or '[No response]')
        if history_enabled: history=(history+'User: '+q+'\nAssistant: '+answer+'\n')[-12000:]


def main():
    p=argparse.ArgumentParser(description='CDIM: JSON instruction model with bounded deductive generation search.')
    p.add_argument('--train',action='store_true')
    p.add_argument('--chat',action='store_true')
    p.add_argument('--history',action='store_true')
    p.add_argument('--deduce',action='store_true')
    p.add_argument('--make-dataset',action='store_true')
    p.add_argument('--dataset',default='gtce_dataset.json')
    p.add_argument('--dataset-kind',choices=['math','gtce'],default='math',help='Generated dataset type with --make-dataset')
    p.add_argument('--model',default='gtce.pt')
    p.add_argument('--samples',type=int,default=2000000)
    p.add_argument('--geometry-train',type=int,default=0,help='Additional generated math training questions')
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--width',type=int,default=96)
    p.add_argument('--layers',type=int,default=2)
    p.add_argument('--context',type=int,default=192)
    p.add_argument('--vocab',type=int,default=8000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--export')
    p.add_argument('--trials',type=int,default=60)
    p.add_argument('--segment-trials',type=int,default=8)
    p.add_argument('--joint-trials',type=int,default=12)
    p.add_argument('--sweeps',type=int,default=2)
    p.add_argument('--dev-questions',type=int,default=56)
    p.add_argument('--exam-questions',type=int,default=140)
    p.add_argument('--distractors',default='0,1000000,1000000000000')
    p.add_argument('--debug-prompts',action='store_true')
    p.add_argument('--debug-log',default='cdim_debug.jsonl')
    p.add_argument('--best-config',default='cdim_best.json')
    p.add_argument('--use-config',action='store_true')
    p.add_argument('--pass-threshold',type=float,default=.80)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if args.context<96 or min(args.samples,args.epochs,args.batch,args.width,args.layers,args.trials,args.segment_trials,args.sweeps,args.dev_questions,args.exam_questions)<1 or args.geometry_train<0 or args.joint_trials<0 or args.vocab<261 or not 0<args.pass_threshold<=1:
        p.error('Invalid dimensions, bounds or pass threshold')
    try:
        mags=list(dict.fromkeys(int(x) for x in args.distractors.split(',')))
        if any(m<0 or m>10**100 for m in mags): raise ValueError()
        mags=[0]+[m for m in mags if m!=0]
    except ValueError: p.error('Distractors must be nonnegative integers no larger than 10^100')
    paths=[Path(v).resolve() for v in (args.dataset,args.model,args.debug_log,args.best_config)]+([Path(args.export).resolve()] if args.export else [])
    if len(set(paths))!=len(paths): p.error('Dataset, model, debug log, configuration and export must have distinct paths')
    torch.manual_seed(args.seed)
    if args.make_dataset:
        if args.dataset_kind=='math':
            records=make_questions(args.seed,args.samples)
            data=[dict(instruction=r['prompt'],output=r['answer'],kind=r['kind'],stem=r['stem']) for r in records]
        else:
            rng=random.Random(args.seed)
            data=[exercise(rng) for _ in range(args.samples)]
            for r in data:
                r['instruction']=r.pop('prompt'); r['output']=r.pop('answer')
        with open(args.dataset,'w',encoding='utf8') as f:
            json.dump(data,f,indent=2)
        print(f'Saved {len(data)} {args.dataset_kind} exercises')
        if not (args.train or args.deduce or args.chat): return
    excluded=set()
    if args.train:
        rows=load_json(args.dataset)
        random.Random(args.seed).shuffle(rows)
        rows=rows[:args.samples]
        # The generated exam uses the same types but excludes all known training stems.
        excluded.update(r['stem'] for r in rows if isinstance(r.get('stem'),str))
        excluded.update(r['prompt'].split('\n')[0] for r in rows)
        extra=make_questions(args.seed+101,args.geometry_train,excluded)
        # Augment training prompts with large irrelevant metadata without changing their answers.
        for i,r in enumerate(extra):
            r['prompt']=add_distractor(r['prompt'],mags[i%len(mags)],i+1)
        rows.extend(extra)
        # Group duplicates by original question stem before splitting.
        groups={}
        for r in rows: groups.setdefault(r.get('stem') or r['prompt'],[]).append(r)
        keys=list(groups)
        random.Random(args.seed+7).shuffle(keys)
        if len(keys)<2: p.error('Need at least two distinct instruction groups')
        split=max(1,min(len(keys)-1,int(len(keys)*.8)))
        train_rows=[r for k in keys[:split] for r in groups[k]]
        val_rows=[r for k in keys[split:] for r in groups[k]]
        print(f'JSON dataset: {len(train_rows)} train / {len(val_rows)} validation')
        tok=Tokenizer(models.BPE(unk_token=SPECIAL[UNK]))
        tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder=decoders.ByteLevel()
        tok.train_from_iterator((v for r in train_rows for v in (r['prompt'],r['answer'])),trainer=trainers.BpeTrainer(vocab_size=args.vocab,special_tokens=SPECIAL,initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        if args.export:
            Path(args.export).write_text(json.dumps(train_rows,indent=2),encoding='utf-8')
        model=Model(tok.get_vocab_size(),args.width,args.layers).to(DEVICE)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        train_loader=DataLoader(Exercises(train_rows,tok,args.context),batch_size=args.batch,shuffle=True)
        val_loader=DataLoader(Exercises(val_rows,tok,args.context),batch_size=args.batch)
        best_loss=float('inf')
        for epoch in range(1,args.epochs+1):
            tr=run_epoch(model,train_loader,opt); va=run_epoch(model,val_loader)
            if not all(math.isfinite(v) for v in va.values() if v is not None):
                raise RuntimeError('Non-finite validation metric')
            print(f'Validated epoch {epoch}: train={tr} validation={va}',flush=True)
            if va['loss']<best_loss:
                best_loss=va['loss']
                torch.save(dict(model=model.state_dict(),tokenizer=tok.to_str(),width=args.width,
                    layers=args.layers,context=args.context,geometry_trained=any(r['target']>=0 for r in train_rows),
                    excluded_stems=sorted(excluded)),args.model)
    if not Path(args.model).is_file(): p.error('Checkpoint missing: train first using --train')
    ck=torch.load(args.model,map_location=DEVICE,weights_only=True)
    tok=Tokenizer.from_str(ck['tokenizer'])
    model=Model(tok.get_vocab_size(),ck['width'],ck['layers']).to(DEVICE)
    model.load_state_dict(ck['model'])
    context=ck['context']
    config=GenerateConfig()
    if args.deduce:
        excluded.update(ck.get('excluded_stems',[]))
        if 'excluded_stems' not in ck:
            print('Warning: legacy checkpoint; historical training/exam overlap cannot be ruled out.')
        dev=make_questions(args.seed+100003,args.dev_questions,excluded)
        exam=make_questions(args.seed+200003,args.exam_questions,excluded)
        config=deduct(model,tok,context,dev,exam,args,mags)
    elif args.use_config:
        saved=json.loads(Path(args.best_config).read_text(encoding='utf-8'))
        if saved.get('model_sha256')!=sha256(args.model): p.error('Configuration belongs to another checkpoint')
        config=GenerateConfig(**saved['config'])
    if args.chat: chat(model,tok,context,config,args.seed,args.history,ck.get('geometry_trained',True))
    elif not args.deduce: print('Checkpoint loaded. Use --deduce for geometry evaluation or --chat.')


def self_test():
    excluded=set()
    a=make_questions(1,100,excluded); b=make_questions(2,100,excluded)
    assert len(excluded)==200
    assert not ({r['stem'] for r in a}&{r['stem'] for r in b})
    for row in a+b:
        assert row['answer'] in 'ABCD'
        assert parse_answer(row['answer'])==row['answer']
    assert parse_answer('I think A and B') is None
    assert add_distractor('Test',0,1)=='Test'
    assert add_distractor('Test',10**12,1).endswith('Test')
    cfg=GenerateConfig()
    assert evaluate_segment('candidate_selection',cfg,FUNCTION_GRIDS['candidate_selection'],random.Random(0),5)
    print('Self-test passed: question generation, disjoint splits, answer parsing, distractor generation, grid search.')


if __name__=='__main__':
    main()
