#!/usr/bin/env python3
"""vocabpack_struct_bpe.py - compact structure-aware BPE + Markov role templates + n-gram generator + validity gate.
 pip install datasets numpy
 python vocabpack_struct_bpe.py --max-examples 20000 --vocab 4096 --save w.pack    (or local .jsonl/.json files as arguments)
 python vocabpack_struct_bpe.py --load w.pack --template "tidal energy" [--all-roles | --min-roles 8 --max-roles 16]
 python vocabpack_struct_bpe.py --load w.pack --chat [--no-gate] [--no-max-gate]   (chat: /roles 8 16|all /mode /quit)
"""
import os,re,math,json,random,argparse
from itertools import combinations
from collections import Counter as C,defaultdict as DD
import numpy as np
os.environ.setdefault("MULTIPROCESSING_START_METHOD","spawn")
U,A,END,CL="<|user|>\n","<|assistant|>\n","<|end|>","<|/p|>"
ROLE=dict(l.split("|") for l in """LEAD|Specifically, {a}
ELAB|In particular, {a} works by
EVIDENCE|Because {a} shows that
CONTRAST|However, {a} faces
EXAMPLE|For example, {a} appears when
CONCLUDE|In summary, {a} ensures that
DEFINE|By definition, {a} is
CONTEXT|In context, {a} sits within
CAUSE|{a} arises from
EFFECT|As a result, {a} leads to
PROCESS|Step by step, {a} proceeds as
COMPARE|Unlike alternatives, {a}
ANALOGY|Put simply, {a} is like
ASSUMPTION|{a} assumes that
CAVEAT|{a} holds only when
REBUT|Contrary to belief, {a} does not
QUANTIFY|{a} is measured by
HISTORY|Historically, {a} began when
RISK|{a} fails when
BENEFIT|The advantage is that {a} allows
RECOMMEND|In practice, {a} is best done by
PREREQ|Before {a}, one needs
IMPLICATION|More broadly, {a} implies that
QUESTION|An open question is how {a}
TRANSITION|Building on {a}, next""".splitlines())
RO=tuple(ROLE);OPEN={r:f"<|p:{r}|>" for r in RO}
CANON="LEAD DEFINE CONTEXT HISTORY CAUSE PROCESS ELAB ANALOGY COMPARE ASSUMPTION PREREQ QUANTIFY EVIDENCE EXAMPLE EFFECT BENEFIT CONTRAST CAVEAT RISK REBUT RECOMMEND IMPLICATION QUESTION TRANSITION CONCLUDE".split()
assert len(RO)==25 and set(CANON)==set(RO)
SPECIAL=[U.strip(),A.strip(),END,*OPEN.values(),CL]
SRE=re.compile("("+"|".join(map(re.escape,sorted(SPECIAL,key=len,reverse=True)))+")")
PRE=re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")
CUE=[(r,re.compile(p if p[0] in "^\\" else r"\b(?:"+p+")",re.I)) for r,p in (l.split("=",1) for l in r"""EXAMPLE=for (?:example|instance)|such as
CONTRAST=however|although|but|yet|whereas
QUESTION=\?\s*$
DEFINE=is defined as|refers? to
ANALOGY=is like|analog|akin to
REBUT=misconception|myth|contrary
PREREQ=prerequisite|you(?:'ll| will)? need
HISTORY=in (?:1\d|20)\d\d|century|historically
PROCESS=^(?:first|then|next|finally|step \d)
COMPARE=compared (?:to|with)|versus|unlike
ASSUMPTION=assum|provided that
CAVEAT=only when|only if|unless
CAUSE=caused by|due to|arises? from
EFFECT=leads? to|results? in
QUANTIFY=\d+(?:\.\d+)?\s?(?:%|percent|times|ms|kg|km|years?)\b
IMPLICATION=implies|implications?|more broadly
TRANSITION=moving on|building on
RISK=risks?|danger|fail|pitfall
RECOMMEND=should|recommend|avoid
BENEFIT=advantages?|benefits?|allows?|enables?
CONTEXT=in the context of|in general
EVIDENCE=because|since|therefore|thus|data""".splitlines())]
def classify(s,i,n):
 if i==n-1 and n>1 and re.search(r"\b(?:in summary|overall|in conclusion|to sum up)\b",s,re.I): return "CONCLUDE"
 return next((r for r,x in CUE if x.search(s)),"LEAD" if i==0 else "CONCLUDE" if i==n-1 and n>=3 else "ELAB")
def tag(text):
 out=[]
 for p in (p.strip() for p in re.split(r"\n\s*\n+",text.strip())):
  if not p: continue
  if p.startswith("```") or re.match(r"(\d+\.|\*|-)\s",p): out.append(OPEN["EXAMPLE"]+p+CL);continue
  ss=[s for s in re.split(r"(?<=[.!?])\s+",p) if s.strip()] or [p]
  out.append(" ".join(OPEN[classify(s,i,len(ss))]+s for i,s in enumerate(ss))+CL)
 return "\n\n".join(out)
untag=lambda t:re.sub(r"[ \t]{2,}"," ",re.sub(r"<\|p:[A-Z]+\|>|<\|/p\|>","",t)).strip()
def pair(d):
 m=d.get("conversations") or d.get("messages")
 if m:
  t=[(str(x.get("from") or x.get("role")),str(x.get("value") or x.get("content") or "")) for x in m if isinstance(x,dict)]
  u=next((v for r,v in t if r in("human","user")),"");a=next((v for r,v in t if r in("gpt","assistant","bot","model")),"")
 else:
  u=d.get("instruction") or d.get("prompt") or "";a=d.get("output") or d.get("response") or ""
  if u and d.get("input"): u+="\n\n"+d["input"]
 u,a=u.strip(),a.strip();return (u,tag(a)) if u and a else None
def load_pairs(a):
 if a.dataset:
  rows=[]
  for p in a.dataset:
   s=open(p,encoding="utf-8",errors="ignore").read();rows+=json.loads(s) if s.lstrip()[:1]=="[" else [json.loads(l) for l in s.splitlines() if l.strip()]
  random.Random(0).shuffle(rows);rows=rows[:a.max_examples]
 else:
  from datasets import load_dataset
  rows=load_dataset(a.hf,split=a.split)
  if len(rows)>a.max_examples: rows=rows.shuffle(seed=0).select(range(a.max_examples))
 return [p for p in map(pair,rows) if p]
# ---- UTF-8-safe byte BPE; role/chat tags are atomic ids 256.. and merges never cross them
def mw(w,a,b,n):
 o,i=[],0
 while i<len(w):
  if i<len(w)-1 and w[i]==a and w[i+1]==b: o.append(n);i+=2
  else: o.append(w[i]);i+=1
 return o
class BPE:
 def __init__(s,merges):
  s.merges=[tuple(m) for m in merges];s.rank={m:i for i,m in enumerate(s.merges)};s.cache={}
  s.sid={t:256+i for i,t in enumerate(SPECIAL)};s.isp={v:k for k,v in s.sid.items()};s.base=256+len(SPECIAL)
  s.tb=[bytes([i]) for i in range(256)]+[t.encode() for t in SPECIAL]
  for a,b in s.merges: s.tb.append(s.tb[a]+s.tb[b])
 @staticmethod
 def train(text,n):
  cnt=C()
  for i,seg in enumerate(SRE.split(text)):
   if i%2==0: cnt.update(PRE.findall(seg))
  W=[list(w.encode()) for w in cnt];F=list(cnt.values());pc=C();loc=DD(set)
  for i,w in enumerate(W):
   for p in zip(w,w[1:]): pc[p]+=F[i];loc[p].add(i)
  tb=[bytes([i]) for i in range(256)]+[t.encode() for t in SPECIAL];ms=[]
  while len(ms)<n and pc:
   p,c=max(pc.items(),key=lambda x:x[1])
   if c<2: break
   try: (tb[p[0]]+tb[p[1]]).decode()
   except UnicodeDecodeError: del pc[p];continue       # would split a UTF-8 character
   new=256+len(SPECIAL)+len(ms);ms.append(p);tb.append(tb[p[0]]+tb[p[1]]);tc=set()
   for i in loc.pop(p,()):
    for q in zip(W[i],W[i][1:]): pc[q]-=F[i];tc.add(q)
    W[i]=mw(W[i],*p,new)
    for q in zip(W[i],W[i][1:]): pc[q]+=F[i];loc[q].add(i);tc.add(q)
   for q in tc:
    if pc[q]<=0: del pc[q]
  return BPE(ms)
 def chunk(s,c):
  if c not in s.cache:
   t=list(c.encode())
   while len(t)>1:
    p=min(zip(t,t[1:]),key=lambda q:s.rank.get(q,1<<30))
    if p not in s.rank: break
    t=mw(t,*p,s.base+s.rank[p])
   s.cache[c]=t
  return s.cache[c]
 def encode(s,text):
  o=[]
  for i,seg in enumerate(SRE.split(text)):
   if i%2: o.append(s.sid[seg])
   else:
    for c in PRE.findall(seg): o+=s.chunk(c)
  return o
 def decode(s,ids,strip=False):
  t=b"".join(s.tb[i] for i in ids).decode("utf-8","ignore");return untag(t) if strip else t
# ---- Markov chain over discourse roles (every history length 1..order, so sampling can back off)
def segments(t):  # salient prompt phrases: quoted spans first, then longest words
 o=[next(g for g in m.groups() if g) for m in re.finditer(r'"([^"\n]{1,40})"|`([^`\n]{1,40})`',t)]
 return o+sorted({w for w in re.findall(r"[A-Za-z0-9][\w'-]{3,}",t)},key=lambda w:(-len(w),w.lower()))
class Markov:
 def __init__(s,pairs,order):
  s.order=order;s.start=C();s.tr=DD(C);s.ex=DD(list)
  for _,resp in pairs:
   for blk in resp.split(CL):
    role,rs=None,[]
    for g in re.split(r"(<\|p:[A-Z]+\|>)",blk):
     m=re.fullmatch(r"<\|p:([A-Z]+)\|>",g)
     if m: role=m[1]
     elif role and g.strip():
      rs.append(role)
      if len(s.ex[role])<128: s.ex[role].append(g.strip())
    if rs:
     s.start[rs[0]]+=1;pad=["<BOS>"]*order+rs+["<EOS>"]
     for i in range(order,len(pad)):
      for k in range(1,order+1): s.tr[tuple(pad[i-k:i])][pad[i]]+=1
  if not s.start: s.start["LEAD"]=1
 def chain(s,lo,hi,rng,allr=False):
  if allr: return list(CANON)
  lo=max(1,lo);hi=max(lo,hi);ks=list(s.start);ch=[rng.choices(ks,[s.start[k] for k in ks])[0]]
  while len(ch)<hi:
   h=["<BOS>"]*s.order+ch;d=None
   for k in range(s.order,0,-1):
    d=s.tr.get(tuple(h[-k:]))
    if d: break
   d=d or C(RO);c=[r for r in d if r!="<EOS>" or len(ch)>=lo] or list(RO)
   n=rng.choices(c,[d.get(r,1)*(.35 if r in ch else 1) for r in c])[0]
   if n=="<EOS>": break
   ch.append(n)
   if n=="CONCLUDE" and len(ch)>=lo: break
  if ch[-1]!="CONCLUDE" and len(ch)<hi: ch.append("CONCLUDE")
  return ch
# ---- token stream + position index (the n-gram "model"), saved as one compressed .npz
class Index:
 def __init__(s,bpe,ids,pairs,order):
  s.bpe,s.ids,s.pairs,s.order=bpe,np.asarray(ids,np.uint32),pairs,order;s.n=len(s.ids);s.mk=Markov(pairs,order)
  o=np.argsort(s.ids,kind="stable");u,st=np.unique(s.ids[o],return_index=True);s.pos={int(t):o[a:b] for t,a,b in zip(u,st,np.append(st[1:],len(o)))}
  top=set(np.argsort(-np.bincount(s.ids,minlength=len(bpe.tb)))[:40].tolist());dt=[b.decode("utf-8","ignore").strip() for b in bpe.tb]
  s.content=np.array([i not in top and len(x)>=3 and x.isalpha() for i,x in enumerate(dt)])
 def nxt(s,ctx,order):
  for k in range(min(order,len(ctx)),0,-1):
   t=ctx[-k:];a=min(range(k),key=lambda i:len(s.pos.get(t[i],())));c=C()
   for p in s.pos.get(t[a],())[:20000]:
    st=int(p)-a
    if st>=0 and st+k<s.n and s.ids[st:st+k].tolist()==t: c[int(s.ids[st+k])]+=1
   if c: return c
  return C()
 def save(s,path):
  m=json.dumps(dict(pairs=s.pairs,order=s.order),ensure_ascii=False).encode()
  with open(path,"wb") as f: np.savez_compressed(f,ids=s.ids,merges=np.array(s.bpe.merges,np.uint32).reshape(-1,2),meta=np.frombuffer(m,np.uint8))
 @staticmethod
 def load(path):
  z=np.load(path);m=json.loads(bytes(z["meta"]).decode());return Index(BPE(z["merges"].tolist()),z["ids"],m["pairs"],m["order"])
class Retr:  # TF-IDF over training instructions: grounds generation and supplies evidence for the gate
 def __init__(s,ix):
  s.ix=ix;s.N=len(ix.pairs);s.iv,s.rv,s.inv=[],[],DD(list)
  for k,(i,r) in enumerate(ix.pairs):
   a=ix.bpe.encode(" "+i);s.iv.append(a);s.rv.append(ix.bpe.encode(" "+r))
   for t in set(a): s.inv[t].append(k)
 def idf(s,t): return math.log((s.N+1)/(len(s.inv.get(t,()))+1))
 def top(s,q,k=8):
  q=set(q);q=[t for t in q if s.ix.content[t] and s.idf(t)>1.1] or list(q);sc=C()
  for t in q:
   for e in s.inv.get(t,()): sc[e]+=s.idf(t)**1.2
  return sorted(((e,v/math.sqrt(len(s.iv[e])+4)) for e,v in sc.items()),key=lambda x:-x[1])[:k]
 def boost(s,near):
  c=C()
  for e,sc in near:
   for t in s.rv[e]: c[t]+=sc
  b={t:v*max(s.idf(t),0) for t,v in c.items() if s.ix.content[t]};m=max(b.values(),default=0)
  return {t:v/m for t,v in b.items()} if m>0 else {}
class Gen:
 def __init__(s,ix,order=12): s.ix=ix;s.o=order;s.r=Retr(ix)
 def walk(s,ctx,n,rng,boost,copy,temp=.8,bias=2.,gamma=0.,rep=1.15,arc=(),slot=False):
  ix=s.ix;ctx=list(ctx);out=list(arc[:1]);ctx+=out;ai=1;seen=set();cnt=C()
  for _ in range(n):
   c=ix.nxt(ctx,s.o)
   if not c:
    if len(out)>=12: break
    ctx.append(int(ix.ids[rng.randrange(ix.n)]));continue
   cs=list(c);ws=[];want=arc[ai] if ai<len(arc) else None;rec=out[-40:]
   for t in cs:
    w=float(c[t])**(1/max(temp,1e-3))
    if t in ix.bpe.isp:
     if slot: w=.05 if len(out)>=8 else 0.
     elif t==want: w*=3.5
    else:
     w*=1+bias*boost.get(t,0)
     if t in copy: w*=1+gamma/(1+cnt[t])
     if ix.content[t] and t in rec: w/=rep**rec.count(t)
     if out and (out[-1],t) in seen: w/=rep**1.5
    ws.append(w)
   if sum(ws)<=0: break
   t=rng.choices(cs,ws)[0]
   if t in ix.bpe.isp and (slot or ix.bpe.isp[t]==END): break
   if out: seen.add((out[-1],t))
   cnt[t]+=1;out.append(t);ctx.append(t)
   if t==want: ai+=1
   if slot and len(out)>=7 and ix.bpe.tb[t].rstrip()[-1:] in (b".",b"!",b"?"): break
  return out
 def fill(s,topic,role,anchor,seed):  # populate a slot: continue the role's seed phrase from the corpus
  ix=s.ix;rng=random.Random(seed);q=ix.bpe.encode(f" {topic} {anchor} {role.lower()}")
  out=s.walk(ix.bpe.encode(OPEN[role]+ROLE[role].format(a=anchor)),36,rng,s.r.boost(s.r.top(q,6)),{t for t in q if ix.content[t]},.65,5.,1.5,slot=True)
  t=re.sub(r"\s+(?:and|or|but|with|to|of|for|in|on|at|by|from|that|which|the|a|an)\s*$","",ix.bpe.decode(out,True).strip(),flags=re.I)
  if len(t.split())<3: ex=ix.mk.ex.get(role);t=rng.choice(ex) if ex else f"how {anchor} shapes {topic}"
  return t.strip().rstrip(".!?")
 def template(s,topic,lo,hi,seed,allr):
  rng=random.Random(seed);ch=s.ix.mk.chain(lo,hi,rng,allr);sg=segments(topic) or [topic.strip() or "the topic"];L=[]
  for i,r in enumerate(ch): a=sg[i%len(sg)];L.append((r,ROLE[r].format(a="{"+a+"}")+" "+s.fill(topic,r,a,rng.randrange(10**6))+"."))
  return L
 def respond(s,ins,n=300,temperature=.8,seed=None,bias=2.,gamma=0.,rep=1.15,ctx=()):
  ix=s.ix;rng=random.Random(seed);p=ix.bpe.encode(f"{U}{ins.strip()}\n{A}")
  near=s.r.top(list(ctx[-48:])+p if sum(bool(ix.content[t]) for t in p)<3 else p,8);arc=ix.mk.chain(6,12,rng)
  out=s.walk(list(ctx)+p,n,rng,s.r.boost(near),{t for t in p if ix.content[t]},temperature,bias,gamma,rep,[ix.bpe.sid[OPEN[r]] for r in arc])
  return ix.bpe.decode(out,True).split(END)[0].strip(),[e for e,_ in near],out,p
# ---- validity gate: evidence axis x proposition axis, each z-certified over k samples
GT=dict(verifiable=.5,relevant=.5,sufficient=.5,consistent=.15,clear=.5,coverage=.25,follows=.5,coherent=.6)
def cert(m):
 m=np.asarray(m,float);mu=float(m.mean());se=float(m.std(ddof=1)/math.sqrt(len(m)))
 z=(0. if abs(mu)<1e-9 else math.copysign(1e9,mu)) if se<1e-9 else mu/se
 return "valid" if z>1.64 else "invalid" if z<-1.64 else "ambiguous",mu
def judge(g,text,runs):
 r,ct=g.r,g.ix.content;w=lambda t:r.idf(t)**1.2;q={t for t in g.ix.bpe.encode(" "+text) if ct[t]};near=runs[0][1];qw=sum(map(w,q))+1e-9
 covs=[sum(w(t) for t in q&set(r.iv[i]))/qw for i in near];ng=sum(c>=.5 for c in covs)
 src=set().union(*[set(r.rv[i]) for i in near[:5]]) if near else set();sets=[{t for t in x[2] if ct[t]} for x in runs]
 cons=float(np.mean([len(a&b)/(len(a|b)+1e-9) for a,b in combinations(sets,2)]));E,P=[],[]
 for x,gs in zip(runs,sets):
  gv=x[2];n=len(gs) or 1;bg=list(zip(gv,gv[1:]))
  e=dict(verifiable=len(gs&src)/n,relevant=max(covs,default=0.),sufficient=min(1.,ng/(1+len(gv)//60)),consistent=cons)
  p=dict(clear=float(bool(q)),coverage=len(gs&q)/len(q) if q else 0.,follows=1-len(gs-src-q)/n,coherent=len(set(bg))/len(bg) if bg else 0.)
  E.append(min(e[k]-GT[k] for k in e));P.append(min(p[k]-GT[k] for k in p))
 (es,em),(ps,pm)=cert(E),cert(P)
 v="UNCERTIFIED" if "ambiguous" in (es,ps) else {("valid","valid"):"REAL",("valid","invalid"):"NOISE",("invalid","valid"):"HALLUCINATION"}.get((es,ps),"PURE HALLUCINATION")
 return dict(runs=runs,verdict=v,score=min(em,pm),best=int(np.argmax([min(a,b) for a,b in zip(E,P)])))
def gated(g,text,sample,k,rounds,maxg,base):
 over,tries={},[]
 for _ in range(rounds+1 if maxg else 1):  # repair: tighter sampling + stronger retrieval pull each round
  J=judge(g,text,[sample(**over) for _ in range(k)]);tries.append(J)
  if J["verdict"]=="REAL": break
  over=dict(bias=min(20,over.get("bias",base["bias"])+4),temperature=max(.2,over.get("temperature",base["temperature"])*.8),gamma=min(8,over.get("gamma",base["gamma"])+1))
 f=next((t for t in tries if t["verdict"]=="REAL"),None) or max(tries,key=lambda t:t["score"]);return f["runs"][f["best"]],f["verdict"]
def main():
 ap=argparse.ArgumentParser();ap.add_argument("dataset",nargs="*")
 for k,d in [("hf","WizardLM/WizardLM_evol_instruct_V2_196k"),("split","train"),("save",""),("load",""),("ask",""),("template",""),("max-examples",40000),("min-roles",6),
  ("max-roles",12),("markov-order",4),("vocab",8192),("order",12),("ctx",512),("n",1200),("seed",0),("gate-k",5),("gate-rounds",3),("rep",1.15),("temp",.8),("bias",6.),("gamma",1.5)]:
  ap.add_argument("--"+k,default=d,type=type(d))
 ap.add_argument("--all-roles",action="store_true");ap.add_argument("--chat",action="store_true")
 for k in ("gate","max-gate"): ap.add_argument("--"+k,action=argparse.BooleanOptionalAction,default=True)
 a=ap.parse_args()
 if a.load: ix=Index.load(a.load)
 else:
  ps=load_pairs(a);text="".join(f"{U}{i}\n{A}{o}\n{END}\n" for i,o in ps);bpe=BPE.train(text,max(0,a.vocab-256-len(SPECIAL)));ids=bpe.encode(text);ix=Index(bpe,ids,ps,a.markov_order)
  if a.save: ix.save(a.save)
  print(f"{len(text):,} chars -> {len(ids):,} tokens ({len(text)/max(len(ids),1):.2f} chars/token), {len(ps):,} pairs, roundtrip={bpe.decode(ids)==text}")
 g=Gen(ix,a.order);base=dict(n=a.n,temperature=a.temp,bias=a.bias,gamma=a.gamma,rep=a.rep);rc=dict(lo=a.min_roles,hi=a.max_roles,allr=a.all_roles)
 st=dict(base,gate=a.gate,maxg=a.gate and a.max_gate,tm=True);rs=random.Random(a.seed);hist=[]
 def show(t):
  L=g.template(t,rc["lo"],rc["hi"],rs.randrange(10**6),rc["allr"])
  print(f"roles ({len(L)}) > "+" -> ".join(r for r,_ in L)+"\n"+"\n".join(f"[{r}] {c}" for r,c in L)+"\n\nparagraph> "+" ".join(c for _,c in L))
 def answer(q):
  smp=lambda **o:g.respond(q,seed=rs.randrange(10**6),ctx=hist,**{**{k:st[k] for k in base},**o})
  return gated(g,q,smp,max(2,a.gate_k),a.gate_rounds,st["maxg"],{k:st[k] for k in base}) if st["gate"] else (smp(),"gate off")
 if a.template: show(a.template)
 if a.ask: r,v=answer(a.ask);print(r[0]);print(f"[{v}]")
 while a.chat:
  try: q=input("\nyou> ").strip()
  except (EOFError,KeyboardInterrupt): break
  if q[:1]=="/":
   c,_,x=q[1:].partition(" ");k={"temp":"temperature","copy":"gamma","len":"n"}.get(c,c)
   try:
    if c in ("quit","q"): break
    elif c=="mode": st["tm"]=not st["tm"]
    elif c=="roles": rc.update(allr=True) if x=="all" else rc.update(allr=False,lo=int(x.split()[0]),hi=int(x.split()[-1]))
    elif c=="gate": st["gate"]=not st["gate"]
    elif c=="maxgate": st["maxg"]=not st["maxg"];st["gate"]|=st["maxg"]
    elif c=="clear": hist=[]
    elif k in base: st[k]=type(base[k])(float(x))
    else: print("unknown command");continue
   except (ValueError,IndexError): print("bad argument");continue
   print(st,rc)
  elif q and st["tm"]: show(q)
  elif q:
   r,v=answer(q);print(f"bot> {r[0]}\n[{v}]");hist=(hist+r[3]+r[2])[-a.ctx:] if a.ctx>0 else []
if __name__=="__main__": main()
