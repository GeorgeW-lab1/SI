#!/usr/bin/env python3
"""vocabpack_struct_bpe.py - compact structure-aware BPE + symmetric BPE-pair DB tokenizer + generator.
 pip install datasets numpy
 python vocabpack_struct_bpe.py --max-examples 20000 --vocab 4096 --save w.pack    (or local .jsonl/.json files as arguments)
 python vocabpack_struct_bpe.py --load w.pack --ask "how does tidal energy work?"
 python vocabpack_struct_bpe.py --load w.pack --template "tidal energy" [--all-roles | --min-roles 8 --max-roles 16]
 python vocabpack_struct_bpe.py --load w.pack --meta "@DEFINE -> @CAUSE{arises from} -> @EFFECT -> @CONCLUDE" --ask "tidal energy"
 python vocabpack_struct_bpe.py --load w.pack --chat [--no-gate] [--no-max-gate]   (chat: /roles 8 16|all /mode /raw /meta ... /quit)
 python vocabpack_struct_bpe.py --load w.pack --raw-chat
"""
import os,re,math,json,random,argparse
from itertools import combinations
from collections import Counter as C,defaultdict as DD
import numpy as np
os.environ.setdefault("MULTIPROCESSING_START_METHOD","spawn")
U,A,END,CL="<|user|>\n","<|assistant|>\n","<|end|>","<|/p|>"
M_END="<|/m|>"
MIN_CANDS=3
MIN_ENTROPY=1.15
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
M_OPEN={r:f"<|m:{r}|>" for r in RO}
CANON="LEAD DEFINE CONTEXT HISTORY CAUSE PROCESS ELAB ANALOGY COMPARE ASSUMPTION PREREQ QUANTIFY EVIDENCE EXAMPLE EFFECT BENEFIT CONTRAST CAVEAT RISK REBUT RECOMMEND IMPLICATION QUESTION TRANSITION CONCLUDE".split()
assert len(RO)==25 and set(CANON)==set(RO)
SPECIAL=[U.strip(),A.strip(),END,*OPEN.values(),CL,*M_OPEN.values(),M_END]
SRE=re.compile("("+"|".join(map(re.escape,sorted(SPECIAL,key=len,reverse=True)))+")")
PRE=re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")
VERB_RE=re.compile(r"^(?:is|are|was|were|be|been|being|have|has|had|do|does|did|will|would|shall|should|can|could|may|might|must|make|makes|made|take|takes|took|give|gives|gave|use|uses|used|work|works|worked|show|shows|showed|lead|leads|led|cause|causes|caused|allow|allows|allowed|create|creates|created|build|builds|built|run|runs|ran|move|moves|moved|change|changes|changed|form|forms|formed|grow|grows|grew|set|sets|put|puts|get|gets|got|go|goes|went|come|comes|came|see|sees|saw|know|knows|knew|find|finds|found|think|thinks|thought|say|says|said|[a-z]{3,}(?:ing|ed|ize|ise|ate|ify|en))$",re.I)
ROLE_TAG_RE=re.compile(r"<\|/?(?:p|m)(?::[A-Z]+)?\|>")
ROLE_PREFIX_RE=re.compile(r"^(?:Specifically,|In particular,|Because .*? shows that|However, .*? faces|For example,|In summary,|By definition,|In context,|Step by step,|Unlike alternatives,|Put simply,|Contrary to belief,|Historically,|The advantage is that|In practice,|More broadly,|An open question is how|Building on .*?, next)\s*",re.I|re.M)
Q_LEVELS=16
Q_TAU_BINS=16
def shannon_entropy(counts):
 total=sum(counts.values())
 if total<=0 or len(counts)<MIN_CANDS: return 0.0
 h=0.0
 for v in counts.values():
  if v>0:
   p=v/total
   h-=p*math.log2(p)
 return h
def quantise_asym(val,lo=0.0,hi=2.0,levels=Q_LEVELS):
 clamped=max(lo,min(hi,float(val)))
 q_idx=int(round(((clamped-lo)/max(hi-lo,1e-9))*(levels-1)))
 return q_idx,lo+(q_idx/max(levels-1,1))*(hi-lo)
def strip_role_tokens(text):
 t=ROLE_TAG_RE.sub("",text)
 t=ROLE_PREFIX_RE.sub("",t)
 return re.sub(r"[ \t]{2,}"," ",t).strip()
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
CUE_MAP=dict((r,p.split("|")[0].replace(r"\b","").replace("(?:","").replace(")","").replace("?","").replace("\\","")) for r,p in (l.split("=",1) for l in r"""EXAMPLE=for (?:example|instance)|such as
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
EVIDENCE=because|since|therefore|thus|data""".splitlines()))
META_STEP_RE=re.compile(r"@([A-Z]+)(?:\{([^}]*)\})?(?:\[(.*?)\])?")
def parse_meta(spec):
 """Parse a cue metalanguage program like '@DEFINE -> @CAUSE{arises from}[heat] -> @EFFECT' into [(role, cue_phrase, target)]."""
 steps=[]
 for m in META_STEP_RE.finditer(spec or ""):
  role=m.group(1).upper()
  if role not in ROLE: continue
  cue_txt=(m.group(2) if m.group(2) is not None else CUE_MAP.get(role,"")).strip()
  subj=(m.group(3) or "").strip()
  steps.append((role,cue_txt,subj))
 return steps
def render_meta_program(steps,topic):
 """Compile parsed cue metalanguage steps into explicit <|m:ROLE|>...<|/m|> metalanguage blocks."""
 out=[]
 for role,cue_txt,subj in steps:
  focus=subj or topic.strip() or "subject"
  body=f"{focus} {cue_txt}".strip() if cue_txt else focus
  out.append(f"{M_OPEN[role]}{body}{M_END}")
 return " ".join(out)
def auto_construct_meta(prompt,rng=None):
 """Automatically construct a cue metalanguage program from the prompt's cues and salient segments."""
 rng=rng or random.Random(0)
 segs=segments(prompt)
 clean_words=[w for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}",prompt) if w.lower() not in {"what","how","why","when","where","which","does","do","is","are","the","and","for","with","from","that","this","explain","tell","about"}]
 primary_anchor=segs[0] if segs else (" ".join(clean_words[:3]) if clean_words else (prompt.strip() or "topic"))
 secondary_anchor=segs[1] if len(segs)>1 else primary_anchor
 matched=[r for r,pat in CUE if pat.search(prompt)]
 if re.search(r"\b(?:how|process|steps?|work|build|create|run)\b",prompt,re.I):
  chain=["DEFINE","PROCESS","CAUSE","EFFECT","BENEFIT","CONCLUDE"]
 elif re.search(r"\b(?:why|cause|reason|lead|effect|impact)\b",prompt,re.I):
  chain=["CONTEXT","CAUSE","EVIDENCE","EFFECT","IMPLICATION","CONCLUDE"]
 elif re.search(r"\b(?:vs|versus|compare|difference|better|pros|cons)\b",prompt,re.I):
  chain=["DEFINE","COMPARE","BENEFIT","RISK","CAVEAT","CONCLUDE"]
 elif matched:
  chain=["CONTEXT"]+[r for r in matched if r in ROLE][:4]+["CONCLUDE"]
 else:
  pool=["ELAB","CAUSE","EFFECT","EXAMPLE","BENEFIT","CONTRAST"]
  rng.shuffle(pool)
  chain=["LEAD"]+pool[:3]+["CONCLUDE"]
 dedup=[]
 for r in chain:
  if not dedup or dedup[-1]!=r:
   dedup.append(r)
 steps=[]
 for idx,r in enumerate(dedup):
  anc=secondary_anchor if (idx%2==1 and secondary_anchor) else primary_anchor
  cue_txt=CUE_MAP.get(r,"").strip()
  steps.append((r,cue_txt,anc))
 spec=" -> ".join(f"@{r}"+(f"{{{c}}}" if c else "")+(f"[{a}]" if a else "") for r,c,a in steps)
 return spec,steps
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
# ---- Symmetric BPE pair database + BPE-connected database-generate tokenizer
class PairDB:
 """Bidirectional database connecting BPE token pairs (a, b) <-> merged token id tid."""
 def __init__(s,merges,base=256+len(SPECIAL)):
  s.base=base
  s.pair_to_id={}
  s.id_to_pair={}
  s.left_next=DD(C)
  s.right_prev=DD(C)
  for idx,m in enumerate(merges):
   a,b=int(m[0]),int(m[1])
   tid=base+idx
   s.pair_to_id[(a,b)]=tid
   s.id_to_pair[tid]=(a,b)
   s.left_next[a][b]+=1
   s.right_prev[b][a]+=1
 def record_stream(s,ids):
  for x,y in zip(ids,ids[1:]):
   s.left_next[int(x)][int(y)]+=1
   s.right_prev[int(y)][int(x)]+=1
 def expand_id(s,tid):
  """Symmetric expand: tid -> (a, b) recursively until leaf tokens."""
  p=s.id_to_pair.get(int(tid))
  if p is None: return [int(tid)]
  return s.expand_id(p[0])+s.expand_id(p[1])
 def gen_from_token(s,tid,steps=8,rng=None):
  """Symmetric generate from a BPE token using pair_to_id / id_to_pair / left_next & right_prev."""
  rng=rng or random.Random(0)
  seq=s.expand_id(int(tid))
  for _ in range(steps):
   cur=seq[-1]
   nxt_cands=s.left_next.get(cur)
   if not nxt_cands:
    p=s.id_to_pair.get(cur)
    if p: seq.append(p[1]);continue
    break
   keys=list(nxt_cands)
   wts=[float(nxt_cands[k]) for k in keys]
   nxt_t=rng.choices(keys,wts)[0]
   merged=s.pair_to_id.get((cur,nxt_t))
   seq.append(merged if merged is not None else nxt_t)
  return seq
class SymDBTokenizer:
 """Tokenizer symmetrically coupled to BPE merges and PairDB."""
 def __init__(s,bpe,pair_db):
  s.bpe=bpe
  s.db=pair_db
 def encode(s,text,update_freq=True):
  ids=s.bpe.encode(text,update_freq=update_freq)
  s.db.record_stream(ids)
  return ids
 def decode(s,ids,strip=False):
  expanded=[]
  for tid in ids:
   expanded.extend(s.db.expand_id(tid))
  return s.bpe.decode(expanded,strip=strip)
 def generate_tokens(s,seed_text,n_steps=16,rng=None):
  rng=rng or random.Random(0)
  seed_ids=s.encode(seed_text,update_freq=False)
  anchor=seed_ids[-1] if seed_ids else 256
  gen_ids=s.db.gen_from_token(anchor,steps=n_steps,rng=rng)
  return seed_ids+gen_ids
# ---- UTF-8-safe byte BPE with inverse positional encoding (end->beginning) and per-token frequency vars
def mw(w,a,b,n):
 o,i=[],0
 while i<len(w):
  if i<len(w)-1 and w[i]==a and w[i+1]==b: o.append(n);i+=2
  else: o.append(w[i]);i+=1
 return o
class BPE:
 def __init__(s,merges,token_freq=None):
  s.merges=[tuple(m) for m in merges];s.rank={m:i for i,m in enumerate(s.merges)};s.cache={}
  s.sid={t:256+i for i,t in enumerate(SPECIAL)};s.isp={v:k for k,v in s.sid.items()};s.base=256+len(SPECIAL)
  s.tb=[bytes([i]) for i in range(256)]+[t.encode() for t in SPECIAL]
  for a,b in s.merges: s.tb.append(s.tb[a]+s.tb[b])
  s.vocab_size=len(s.tb)
  s.freq_var=np.zeros(s.vocab_size,np.int64)
  if token_freq is not None:
   for k,v in (token_freq.items() if isinstance(token_freq,dict) else enumerate(token_freq)):
    if 0<=int(k)<s.vocab_size: s.freq_var[int(k)]=int(v)
  s.pair_db=PairDB(s.merges,base=s.base)
  s.tok=SymDBTokenizer(s,s.pair_db)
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
   except UnicodeDecodeError: del pc[p];continue
   new=256+len(SPECIAL)+len(ms);ms.append(p);tb.append(tb[p[0]]+tb[p[1]]);tc=set()
   for i in loc.pop(p,()):
    for q in zip(W[i],W[i][1:]): pc[q]-=F[i];tc.add(q)
    W[i]=mw(W[i],*p,new)
    for q in zip(W[i],W[i][1:]): pc[q]+=F[i];loc[q].add(i);tc.add(q)
   for q in tc:
    if pc[q]<=0: del pc[q]
  bpe=BPE(ms)
  for i,w in enumerate(W):
   for tid in w:
    if tid<bpe.vocab_size: bpe.freq_var[tid]+=F[i]
  for seg in SRE.findall(text):
   tid=bpe.sid.get(seg)
   if tid is not None: bpe.freq_var[tid]+=1
  return bpe
 def chunk(s,c):
  if c not in s.cache:
   t=list(c.encode())
   while len(t)>1:
    p=min(zip(t,t[1:]),key=lambda q:s.rank.get(q,1<<30))
    if p not in s.rank: break
    t=mw(t,*p,s.base+s.rank[p])
   s.cache[c]=t
  return s.cache[c]
 def inverse_positional_encode(s,ids,update_freq=True):
  L=len(ids)
  inv_encoded=[]
  for idx in range(L-1,-1,-1):
   tid=int(ids[idx])
   inv_pos=(L-1)-idx
   if update_freq and 0<=tid<s.vocab_size:
    s.freq_var[tid]+=1
   f_val=int(s.freq_var[tid]) if 0<=tid<s.vocab_size else 0
   inv_encoded.append((tid,inv_pos,f_val))
  inv_encoded.reverse()
  return inv_encoded
 def encode(s,text,update_freq=True):
  o=[]
  for i,seg in enumerate(SRE.split(text)):
   if i%2: o.append(s.sid[seg])
   else:
    for c in PRE.findall(seg): o+=s.chunk(c)
  s.last_inv_pos=s.inverse_positional_encode(o,update_freq=update_freq)
  return o
 def decode(s,ids,strip=False):
  t=b"".join(s.tb[i] for i in ids).decode("utf-8","ignore");return untag(t) if strip else t
# ---- Markov chain over discourse roles (every history length 1..order, so sampling can back off)
def segments(t):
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
    if d and shannon_entropy(d)>=MIN_ENTROPY: break
    d=None
   d=d or C(RO);c=[r for r in d if r!="<EOS>" or len(ch)>=lo] or list(RO)
   n=rng.choices(c,[d.get(r,1)*(.35 if r in ch else 1) for r in c])[0]
   if n=="<EOS>": break
   ch.append(n)
   if n=="CONCLUDE" and len(ch)>=lo: break
  if ch[-1]!="CONCLUDE" and len(ch)<hi: ch.append("CONCLUDE")
  return ch
# ---- token stream + position index (the n-gram "model"), saved as one compressed .npz
class Index:
 def __init__(s,bpe,ids,pairs,order,q_asym_table=None):
  s.bpe,s.ids,s.pairs,s.order=bpe,np.asarray(ids,np.uint32),pairs,order;s.n=len(s.ids);s.mk=Markov(pairs,order)
  s.bpe.pair_db.record_stream(s.ids.tolist())
  o=np.argsort(s.ids,kind="stable");u,st=np.unique(s.ids[o],return_index=True);s.pos={int(t):o[a:b] for t,a,b in zip(u,st,np.append(st[1:],len(o)))}
  top=set(np.argsort(-np.bincount(s.ids,minlength=len(bpe.tb)))[:40].tolist());dt=[b.decode("utf-8","ignore").strip() for b in bpe.tb]
  s.content=np.array([i not in top and len(x)>=3 and x.isalpha() for i,x in enumerate(dt)])
  s.verb=np.array([i>=256+len(SPECIAL) and bool(VERB_RE.match(x)) for i,x in enumerate(dt)])
  s.role_tok={
   tid for tid,tok_str in bpe.isp.items()
   if tok_str.startswith("<|p:") or tok_str==CL or tok_str.startswith("<|m:") or tok_str==M_END
  }
  byte_cnt=np.zeros(256,np.float64)
  for tid,cnt_t in zip(u,np.diff(np.append(st,len(o)))):
   for b_val in bpe.tb[int(tid)]:
    byte_cnt[b_val]+=float(cnt_t)
  if q_asym_table is not None:
   s.byte_q_asym=np.asarray(q_asym_table,np.uint8)[:256]
  else:
   max_b=max(float(byte_cnt.max()),1.0)
   norm_b=byte_cnt/max_b
   s.byte_q_asym=np.clip(np.round(norm_b*(Q_LEVELS-1)),0,Q_LEVELS-1).astype(np.uint8)
  s.tok_q_asym=np.array([
   int(np.clip(round(float(np.mean([s.byte_q_asym[bv] for bv in raw]))),0,Q_LEVELS-1)) if raw else 0
   for raw in bpe.tb
  ],np.uint8)
 def nxt(s,ctx,order):
  fallback=C()
  for k in range(min(order,len(ctx)),0,-1):
   t=ctx[-k:];a=min(range(k),key=lambda i:len(s.pos.get(t[i],())));c=C()
   for p in s.pos.get(t[a],())[:20000]:
    st=int(p)-a
    if st>=0 and st+k<s.n and s.ids[st:st+k].tolist()==t: c[int(s.ids[st+k])]+=1
   if c and not fallback: fallback=c
   if len(c)>=MIN_CANDS and shannon_entropy(c)>=MIN_ENTROPY:
    return c
  if ctx:
   db_c=s.bpe.pair_db.left_next.get(int(ctx[-1]))
   if db_c: return db_c
  return fallback
 def save(s,path):
  m=json.dumps(dict(pairs=s.pairs,order=s.order),ensure_ascii=False).encode()
  with open(path,"wb") as f: np.savez_compressed(f,ids=s.ids,merges=np.array(s.bpe.merges,np.uint32).reshape(-1,2),meta=np.frombuffer(m,np.uint8),byte_q_asym=s.byte_q_asym,freq_var=s.bpe.freq_var)
 @staticmethod
 def load(path):
  z=np.load(path);m=json.loads(bytes(z["meta"]).decode())
  raw_ids=np.frombuffer(np.asarray(z["ids"],np.uint32).tobytes(),dtype=np.uint32)
  q_tbl=z["byte_q_asym"] if "byte_q_asym" in z else None
  f_arr=z["freq_var"] if "freq_var" in z else None
  return Index(BPE(z["merges"].tolist(),token_freq=f_arr),raw_ids,m["pairs"],m["order"],q_asym_table=q_tbl)
class Retr:
 def __init__(s,ix):
  s.ix=ix;s.N=len(ix.pairs);s.iv,s.rv,s.inv=[],[],DD(list)
  for k,(i,r) in enumerate(ix.pairs):
   a=ix.bpe.tok.encode(" "+i,update_freq=False);s.iv.append(a);s.rv.append(ix.bpe.tok.encode(" "+r,update_freq=False))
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
 def walk(s,ctx,n,rng,boost,copy,temp=.8,bias=2.,gamma=0.,rep=1.15,arc=(),slot=False,t_asym=.85,raw=False):
  ix=s.ix;ctx=list(ctx);out=list(arc[:1]);ctx+=out;ai=1;seen=set();cnt=C()
  _,q_asym=quantise_asym(t_asym)
  denom=max(n-1,1)
  min_toks=16 if raw else 12
  for step in range(n):
   c=ix.nxt(ctx,s.o)
   if not c:
    if len(out)>=min_toks: break
    seed_t=ctx[-1] if ctx else int(ix.ids[rng.randrange(ix.n)])
    db_gen=ix.bpe.tok.generate_tokens(ix.bpe.decode([seed_t]),n_steps=4,rng=rng)
    rtok=int(db_gen[-1]) if db_gen else int(ix.ids[rng.randrange(ix.n)])
    if raw and rtok in ix.role_tok: continue
    out.append(rtok);ctx.append(rtok);continue
    if len(c)<MIN_CANDS or shannon_entropy(c)<MIN_ENTROPY:
     hi_c=C({k:v for k,v in c.items() if int(ix.tok_q_asym[k])>=Q_LEVELS//2})
     if len(hi_c)>=MIN_CANDS and shannon_entropy(hi_c)>=MIN_ENTROPY:
       c=hi_c
   raw_tau=min(1.,0.7*(step/denom)+0.3*(ai/max(len(arc),1)))
   q_bin=min(Q_TAU_BINS-1,int(raw_tau*Q_TAU_BINS))
   q_tau=(q_bin+0.5)/Q_TAU_BINS
   prev_v=bool(out and ix.verb[out[-1]])
   cs=list(c);ws=[];want=arc[ai] if ai<len(arc) else None;rec=out[-40:]
   for t in cs:
    if raw and t in ix.role_tok:
     ws.append(0.0);continue
    w=float(c[t])**(1/max(temp,1e-3))
    tok_q_scale=0.5+(int(ix.tok_q_asym[t])/max(Q_LEVELS-1,1))
    eff_asym=q_asym*tok_q_scale
    if t in ix.bpe.isp:
     if slot: w=.05 if len(out)>=8 else 0.
     elif raw and ix.bpe.isp[t]==END: w=0.01 if len(out)>=min_toks else 0.
     elif t==want: w*=3.5*(1.+0.25*eff_asym*q_tau)
    else:
     w*=1+bias*boost.get(t,0)
     if t in copy: w*=1+gamma/(1+cnt[t])
     is_v=bool(ix.verb[t])
     if is_v:
      w*=max(0.15,1.+eff_asym*(0.65-1.3*q_tau)*(1.35 if prev_v else 1.0))
     elif prev_v:
      w*=max(0.15,1.+eff_asym*(0.8*q_tau-0.25))
     if out and (t,out[-1]) in seen: w/=rep**(2.0+eff_asym)
     if ix.content[t] and t in rec: w/=rep**rec.count(t)
     if out and (out[-1],t) in seen: w/=rep**1.5
    ws.append(w)
   if sum(ws)<=0:
    if len(out)>=min_toks: break
    rtok=int(ix.ids[rng.randrange(ix.n)])
    if raw and rtok in ix.role_tok: continue
    out.append(rtok);ctx.append(rtok);continue
   t=rng.choices(cs,ws)[0]
   if t in ix.bpe.isp and (slot or (ix.bpe.isp[t]==END and len(out)>=min_toks)): break
   if out: seen.add((out[-1],t))
   cnt[t]+=1;out.append(t);ctx.append(t)
   if t==want: ai+=1
   if slot and len(out)>=7 and ix.bpe.tb[t].rstrip()[-1:] in (b".",b"!",b"?"): break
  return out
 def fill(s,topic,role,anchor,seed):
  ix=s.ix;rng=random.Random(seed);q=ix.bpe.tok.encode(f" {topic} {anchor} {role.lower()}",update_freq=False)
  out=s.walk(ix.bpe.tok.encode(OPEN[role]+ROLE[role].format(a=anchor),update_freq=False),36,rng,s.r.boost(s.r.top(q,6)),{t for t in q if ix.content[t]},.65,5.,1.5,slot=True)
  t=re.sub(r"\s+(?:and|or|but|with|to|of|for|in|on|at|by|from|that|which|the|a|an)\s*$","",ix.bpe.tok.decode(out,True).strip(),flags=re.I)
  if len(t.split())<3: ex=ix.mk.ex.get(role);t=rng.choice(ex) if ex else f"how {anchor} shapes {topic}"
  return t.strip().rstrip(".!?")
 def template(s,topic,lo,hi,seed,allr):
  rng=random.Random(seed);ch=s.ix.mk.chain(lo,hi,rng,allr);sg=segments(topic) or [topic.strip() or "the topic"];L=[]
  for i,r in enumerate(ch): a=sg[i%len(sg)];L.append((r,ROLE[r].format(a="{"+a+"}")+" "+s.fill(topic,r,a,rng.randrange(10**6))+"."))
  return L
 def generate_meta(s,meta_spec,topic,seed=0,temp=.8,bias=3.0,gamma=1.5,rep=1.15,t_asym=.85,natural=False):
  ix=s.ix;rng=random.Random(seed)
  steps=parse_meta(meta_spec) or [(r,CUE_MAP.get(r,""),"") for r in ("LEAD","ELAB","CAUSE","EFFECT","CONCLUDE")]
  compiled=render_meta_program(steps,topic)
  blocks=[]
  seen_sents=set()
  for role,cue_txt,subj in steps:
   anchor=subj or (segments(topic)[0] if segments(topic) else (topic.strip() or "topic"))
   cue_seed=f" {anchor} {cue_txt} {ROLE[role].format(a=anchor)}".strip()
   q=ix.bpe.tok.encode(f" {topic} {anchor} {cue_txt} {role.lower()}",update_freq=False)
   ctx=ix.bpe.tok.encode(f"{M_OPEN[role]}{cue_seed}{M_END}{OPEN[role]}{ROLE[role].format(a=anchor)}",update_freq=False)
   out=s.walk(ctx,40,rng,s.r.boost(s.r.top(q,6)),{t for t in q if ix.content[t]},temp,bias,gamma,rep,slot=True,t_asym=t_asym)
   cont=re.sub(r"\s+(?:and|or|but|with|to|of|for|in|on|at|by|from|that|which|the|a|an)\s*$","",ix.bpe.tok.decode(out,True).strip(),flags=re.I)
   if len(cont.split())<3:
    ex=ix.mk.ex.get(role)
    cont=rng.choice(ex) if ex else f"{cue_txt or role.lower()} {anchor}"
   cont=cont.strip().rstrip(".!?")
   if natural:
    prefix=ROLE[role].format(a=anchor)
    sent=f"{prefix} {cont}.".strip()
    sent=re.sub(r"\s+([.,!?;:])",r"\1",sent)
    norm_key=re.sub(r"\W+"," ",sent.lower()).strip()
    if norm_key and norm_key not in seen_sents:
     seen_sents.add(norm_key)
     blocks.append((role,cue_txt,sent))
   else:
    line=f"{ROLE[role].format(a=anchor)} {cont}."
    blocks.append((role,cue_txt,line))
  prose=" ".join(line for _,_,line in blocks).strip()
  return compiled,blocks,prose
 def respond(s,ins,n=300,temperature=.8,seed=None,bias=2.,gamma=0.,rep=1.15,t_asym=.85,ctx=(),raw=False,meta_spec=""):
  ix=s.ix;rng=random.Random(seed)
  if raw:
   p=ix.bpe.tok.encode(f"{U}{ins.strip()}\n{A}",update_freq=False)
   near=s.r.top(list(ctx[-48:])+p if sum(bool(ix.content[t]) for t in p)<3 else p,8)
   out=s.walk(list(ctx)+p,n,rng,s.r.boost(near),{t for t in p if ix.content[t]},temperature,bias,gamma,rep,(),t_asym=t_asym,raw=True)
   txt=strip_role_tokens(ix.bpe.tok.decode(out,strip=False).split(END)[0])
   return txt,[e for e,_ in near],out,p
  spec,_=parse_meta(meta_spec) and (meta_spec,parse_meta(meta_spec)) or auto_construct_meta(ins,rng)
  _,_,prose=s.generate_meta(spec,ins,seed=rng.randrange(10**6),temp=temperature,bias=max(bias,3.0),gamma=max(gamma,1.5),rep=rep,t_asym=t_asym,natural=True)
  p=ix.bpe.tok.encode(f"{U}{ins.strip()}\n{A}",update_freq=False)
  near=s.r.top(list(ctx[-48:])+p if sum(bool(ix.content[t]) for t in p)<3 else p,8)
  out_ids=ix.bpe.tok.encode(prose,update_freq=False)
  return prose,[e for e,_ in near],out_ids,p
# ---- validity gate: evidence axis x proposition axis, each z-certified over k samples
GT=dict(verifiable=.5,relevant=.5,sufficient=.5,consistent=.15,clear=.5,coverage=.25,follows=.5,coherent=.6)
def cert(m):
 m=np.asarray(m,float);mu=float(m.mean());se=float(m.std(ddof=1)/math.sqrt(len(m)))
 z=(0. if abs(mu)<1e-9 else math.copysign(1e9,mu)) if se<1e-9 else mu/se
 return "valid" if z>1.64 else "invalid" if z<-1.64 else "ambiguous",mu
def judge(g,text,runs):
 r,ct=g.r,g.ix.content;w=lambda t:r.idf(t)**1.2;q={t for t in g.ix.bpe.tok.encode(" "+text,update_freq=False) if ct[t]};near=runs[0][1];qw=sum(map(w,q))+1e-9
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
 for _ in range(rounds+1 if maxg else 1):
  J=judge(g,text,[sample(**over) for _ in range(k)]);tries.append(J)
  if J["verdict"]=="REAL": break
  over=dict(bias=min(20,over.get("bias",base["bias"])+4),temperature=max(.2,over.get("temperature",base["temperature"])*.8),gamma=min(8,over.get("gamma",base["gamma"])+1))
 f=next((t for t in tries if t["verdict"]=="REAL"),None) or max(tries,key=lambda t:t["score"]);return f["runs"][f["best"]],f["verdict"]
def main():
 ap=argparse.ArgumentParser();ap.add_argument("dataset",nargs="*")
 for k,d in [("hf","WizardLM/WizardLM_evol_instruct_V2_196k"),("split","train"),("save",""),("load",""),("ask",""),("template",""),("meta",""),("max-examples",40000),("min-roles",6),
  ("max-roles",12),("markov-order",4),("vocab",8192),("order",12),("ctx",512),("n",1200),("seed",0),("gate-k",5),("gate-rounds",3),("rep",1.15),("temp",.8),("bias",6.),("gamma",1.5),("t-asym",.85)]:
  ap.add_argument("--"+k,default=d,type=type(d))
 ap.add_argument("--all-roles",action="store_true");ap.add_argument("--chat",action="store_true");ap.add_argument("--raw-chat",action="store_true")
 for k in ("gate","max-gate"): ap.add_argument("--"+k,action=argparse.BooleanOptionalAction,default=True)
 a=ap.parse_args()
 if a.load: ix=Index.load(a.load)
 else:
  ps=load_pairs(a);text="".join(f"{U}{i}\n{A}{o}\n{END}\n" for i,o in ps);bpe=BPE.train(text,max(0,a.vocab-256-len(SPECIAL)));ids=bpe.tok.encode(text);ix=Index(bpe,ids,ps,a.markov_order)
  if a.save: ix.save(a.save)
  print(f"{len(text):,} chars -> {len(ids):,} tokens ({len(text)/max(len(ids),1):.2f} chars/token), {len(ps):,} pairs, roundtrip={bpe.tok.decode(ids)==text}")
 g=Gen(ix,a.order);base=dict(n=a.n,temperature=a.temp,bias=a.bias,gamma=a.gamma,rep=a.rep,t_asym=a.t_asym);rc=dict(lo=a.min_roles,hi=a.max_roles,allr=a.all_roles)
 st=dict(base,gate=a.gate,maxg=a.gate and a.max_gate,tm=False,raw=a.raw_chat,meta=a.meta);rs=random.Random(a.seed);hist=[]
 def show(t):
  L=g.template(t,rc["lo"],rc["hi"],rs.randrange(10**6),rc["allr"])
  print(f"roles ({len(L)}) > "+" -> ".join(r for r,_ in L)+"\n"+"\n".join(f"[{r}] {c}" for r,c in L)+"\n\nparagraph> "+" ".join(c for _,c in L))
 def show_meta(spec,t):
  compiled,blocks,prose=g.generate_meta(spec,t,seed=rs.randrange(10**6),temp=st["temperature"],bias=st["bias"],gamma=st["gamma"],rep=st["rep"],t_asym=st["t_asym"],natural=True)
  print(f"meta-ir> {compiled}\n"+"\n".join(f"[{r} | cue={c or 'default'}] {line}" for r,c,line in blocks)+"\n\nparagraph> "+prose)
 def answer(q):
  if st["raw"]:
   r=g.respond(q,seed=rs.randrange(10**6),ctx=hist,raw=True,**{k:st[k] for k in base})
   return r,"raw"
  smp=lambda **o:g.respond(q,seed=rs.randrange(10**6),ctx=hist,meta_spec=st["meta"],**{**{k:st[k] for k in base},**o})
  return gated(g,q,smp,max(2,a.gate_k),a.gate_rounds,st["maxg"],{k:st[k] for k in base}) if st["gate"] else (smp(),"gate off")
 if a.meta: show_meta(a.meta,a.ask or a.template or "system")
 elif a.template: show(a.template)
 elif a.ask: r,v=answer(a.ask);print(r[0]);print(f"[{v}]")
 chat_active=a.chat or a.raw_chat
 while chat_active:
  try: q=input("\nraw> " if st["raw"] else "\nyou> ").strip()
  except (EOFError,KeyboardInterrupt): break
  if q[:1]=="/":
   c,_,x=q[1:].partition(" ");k={"temp":"temperature","copy":"gamma","len":"n","tasym":"t_asym"}.get(c,c)
   try:
    if c in ("quit","q"): break
    elif c=="mode": st["tm"]=not st["tm"]
    elif c=="raw": st["raw"]=not st["raw"]
    elif c=="meta": st["meta"]=x.strip()
    elif c=="roles": rc.update(allr=True) if x=="all" else rc.update(allr=False,lo=int(x.split()[0]),hi=int(x.split()[-1]))
    elif c=="gate": st["gate"]=not st["gate"]
    elif c=="maxgate": st["maxg"]=not st["maxg"];st["gate"]|=st["maxg"]
    elif c=="clear": hist=[]
    elif k in base: st[k]=type(base[k])(float(x))
    else: print("unknown command");continue
   except (ValueError,IndexError): print("bad argument");continue
   print(st,rc)
  elif q and not st["raw"] and st["tm"]: show(q)
  elif q:
   r,v=answer(q)
   if st["raw"]: print(r[0])
   else: print(f"bot> {r[0]}\n[{v}]")
   hist=(hist+r[3]+r[2])[-a.ctx:] if a.ctx>0 else []
   
if __name__=="__main__":
 main()
 import sys; sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
