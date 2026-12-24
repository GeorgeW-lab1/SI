"""Copper oxide pretraining and offline trigram generation.
George Wagenknecht
"""
import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

MODEL = Path('copper.npz')
ROUTES = [(a,b) for a in range(5) for b in range(5) if a != b]
SHAPE = (20,48)
OPPOSITES = dict(zip('love hate trust distrust hope despair joy sadness alive dead start stop accept reject remember forget'.split(), 'hate love distrust trust despair hope sadness joy dead alive stop start reject accept forget remember'.split()))

def words(s):
    return re.findall(r'[a-z]+', str(s).lower())

class Copper:
    def __init__(self, port):
        import serial
        self.ser = serial.Serial(port,115200,timeout=.25,write_timeout=2)
        time.sleep(2)
        self.ser.reset_input_buffer()

    def route(self,a,b):
        self.ser.reset_input_buffer()
        self.ser.write(f'ROUTE,{a},{b}\n'.encode())
        self.ser.flush()
        samples = np.full((8,6),np.nan,np.float32)
        sid = None

        p = self.ser.readline().decode(errors='ignore').strip().split(',')
        if p[0]=='ROUTE' and len(p)==12:
            s,x,y,t = map(int,p[1:5])
            if sid is None: sid=s
            if sid==s: samples[t]=list(map(float,p[6:12]))
        elif p==['DONE',str(sid)] and np.isfinite(samples).all():
            return samples.ravel()

    def scan(self,w):
        seed=int.from_bytes(hashlib.sha256(w.encode()).digest()[:8],'little')
        result=np.zeros(SHAPE,np.float32)
        for i in np.random.default_rng(seed).permutation(20):
            result[i]=self.route(*ROUTES[i])
        return result

    def off(self):
        self.ser.write(b'OFF\n'); self.ser.flush()

    def calibrate(self):
        x=np.stack([self.scan('calibration') for _ in range(4)])
        self.baseline=x.mean(0); self.noise=np.maximum(x.std(0),2)
        self.off()

    def measure(self,w):
        z=(self.scan(w)-self.baseline)/self.noise
        return np.tanh(np.sign(z)*np.maximum(abs(z)-1,0)/4)

    def close(self):
        try: self.off()
        finally: self.ser.close()

def records(path):
    with open(path,encoding='utf-8-sig') as f:
        if str(path).lower().endswith('.json'):
            yield from flatten(json.load(f))
        elif str(path).lower().endswith('.jsonl'):
            for line in f:
                if line.strip(): yield from flatten(json.loads(line))
        else:
            for line in f:
                if line.strip(): yield '',line

def flatten(x):
    if isinstance(x,str): yield '',x
    elif isinstance(x,list):
        for item in x: yield from flatten(item)
    elif isinstance(x,dict):
        p=next((x[k] for k in ('instruction','prompt','question') if isinstance(x.get(k),str)), '')
        a=next((x[k] for k in ('output','response','answer','completion') if isinstance(x.get(k),str)), '')
        if a:
            yield p+' '+str(x.get('input') or ''),a
        elif isinstance(x.get('text'),str): yield '',x['text']
        else:
            for k in ('data','records','sentences','messages','conversations','content','value','conversation'):
                if k in x: yield from flatten(x[k])

def pretrain(args):
    from tqdm import tqdm
    vocab=['<s>','</s>']; ids={w:i for i,w in enumerate(vocab)}
    def encode(s):
        out=[]
        for w in words(s):
            if w not in ids: ids[w]=len(vocab); vocab.append(w)
            out.append(ids[w])
        return out
    counts=defaultdict(Counter); freq=Counter()
    for prompt,answer in tqdm(records(args.pretrain),desc='Corpus',unit='record'):
        p=encode(prompt); a=encode(answer)
        if not a: continue
        freq.update(p+a)
        seq=([0,0]+p)[-2:]+a+[1]
        for x,y,z in zip(seq,seq[1:],seq[2:]):
            counts[x,y][z]+=1; counts[-1,y][z]+=1; counts[-1,-1][z]+=1
    if not counts: raise ValueError('No usable training records')
    memory={}
    if not args.text_only:
        device=Copper(args.port)
        try:
            device.calibrate()
            selected=freq.most_common(args.physical_words or None)
            for i,_ in tqdm(selected,desc='Copper signatures',unit='word'):
                for _ in range(args.scans):
                    m=device.measure(vocab[i])
                    memory[i]=.75*memory[i]+.25*m if i in memory else m
        finally: device.close()
    zero=np.zeros(SHAPE,np.float32)
    def context_field(key):
        f=zero.copy()
        for i in key:
            if i<0: continue
            f*=.98
            opposite=ids.get(OPPOSITES.get(vocab[i]),-1)
            if opposite in memory:
                o=memory[opposite]; f-=max(0,float(np.sum(f*o))/max(float(np.sum(o*o)),1e-9))*o
            else: f+=memory.get(i,zero)
            np.clip(f,-1,1,out=f)
            if np.sqrt(np.mean(f*f))<=.025: f.fill(0)
        return f.ravel()
    keys=[]; offsets=[0]; tokens=[]; cdf=[]
    for key,row in tqdm(sorted(counts.items()),desc='Compile probabilities',unit='context'):
        candidates=np.array(list(row),dtype=np.int32)
        logits=np.log(np.array(list(row.values()),dtype=np.float64))
        f=context_field(key); norm=np.linalg.norm(f)
        if norm>1e-9:
            for j,i in enumerate(candidates):
                if i in memory:
                    m=memory[i].ravel(); logits[j]+=.35*float(f@m)/max(float(norm*np.linalg.norm(m)),1e-9)
        logits/=args.temperature
        probs=np.exp(logits-logits.max()); probs/=probs.sum()
        cumulative=np.cumsum(probs); cumulative[-1]=1
        keys.append(key); tokens.extend(candidates); cdf.extend(cumulative); offsets.append(len(tokens))
    # One self-contained model; no pickle or sidecar files.
    tmp=MODEL.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,vocab=np.array(vocab),keys=np.array(keys,np.int32),offsets=np.array(offsets,np.int64),tokens=np.array(tokens,np.int32),cdf=np.array(cdf,np.float64),physical_ids=np.array(list(memory),np.int32),signatures=np.stack(list(memory.values())) if memory else np.empty((0,*SHAPE),np.float32))
    tmp.replace(MODEL)
    print(f'Saved {MODEL}: {len(vocab):,} words, {len(keys):,} contexts, {len(memory):,} measured signatures')

class Generator:
    def __init__(self):
        with np.load(MODEL,allow_pickle=False) as m:
            self.vocab=m['vocab']; self.offsets=m['offsets']; self.tokens=m['tokens']; self.cdf=m['cdf']
            self.rows={tuple(k):i for i,k in enumerate(m['keys'])}
        self.ids={w:i for i,w in enumerate(self.vocab)}
        self.rng=np.random.default_rng()

    def generate(self,prompt,length=256):
        a,b=([0,0]+[self.ids.get(w,-2) for w in words(prompt)])[-2:]
        out=[]
        for _ in range(length):
            row=self.rows.get((a,b),self.rows.get((-1,b),self.rows[-1,-1]))
            lo,hi=self.offsets[row:row+2]
            i=lo+np.searchsorted(self.cdf[lo:hi],self.rng.random(),side='right')
            c=int(self.tokens[i])
            if c==1: break
            out.append(str(self.vocab[c])); a,b=b,c
        return ' '.join(out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pretrain'); p.add_argument('--prompt'); p.add_argument('--port',default='COM6')
    p.add_argument('--physical-words',type=int,default=512); p.add_argument('--scans',type=int,default=1)
    p.add_argument('--temperature',type=float,default=.8); p.add_argument('--length',type=int,default=256)
    p.add_argument('--text-only',action='store_true'); args=p.parse_args()
    if args.temperature<=0 or args.scans<1 or args.physical_words<0 or args.length<1: p.error('Invalid training or generation settings')
    if args.pretrain: pretrain(args); return
    g=Generator()
    if args.prompt is not None: print('Assistant:',g.generate(args.prompt,args.length)); return
    while True:
        try: prompt=input('You: ')
        except (EOFError,KeyboardInterrupt): break
        if prompt.strip().lower()=='/quit': break
        if prompt.strip(): print('Assistant:',g.generate(prompt,args.length))

if __name__=='__main__': main()
