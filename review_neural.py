#!/usr/bin/env python3
"""Train a real, NumPy neural language model on review.jsonl sentence fields.

Input: an ordered BPE-token trigram and its exact trigram ID.
Target: the next BPE token, including EOS. No review category labels are used.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import numpy as np
from bpe_tokenizer import ByteBPE, SPECIAL
from ranked_display import one_line

BOS, EOS, UNK = "<BOS>", "<EOS>", "<UNK>"
TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)


def tokenize(text):
    return TOKEN.findall(text.casefold())


def read_sentences(path, keep_duplicates=False):
    """Read only sentence values; repeated review rows may share one sentence."""
    rows, seen, duplicates, valid = [], set(), 0, 0
    with Path(path).open(encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record,dict) or not isinstance(record.get("sentence"),str):
                raise ValueError(f"{path}:{line_number}: expected a string 'sentence' field")
            tokens = record["sentence"]
            if not tokens.strip():
                continue
            valid += 1
            if tokens in seen and not keep_duplicates:
                duplicates += 1
                continue
            seen.add(tokens)
            rows.append(tokens)
    if not rows:
        raise ValueError("No nonempty sentence fields found in review JSONL")
    return rows, {"valid_rows":valid,"training_sentences":len(rows),"duplicate_sentences_skipped":duplicates}


def row_text(row):
    return row if isinstance(row,str) else detokenize(row)


class TrigramTokenizer:
    """A byte-level BPE tokenizer plus exact ordered token-trigram IDs."""
    def __init__(self, bpe, trigrams):
        if not isinstance(bpe,ByteBPE):
            raise ValueError("Use a trained ByteBPE tokenizer, not a word vocabulary")
        self.bpe=bpe
        self.vocab=bpe.vocab
        self.ids={w:i for i,w in enumerate(self.vocab)}
        self.trigrams=[tuple(t) for t in trigrams]
        if any(len(t)!=3 or any(x<0 or x>=len(self.vocab) for x in t) for t in self.trigrams):
            raise ValueError("Invalid trigram index")
        self.trigram_ids={t:i+1 for i,t in enumerate(self.trigrams)}
        if len(self.trigram_ids)!=len(self.trigrams):
            raise ValueError("Duplicate trigram indexes")
        self.bos,self.eos,self.unk=0,1,2

    @classmethod
    def fit(cls,sentences,max_vocab=2048,max_trigrams=100000):
        rows=[row_text(row) for row in sentences]
        if max_trigrams<1: raise ValueError("max_trigrams must be positive")
        bpe=ByteBPE.fit(rows,max_vocab)
        return cls.from_bpe(bpe,rows,max_trigrams)

    @classmethod
    def from_bpe(cls,bpe,rows,max_trigrams=100000,existing=()):
        counts=Counter()
        for row in rows:
            seq=[0,0,0]+bpe.encode(row_text(row))+[1]
            counts.update(tuple(seq[i:i+3]) for i in range(len(seq)-3))
        trigrams=list(existing)
        seen=set(trigrams)
        trigrams.extend(t for t,_ in sorted(counts.items(),key=lambda p:(-p[1],p[0]))
                        if t not in seen)
        return cls(bpe,trigrams[:max_trigrams])

    def encode(self,row):
        return self.bpe.encode(row_text(row))

    def decode(self,ids,errors="strict"):
        return self.bpe.decode(ids,errors)

    def feature(self,indexes):
        triple=tuple(([self.bos]*3+list(indexes))[-3:])
        return triple,self.trigram_ids.get(triple,0)

    def examples(self,sentences):
        encoded=[self.encode(row) for row in sentences]
        total=sum(len(row)+1 for row in encoded)
        x=np.empty((total,3),dtype=np.int32)
        t=np.empty(total,dtype=np.int32)
        y=np.empty(total,dtype=np.int32)
        i=0
        for row in encoded:
            seq=[self.bos]*3+row+[self.eos]
            for j in range(len(seq)-3):
                triple=tuple(seq[j:j+3])
                x[i],t[i],y[i]=triple,self.trigram_ids.get(triple,0),seq[j+3]
                i+=1
        return x,t,y


class TrigramNetwork:
    """Ordered BPE token embeddings + exact trigram embedding -> tanh MLP -> vocabulary."""
    def __init__(self,vocab_size,trigram_size,dim=48,hidden=128,seed=42):
        if min(vocab_size,trigram_size,dim,hidden)<1:
            raise ValueError("Network dimensions must be positive")
        self.dim,self.hidden = dim,hidden
        rng=np.random.default_rng(seed)
        def normal(shape, scale):
            return rng.normal(0,scale,shape).astype(np.float32)
        self.params = {
            "word_embedding":normal((vocab_size,dim),0.12),
            "trigram_embedding":normal((trigram_size,dim),0.12),
            "w1":normal((4*dim,hidden),math.sqrt(1/(4*dim))),
            "b1":np.zeros(hidden,np.float32),
            "w2":normal((hidden,vocab_size),math.sqrt(1/hidden)),
            "b2":np.zeros(vocab_size,np.float32),
        }
        self.params["trigram_embedding"][0] = 0 # unseen triple: ordered BPE fallback

    def forward(self,x,t):
        p=self.params
        ordered=p["word_embedding"][x].reshape(len(x),3*self.dim)
        f=np.concatenate([ordered,p["trigram_embedding"][t]],axis=1)
        h=np.tanh(f@p["w1"]+p["b1"])
        return h@p["w2"]+p["b2"],f,h

    def step(self,x,t,y,lr,clip=5.0):
        """Vectorised sparse-embedding SGD and dense MLP backprop."""
        p=self.params
        logits,f,h=self.forward(x,t)
        logits-=logits.max(axis=1,keepdims=True)
        probs=np.exp(logits)
        probs/=probs.sum(axis=1,keepdims=True)
        ridx=np.arange(len(y))
        loss=-np.log(np.maximum(probs[ridx,y],1e-30)).mean()
        dl=probs
        dl[ridx,y]-=1
        dl/=len(y)
        gw2=h.T@dl
        gb2=dl.sum(axis=0)
        dh=(dl@p["w2"].T)*(1-h*h)
        gw1=f.T@dh
        gb1=dh.sum(axis=0)
        df=dh@p["w1"].T
        # Aggregate repeated embedding rows before clipping/updating.
        word_ids,wi=np.unique(x.reshape(-1),return_inverse=True)
        word_grad=np.zeros((len(word_ids),self.dim),np.float32)
        np.add.at(word_grad,wi,df[:,:3*self.dim].reshape(-1,self.dim))
        tri_ids,ti=np.unique(t,return_inverse=True)
        tri_grad=np.zeros((len(tri_ids),self.dim),np.float32)
        np.add.at(tri_grad,ti,df[:,3*self.dim:])
        tri_grad[tri_ids==0]=0
        grads=[gw2,gb2,gw1,gb1,word_grad,tri_grad]
        norm=math.sqrt(sum(float(np.sum(g*g)) for g in grads))
        rate=lr*min(1.0,clip/max(norm,1e-12))
        for key,g in zip(("w2","b2","w1","b1"),grads[:4]):
            p[key]-=rate*g
        p["word_embedding"][word_ids]-=rate*word_grad
        p["trigram_embedding"][tri_ids]-=rate*tri_grad
        return float(loss)


def train_model(sentences,*,epochs=30,batch_size=128,dim=48,hidden=128,
                lr=0.15,max_vocab=2048,max_trigrams=100000,seed=42,
                trigram_dropout=0.15,progress=True):
    if epochs<1 or batch_size<1 or not math.isfinite(lr) or lr<=0:
        raise ValueError("epochs, batch size and finite learning rate must be positive")
    if not 0<=trigram_dropout<1:
        raise ValueError("trigram dropout must be in [0,1)")
    tokenizer=TrigramTokenizer.fit(sentences,max_vocab,max_trigrams)
    model=TrigramNetwork(len(tokenizer.vocab),len(tokenizer.trigrams)+1,dim,hidden,seed)
    x,t,y=tokenizer.examples(sentences)
    rng=np.random.default_rng(seed)
    history=[]
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(x))
        total=0.0
        for start in range(0,len(order),batch_size):
            idx=order[start:start+batch_size]
            tri=t[idx].copy()
            # Force ordered BPE embeddings to learn unseen-trigram generalisation.
            tri[rng.random(len(idx))<trigram_dropout]=0
            total+=model.step(x[idx],tri,y[idx],lr)*len(idx)
        loss=total/len(x)
        if not math.isfinite(loss):
            raise ValueError("Training diverged; try a smaller --lr")
        history.append(loss)
        if progress:
            print(f"Epoch {epoch:03d}/{epochs} | loss {loss:.4f} | train perplexity {math.exp(min(loss,50)):.3f}",file=sys.stderr)
    return model,tokenizer,{"examples":len(x),"vocabulary":len(tokenizer.vocab),
                            "tokenizer":"BPE","bpe_merges":len(tokenizer.bpe.merges),"distinct_trigram_indexes":len(tokenizer.trigrams),"training_loss":history}


def detokenize(words):
    result=" ".join(words)
    result=re.sub(r"\s+([.,!?;:%)\]}])",r"\1",result)
    result=re.sub(r"([(\[{])\s+",r"\1",result)
    return result


def generate(model,tokenizer,prompt="",max_new_tokens=60,temperature=0.8,top_k=20,
             seed=42,min_new_tokens=0,*,single_sentence=False,max_sentences=0):
    """Generate multiple sentences by default, resetting on EOS.

    The token budget counts model-emitted content tokens, not EOS or display
    punctuation inserted at a boundary. A new sentence never inherits an
    out-of-distribution trigram spanning the preceding sentence's EOS.
    """
    if max_new_tokens<0 or min_new_tokens<0 or min_new_tokens>max_new_tokens or top_k<0 or max_sentences<0 or not math.isfinite(temperature) or temperature<0:
        raise ValueError("Invalid generation parameters")
    if single_sentence:
        max_sentences=1
    rng=np.random.default_rng(seed)
    indexes=tokenizer.encode(prompt)[-3:]
    current=tokenizer.encode(prompt)
    sentences=[]
    emitted=completed=0
    while emitted<max_new_tokens:
        triple,tri=tokenizer.feature(indexes)
        logits=model.forward(np.asarray([triple],np.int32),np.asarray([tri],np.int32))[0][0].astype(np.float64)
        logits[tokenizer.bos]=logits[tokenizer.unk]=-np.inf
        if not current or emitted<min_new_tokens:
            logits[tokenizer.eos]=-np.inf
        if temperature==0:
            next_id=int(np.argmax(logits))
        else:
            logits=(logits-np.max(logits))/max(temperature,1e-8)
            if 0<top_k<len(logits):
                keep=np.argpartition(logits,-top_k)[-top_k:]
                mask=np.ones(len(logits),dtype=bool); mask[keep]=False
                logits[mask]=-np.inf
            prob=np.exp(logits); prob/=prob.sum()
            next_id=int(rng.choice(len(prob),p=prob))
        if next_id==tokenizer.eos:
            completed+=1
            sentence=one_line(tokenizer.decode(current,errors="replace"))
            if not single_sentence and sentence and sentence[-1] not in ".!?…":
                sentence+="."
            sentences.append(sentence)
            current=[]; indexes=[]
            if single_sentence or (max_sentences and completed>=max_sentences):
                break
            continue
        current.append(next_id)
        indexes=(indexes+[next_id])[-3:]
        emitted+=1
    if current: sentences.append(one_line(tokenizer.decode(current,errors="replace")))
    # Restore continuous display: completed EOS boundaries become punctuation
    # instead of line breaks. The token budget is unchanged.
    return " ".join(s for s in sentences if s)


def save_model(path,model,tokenizer,stats):
    metadata={"format":2,"bpe":tokenizer.bpe.record(),"trigrams":tokenizer.trigrams,
              "dim":model.dim,"hidden":model.hidden,"training":stats}
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    # File object preserves exact chosen filename; all arrays are plain numeric or Unicode.
    with path.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(metadata)),**model.params)


def load_model(path):
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data["metadata"].item()))
        if meta["format"]!=2:
            raise ValueError("Word-level checkpoint is incompatible: train a new BPE model")
        tok=TrigramTokenizer(ByteBPE.restore(meta["bpe"]),meta["trigrams"])
        model=TrigramNetwork(len(tok.vocab),len(tok.trigrams)+1,int(meta["dim"]),int(meta["hidden"]))
        for key,v in model.params.items():
            arr=data[key]
            if arr.shape!=v.shape or arr.dtype.kind!="f" or not np.isfinite(arr).all():
                raise ValueError(f"Invalid checkpoint parameter {key}")
            model.params[key]=arr.astype(np.float32)
    return model,tok,meta["training"]


def generation_args(parser):
    parser.add_argument("--tokens",type=int,default=60,help="maximum new content tokens across sentences")
    limit=parser.add_mutually_exclusive_group()
    limit.add_argument("--single-sentence",action="store_true",help="stop at the first end-of-sentence token")
    limit.add_argument("--sentences",type=int,default=0,help="maximum completed sentences (0 = token limit only)")
    parser.add_argument("--min-new-tokens",type=int,default=0)
    parser.add_argument("--temperature",type=float,default=0.8,help="0 = greedy decoding")
    parser.add_argument("--top-k",type=int,default=20,help="0 = full vocabulary")
    parser.add_argument("--seed",type=int,default=42)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    tr=sub.add_parser("train",help="train from sentence fields of review.jsonl")
    tr.add_argument("review")
    tr.add_argument("-o","--model",default="review_bpe.npz")
    tr.add_argument("--epochs",type=int,default=30)
    tr.add_argument("--batch-size",type=int,default=128)
    tr.add_argument("--dim",type=int,default=48)
    tr.add_argument("--hidden",type=int,default=128)
    tr.add_argument("--lr",type=float,default=0.15)
    tr.add_argument("--max-vocab",type=int,default=2048)
    tr.add_argument("--max-trigrams",type=int,default=100000)
    tr.add_argument("--trigram-dropout",type=float,default=0.15)
    tr.add_argument("--keep-duplicates",action="store_true")
    tr.add_argument("--prompt",help="generate immediately after training")
    generation_args(tr)
    ge=sub.add_parser("generate",help="generate from saved neural weights")
    ge.add_argument("prompt",nargs="?",default="")
    ge.add_argument("-m","--model",default="review_bpe.npz")
    generation_args(ge)
    args=ap.parse_args(argv)
    try:
        if args.cmd=="train":
            sentences,counts=read_sentences(args.review,args.keep_duplicates)
            model,tok,stats=train_model(sentences,epochs=args.epochs,batch_size=args.batch_size,
                dim=args.dim,hidden=args.hidden,lr=args.lr,max_vocab=args.max_vocab,
                max_trigrams=args.max_trigrams,seed=args.seed,trigram_dropout=args.trigram_dropout)
            stats.update(counts)
            save_model(args.model,model,tok,stats)
            print(json.dumps({k:v for k,v in stats.items() if k!="training_loss"},indent=2),file=sys.stderr)
            print(f"Saved neural model: {args.model}",file=sys.stderr)
            if args.prompt is not None:
                print(generate(model,tok,args.prompt,args.tokens,args.temperature,args.top_k,args.seed,args.min_new_tokens, single_sentence=args.single_sentence, max_sentences=args.sentences))
        else:
            model,tok,_=load_model(args.model)
            print(generate(model,tok,args.prompt,args.tokens,args.temperature,args.top_k,args.seed,args.min_new_tokens, single_sentence=args.single_sentence, max_sentences=args.sentences))
    except (ValueError,OSError,KeyError,TypeError) as exc:
        ap.exit(2,f"Error: {exc}\n")
    return 0

if __name__=="__main__":
    sys.exit(main())
