"""Context-conditioned BPE trigram synthesis with conservative copy rejection.

The old input ranker is used only as conditioning weights; its full-message
classes never become public suggestions. The generator combines transitions
from distinct training responses, then checks candidates against stored text.
This is a heuristic originality filter, not differential privacy/anonymization.
"""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import math
import random
import re
import unicodedata

WORDS=re.compile(r"\w+(?:['’]\w+)*",re.UNICODE)
BOS="<BOS>"
EOS="<EOS>"
MIN_WORDS=4
MAX_WORDS=28
MAX_RESULTS=24
MAX_POOL=256
DEFAULT_ATTEMPTS=64
MAX_ATTEMPTS=4096


def signature(text):
    return tuple(WORDS.findall(unicodedata.normalize("NFKC",text).casefold()))


def grams(words,n):
    return (words[i:i+n] for i in range(len(words)-n+1))


class OriginalityGuard:
    """Index all observed predecessors and targets, not only ranked matches."""
    def __init__(self,texts=()):
        self.documents=[]
        self.exact=set()
        self.spans4=set()
        self.spans5=set()
        self.postings=defaultdict(set)
        self.add(texts)

    def add(self,texts):
        for text in texts:
            sig=signature(text)
            if not sig or sig in self.exact: continue
            doc_id=len(self.documents)
            self.exact.add(sig); self.documents.append(sig)
            self.spans4.update(hash(g) for g in grams(sig,4))
            self.spans5.update(hash(g) for g in grams(sig,5))
            for word in set(sig): self.postings[word].add(doc_id)

    def accepts(self,text):
        sig=signature(text)
        if len(sig)<MIN_WORDS or len(sig)>MAX_WORDS or sig in self.exact:
            return False
        if len(sig)==4 and hash(sig) in self.spans4:
            return False
        if any(hash(g) in self.spans5 for g in grams(sig,5)):
            return False
        # Word order and length-sensitive near-duplicate check, including
        # small edits, case/punctuation changes, and near-identical messages.
        found=Counter(i for w in set(sig) for i in self.postings.get(w,()))
        for i,overlap in found.items():
            old=self.documents[i]
            if 2*min(len(sig),len(old))/(len(sig)+len(old))<.75:
                continue
            if overlap < max(1,math.ceil(.65*min(len(set(sig)),len(set(old))))):
                continue
            if SequenceMatcher(None,sig,old,autojunk=False).ratio()>=.75:
                return False
            left,right=set(sig),set(old)
            if len(left&right)/len(left|right)>=.75:
                return False
        return True


class NovelTrigramGenerator:
    """Choose valid lexical chunks, using weighted BPE trigram likelihood.

    The lexical graph constrains spelling and observed adjacency only. BPE
    IDs, ranked source weights and context-specific trigram counts determine
    the stochastic ordering. No source message is returned directly.
    """
    def __init__(self,tokenizer,ranked,guard):
        self.tokenizer=tokenizer
        self.guard=guard
        self.trigrams=defaultdict(Counter)
        self.bigrams=defaultdict(Counter)
        self.unigrams=Counter()
        self.edges=defaultdict(Counter)
        self.support=defaultdict(set)
        self.lexical_context=defaultdict(set)
        self.doc_count=0
        self.lengths=[]
        seen=set()
        for item in ranked[:MAX_POOL]:
            text=" ".join(item["input"].split())
            sig=signature(text)
            if not sig or sig in seen: continue
            seen.add(sig)
            # Whitespace chunks preserve observed spelling and punctuation.
            # Punctuation-only chunks are rejected at acceptance if empty.
            words=text.split()
            if not 2<=len(words)<=128: continue
            doc=self.doc_count; self.doc_count+=1
            weight=max(float(item["score"]),1e-9)
            self.lengths.append(len(words))
            for a,b,c in zip([BOS,BOS]+words,[BOS]+words,words+[EOS]):
                self.lexical_context[a,b].add(c)
            for a,b in zip([BOS]+words,words+[EOS]):
                self.edges[a][b]+=weight
                self.support[a,b].add(doc)
            ids=[0,0]+tokenizer.encode(text)+[1]
            for i in ids[2:]: self.unigrams[i]+=weight
            for a,b in zip(ids,ids[1:]): self.bigrams[a][b]+=weight
            for a,b,c in zip(ids,ids[1:],ids[2:]): self.trigrams[a,b][c]+=weight
        self.tri_total={k:sum(v.values()) for k,v in self.trigrams.items()}
        self.bi_total={k:sum(v.values()) for k,v in self.bigrams.items()}
        self.uni_total=sum(self.unigrams.values())
        self.valid_cache={}
        self.extra_excluded=""
        self.rejected=set()
        self.rewards={}
        self._score_cache={}

    def _chunk_ids(self,word,first):
        if word==EOS: return (1,)
        return tuple(self.tokenizer.encode(("" if first else " ")+word))

    def _chunk_score(self,prefix,word,first):
        key=(prefix,word,first)
        if key in self._score_cache: return self._score_cache[key]
        ids=self._chunk_ids(word,first)
        hist=list(prefix); logp=0.
        for token in ids:
            p0=(self.unigrams[token]+1e-6)/(self.uni_total+1e-6*self.tokenizer.vocab_size)
            k1=hist[-1]; k2=tuple(hist)
            p1=(self.bigrams.get(k1,{}).get(token,0)+.1*p0)/(self.bi_total.get(k1,0)+.1)
            p2=(self.trigrams.get(k2,{}).get(token,0)+.1*p1)/(self.tri_total.get(k2,0)+.1)
            logp+=math.log(max(p2,1e-30))+1.2*self.rewards.get((hist[-2],hist[-1],token),0.)
            hist=[hist[-1],token]
        result=logp/max(1,len(ids)),tuple(hist)
        if len(self._score_cache)<32768: self._score_cache[key]=result
        return result

    def generate(self,seed,limit=MAX_RESULTS,attempts=DEFAULT_ATTEMPTS):
        if self.doc_count<2: return []
        rng=random.Random(seed)
        accepted={}
        extra_guard=OriginalityGuard([self.extra_excluded]) if self.extra_excluded.strip() else None
        max_words=min(MAX_WORDS,max(MIN_WORDS+2,max(self.lengths)+5))
        for _ in range(attempts):
            path=[]; prev=BOS; prev2=BOS; hist=(0,0); common=None; union=set()
            total=0.; ended=False
            for step in range(max_words+1):
                choices=self.edges.get(prev,{})
                if not choices: break
                candidates=[]
                lexically_supported=self.lexical_context.get((prev2,prev),set())
                mass=sum(choices.values())
                for word,weight in choices.items():
                    if word==EOS:
                        if len(path)<MIN_WORDS: continue
                    elif len(path)>=max_words or path.count(word)>=2:
                        continue
                    score,new_hist=self._chunk_score(hist,word,not path)
                    # Main score is the BPE trigram likelihood. The original
                    # context rank weights are already in the trigram counts.
                    score=.85*score+.15*math.log(weight/mass)
                    # Soft observed lexical triples discourage agreement errors
                    # without replacing the BPE-trigram ranker.
                    if word not in lexically_supported: score-=.95
                    candidates.append((word,score,new_hist))
                if not candidates: break
                peak=max(c[1] for c in candidates)
                w,score,new_hist=rng.choices(candidates,weights=[math.exp((c[1]-peak)/.95) for c in candidates])[0]
                sources=self.support[prev,w]
                union.update(sources)
                common=set(sources) if common is None else common & sources
                total+=score; hist=new_hist
                if w==EOS:
                    ended=True; break
                path.append(w); prev2,prev=prev,w
            if not ended or len(union)<2 or common or not path: continue
            text=" ".join(path)
            if text[0].islower(): text=text[0].upper()+text[1:]
            sig=signature(text)
            if sig in self.rejected: continue
            if extra_guard is not None and not extra_guard.accepts(text): continue
            if sig not in self.valid_cache:
                self.valid_cache[sig]=self.guard.accepts(text)
            if not self.valid_cache[sig]: continue
            score=total/(len(path)+1)
            if sig not in accepted or accepted[sig][1]<score:
                accepted[sig]=(text,score)
        ranked=sorted(accepted.values(),key=lambda row:(-row[1],row[0]))[:min(max(1,limit),MAX_RESULTS)]
        if not ranked: return []
        peak=max(s for _,s in ranked)
        weights=[math.exp(s-peak) for _,s in ranked]; norm=sum(weights)
        return [{"input":text,"score":round(w/norm,6)} for (text,_),w in zip(ranked,weights)]
