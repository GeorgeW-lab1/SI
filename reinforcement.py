"""Explicit human-reward contextual BPE-trigram bandit.

Reward is approval (+1) or rejection (-1), never an automatically inferred
user preference. Smoothed average rewards bias the stochastic generation
policy, rather than converting accepted synthetic text into training sources.
"""
from collections import defaultdict, Counter
from novel_input import signature, DEFAULT_ATTEMPTS, MAX_ATTEMPTS

def curve(stage):
    # Slowly increase initial search cost; capped by the per-search ceiling.
    return min(MAX_ATTEMPTS,DEFAULT_ATTEMPTS+16*max(0,int(stage))**2)


class FeedbackMemory:
    def __init__(self,events=(),stages=None):
        self.events=[(str(c),str(t),int(r)) for c,t,r in events if int(r) in (-1,1)]
        self.stages={str(c):max(0,min(16,int(s))) for c,s in (stages or {}).items()}

    def update(self,context,text,reward):
        if reward not in (-1,1): raise ValueError("Reward must be +1 (approve) or -1 (reject)")
        if not context.strip() or not text.strip(): raise ValueError("Context and prediction are required for feedback")
        self.events.append((context,text,reward))
        self.stages[context]=0 if reward>0 else min(16,self.stages.get(context,0)+1)

    def reward_map(self,context,tokenizer):
        total=Counter(); counts=Counter()
        local_total=Counter(); local_counts=Counter()
        for c,text,reward in self.events:
            # Re-encode feedback under the active BPE merge table, including
            # when the first dataset changes the initial byte-only tokenizer.
            seq=[0,0]+tokenizer.encode(text)+[1]
            triples=set(zip(seq,seq[1:],seq[2:]))
            for t in triples:
                total[t]+=reward; counts[t]+=1
                if c==context:
                    local_total[t]+=reward; local_counts[t]+=1
        return {t:.35*total[t]/(counts[t]+2)+.65*local_total[t]/(local_counts[t]+2)
                for t in counts}

    def rejected(self,context):
        last={}
        for c,text,reward in self.events:
            if c==context: last[signature(text)]=reward
        return {sig for sig,reward in last.items() if reward<0}

    def record(self):
        return {"events":self.events,"stages":self.stages}

    @classmethod
    def restore(cls,data):
        return cls(data.get("events",()),data.get("stages",{}))
