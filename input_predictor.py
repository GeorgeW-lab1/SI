#!/usr/bin/env python3
"""Predict the next complete user input from a previously submitted input.

Internal full-message ranker conditions novel BPE-trigram synthesis.
Observed training messages are not public output classes.
"""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading

import numpy as np
from bpe_tokenizer import ByteBPE
from input_insights import InsightIndex
from ranked_display import ranked_label, ranked_line
from gui_widgets import vertical_text
from novel_input import NovelTrigramGenerator, OriginalityGuard, MAX_RESULTS, MAX_ATTEMPTS, MAX_POOL
from reinforcement import FeedbackMemory, curve

BUCKETS=8192
HIDDEN=48
BASE_BPE=ByteBPE()


def normalise(text):
    return " ".join(text.casefold().split())


def trigram_features(text,tokenizer=None):
    # Preexisting trigram and relative-position indexing, now over BPE IDs.
    tok=tokenizer or BASE_BPE
    tokens=[-1,-1]+tok.encode(normalise(text))+[-2,-2]
    triples=[tuple(tokens[i:i+3]) for i in range(len(tokens)-2)]
    features=[]
    for i,t in enumerate(triples):
        features.append(("tri",*t))
        features.append(("pos",str(min(3,4*i//len(triples))),*t))
    return features


def feature_ids(text,buckets=BUCKETS,insight_features=(),tokenizer=None):
    ids=[]
    tok=tokenizer or BASE_BPE
    encoded_insights=[]
    for family,kind,value in insight_features:
        if kind in ("core","expanded","analogs"):
            pieces=tok.encode(value)
            encoded_insights.extend((family,kind,"piece",i) for i in pieces)
            encoded_insights.append((family,kind,"sequence",*pieces))
        else:
            # Spatial offsets and accepted category roles are symbolic.
            encoded_insights.append((family,kind,value))
    for feature in [*trigram_features(text,tok),*encoded_insights]:
        raw=json.dumps(feature,ensure_ascii=False,separators=(",",":")).encode("utf-8")
        ids.append(int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),"little")%buckets)
    return np.asarray(ids,np.int32)


def exact_trigrams(text,tokenizer=None):
    return frozenset(f[1:] for f in trigram_features(text,tokenizer) if f[0]=="tri")


def read_pairs(path):
    """Explicit pairs or consecutive observed full inputs, never token windows."""
    path=Path(path)
    pairs=[]
    explicit=adjacent=gaps=duplicates=0
    if path.suffix.lower()==".txt":
        rows=[line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        pairs=list(zip(rows,rows[1:]))
        adjacent=len(pairs)
    else:
        last=None
        with path.open(encoding="utf-8-sig") as f:
            for lineno,line in enumerate(f,1):
                if not line.strip(): continue
                try:
                    item=json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{lineno}: invalid JSON") from exc
                if not isinstance(item,dict):
                    raise ValueError(f"{path}:{lineno}: expected object")
                if "previous_input" in item or "next_input" in item:
                    a,b=item.get("previous_input"),item.get("next_input")
                    if not isinstance(a,str) or not isinstance(b,str) or not a.strip() or not b.strip():
                        raise ValueError(f"{path}:{lineno}: expected nonempty previous_input and next_input")
                    pairs.append((a.strip(),b.strip())); explicit+=1; last=None
                    continue
                text=item.get("input",item.get("sentence"))
                if not isinstance(text,str):
                    raise ValueError(f"{path}:{lineno}: expected input or sentence field")
                if not text.strip(): continue
                text=text.strip()
                group=(str(item.get("source","")),str(item.get("session_id","")))
                index=item.get("sentence_index")
                if last and group==last[0]:
                    # Review rows often repeat a sentence once per unresolved word.
                    if "input" not in item and (index is not None and index==last[1] or index is None and text==last[2]):
                        duplicates+=1; continue
                    if isinstance(index,int) and isinstance(last[1],int) and index<last[1]:
                        last=(group,index,text); continue
                    if isinstance(index,int) and isinstance(last[1],int) and index>last[1]+1:
                        gaps+=1
                    pairs.append((last[2],text)); adjacent+=1
                last=(group,index,text)
    if not pairs:
        raise ValueError("Dataset needs at least two ordered inputs in one source/session, or explicit previous_input/next_input pairs")
    return pairs,{"pairs":len(pairs),"explicit_pairs":explicit,"observed_adjacencies":adjacent,
                  "index_gaps":gaps,"duplicate_review_rows_skipped":duplicates}


class InputNetwork:
    """Mean pooled whole-input BPE n-gram embeddings -> tanh -> full-input class."""
    def __init__(self,seed=42,buckets=BUCKETS,hidden=HIDDEN):
        self.buckets,self.hidden=buckets,hidden
        self.rng=np.random.default_rng(seed)
        self.embedding=self.rng.normal(0,.12,(buckets,hidden)).astype(np.float32)
        self.w=np.empty((hidden,0),np.float32)
        self.b=np.empty(0,np.float32)

    def expand(self,n):
        if n>len(self.b):
            self.w=np.concatenate((self.w,self.rng.normal(0,math.sqrt(1/self.hidden),(self.hidden,n-len(self.b))).astype(np.float32)),axis=1)
            self.b=np.concatenate((self.b,np.zeros(n-len(self.b),np.float32)))

    def forward(self,x):
        # Input features are the entire previous message, never partial
        # tokens of the target message.
        h=np.tanh(np.stack([self.embedding[i].mean(axis=0) for i in x]))
        return h@self.w+self.b,h

    def step(self,x,y,lr):
        logits,h=self.forward(x)
        logits-=logits.max(axis=1,keepdims=True)
        probs=np.exp(logits); probs/=probs.sum(axis=1,keepdims=True)
        r=np.arange(len(y))
        loss=-np.log(np.maximum(probs[r,y],1e-30)).mean()
        probs[r,y]-=1; probs/=len(y)
        dw=h.T@probs
        db=probs.sum(axis=0)
        dh=(probs@self.w.T)*(1-h*h)
        ids=np.concatenate(x)
        grad=np.concatenate([np.repeat((v/len(i))[None,:],len(i),axis=0) for i,v in zip(x,dh)])
        unique,inverse=np.unique(ids,return_inverse=True)
        de=np.zeros((len(unique),self.hidden),np.float32)
        np.add.at(de,inverse,grad)
        norm=math.sqrt(float(np.sum(dw*dw)+np.sum(db*db)+np.sum(de*de)))
        rate=lr*min(1,5/max(norm,1e-12))
        self.w-=rate*dw; self.b-=rate*db; self.embedding[unique]-=rate*de
        return float(loss)


class InputPredictor:
    def __init__(self,max_outputs=10000,seed=42,bpe_vocab=2048):
        self.network=InputNetwork(seed)
        if bpe_vocab<259: raise ValueError("BPE vocabulary must be at least 259")
        self.bpe_vocab=bpe_vocab
        self.tokenizer=ByteBPE()
        self.bpe_trained=False
        self.labels=[]
        self.label_ids={}
        self.dataset=defaultdict(Counter)
        self.personal=defaultdict(Counter)
        self.trigram_index=defaultdict(set)
        self.history_features={}
        self.insights=InsightIndex()
        self.last_input=""
        self.submitted=0
        self.dataset_pairs=0
        self.personal_pairs=0
        self.max_outputs=max_outputs
        self.rng=np.random.default_rng(seed)
        self._originality_guard=None
        self.feedback_memory=FeedbackMemory()

    def _index(self,context):
        if context not in self.history_features:
            features=exact_trigrams(context,self.tokenizer)
            self.history_features[context]=features
            for feature in features: self.trigram_index[feature].add(context)

    def fit(self,pairs,source,epochs=8,lr=.15,progress=None,cancel=None):
        if epochs<1 or not math.isfinite(lr) or lr<=0: raise ValueError("Invalid training settings")
        if source not in ("dataset","personal"): raise ValueError("Unknown source")
        pairs=[(normalise(a),b.strip()) for a,b in pairs if a.strip() and b.strip()]
        if not pairs: return {"pairs":0,"loss":None}
        new=list(dict.fromkeys(b for _,b in pairs if b not in self.label_ids))
        if len(self.labels)+len(new)>self.max_outputs:
            raise ValueError(f"Dataset exceeds {self.max_outputs:,} distinct full-input output classes; use a smaller dataset or increase --max-outputs")
        # Learn a vocabulary on the first explicit dataset. If personal
        # transitions already exist, re-encode and replay those transitions,
        # rather than using weights tied to a different token segmentation.
        if source=="dataset" and not self.bpe_trained:
            self.tokenizer=ByteBPE.fit((a for a,_ in pairs),self.bpe_vocab,cancel=cancel)
            self.bpe_trained=True
            self.network=InputNetwork(buckets=self.network.buckets,hidden=self.network.hidden)
            self.network.expand(len(self.labels))
            self.trigram_index.clear(); self.history_features.clear()
            old=[(a,i,n) for table in (self.dataset,self.personal) for a,c in table.items() for i,n in c.items()]
            for a,i,n in old:
                self._index(a)
                features=feature_ids(a,self.network.buckets,self.insights.features(a),self.tokenizer)
                for _ in range(min(n,32)):
                    self.network.step([features],np.asarray([i],np.int32),lr)
        table=self.dataset if source=="dataset" else self.personal
        for label in new:
            self.label_ids[label]=len(self.labels); self.labels.append(label)
        self.network.expand(len(self.labels))
        self.insights.register((a for a,_ in pairs),corpus=source=="dataset")
        x=[feature_ids(a,self.network.buckets,self.insights.features(a),self.tokenizer) for a,_ in pairs]
        y=np.asarray([self.label_ids[b] for _,b in pairs],dtype=np.int32)
        loss=0.
        for epoch in range(epochs):
            order=self.rng.permutation(len(x)); loss=0.
            for start in range(0,len(x),64):
                if cancel and cancel(): raise InterruptedError("Training cancelled")
                batch=order[start:start+64]
                loss+=self.network.step([x[i] for i in batch],y[batch],lr)*len(batch)
                done=start+len(batch)
                if progress and (start==0 or done==len(x) or start%1280==0): progress(epoch+1,epochs,done,len(x),loss/done)
            if not math.isfinite(loss): raise ValueError("Training diverged")
        for (a,_),label in zip(pairs,y):
            table[a][int(label)]+=1
            self._index(a)
        if self._originality_guard is not None:
            self._originality_guard.add(text for pair in pairs for text in pair)
        if source=="dataset": self.dataset_pairs+=len(pairs)
        else: self.personal_pairs+=len(pairs)
        return {"pairs":len(pairs),"loss":loss/len(pairs)}

    def learn_dataset(self,path,epochs=8,lr=.15,progress=None,cancel=None):
        pairs,stats=read_pairs(path)
        annotated=self.insights.read_annotations(path,[a for a,_ in pairs])
        result=self.fit(pairs,"dataset",epochs,lr,progress,cancel)
        return {**result,**stats,"insight_rows":annotated,"insight_contexts":len(self.insights.corpus),
                "association_terms":sum(bool(v) for v in self.insights.neighbours.values()),"bpe_vocab_size":self.tokenizer.vocab_size,"bpe_merges":len(self.tokenizer.merges)}

    def submit(self,text,epochs=8,lr=.15):
        """Only an explicitly submitted whole input creates a personal transition."""
        text=text.strip()
        if not text: return {"pairs":0,"loss":None}
        result=self.fit([(self.last_input,text)],"personal",epochs,lr) if self.last_input else {"pairs":0,"loss":None}
        self.last_input=text
        self.submitted+=1
        return result

    def _rank_observed(self,previous_input=None,top=0,include_related=False):
        if top<0: raise ValueError("top must be nonnegative (0 = all eligible predictions)")
        previous=self.last_input if previous_input is None else previous_input
        ctx=normalise(previous)
        answer={"previous_input":previous,"suggestions":[],"mode":"whole_input","tokenizer":"BPE","ranking":"original_trigram","bpe_vocab_size":self.tokenizer.vocab_size}
        if not ctx or not self.labels: return answer
        personal=self.personal.get(ctx,{})
        dataset=self.dataset.get(ctx,{})
        # Exact transitions retain priority. Otherwise compare the entire
        # previous input using lexical trigrams AND corpus-grounded insights.
        explanations={}
        if (personal or dataset) and not include_related:
            related=[(ctx,1.)]
            explanations[ctx]=self.insights.compare(ctx,ctx)
        else:
            fs=exact_trigrams(ctx,self.tokenizer)
            found=set(self.insights.candidates(ctx))
            if personal or dataset: found.add(ctx)
            for t in sorted(fs,key=lambda t:(len(self.trigram_index.get(t,())),t)):
                found.update(sorted(self.trigram_index.get(t,()))[:500])
                if len(found)>4000: break
            related=[]
            for a in found:
                if a not in self.history_features: continue
                af=self.history_features[a]
                j=len(fs&af)/len(fs|af) if fs|af else 0
                insight=self.insights.compare(ctx,a)
                if a==ctx or j>=.15 or insight["eligible"]:
                    combined=1. if a==ctx else max(j,insight["score"])*.85+min(j,insight["score"])*.15
                    related.append((a,combined))
                    explanations[a]={**insight,"trigram_similarity":round(j,4),"bpe_trigram_similarity":round(j,4)}
            related=sorted(related,key=lambda v:(-v[1],v[0]))[:24]
        if not related: return answer
        p,d=Counter(),Counter()
        for a,similarity in related:
            for i,n in self.personal.get(a,{}).items(): p[i]+=n*similarity
            for i,n in self.dataset.get(a,{}).items(): d[i]+=n*similarity
        candidates=sorted(p.keys()|d.keys())
        if not candidates: return answer
        neural=self.network.forward([feature_ids(ctx,self.network.buckets,self.insights.features(ctx),self.tokenizer)])[0][0][candidates].astype(np.float64)
        neural=np.exp(neural-neural.max()); neural/=neural.sum()
        pp=np.asarray([p[i] for i in candidates],np.float64); dd=np.asarray([d[i] for i in candidates],np.float64)
        if pp.sum() and dd.sum():
            combined=.70*pp/pp.sum()+.20*dd/dd.sum()+.10*neural
        elif pp.sum():
            combined=.85*pp/pp.sum()+.15*neural
        else:
            combined=.85*dd/dd.sum()+.15*neural
        order=np.argsort(-combined,kind="stable")
        if top: order=order[:top]
        answer["matched_contexts"]=[{"input":a,"similarity":round(s,4),"insights":explanations[a]} for a,s in related[:5]]
        for a,s in related[:5]:
            explanations[a]["matched_context"] = a
        answer["suggestions"]=[{"input":self.labels[candidates[i]],"score":round(float(combined[i]),6),
                                "personal_support":round(float(pp[i]),4),"dataset_support":round(float(dd[i]),4),
                                "insight_evidence":[{"previous_input":a,"similarity":round(s,4),
                                  "shared_concepts":explanations[a]["shared_concepts"],
                                  "association_bridges":explanations[a]["association_bridges"],
                                  "structural_analog_matches":explanations[a]["structural_analog_matches"],
                                  "supported_deduced_properties":explanations[a]["supported_deduced_properties"]}
                                  for a,s in related if candidates[i] in self.personal.get(a,{}) or candidates[i] in self.dataset.get(a,{})][:3]}
                               for i in order]
        return answer

    def predict(self,previous_input=None,top=0,max_attempts=MAX_ATTEMPTS,progress=None):
        """Public output: newly synthesized complete texts only.
        
        Never expose matched training inputs, target labels or per-source
        evidence in the result. The internal ranking stays unchanged and
        exact contexts keep priority; related contexts provide diversity.
        """
        if top<0: raise ValueError("top must be nonnegative")
        if not 1<=max_attempts<=MAX_ATTEMPTS: raise ValueError(f"max_attempts must be between 1 and {MAX_ATTEMPTS}")
        previous=self.last_input if previous_input is None else previous_input
        answer={"suggestions":[],"mode":"whole_input","tokenizer":"BPE",
                "ranking":"original_trigram","generation":"novel_bpe_trigrams",
                "bpe_vocab_size":self.tokenizer.vocab_size}
        ctx=normalise(previous)
        stage=self.feedback_memory.stages.get(ctx,0)
        answer["attempts"]=0
        answer["reinforcement_stage"]=stage
        ranked=self._rank_observed(previous,top=MAX_POOL,include_related=True)["suggestions"]
        if len(ranked)<2:
            answer["status"]="insufficient_distinct_evidence"
            return answer
        if self._originality_guard is None:
            self._originality_guard=OriginalityGuard([*self.history_features,*self.labels])
        # Do not output the live input itself either, even before submission.
        seed=int.from_bytes(hashlib.blake2b(ctx.encode("utf-8"),digest_size=8).digest(),"little")
        generator=NovelTrigramGenerator(self.tokenizer,ranked,self._originality_guard)
        generator.extra_excluded=previous
        generator.rewards=self.feedback_memory.reward_map(ctx,self.tokenizer)
        generator.rejected=self.feedback_memory.rejected(ctx)
        # Grow the search budget in curved stages until the originality
        # filter accepts a candidate or the configured ceiling is reached.
        total=0; current_stage=stage
        while total<max_attempts and generator.doc_count>=2:
            budget=min(curve(current_stage),max_attempts-total)
            if progress: progress(current_stage,total,budget,max_attempts)
            results=generator.generate(seed+current_stage*104729+len(self.feedback_memory.events)*997,
                                       top or MAX_RESULTS,budget)
            total+=budget
            if results:
                answer["suggestions"]=results
                break
            current_stage+=1
        answer["attempts"]=total
        answer["search_stage"]=current_stage
        answer["status"]="ok" if answer["suggestions"] else "no_novel_prediction"
        return answer

    def feedback(self,text,reward,previous_input=None,search_stage=None):
        context=normalise(self.last_input if previous_input is None else previous_input)
        if search_stage is not None and reward<0:
            self.feedback_memory.stages[context]=max(self.feedback_memory.stages.get(context,0),
                                                     min(16,int(search_stage)))
        self.feedback_memory.update(context,text,reward)

    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        meta={"format":"whole_input_bpe_trigram_v3","bpe":self.tokenizer.record(),"bpe_vocab":self.bpe_vocab,"bpe_trained":self.bpe_trained,"labels":self.labels,"buckets":self.network.buckets,"hidden":self.network.hidden,
              "dataset":[[a,i,n] for a,c in self.dataset.items() for i,n in c.items()],
              "personal":[[a,i,n] for a,c in self.personal.items() for i,n in c.items()],
              "last_input":self.last_input,"submitted":self.submitted,"dataset_pairs":self.dataset_pairs,
              "personal_pairs":self.personal_pairs,"max_outputs":self.max_outputs,"insights":self.insights.record(),"reinforcement":self.feedback_memory.record()}
        fd,temp=tempfile.mkstemp(dir=path.parent,suffix=".npz"); os.close(fd)
        try:
            with open(temp,"wb") as f:
                np.savez_compressed(f,metadata=np.asarray(json.dumps(meta,ensure_ascii=False)),
                    embedding=self.network.embedding,w=self.network.w,b=self.network.b)
            os.replace(temp,path)
        finally:
            if os.path.exists(temp): os.unlink(temp)

    @classmethod
    def open(cls,path,max_outputs=10000,bpe_vocab=2048):
        path=Path(path)
        obj=cls(max_outputs,bpe_vocab=bpe_vocab)
        if not path.exists(): return obj
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"].item()))
            if meta.get("format") not in ("whole_input_bpe_v2","whole_input_bpe_trigram_v3"):
                raise ValueError("Old word-level checkpoint is incompatible. Choose a new model file and learn the dataset again.")
            obj.tokenizer=ByteBPE.restore(meta["bpe"])
            obj.bpe_trained=bool(meta["bpe_trained"]); obj.bpe_vocab=int(meta["bpe_vocab"])
            obj.labels=list(meta["labels"])
            obj.label_ids={label:i for i,label in enumerate(obj.labels)}
            obj.max_outputs=max(max_outputs,meta["max_outputs"],len(obj.labels))
            obj.network=InputNetwork(buckets=meta["buckets"],hidden=meta["hidden"])
            obj.network.expand(len(obj.labels))
            migrating=meta["format"]=="whole_input_bpe_v2"
            if not migrating:
                for k in ("embedding","w","b"):
                    value=z[k]
                    if value.shape!=getattr(obj.network,k).shape or not np.isfinite(value).all():
                        raise ValueError("Invalid checkpoint dimensions or values")
                    setattr(obj.network,k,value.astype(np.float32))
            for name in ("dataset","personal"):
                table=getattr(obj,name)
                for a,i,n in meta[name]:
                    if not 0<=i<len(obj.labels) or n<1: raise ValueError("Invalid transition")
                    table[a][i]=n; obj._index(a)
            obj.insights.restore(meta.get("insights",{"corpus":list(obj.dataset)}),obj.history_features.keys())
            obj.feedback_memory=FeedbackMemory.restore(meta.get("reinforcement",{}))
            for k in ("last_input","submitted","dataset_pairs","personal_pairs"):
                setattr(obj,k,meta[k])
        if migrating:
            # V2 also used uni/bigram features with different hash keys. Its
            # saved observed transitions are sufficient to rebuild the neural
            # ranker with original trigram inputs without duplicating evidence.
            print("Upgrading old mixed-n-gram BPE ranker from saved transitions...",file=sys.stderr)
            obj._replay_trigram_model()
        return obj

    def _replay_trigram_model(self,epochs=4):
        rows=[(a,i,n) for table in (self.dataset,self.personal)
              for a,c in table.items() for i,n in c.items()]
        if not rows: return
        features={a:feature_ids(a,self.network.buckets,self.insights.features(a),self.tokenizer)
                  for a in self.history_features}
        # Replay no more than 32 examples per distinct observed transition.
        # Exact counts remain unchanged for evidence-based ranking.
        indexes=np.repeat(np.arange(len(rows)),[min(n,32) for _,_,n in rows])
        for _ in range(epochs):
            order=self.rng.permutation(indexes)
            for start in range(0,len(order),64):
                batch=[rows[i] for i in order[start:start+64]]
                x=[features[a] for a,_,_ in batch]
                y=np.asarray([i for _,i,_ in batch],np.int32)
                self.network.step(x,y,.15)


def run_editor(predictor,path,top=0,epochs=8,lr=.15,dataset_epochs=8,dataset_path=None,max_attempts=MAX_ATTEMPTS):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    try: root=tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("Desktop display required; use neural-predict in a terminal.") from exc
    root.title("SynthReason · BPE trigram input prediction")
    root.geometry("850x750"); root.minsize(650,630)
    frame=ttk.Frame(root,padding=16); frame.pack(fill="both",expand=True)
    ttk.Label(frame,text="Previous submitted input").pack(anchor="w")
    previous_frame,previous=vertical_text(frame,height=3,font=("Segoe UI",11),
                                         state="disabled",padx=5,pady=5)
    previous_frame.pack(fill="x",pady=(2,8))
    ttk.Label(frame,text="Synthesized next inputs — select a prediction").pack(anchor="w")
    ranking,options=vertical_text(frame,height=6,font=("Segoe UI",11),
                                  state="disabled",cursor="hand2",padx=5,pady=5)
    ranking.pack(fill="x",pady=(3,6))
    ttk.Label(frame,text="Your actual next input").pack(anchor="w",pady=(12,3))
    draft_frame,draft=vertical_text(frame,wrap="word",font=("Segoe UI",12),undo=True,height=5)
    draft_frame.pack(fill="both",expand=True)
    status=tk.StringVar()
    ttk.Label(frame,textvariable=status,wraplength=780).pack(anchor="w",pady=(6,4))
    actions=ttk.Frame(frame); actions.pack(fill="x")
    training=ttk.Frame(frame); training.pack(fill="x",pady=(5,0))
    progress=ttk.Progressbar(frame,mode="determinate",maximum=100); progress.pack(fill="x",pady=(6,0))
    predicted=[]
    latest_result={}
    selected_index=None
    busy=False
    messages=queue.Queue()
    cancel=threading.Event()

    def select_prediction(index):
        nonlocal selected_index
        if selected_index is not None:
            options.tag_configure(f"prediction_{selected_index}",background="",foreground="")
        selected_index=index if index is not None and 0<=index<len(predicted) else None
        if selected_index is not None:
            options.tag_configure(f"prediction_{selected_index}",background="#245aa8",foreground="#ffffff")
    def refresh():
        nonlocal predicted,selected_index,latest_result
        previous.configure(state="normal")
        previous.delete("1.0","end")
        previous.insert("1.0",predictor.last_input or "No input submitted yet.")
        previous.configure(state="disabled")
        previous.yview_moveto(0)
        def searching(stage,done,budget,ceiling):
            status.set(f"Searching stage {stage+1}: {done:,} + {budget:,} attempts (limit {ceiling:,})")
            root.update_idletasks()
        result=predictor.predict(top=top,max_attempts=max_attempts,progress=searching)
        latest_result=result
        predicted=result["suggestions"]
        selected_index=None
        options.configure(state="normal")
        options.delete("1.0","end")
        for tag in options.tag_names():
            if tag.startswith("prediction_"): options.tag_delete(tag)
        for i,item in enumerate(predicted):
            if i: options.insert("end","  |  ")
            tag=f"prediction_{i}"
            options.insert("end",ranked_label(item,i),tag)
            options.tag_bind(tag,"<Button-1>",lambda event,n=i:select_prediction(n))
        if not predicted: options.insert("end","No distinct prediction available.")
        options.configure(state="disabled")
        options.yview_moveto(0)
        select_prediction(0 if predicted else None)
        status.set(f"{len(predicted):,} predictions | {result.get('attempts',0):,} attempts | feedback: {len(predictor.feedback_memory.events):,}"
                   if predicted else f"No distinct prediction passed the checks after {result.get('attempts',0):,} attempts. Learn more varied inputs.")
    def use():
        nonlocal predictor
        if busy or selected_index is None: return
        if draft.get("1.0","end-1c").strip() and not messagebox.askyesno("Replace draft","Replace your unsubmitted draft with the selected prediction?"):
            return
        text=predicted[selected_index]["input"]
        try:
            memory=copy.deepcopy(predictor.feedback_memory)
            try:
                predictor.feedback(text,1); predictor.save(path)
            except (ValueError,OSError):
                predictor.feedback_memory=memory
                raise
        except (ValueError,OSError) as exc:
            messagebox.showerror("Unable to save feedback",str(exc)); return
        draft.delete("1.0","end"); draft.insert("1.0",text); draft.focus_set()
        status.set("Approved prediction: positive reinforcement saved. Submit your actual input when ready.")
    def reject():
        nonlocal predictor
        if busy or selected_index is None: return
        text=predicted[selected_index]["input"]
        try:
            memory=copy.deepcopy(predictor.feedback_memory)
            try:
                predictor.feedback(text,-1,search_stage=latest_result.get("search_stage",0))
                predictor.save(path)
            except (ValueError,OSError):
                predictor.feedback_memory=memory
                raise
        except (ValueError,OSError) as exc:
            messagebox.showerror("Unable to save feedback",str(exc)); return
        refresh()
    def submit(event=None):
        nonlocal predictor
        if busy: return "break"
        text=draft.get("1.0","end-1c").strip()
        if text:
            try:
                updated=copy.deepcopy(predictor)
                updated.submit(text,epochs,lr); updated.save(path); predictor=updated
            except (ValueError,OSError) as exc:
                messagebox.showerror("Unable to learn input",str(exc)); return "break"
            draft.delete("1.0","end")
            refresh()
        return "break"
    def reset():
        if busy: return
        predictor.last_input=""
        try: predictor.save(path)
        except OSError as exc: messagebox.showerror("Save error",str(exc))
        refresh()
    def set_busy(value):
        nonlocal busy
        busy=value
        draft.configure(state="disabled" if value else "normal")
        for b in (submit_button,use_button,reject_button,reset_button,learn_button,epoch_spin):
            b.configure(state="disabled" if value else "normal")
        cancel_button.configure(state="normal" if value else "disabled")
        if value: progress["value"]=0
        else: refresh(); draft.focus_set()
    def poll():
        nonlocal predictor
        try:
            while True:
                msg=messages.get_nowait()
                if msg[0]=="progress":
                    _,e,n,done,total,loss=msg
                    progress["value"]=100*((e-1)+done/total)/n
                    status.set(f"Epoch {e}/{n} | {done:,}/{total:,} input pairs | loss {loss:.4f}")
                elif msg[0]=="done":
                    _,predictor,stats=msg
                    progress["value"]=100; set_busy(False)
                    status.set(f"Learned {stats['pairs']:,} whole-input pairs. Submit your previous input to predict the next.")
                else:
                    set_busy(False); status.set(msg[1])
                    messagebox.showerror("Dataset training",msg[1])
        except queue.Empty: pass
        if busy: root.after(100,poll)
    def learn():
        if busy: return
        try:
            n=int(epoch_value.get())
            if not 1<=n<=10000: raise ValueError
        except ValueError:
            messagebox.showerror("Invalid epochs","Enter 1–10000."); return
        initial=Path(dataset_path or "review.jsonl")
        filename=filedialog.askopenfilename(title="Choose input dataset",initialdir=str(initial.resolve().parent),
            initialfile=initial.name,filetypes=[("JSONL inputs","*.jsonl"),("Text lines","*.txt"),("All files","*.*")])
        if not filename: return
        cancel.clear(); set_busy(True); status.set("Loading ordered inputs…")
        def job():
            try:
                updated=copy.deepcopy(predictor)
                stats=updated.learn_dataset(filename,n,lr,lambda *v:messages.put(("progress",*v)),cancel.is_set)
                if cancel.is_set(): raise InterruptedError("Training cancelled.")
                updated.save(path); messages.put(("done",updated,stats))
            except Exception as exc: messages.put(("error",str(exc) or type(exc).__name__))
        threading.Thread(target=job,daemon=True).start(); root.after(100,poll)
    def close():
        if busy: messagebox.showinfo("Training","Cancel training or wait for it to finish.")
        else: root.destroy()
    submit_button=ttk.Button(actions,text="Submit actual input",command=submit); submit_button.pack(side="left")
    use_button=ttk.Button(actions,text="Approve & use (+1)",command=use); use_button.pack(side="left",padx=8)
    reject_button=ttk.Button(actions,text="Reject & retry (-1)",command=reject); reject_button.pack(side="left",padx=(0,8))
    reset_button=ttk.Button(actions,text="New session",command=reset); reset_button.pack(side="left")
    learn_button=ttk.Button(training,text="Learn dataset…",command=learn); learn_button.pack(side="left")
    ttk.Label(training,text="Epochs").pack(side="left",padx=(8,3))
    epoch_value=tk.StringVar(value=str(dataset_epochs))
    epoch_spin=ttk.Spinbox(training,from_=1,to=10000,textvariable=epoch_value,width=6); epoch_spin.pack(side="left")
    cancel_button=ttk.Button(training,text="Cancel training",command=cancel.set,state="disabled"); cancel_button.pack(side="left",padx=8)
    draft.bind("<Control-Return>",submit)
    root.protocol("WM_DELETE_WINDOW",close)
    refresh(); draft.focus_set(); root.mainloop()


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ("predict","type"):
        p=sub.add_parser(name)
        p.add_argument("--model",default="personal_inputs_bpe.npz")
        p.add_argument("--top",type=int,default=0,help="maximum synthesized inputs (0 = all accepted, up to 24)")
        p.add_argument("--epochs-per-update",type=int,default=8)
        p.add_argument("--lr",type=float,default=.15)
        p.add_argument("--dataset",help="ordered JSONL or TXT; GUI file-picker default or terminal training source")
        p.add_argument("--dataset-epochs",type=int,default=8)
        p.add_argument("--max-outputs",type=int,default=10000)
        p.add_argument("--max-attempts",type=int,default=MAX_ATTEMPTS,help="per-search ceiling for the curved reinforcement retry budget")
        p.add_argument("--bpe-vocab",type=int,default=2048,help="maximum byte-level BPE vocabulary, learned on first dataset import")
        if name=="predict":
            p.add_argument("previous_input",nargs="?",default=None)
            p.add_argument("--learn",action="append",default=[],help="submit an actual input; repeat in chronological order")
            p.add_argument("--reset-context",action="store_true",help="clear previous input without deleting learned transitions")
            p.add_argument("--json",action="store_true",help="output compact JSON instead of the ranked one-line display")
            p.add_argument("--upgrade-model",action="store_true",help="save an upgraded older BPE checkpoint")
            feedback=p.add_mutually_exclusive_group()
            feedback.add_argument("--approve",help="give +1 reward to a generated prediction for this context")
            feedback.add_argument("--reject",help="give -1 reward and raise the retry stage for this context")
    args=ap.parse_args(argv)
    try:
        if not 1<=args.max_attempts<=MAX_ATTEMPTS or args.top<0 or min(args.epochs_per_update,args.dataset_epochs,args.max_outputs)<1 or not math.isfinite(args.lr) or args.lr<=0: raise ValueError("Invalid training settings")
        predictor=InputPredictor.open(args.model,args.max_outputs,args.bpe_vocab)
        if args.cmd=="predict":
            if args.reset_context: predictor.last_input=""
            if args.dataset:
                stats=predictor.learn_dataset(args.dataset,args.dataset_epochs,args.lr,
                    lambda e,n,d,t,l:print(f"Epoch {e}/{n} | {d}/{t} pairs | loss {l:.4f}",file=sys.stderr))
                print(json.dumps(stats),file=sys.stderr)
            for text in args.learn: predictor.submit(text,args.epochs_per_update,args.lr)
            if args.approve is not None or args.reject is not None:
                txt=args.approve if args.approve is not None else args.reject
                previous_result=predictor.predict(args.previous_input,args.top,args.max_attempts) if args.reject is not None else {}
                predictor.feedback(txt,1 if args.approve is not None else -1,args.previous_input,
                                   previous_result.get("search_stage"))
            if args.dataset or args.learn or args.reset_context or args.upgrade_model or args.approve is not None or args.reject is not None: predictor.save(args.model)
            result=predictor.predict(args.previous_input,args.top,args.max_attempts,
                progress=lambda stage,done,budget,ceiling:print(f"Search stage {stage+1}: {done:,} + {budget:,} attempts (limit {ceiling:,})",file=sys.stderr))
            print(json.dumps(result,ensure_ascii=False,separators=(",",":")) if args.json else (ranked_line(result["suggestions"]) if result["suggestions"] else "No distinct prediction available."))
        else:
            run_editor(predictor,args.model,args.top,args.epochs_per_update,args.lr,args.dataset_epochs,args.dataset,args.max_attempts)
    except (ValueError,OSError,KeyError,ImportError,RuntimeError) as exc:
        ap.exit(2,f"Error: {exc}\n")
    return 0

if __name__=="__main__":
    sys.exit(main())
