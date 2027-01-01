#!/usr/bin/env python3
"""Predict the next complete user input from a previously submitted input.

No next-token generation: output classes are complete observed messages.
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
from review_neural import tokenize
from input_insights import InsightIndex

BUCKETS=8192
HIDDEN=48


def normalise(text):
    return " ".join(tokenize(text))


def trigram_features(text):
    tokens=["<START>","<START>"]+tokenize(text)+["<END>","<END>"]
    triples=[tuple(tokens[i:i+3]) for i in range(len(tokens)-2)]
    # Global trigram and positional-bin trigram indexes preserve the relative
    # topology of the entire previous input; no target content enters here.
    features=[]
    for i,t in enumerate(triples):
        features.append(("tri",*t))
        features.append(("pos",str(min(3,4*i//len(triples))),*t))
    return features


def feature_ids(text,buckets=BUCKETS,insight_features=()):
    ids=[]
    for feature in [*trigram_features(text),*insight_features]:
        raw=json.dumps(feature,ensure_ascii=False,separators=(",",":")).encode("utf-8")
        ids.append(int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),"little")%buckets)
    return np.asarray(ids,np.int32)


def exact_trigrams(text):
    return frozenset(f[1:] for f in trigram_features(text) if f[0]=="tri")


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
    """Mean pooled whole-input trigram embeddings -> tanh -> full-input class."""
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
    def __init__(self,max_outputs=10000,seed=42):
        self.network=InputNetwork(seed)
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

    def _index(self,context):
        if context not in self.history_features:
            features=exact_trigrams(context)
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
        table=self.dataset if source=="dataset" else self.personal
        for label in new:
            self.label_ids[label]=len(self.labels); self.labels.append(label)
        self.network.expand(len(self.labels))
        self.insights.register((a for a,_ in pairs),corpus=source=="dataset")
        x=[feature_ids(a,self.network.buckets,self.insights.features(a)) for a,_ in pairs]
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
        if source=="dataset": self.dataset_pairs+=len(pairs)
        else: self.personal_pairs+=len(pairs)
        return {"pairs":len(pairs),"loss":loss/len(pairs)}

    def learn_dataset(self,path,epochs=8,lr=.15,progress=None,cancel=None):
        pairs,stats=read_pairs(path)
        annotated=self.insights.read_annotations(path,[a for a,_ in pairs])
        result=self.fit(pairs,"dataset",epochs,lr,progress,cancel)
        return {**result,**stats,"insight_rows":annotated,"insight_contexts":len(self.insights.corpus),
                "association_terms":sum(bool(v) for v in self.insights.neighbours.values())}

    def submit(self,text,epochs=8,lr=.15):
        """Only an explicitly submitted whole input creates a personal transition."""
        text=text.strip()
        if not text: return {"pairs":0,"loss":None}
        result=self.fit([(self.last_input,text)],"personal",epochs,lr) if self.last_input else {"pairs":0,"loss":None}
        self.last_input=text
        self.submitted+=1
        return result

    def predict(self,previous_input=None,top=3):
        if top<1: raise ValueError("top must be positive")
        previous=self.last_input if previous_input is None else previous_input
        ctx=normalise(previous)
        answer={"previous_input":previous,"suggestions":[],"mode":"whole_input"}
        if not ctx or not self.labels: return answer
        personal=self.personal.get(ctx,{})
        dataset=self.dataset.get(ctx,{})
        # Exact transitions retain priority. Otherwise compare the entire
        # previous input using lexical trigrams AND corpus-grounded insights.
        explanations={}
        if personal or dataset:
            related=[(ctx,1.)]
            explanations[ctx]=self.insights.compare(ctx,ctx)
        else:
            fs=exact_trigrams(ctx)
            found=set(self.insights.candidates(ctx))
            for t in sorted(fs,key=lambda t:(len(self.trigram_index.get(t,())),t)):
                found.update(sorted(self.trigram_index.get(t,()))[:500])
                if len(found)>4000: break
            related=[]
            for a in found:
                if a not in self.history_features: continue
                af=self.history_features[a]
                j=len(fs&af)/len(fs|af) if fs|af else 0
                insight=self.insights.compare(ctx,a)
                if j>=.15 or insight["eligible"]:
                    combined=max(j,insight["score"])*.85+min(j,insight["score"])*.15
                    related.append((a,combined))
                    explanations[a]={**insight,"trigram_similarity":round(j,4)}
            related=sorted(related,key=lambda v:(-v[1],v[0]))[:24]
        if not related: return answer
        p,d=Counter(),Counter()
        for a,similarity in related:
            for i,n in self.personal.get(a,{}).items(): p[i]+=n*similarity
            for i,n in self.dataset.get(a,{}).items(): d[i]+=n*similarity
        candidates=sorted(p.keys()|d.keys())
        if not candidates: return answer
        neural=self.network.forward([feature_ids(ctx,self.network.buckets,self.insights.features(ctx))])[0][0][candidates].astype(np.float64)
        neural=np.exp(neural-neural.max()); neural/=neural.sum()
        pp=np.asarray([p[i] for i in candidates],np.float64); dd=np.asarray([d[i] for i in candidates],np.float64)
        if pp.sum() and dd.sum():
            combined=.70*pp/pp.sum()+.20*dd/dd.sum()+.10*neural
        elif pp.sum():
            combined=.85*pp/pp.sum()+.15*neural
        else:
            combined=.85*dd/dd.sum()+.15*neural
        order=np.argsort(-combined,kind="stable")[:top]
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

    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        meta={"format":"whole_input_v1","labels":self.labels,"buckets":self.network.buckets,"hidden":self.network.hidden,
              "dataset":[[a,i,n] for a,c in self.dataset.items() for i,n in c.items()],
              "personal":[[a,i,n] for a,c in self.personal.items() for i,n in c.items()],
              "last_input":self.last_input,"submitted":self.submitted,"dataset_pairs":self.dataset_pairs,
              "personal_pairs":self.personal_pairs,"max_outputs":self.max_outputs,"insights":self.insights.record()}
        fd,temp=tempfile.mkstemp(dir=path.parent,suffix=".npz"); os.close(fd)
        try:
            with open(temp,"wb") as f:
                np.savez_compressed(f,metadata=np.asarray(json.dumps(meta,ensure_ascii=False)),
                    embedding=self.network.embedding,w=self.network.w,b=self.network.b)
            os.replace(temp,path)
        finally:
            if os.path.exists(temp): os.unlink(temp)

    @classmethod
    def open(cls,path,max_outputs=10000):
        path=Path(path)
        obj=cls(max_outputs)
        if not path.exists(): return obj
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"].item()))
            if meta.get("format")!="whole_input_v1":
                raise ValueError("Old word-level checkpoint is incompatible. Choose a new model file and learn the dataset again.")
            obj.labels=list(meta["labels"])
            obj.label_ids={label:i for i,label in enumerate(obj.labels)}
            obj.max_outputs=max(max_outputs,meta["max_outputs"],len(obj.labels))
            obj.network=InputNetwork(buckets=meta["buckets"],hidden=meta["hidden"])
            obj.network.expand(len(obj.labels))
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
            for k in ("last_input","submitted","dataset_pairs","personal_pairs"):
                setattr(obj,k,meta[k])
        return obj


def run_editor(predictor,path,top=3,epochs=8,lr=.15,dataset_epochs=8,dataset_path=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    try: root=tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("Desktop display required; use neural-predict in a terminal.") from exc
    root.title("SynthReason · Predict next complete input")
    root.geometry("850x650"); root.minsize(600,500)
    frame=ttk.Frame(root,padding=16); frame.pack(fill="both",expand=True)
    ttk.Label(frame,text="Previous submitted input").pack(anchor="w")
    previous=tk.StringVar()
    ttk.Label(frame,textvariable=previous,wraplength=780).pack(anchor="w",fill="x",pady=(2,8))
    ttk.Label(frame,text="Predicted next complete input").pack(anchor="w")
    options=tk.Listbox(frame,height=min(top,4),exportselection=False,font=("Segoe UI",11))
    options.pack(fill="x",pady=(3,6))
    preview=tk.Text(frame,height=4,wrap="word",font=("Segoe UI",11),state="disabled")
    preview.pack(fill="x")
    insight_text=tk.StringVar()
    ttk.Label(frame,textvariable=insight_text,wraplength=780).pack(anchor="w",pady=(4,0))
    ttk.Label(frame,text="Your actual next input").pack(anchor="w",pady=(12,3))
    draft=tk.Text(frame,wrap="word",font=("Segoe UI",12),undo=True)
    draft.pack(fill="both",expand=True)
    status=tk.StringVar()
    ttk.Label(frame,textvariable=status,wraplength=780).pack(anchor="w",pady=(6,4))
    actions=ttk.Frame(frame); actions.pack(fill="x")
    training=ttk.Frame(frame); training.pack(fill="x",pady=(5,0))
    progress=ttk.Progressbar(frame,mode="determinate",maximum=100); progress.pack(fill="x",pady=(6,0))
    predicted=[]
    busy=False
    messages=queue.Queue()
    cancel=threading.Event()

    def update_preview(event=None):
        selected=options.curselection()
        text=predicted[selected[0]]["input"] if selected and selected[0]<len(predicted) else ""
        preview.configure(state="normal"); preview.delete("1.0","end"); preview.insert("1.0",text); preview.configure(state="disabled")
        evidence=predicted[selected[0]].get("insight_evidence",[]) if selected and selected[0]<len(predicted) else []
        pieces=[]
        for item in evidence[:2]:
            words=item["shared_concepts"]+item["association_bridges"]+item.get("structural_analog_matches",[])
            if words: pieces.append("concepts: "+", ".join(dict.fromkeys(words)))
            props=item["supported_deduced_properties"]
            if props: pieces.append("properties: "+", ".join(props[:3]))
        insight_text.set("Dataset insights: "+" | ".join(pieces) if pieces else "")
    def refresh():
        nonlocal predicted
        previous.set(predictor.last_input or "No input submitted yet.")
        result=predictor.predict(top=top)
        predicted=result["suggestions"]
        options.delete(0,"end")
        for item in predicted:
            summary=" ".join(item["input"].split())
            options.insert("end",summary[:150]+("…" if len(summary)>150 else ""))
        if predicted: options.selection_set(0)
        update_preview()
        status.set(f"Dataset transitions: {predictor.dataset_pairs:,} | Personal transitions: {predictor.personal_pairs:,}"
                   if predicted else "No comparable previous input yet. Submit an actual input or learn a dataset.")
    def use():
        if busy: return
        selected=options.curselection()
        if not selected: return
        if draft.get("1.0","end-1c").strip() and not messagebox.askyesno("Replace draft","Replace your unsubmitted draft with the selected prediction?"):
            return
        draft.delete("1.0","end"); draft.insert("1.0",predicted[selected[0]]["input"]); draft.focus_set()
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
        for b in (submit_button,use_button,reset_button,learn_button,epoch_spin):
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
    use_button=ttk.Button(actions,text="Use selected prediction",command=use); use_button.pack(side="left",padx=8)
    reset_button=ttk.Button(actions,text="New session",command=reset); reset_button.pack(side="left")
    learn_button=ttk.Button(training,text="Learn dataset…",command=learn); learn_button.pack(side="left")
    ttk.Label(training,text="Epochs").pack(side="left",padx=(8,3))
    epoch_value=tk.StringVar(value=str(dataset_epochs))
    epoch_spin=ttk.Spinbox(training,from_=1,to=10000,textvariable=epoch_value,width=6); epoch_spin.pack(side="left")
    cancel_button=ttk.Button(training,text="Cancel training",command=cancel.set,state="disabled"); cancel_button.pack(side="left",padx=8)
    options.bind("<<ListboxSelect>>",update_preview)
    draft.bind("<Control-Return>",submit)
    root.protocol("WM_DELETE_WINDOW",close)
    refresh(); draft.focus_set(); root.mainloop()


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ("predict","type"):
        p=sub.add_parser(name)
        p.add_argument("--model",default="personal_inputs.npz")
        p.add_argument("--top",type=int,default=3)
        p.add_argument("--epochs-per-update",type=int,default=8)
        p.add_argument("--lr",type=float,default=.15)
        p.add_argument("--dataset",help="ordered JSONL or TXT; GUI file-picker default or terminal training source")
        p.add_argument("--dataset-epochs",type=int,default=8)
        p.add_argument("--max-outputs",type=int,default=10000000000)
        if name=="predict":
            p.add_argument("previous_input",nargs="?",default=None)
            p.add_argument("--learn",action="append",default=[],help="submit an actual input; repeat in chronological order")
            p.add_argument("--reset-context",action="store_true",help="clear previous input without deleting learned transitions")
    args=ap.parse_args(argv)
    try:
        if min(args.top,args.epochs_per_update,args.dataset_epochs,args.max_outputs)<1 or not math.isfinite(args.lr) or args.lr<=0: raise ValueError("Invalid training settings")
        predictor=InputPredictor.open(args.model,args.max_outputs)
        if args.cmd=="predict":
            if args.reset_context: predictor.last_input=""
            if args.dataset:
                stats=predictor.learn_dataset(args.dataset,args.dataset_epochs,args.lr,
                    lambda e,n,d,t,l:print(f"Epoch {e}/{n} | {d}/{t} pairs | loss {l:.4f}",file=sys.stderr))
                print(json.dumps(stats),file=sys.stderr)
            for text in args.learn: predictor.submit(text,args.epochs_per_update,args.lr)
            if args.dataset or args.learn or args.reset_context: predictor.save(args.model)
            print(json.dumps(predictor.predict(args.previous_input,args.top),indent=2,ensure_ascii=False))
        else:
            run_editor(predictor,args.model,args.top,args.epochs_per_update,args.lr,args.dataset_epochs,args.dataset)
    except (ValueError,OSError,KeyError,ImportError,RuntimeError) as exc:
        ap.exit(2,f"Error: {exc}\n")
    return 0

if __name__=="__main__":
    sys.exit(main())
