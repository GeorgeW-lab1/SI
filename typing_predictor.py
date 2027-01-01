#!/usr/bin/env python3
"""Local personal typing prediction using a continually trained trigram network."""
import argparse
import copy
import queue
import threading
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from review_neural import (SPECIAL, TrigramTokenizer, TrigramNetwork,
                           tokenize, save_model, load_model, read_sentences, row_text, detokenize)
from bpe_tokenizer import ByteBPE
from ranked_display import ranked_line
from gui_widgets import vertical_text

WORD = re.compile(r"\w+(?:['’]\w+)*\Z",re.UNICODE)
PARTIAL = re.compile(r"\w+(?:['’]\w*)*\Z",re.UNICODE)
BOUNDARY = re.compile(r"(?<=[.!?])\s*|\n+")


def typing_context(text):
    """Use only complete words before cursor; filter on unfinished word prefix."""
    m=PARTIAL.search(text)
    raw=m.group() if m else ""
    previous=text[:m.start()] if m else text
    # Newline or terminal punctuation separates independent training contexts.
    fragment=BOUNDARY.split(previous)[-1]
    return tokenize(fragment)[-3:],raw.casefold(),len(raw)


class PersonalPredictor:
    def __init__(self,model=None,tokenizer=None,*,seed=42,max_vocab=2048,max_trigrams=100000):
        self.tokenizer=tokenizer or TrigramTokenizer(ByteBPE(),[])
        self.bpe_trained=tokenizer is not None
        self.model=model or TrigramNetwork(len(self.tokenizer.vocab),len(self.tokenizer.trigrams)+1,dim=32,hidden=64,seed=seed)
        self.rng=np.random.default_rng(seed)
        self.max_vocab=max(max_vocab,len(self.tokenizer.vocab))
        self.max_trigrams=max(max_trigrams,len(self.tokenizer.trigrams))
        self.counts=defaultdict(Counter)
        self.dataset_counts=defaultdict(Counter)
        self.dataset_tokens=0
        self.dataset_sentences=0
        self.dataset_imports=0
        self.submissions=0
        self.observed_tokens=0

    @classmethod
    def open(cls,path,base_model=None):
        path=Path(path)
        if path.exists():
            if base_model:
                raise ValueError("Personal checkpoint already exists; omit --base-model or choose a new --model path")
            model,tok,stats=load_model(path)
            data=stats.get("personal_typing")
            if data is None:
                raise ValueError("This is a review checkpoint, not a personal model. Use --base-model to initialise a new personal checkpoint.")
            obj=cls(model,tok)
            obj.bpe_trained=bool(data.get("bpe_trained",True))
            obj.submissions=int(data["submissions"])
            obj.observed_tokens=int(data["observed_tokens"])
            obj.dataset_tokens=int(data.get("dataset_tokens",0))
            obj.dataset_sentences=int(data.get("dataset_sentences",0))
            obj.dataset_imports=int(data.get("dataset_imports",0))
            for field, target in (("counts",obj.counts),("dataset_counts",obj.dataset_counts)):
                for ctx,word,count in data.get(field,[]):
                    if len(ctx)>3 or any(not 0<=i<len(tok.vocab) for i in ctx) or not isinstance(word,str) or not WORD.fullmatch(word) or count<1:
                        raise ValueError("Invalid feedback count")
                    target[tuple(ctx)][word]=count
            return obj
        if base_model:
            model,tok,_=load_model(base_model)
            return cls(model,tok)
        return cls()

    def _expand(self,rows,cancel=None):
        """Learn BPE on the first training batch, then keep IDs stable."""
        old=self.tokenizer
        if not self.bpe_trained:
            bpe=ByteBPE.fit(rows,self.max_vocab,cancel=cancel)
            self.tokenizer=TrigramTokenizer.from_bpe(bpe,rows,self.max_trigrams)
            self.model=TrigramNetwork(len(self.tokenizer.vocab),len(self.tokenizer.trigrams)+1,dim=self.model.dim,hidden=self.model.hidden)
            self.bpe_trained=True
            return
        self.tokenizer=TrigramTokenizer.from_bpe(old.bpe,rows,self.max_trigrams,old.trigrams)
        nt=len(self.tokenizer.trigrams)-len(old.trigrams)
        if nt:
            p=self.model.params
            p["trigram_embedding"]=np.concatenate([p["trigram_embedding"],self.rng.normal(0,.12,(nt,self.model.dim)).astype(np.float32)])

    def _fit_rows(self,rows,counts,epochs,lr,progress=None,cancel=None):
        if epochs<1 or not math.isfinite(lr) or lr<=0:
            raise ValueError("Invalid training settings")
        if not rows:
            return {"tokens":0,"loss":None}
        def check_cancel():
            if cancel and cancel():
                raise InterruptedError("Dataset training cancelled")
        check_cancel()
        rows=[row_text(row).casefold().strip() for row in rows]
        self._expand(rows,cancel)
        tok=self.tokenizer
        for row in rows:
            check_cancel()
            for match in re.finditer(r"\w+(?:['’]\w+)*",row,re.UNICODE):
                word=match.group()
                history=tok.feature(tok.encode(row[:match.start()]))[0]
                for width in range(4):
                    ctx=tuple(history[-width:]) if width else ()
                    counts[ctx][word]+=1
        x,t,y=tok.examples(rows)
        loss=0.
        for epoch in range(epochs):
            loss=0.
            idx=self.rng.permutation(len(x))
            for start in range(0,len(x),64):
                check_cancel()
                batch=idx[start:start+64]
                tri=t[batch].copy()
                tri[self.rng.random(len(batch))<.15]=0
                loss+=self.model.step(x[batch],tri,y[batch],lr)*len(batch)
                done=min(start+len(batch),len(x))
                if progress and (start==0 or done==len(x) or (start//64)%20==0):
                    progress(epoch+1,epochs,done,len(x),loss/done)
            if not math.isfinite(loss):
                raise ValueError("Training diverged; lower the learning rate")
        tokens=sum(len(tok.encode(row)) for row in rows)
        return {"tokens":tokens,"loss":loss/len(x)}

    def observe(self,text,epochs=4,lr=.15):
        """Train on a user-confirmed submission, never on a suggestion alone."""
        rows=[part.strip() for part in BOUNDARY.split(text)]
        rows=[row for row in rows if row]
        result=self._fit_rows(rows,self.counts,epochs,lr)
        if rows:
            self.submissions+=1
            self.observed_tokens+=result["tokens"]
        return result

    def learn_dataset(self,path,epochs=4,lr=.15,progress=None,cancel=None):
        """Explicit opt-in dataset training; keep source counts separate from personal feedback."""
        file=Path(path)
        if file.suffix.lower()==".txt":
            rows=[part.strip() for part in BOUNDARY.split(file.read_text(encoding="utf-8-sig"))]
            rows=list(dict.fromkeys(row for row in rows if row))
            stats={"training_sentences":len(rows)}
            if not rows:
                raise ValueError("No nonempty sentences in text file")
        else:
            rows,stats=read_sentences(file)
        result=self._fit_rows(rows,self.dataset_counts,epochs,lr,progress,cancel)
        self.dataset_tokens+=result["tokens"]
        self.dataset_sentences+=len(rows)
        self.dataset_imports+=1
        return {**result,**stats}

    def predict(self,text,top=5):
        """Rank a single next word from the current typed context.

        Candidate words must have been seen in explicit dataset training or
        personal feedback. Dataset and personal evidence remain separate.
        """
        if top<1:
            raise ValueError("--top must be positive")
        words,prefix,replace_chars=typing_context(text)
        tok=self.tokenizer
        known=set(self.counts.get((),{})) | set(self.dataset_counts.get((),{}))
        candidates=[w for w in sorted(known) if w.startswith(prefix)]
        if not candidates:
            return {"context":words,"prefix":prefix,"replace_chars":replace_chars,"suggestions":[]}
        # BPE is used for the causal context and for scoring each candidate
        # whole word as a sequence of subword IDs.
        previous=text[:-replace_chars] if replace_chars else text
        context=BOUNDARY.split(previous)[-1].casefold().lstrip()
        triple,tri=tok.feature(tok.encode(context))
        def evidence_rank(word):
            for width in (3,2,1,0):
                key=tuple(triple[-width:]) if width else ()
                n=3*self.counts.get(key,{}).get(word,0)+self.dataset_counts.get(key,{}).get(word,0)
                if n: return (-width,-n,word)
            return (1,0,word)
        candidates=sorted(candidates,key=evidence_rank)[:256]
        sequences=[tok.encode(w) for w in candidates]
        histories=[list(triple) for _ in candidates]
        scores=np.zeros(len(candidates),np.float64)
        for pos in range(max(map(len,sequences))):
            active=[j for j,seq in enumerate(sequences) if pos<len(seq)]
            feats=[tok.feature(histories[j]) for j in active]
            logits=self.model.forward(np.asarray([f[0] for f in feats],np.int32),np.asarray([f[1] for f in feats],np.int32))[0].astype(np.float64)
            logits-=logits.max(axis=1,keepdims=True)
            logp=logits-np.log(np.exp(logits).sum(axis=1,keepdims=True))
            for k,j in enumerate(active):
                tid=sequences[j][pos]
                scores[j]+=logp[k,tid]
                histories[j]=(histories[j]+[tid])[-3:]
        scores/=np.asarray([len(seq) for seq in sequences])
        neural=np.exp(scores-scores.max()); neural/=neural.sum()
        def distribution(counts):
            for width in (3,2,1,0):
                key=tuple(triple[-width:]) if width else ()
                counter=counts.get(key,{})
                values=np.asarray([counter.get(i,0) for i in candidates],np.float64)
                if values.sum():
                    return values/values.sum(),width
            return np.zeros(len(candidates),np.float64),-1
        personal,pwidth=distribution(self.counts)
        dataset,dwidth=distribution(self.dataset_counts)
        if pwidth<0:
            weight=.85 if dwidth>0 else .55
            combined=weight*dataset+(1-weight)*neural
        elif dwidth<0:
            weight=.85 if pwidth>0 else .55
            combined=weight*personal+(1-weight)*neural
        elif pwidth>=dwidth:
            combined=.75*personal+.15*dataset+.10*neural
        else:
            combined=.20*personal+.65*dataset+.15*neural
        indexes=np.argsort(-combined,kind="stable")[:top]
        return {"context":words,"prefix":prefix,"replace_chars":replace_chars,
                "matched_context_length":max(pwidth,dwidth),
                "personal_context_length":pwidth,"dataset_context_length":dwidth,
                "suggestions":[{"word":candidates[j],"score":round(float(combined[j]),6)}
                               for j in indexes]}

    def save(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        stats={"personal_typing":{"submissions":self.submissions,
               "observed_tokens":self.observed_tokens,"bpe_trained":self.bpe_trained,
               "dataset_tokens":self.dataset_tokens,"dataset_sentences":self.dataset_sentences,
               "dataset_imports":self.dataset_imports,
               "dataset_counts":[[list(ctx),w,int(n)] for ctx,words in self.dataset_counts.items() for w,n in words.items()],
               "counts":[[list(ctx),w,int(n)] for ctx,words in self.counts.items() for w,n in words.items()]}}
        fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+".",suffix=".npz")
        os.close(fd)
        try:
            save_model(tmp,self.model,self.tokenizer,stats)
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


def run_editor(predictor,path,top=5,epochs=4,lr=.15,dataset_epochs=4,dataset_path=None):
    """Tkinter editor, not an OS-wide keyboard hook. Training requires consent."""
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    try:
        root=tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("A desktop display is required for neural-type. Use neural-predict in a terminal.") from exc
    root.title("SynthReason · Personal typing predictor")
    root.geometry("850x500")
    root.minsize(550,400)
    main=ttk.Frame(root,padding=16)
    main.pack(fill="both",expand=True)
    ttk.Label(main,text="Type here. Tab accepts the first suggestion; Ctrl+Enter learns your text.",wraplength=750).pack(anchor="w")
    editor_frame,editor=vertical_text(main,wrap="word",font=("Segoe UI",13),undo=True,padx=10,pady=10)
    editor_frame.pack(fill="both",expand=True,pady=(10,8))
    suggestions=ttk.Frame(main); suggestions.pack(fill="x")
    status=tk.StringVar()
    ttk.Label(main,textvariable=status,wraplength=760).pack(anchor="w",pady=(8,4))
    actions=ttk.Frame(main); actions.pack(fill="x")
    latest={"suggestions":[],"replace_chars":0}
    pending=None
    busy=False
    jobs=queue.Queue()
    cancel_training=threading.Event()
    def refresh():
        nonlocal latest,pending
        pending=None
        if busy:
            return
        for child in suggestions.winfo_children(): child.destroy()
        if editor.compare("insert","!=","end-1c"):
            latest={"suggestions":[],"replace_chars":0}
            status.set("Move to the end of the draft for suggestions.")
            return
        latest=predictor.predict(editor.get("1.0","insert"),top)
        for suggestion in latest["suggestions"]:
            word=suggestion["word"]
            ttk.Button(suggestions,text=word,command=lambda w=word:accept(w)).pack(side="left",padx=(0,6))
        status.set(f"Dataset: {predictor.dataset_tokens:,} tokens | Personal: {predictor.observed_tokens:,} tokens."
                   if latest["suggestions"] else
                   "No matching words yet. Choose Learn dataset or Learn & clear.")
    def schedule(event=None):
        nonlocal pending
        if pending is not None: root.after_cancel(pending)
        pending=root.after(90,refresh)
    def accept(word=None):
        if busy: return "break"
        # Refresh on acceptance to prevent stale suggestions replacing newer input.
        refresh()
        words=[v["word"] for v in latest["suggestions"]]
        if not words: return "break"
        if word is None: word=words[0]
        if word not in words: return "break"
        length=latest["replace_chars"]
        if length:
            old=editor.get(f"insert-{length}c","insert")
            if old[:1].isupper(): word=word[:1].upper()+word[1:]
            editor.delete(f"insert-{length}c","insert")
        before=editor.get("1.0","insert")
        if not length and before and not before[-1].isspace(): word=" "+word
        editor.insert("insert",word+" ")
        editor.focus_set()
        schedule()
        return "break"
    def learn(event=None):
        if busy: return "break"
        text=editor.get("1.0","end-1c")
        if text.strip():
            try:
                predictor.observe(text,epochs,lr)
                predictor.save(path)
            except (ValueError,OSError) as exc:
                messagebox.showerror("Unable to save learning",str(exc))
                return "break"
            editor.delete("1.0","end")
        refresh()
        return "break"
    def set_busy(value):
        nonlocal busy
        busy=value
        editor.configure(state="disabled" if value else "normal")
        for widget in (learn_button,discard_button,dataset_button,epoch_spin):
            widget.configure(state="disabled" if value else "normal")
        cancel_button.configure(state="normal" if value else "disabled")
        if value:
            for child in suggestions.winfo_children(): child.destroy()
            progress_bar["value"]=0
        else:
            editor.focus_set()
            refresh()

    def poll_training():
        nonlocal predictor
        try:
            while True:
                msg=jobs.get_nowait()
                if msg[0]=="progress":
                    _,epoch,total,done,batches,loss=msg
                    progress_bar["value"]=100*((epoch-1)+done/batches)/total
                    status.set(f"Training dataset: epoch {epoch}/{total} | {done:,}/{batches:,} examples | loss {loss:.4f}")
                elif msg[0]=="done":
                    _,updated,result=msg
                    predictor=updated
                    progress_bar["value"]=100
                    set_busy(False)
                    status.set(f"Dataset trained: {result['training_sentences']:,} sentences, {result['tokens']:,} tokens | loss {result['loss']:.4f}. Start typing.")
                elif msg[0]=="error":
                    set_busy(False)
                    status.set(msg[1])
                    messagebox.showerror("Dataset training",msg[1])
        except queue.Empty:
            pass
        if busy:
            root.after(100,poll_training)

    def import_dataset():
        if busy: return
        try:
            n=int(epoch_value.get())
            if n<1 or n>10000: raise ValueError
        except ValueError:
            messagebox.showerror("Invalid epochs","Enter a positive number of epochs (1–10000).")
            return
        initial=Path(dataset_path) if dataset_path else Path("review.jsonl")
        filename=filedialog.askopenfilename(title="Choose dataset",initialdir=str(initial.resolve().parent),
                    initialfile=initial.name,filetypes=[("JSONL sentences","*.jsonl"),("Text document","*.txt"),("All files","*.*")])
        if not filename: return
        cancel_training.clear()
        set_busy(True)
        status.set("Loading dataset…")
        def worker():
            try:
                # Train a private copy, so a failed/cancelled import leaves
                # the working model and previous checkpoint unchanged.
                updated=copy.deepcopy(predictor)
                result=updated.learn_dataset(filename,n,lr,
                    progress=lambda *info:jobs.put(("progress",*info)),cancel=cancel_training.is_set)
                if cancel_training.is_set():
                    raise InterruptedError("Dataset training cancelled.")
                updated.save(path)
                jobs.put(("done",updated,result))
            except Exception as exc:
                jobs.put(("error",str(exc) or type(exc).__name__))
        threading.Thread(target=worker,daemon=True).start()
        root.after(100,poll_training)

    def close():
        if busy:
            messagebox.showinfo("Training in progress","Cancel training or wait for it to finish before closing.")
        else:
            root.destroy()

    learn_button=ttk.Button(actions,text="Learn & clear",command=learn)
    learn_button.pack(side="left")
    discard_button=ttk.Button(actions,text="Discard draft",command=lambda:(editor.delete("1.0","end"),refresh()))
    discard_button.pack(side="left",padx=8)
    training_actions=ttk.Frame(main)
    training_actions.pack(fill="x",pady=(6,0))
    dataset_button=ttk.Button(training_actions,text="Learn dataset…",command=import_dataset)
    dataset_button.pack(side="left",padx=4)
    ttk.Label(training_actions,text="Epochs").pack(side="left",padx=(8,2))
    epoch_value=tk.StringVar(value=str(dataset_epochs))
    epoch_spin=ttk.Spinbox(training_actions,from_=1,to=10000,textvariable=epoch_value,width=6)
    epoch_spin.pack(side="left")
    cancel_button=ttk.Button(training_actions,text="Cancel training",command=cancel_training.set,state="disabled")
    cancel_button.pack(side="left",padx=6)
    progress_bar=ttk.Progressbar(main,mode="determinate",maximum=100)
    progress_bar.pack(fill="x",pady=(6,0))
    root.protocol("WM_DELETE_WINDOW",close)
    editor.bind("<KeyRelease>",schedule)
    editor.bind("<ButtonRelease-1>",schedule)
    editor.bind("<Tab>",lambda e:accept())
    editor.bind("<Control-Return>",learn)
    refresh()
    editor.focus_set()
    root.mainloop()


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ("predict","type"):
        p=sub.add_parser(name,help="rank next word" if name=="predict" else "open local typing editor")
        p.add_argument("--model",default="personal_typing_bpe.npz")
        p.add_argument("--base-model",help="optional review checkpoint as initial neural weights; suggestions use explicitly learned vocabulary only")
        p.add_argument("--top",type=int,default=5)
        p.add_argument("--epochs-per-update",type=int,default=4)
        p.add_argument("--lr",type=float,default=.15)
        p.add_argument("--dataset",help="JSONL sentence dataset or TXT (editor: initial file picker path; predict: import and train)")
        p.add_argument("--dataset-epochs",type=int,default=4)
        if name=="predict":
            p.add_argument("context",nargs="?",default="")
            p.add_argument("--next-word",action="store_true",help="treat final word as complete even without a trailing space")
            p.add_argument("--json",action="store_true",help="output compact JSON instead of the one-line ranking")
            p.add_argument("--learn",action="append",default=[],help="explicitly learn a typed text; repeat to submit more")
    args=ap.parse_args(argv)
    try:
        if args.top<1 or args.epochs_per_update<1 or args.dataset_epochs<1 or not math.isfinite(args.lr) or args.lr<=0:
            raise ValueError("Invalid prediction/training settings")
        pred=PersonalPredictor.open(args.model,args.base_model)
        if args.cmd=="predict":
            if args.dataset:
                stats=pred.learn_dataset(args.dataset,args.dataset_epochs,args.lr,
                    progress=lambda e,n,d,t,l:print(f"Dataset epoch {e}/{n}: {d}/{t} loss {l:.4f}",file=sys.stderr))
                print(json.dumps(stats),file=sys.stderr)
            for text in args.learn:
                pred.observe(text,args.epochs_per_update,args.lr)
            if args.learn or args.dataset:
                pred.save(args.model)
            result=pred.predict(args.context+" " if args.next_word else args.context,args.top)
            print(json.dumps(result,ensure_ascii=False,separators=(",",":")) if args.json else ranked_line(result["suggestions"],"word"))
        else:
            run_editor(pred,args.model,args.top,args.epochs_per_update,args.lr,args.dataset_epochs,args.dataset)
    except (ValueError,OSError,KeyError,ImportError,RuntimeError) as exc:
        ap.exit(2,f"Error: {exc}\n")
    return 0

if __name__=="__main__":
    sys.exit(main())
