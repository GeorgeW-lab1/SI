try:
    import serial
except ImportError:
    serial = None
import numpy as np
import sqlite3
import re
import time
import math
import hashlib
import json
import argparse

from pathlib import Path
from collections import Counter, defaultdict

# ==========================================
# FAST COPPER OXIDE PROMPT PROCESSOR
# George Wagenknecht
# ==========================================

PORT = "COM6"
BAUD = 115200

DATASET = "xaa"
CACHE = "copper_trained_physical.db"
OUTPUT = "final_generation.txt"

DATASET_LIMIT = 0
GENERATE_LENGTH = 256

# Number of candidates physically examined
# for each contextual selection.

CANDIDATES = 3

# Physical routing operations per trigram.

FEEDBACK_STEPS = 1

# Maximum new hardware measurements
# allowed per prompt.

PHYSICAL_BUDGET = 40

PROMPT_WEIGHT = 3.0
PHYSICAL_WEIGHT = 4.0
FREQUENCY_WEIGHT = 1.0

REPETITION_PENALTY = 2.0
MAX_REPETITIONS = 2

VREF = 5.0
ADC_LEVELS = 1024
R_PULLUP = 35000.0

TIMEOUT = 5.0
EPS = 1e-12

# ==========================================
# PHYSICAL ROUTING SPACE
# ==========================================

PATHS = [
    (a, b)
    for a in range(5)
    for b in range(5)
    if a != b
]

PATH_COUNT = len(PATHS)

route_visits = np.zeros(PATH_COUNT)
route_response = np.zeros(PATH_COUNT)

hardware_reads = 0
cache_hits = 0

ser = None


"""Trainable NumPy instruction language model with optional live CuO reranking.
Requires numpy; pyserial only for --physical. Existing ROUTE firmware required.
"""
import os

db = None
memory = {}

def init_physical():
    global db
    if serial is None:
        raise RuntimeError("Install pyserial for physical mode")
    db = sqlite3.connect(CACHE)
    db.execute("""CREATE TABLE IF NOT EXISTS physical_memory (
        trigram TEXT PRIMARY KEY, activity REAL, redistribution REAL,
        resistance REAL, score REAL)""")
    for row in db.execute("SELECT trigram,activity,redistribution,resistance,score FROM physical_memory"):
        memory[tuple(row[0].split())] = dict(zip(
            ("activity","redistribution","resistance","score"), row[1:]))
    db.commit()

def connect():

    global ser

    if ser is not None:
        return

    print("\nConnecting to", PORT)

    ser = serial.Serial(
        PORT,
        BAUD,
        timeout=0.1
    )

    time.sleep(2)

    ser.reset_input_buffer()


def send(command):

    connect()

    ser.write(
        (command + "\n").encode("ascii")
    )

    ser.flush()


# ==========================================
# FAST PHYSICAL ACQUISITION
# ==========================================

def acquire(route):

    global hardware_reads

    source, sink = PATHS[route]

    send(f"ROUTE,{source},{sink}")

    measurements = {}

    active_scan = None

    deadline = time.monotonic() + TIMEOUT

    while time.monotonic() < deadline:

        line = ser.readline().decode(
            "ascii",
            errors="ignore"
        ).strip()

        parts = line.split(",")

        if len(parts) != 12:
            continue

        if parts[0] != "ROUTE":
            continue

        try:

            scan = int(parts[1])

            src = int(parts[2])
            dst = int(parts[3])

            index = int(parts[4])

            elapsed = int(parts[5])

            adc = np.array(
                parts[6:12],
                dtype=float
            )

        except ValueError:

            continue

        if src != source or dst != sink:
            continue

        if not 0 <= index < 8:
            continue

        if elapsed < 0:
            continue

        if not np.all(np.isfinite(adc)):
            continue

        if np.any(adc < 0) or np.any(adc > 1023):
            continue

        if scan != active_scan:

            measurements.clear()

            active_scan = scan

        measurements[index] = (
            elapsed,
            adc
        )

        if len(measurements) == 8:

            times = np.array([
                measurements[i][0]
                for i in range(8)
            ]) / 1e6

            voltage = np.array([
                measurements[i][1]
                for i in range(8)
            ]) * VREF / ADC_LEVELS

            if np.any(np.diff(times) <= 0):

                raise ValueError(
                    "Invalid hardware timing."
                )

            hardware_reads += 1

            return times, voltage

    raise TimeoutError(
        "No complete Arduino response."
    )


# ==========================================
# WORD TO PHYSICAL ELECTRODE
# ==========================================

def encode_word(word):

    digest = hashlib.blake2s(
        word.encode("utf-8"),
        digest_size=4
    ).digest()

    return (
        int.from_bytes(digest, "little")
        % PATH_COUNT
    )


# ==========================================
# PHYSICAL OBSERVATION
# ==========================================

def observe(route):

    source, sink = PATHS[route]

    times, voltage = acquire(route)

    # Nine differential accumulation rates.

    waveforms = (
        voltage[:, :3, None]
        - voltage[:, None, 3:]
    )

    x = times - times.mean()

    y = waveforms - waveforms.mean(axis=0)

    rates = np.tensordot(
        x,
        y,
        axes=(0, 0)
    ) / max(x @ x, EPS)

    activity = float(
        np.sqrt(
            np.mean(rates ** 2)
        )
    )

    redistribution = float(
        np.linalg.norm(
            voltage[-1] - voltage[0]
        )
    )

    final = voltage[-2:].mean(axis=0)

    amps = max(
        (VREF - final[source]) / R_PULLUP,
        0.0
    )

    difference = max(
        final[source] - final[sink],
        0.0
    )

    resistance = (
        difference / amps
        if amps > EPS
        else float("inf")
    )

    route_visits[route] += 1

    route_response[route] += (
        redistribution
        - route_response[route]
    ) / route_visits[route]

    return {
        "activity": activity,
        "redistribution": redistribution,
        "resistance": resistance,
        "voltage": final,
        "rates": rates
    }


# ==========================================
# ADAPTIVE ENERGY REDIRECTION
# ==========================================

def redirect(route, response):

    source, sink = PATHS[route]

    voltage = response["voltage"]

    candidates = [
        i
        for i, (a, b) in enumerate(PATHS)
        if (a == source or b == sink)
        and i != route
    ]

    def score(index):

        a, b = PATHS[index]

        gradient = abs(
            voltage[a] - voltage[b]
        )

        exploration = (
            0.05
            / np.sqrt(route_visits[index] + 1)
        )

        return (
            gradient
            + route_response[index]
            + exploration
        )

    return max(
        candidates,
        key=score
    )


# ==========================================
# ON-DEMAND PHYSICAL ASSOCIATION
# ==========================================

def physical_measure(trigram):

    global cache_hits

    if trigram in memory:

        cache_hits += 1

        return memory[trigram]

    routes = [
        encode_word(word)
        for word in trigram
    ]

    responses = []

    for route in routes:

        responses.append(
            observe(route)
        )

    current_route = routes[-1]

    for _ in range(FEEDBACK_STEPS):

        current_route = redirect(
            current_route,
            responses[-1]
        )

        responses.append(
            observe(current_route)
        )

    activity = float(np.mean([
        r["activity"]
        for r in responses
    ]))

    redistribution = float(np.mean([
        r["redistribution"]
        for r in responses
    ]))

    resistances = [
        r["resistance"]
        for r in responses
        if np.isfinite(r["resistance"])
    ]

    resistance = (
        float(np.median(resistances))
        if resistances
        else float("inf")
    )

    # Bounded physical response score.
    # No invented measurements.

    score = (
        0.5 * activity / (1.0 + activity)

        + 0.5 * redistribution
        / (1.0 + redistribution)
    )

    result = {
        "activity": activity,
        "redistribution": redistribution,
        "resistance": resistance,
        "score": score
    }

    memory[trigram] = result

    db.execute("""
        INSERT OR REPLACE INTO physical_memory
        VALUES (?, ?, ?, ?, ?)
    """, (
        " ".join(trigram),
        activity,
        redistribution,
        resistance,
        score
    ))

    db.commit()

    return result


# ==========================================
# TRAINABLE INSTRUCTION MODEL
# ==========================================
PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIAL = [PAD, UNK, BOS, EOS]
CONTEXT = 4
PROMPT_SIZE = 32
STOP = set("the a an is are of and to in for it this that what how explain describe please".split())

def tokenize(text):
    return re.findall(r"[^\W_]+(?:['’-][^\W_]+)*|[^\w\s]", text.casefold())

def load_records(filename):

    raw = Path(filename).read_text(
        encoding="utf-8-sig"
    )

    records = []

    # Maximum instruction-response pairs.
    # Set to 0 for unlimited.
    RECORD_LIMIT = 50000000

    if Path(filename).suffix.lower() in (".json", ".jsonl"):

        if filename.lower().endswith(".jsonl"):

            data = [
                json.loads(line)
                for line in raw.splitlines()
                if line.strip()
            ]

        else:

            data = json.loads(raw)

        if isinstance(data, dict):

            data = data.get(
                "data",
                data.get("train", [data])
            )

        print(f"Dataset entries: {len(data):,}")

        if data and isinstance(data[0], dict):

            print(
                "Dataset fields:",
                list(data[0].keys())
            )

        for item in data:

            if not isinstance(item, dict):
                continue

            # ==================================
            # WIZARDLM / SHAREGPT / CHATML
            # ==================================

            conversations = item.get(
                "conversations",
                item.get("messages", [])
            )

            if isinstance(conversations, list) and conversations:

                pending = None

                for message in conversations:

                    if not isinstance(message, dict):
                        continue

                    role = str(
                        message.get(
                            "from",
                            message.get("role", "")
                        )
                    ).casefold()

                    content = message.get(
                        "value",
                        message.get("content", "")
                    )

                    if not isinstance(content, str):
                        continue

                    content = content.strip()

                    if not content:
                        continue

                    if role in ("human", "user"):

                        pending = content

                    elif role in ("gpt", "assistant", "bot"):

                        if pending:

                            records.append(
                                (pending, content)
                            )

                            pending = None

            # ==================================
            # ALPACA / INSTRUCTION FORMATS
            # ==================================

            else:

                question = item.get(
                    "instruction",
                    item.get(
                        "prompt",
                        item.get("question", "")
                    )
                )

                extra = item.get("input", "")

                answer = item.get(
                    "output",
                    item.get(
                        "response",
                        item.get(
                            "answer",
                            item.get(
                                "completion",
                                ""
                            )
                        )
                    )
                )

                if isinstance(question, str):

                    if isinstance(extra, str):

                        question = (
                            question + " " + extra
                        ).strip()

                    if isinstance(answer, str):

                        answer = answer.strip()

                        if question and answer:

                            records.append(
                                (question, answer)
                            )

            if (
                RECORD_LIMIT > 0
                and len(records) >= RECORD_LIMIT
            ):

                records = records[:RECORD_LIMIT]
                break

        mode = "instruction-response training"

    # ==========================================
    # UNSTRUCTURED TEXT
    # ==========================================

    else:

        for sentence in re.split(
            r"(?<=[.!?])\s+|\n+",
            raw
        ):

            words = [
                w for w in tokenize(sentence)
                if w.isalpha() and w not in STOP
            ]

            if len(words) < 2:
                continue

            topic = " ".join(
                dict.fromkeys(words[:5])
            )

            records.append((
                "explain " + topic,
                sentence.strip()
            ))

            if (
                RECORD_LIMIT > 0
                and len(records) >= RECORD_LIMIT
            ):
                break

        mode = "unstructured text training"

    # ==========================================
    # REMOVE DUPLICATES
    # ==========================================

    records = list(
        dict.fromkeys(records)
    )

    if not records:

        raise ValueError(
            "No usable records. Check the printed "
            "dataset fields for an unsupported format."
        )

    print(f"Training format: {mode}")
    print(f"Instruction pairs: {len(records):,}")

    print("\nSample instruction:")
    print(records[0][0][:300])

    print("\nSample response:")
    print(records[0][1][:300])

    return records, mode
class Model:
    def __init__(self, vocab, width=48, hidden=96, seed=42):
        self.vocab = vocab
        self.ids = {w:i for i,w in enumerate(vocab)}
        self.width, self.hidden = width, hidden
        self.epochs = 0
        rng = np.random.default_rng(seed)
        v = len(vocab)
        d = (CONTEXT+1)*width
        self.p = {
            "E": (rng.standard_normal((v,width))*.12).astype(np.float32),
            "W": (rng.standard_normal((d,hidden))/np.sqrt(d)).astype(np.float32),
            "b": np.zeros(hidden,np.float32),
            "O": (rng.standard_normal((hidden,v))/np.sqrt(hidden)).astype(np.float32),
            "c": np.zeros(v,np.float32),
        }
    def encode(self, text):
        return [self.ids.get(w,1) for w in tokenize(text)]
    def prompt(self, text):
        ids = self.encode(text)[:PROMPT_SIZE]
        return (ids+[0]*PROMPT_SIZE)[:PROMPT_SIZE]
    def forward(self, x, q):
        E = self.p["E"]
        mask = (q != 0).astype(np.float32)
        den = np.maximum(mask.sum(axis=1,keepdims=True),1)
        avg = (E[q]*mask[:,:,None]).sum(axis=1)/den
        z = np.concatenate((E[x].reshape(len(x),-1),avg),axis=1)
        h = np.tanh(z @ self.p["W"] + self.p["b"])
        logits = h @ self.p["O"] + self.p["c"]
        return logits, z, h, mask, den
    def batch(self, x,q,y, update=False, optimizer=None):
        logits,z,h,mask,den = self.forward(x,q)
        logits -= logits.max(axis=1,keepdims=True)
        prob=np.exp(logits); prob/=prob.sum(axis=1,keepdims=True)
        loss=float(-np.log(np.maximum(prob[np.arange(len(y)),y],1e-30)).mean())
        acc=float((prob.argmax(axis=1)==y).mean())
        if update:
            prob[np.arange(len(y)),y]-=1
            prob/=len(y)
            g={}
            g["O"]=h.T@prob; g["c"]=prob.sum(axis=0)
            dh=(prob@self.p["O"].T)*(1-h*h)
            g["W"]=z.T@dh; g["b"]=dh.sum(axis=0)
            dz=dh@self.p["W"].T
            g["E"]=np.zeros_like(self.p["E"])
            np.add.at(g["E"],x,dz[:,:CONTEXT*self.width].reshape(len(x),CONTEXT,self.width))
            np.add.at(g["E"],q,dz[:,None,CONTEXT*self.width:]*mask[:,:,None]/den[:,:,None])
            optimizer.step(g)
        return loss,acc
    def save(self, filename):
        meta=json.dumps(dict(version=1,vocab=self.vocab,width=self.width,hidden=self.hidden,epochs=self.epochs))
        tmp=str(filename)+".tmp"
        with open(tmp,"wb") as f:
            np.savez_compressed(f,meta=np.array(meta),**self.p)
        os.replace(tmp,filename)
    @classmethod
    def load(cls, filename):
        with np.load(filename,allow_pickle=False) as f:
            m=json.loads(str(f["meta"].item()))
            if m["version"]!=1 or m["vocab"][:4]!=SPECIAL: raise ValueError("Unsupported checkpoint")
            model=cls(m["vocab"],m["width"],m["hidden"])
            for k in model.p:
                a=f[k]
                if a.shape!=model.p[k].shape or not np.isfinite(a).all(): raise ValueError("Invalid weights")
                model.p[k]=a.astype(np.float32)
            model.epochs=m["epochs"]
        return model

class Adam:
    def __init__(self,p,lr):
        self.p=p; self.lr=lr; self.t=0
        self.m={k:np.zeros_like(v) for k,v in p.items()}
        self.v={k:np.zeros_like(v) for k,v in p.items()}
    def step(self,g):
        self.t+=1
        for k in g:
            a=np.clip(g[k],-5,5)
            self.m[k]=.9*self.m[k]+.1*a
            self.v[k]=.999*self.v[k]+.001*a*a
            self.p[k]-=self.lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)

def examples(model, records):
    X,Q,Y=[],[],[]
    for prompt,answer in records:
        q=model.prompt(prompt)
        history=[2]*CONTEXT
        for token in model.encode(answer)+[3]:
            X.append(history[-CONTEXT:]); Q.append(q); Y.append(token)
            history.append(token)
    return tuple(np.array(a,dtype=np.int32) for a in (X,Q,Y))

def evaluate(model,data,batch_size):
    X,Q,Y=data
    if not len(Y): return None
    loss=acc=0.
    for i in range(0,len(Y),batch_size):
        sl=slice(i,i+batch_size); n=len(Y[sl])
        l,a=model.batch(X[sl],Q[sl],Y[sl])
        loss+=l*n; acc+=a*n
    return loss/len(Y),acc/len(Y)

def train(args):
    records,mode=load_records(args.dataset)
    rng=np.random.default_rng(args.seed)
    order=rng.permutation(len(records))
    nval=max(1,int(.1*len(records))) if len(records)>=10 else 0
    training=[records[i] for i in order[nval:]]
    validation=[records[i] for i in order[:nval]]
    if args.resume:
        model=Model.load(args.model)
        print("Resuming weights; Adam state starts fresh.")
    else:
        c=Counter(w for q,a in training for w in tokenize(q+" "+a))
        vocab=SPECIAL+[w for w,_ in c.most_common(args.vocab-4) if w not in SPECIAL]
        model=Model(vocab,args.width,args.hidden,args.seed)
    data=examples(model,training); val=examples(model,validation)
    opt=Adam(model.p,args.lr)
    X,Q,Y=data
    print(f"Training: {mode} | {len(training)} records | {len(validation)} held-out | {len(Y)} target tokens | vocabulary={len(model.vocab)}",flush=True)
    # tqdm is optional for generation and for headless training.
    from contextlib import nullcontext
    tqdm = None
    if not args.no_progress:
        try:
            from tqdm import tqdm
        except ImportError:
            print("Install tqdm for progress bars: python -m pip install tqdm")

    epochs = range(args.epochs)
    outer = tqdm(epochs, desc="Training", unit="epoch", dynamic_ncols=True) if tqdm else epochs
    with (outer if tqdm else nullcontext()):
        for epoch in outer:
            idx=rng.permutation(len(Y))
            steps=range(0,len(Y),args.batch)
            batches=tqdm(steps, desc=f"Epoch {model.epochs+1}", unit="batch",
                         leave=False, dynamic_ncols=True) if tqdm else steps
            running_loss=running_acc=0.0
            seen=0
            with (batches if tqdm else nullcontext()):
                for i in batches:
                    b=idx[i:i+args.batch]
                    loss,acc=model.batch(X[b],Q[b],Y[b],True,opt)
                    seen+=len(b)
                    running_loss+=loss*len(b)
                    running_acc+=acc*len(b)
                    if tqdm:
                        batches.set_postfix(loss=f"{running_loss/seen:.4f}",
                                            acc=f"{running_acc/seen:.2%}",
                                            tokens=seen, refresh=False)
            model.epochs+=1
            l,a=evaluate(model,data,args.batch)
            v=evaluate(model,val,args.batch)
            status=f"Epoch {model.epochs:03d} | train loss={l:.4f} | next-token accuracy={a:.2%}"
            if v: status+=f" | validation loss={v[0]:.4f} | validation accuracy={v[1]:.2%}"
            model.save(args.model)
            if tqdm:
                metrics={"loss":f"{l:.4f}","acc":f"{a:.2%}"}
                if v: metrics.update(val_loss=f"{v[0]:.4f}",val_acc=f"{v[1]:.2%}")
                outer.set_postfix(metrics,refresh=False)
                tqdm.write(status+" | saved")
            else:
                print(status+" | saved",flush=True)
    print(f"Saved model: {args.model}",flush=True)

def render(tokens):
    sentence=" ".join(tokens)
    sentence=re.sub(r"\s+([,.!?;:%)])",r"\1",sentence)
    sentence=re.sub(r"([(])\s+",r"\1",sentence)
    return re.sub(r"(^|[.!?]\s+)([a-z])",lambda m:m[1]+m[2].upper(),sentence)

def generate(model,prompt,args):
    started=time.perf_counter()
    start_reads=hardware_reads
    rng=np.random.default_rng(args.seed)
    q=np.array([model.prompt(prompt)],dtype=np.int32)
    if not np.any(q>=4):
        print("No familiar prompt words in vocabulary.")
        return
    history=[2]*CONTEXT; output=[]; used=Counter()
    for _ in range(args.length):
        x=np.array([history[-CONTEXT:]],dtype=np.int32)
        logits=model.forward(x,q)[0][0].astype(float)
        logits[:3]=-np.inf
        for idx in range(3,len(logits)):
            logits[idx]-=.6*used[(history[-1],idx)]
        if len(output)<5: logits[3]=-np.inf
        ids=np.argsort(logits)[-min(args.top_k,len(logits)-3):]
        score=logits[ids].copy()
        # Existing film acts as a measured reranker, not a neural optimizer.
        if args.physical and len(output)>=2:
            for j in np.argsort(score)[-min(CANDIDATES,len(ids)):]:
                idx=int(ids[j])
                if idx==3: continue
                tri=tuple(output[-2:]+[model.vocab[idx]])
                if tri in memory or hardware_reads-start_reads+3+FEEDBACK_STEPS <= args.budget:
                    score[j]+=args.physical_weight*physical_measure(tri)["score"]
        if args.temperature==0:
            pick=int(ids[np.argmax(score)])
        else:
            score=(score-score.max())/args.temperature
            p=np.exp(score);p/=p.sum()
            pick=int(rng.choice(ids,p=p))
        if pick==3: break
        used[(history[-1],pick)]+=1
        history.append(pick);output.append(model.vocab[pick])
    if not output: print("No response generated.");return
    final=render(output)
    if final[-1] not in ".!?": final+="."
    Path(OUTPUT).write_text(final,encoding="utf-8")
    print("\nAssistant: "+final)
    print(f"Tokens={len(output)} | hardware observations={hardware_reads-start_reads} | elapsed={time.perf_counter()-started:.3f}s")
    return final

def main():
    ap=argparse.ArgumentParser(description="Train, save and load a CuO-assisted instruction model")
    ap.add_argument("mode",choices=["train","chat","generate"])
    ap.add_argument("--dataset",default="dataset.txt")
    ap.add_argument("--model",default="copper_instruct_model.npz")
    ap.add_argument("--epochs",type=int,default=2)
    ap.add_argument("--no-progress",action="store_true",help="Disable tqdm bars")
    ap.add_argument("--batch",type=int,default=512)
    ap.add_argument("--lr",type=float,default=.003)
    ap.add_argument("--vocab",type=int,default=4000)
    ap.add_argument("--width",type=int,default=48)
    ap.add_argument("--hidden",type=int,default=96)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--prompt")
    ap.add_argument("--length",type=int,default=128)
    ap.add_argument("--temperature",type=float,default=.75)
    ap.add_argument("--top-k",type=int,default=8)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--physical",action="store_true")
    ap.add_argument("--physical-weight",type=float,default=.35)
    ap.add_argument("--budget",type=int,default=40)
    args=ap.parse_args()
    if min(args.epochs,args.batch,args.width,args.hidden,args.length,args.top_k)<1 or args.vocab<5 or args.lr<=0 or args.temperature<0 or args.budget<0:
        ap.error("Invalid model parameters")
    if args.mode=="train":
        train(args);return
    model=Model.load(args.model)
    print(f"Loaded {args.model} | epochs={model.epochs} | vocabulary={len(model.vocab)}")
    if args.physical: init_physical()
    try:
        if args.mode=="generate":
            if not args.prompt: ap.error("generate requires --prompt")
            generate(model,args.prompt,args)
        else:
            while True:
                prompt=input("\nInput: ").strip()
                if prompt.lower() in ("/exit","/quit"): break
                if not prompt: continue
                try: generate(model,prompt,args)
                finally:
                    if ser is not None: send("OFF")
    except (EOFError,KeyboardInterrupt):
        pass
    finally:
        if ser is not None:
            try: send("OFF")
            except OSError: pass
            ser.close()
        if db is not None: db.close()

if __name__=="__main__":
    main()
