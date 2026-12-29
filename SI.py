#!/usr/bin/env python3
"""Generative Processual Predication (GPP) — original experimental text solver.
Python 3.10+. Standard library only. Not a fact checker or general reasoning oracle.
Train an SQLite corpus model, then use retrieval, interpolated n-grams, bounded
arithmetic, and score-monotonic whole-answer revision.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
import operator
from pathlib import Path
import random
import re
import sqlite3
import sys
import tempfile
import time

BOS, EOS = "<BOS>", "<EOS>"
TOKEN = re.compile(r"[\w]+(?:['’][\w]+)*|[^\w\s]", re.UNICODE)
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
STOP = set("a an the and or of in to is are was were be been it this that these those for on at with from by as what which who why how can could should would do does did you your i me my we our please explain about".split())


def tokens(s):
    return [x.lower() for x in TOKEN.findall(s)]

def terms(s):
    return {x.lower() for x in WORDS.findall(s) if x.lower() not in STOP and len(x) > 1}

def sentences(s):
    s = re.sub(r"\s+", " ", s).strip()
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", s) if x.strip()]

def render(ts):
    s = " ".join(ts).strip()
    s = re.sub(r"\s+([.,;:!?%\)\]])", r"\1", s)
    s = re.sub(r"([\(\[])\s+", r"\1", s)
    s = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m[1]+m[2].upper(), s)
    return s

def text_value(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(text_value(v) for v in value if isinstance(v, (str, dict)))
    if isinstance(value, dict):
        return text_value(value.get("text", value.get("content", value.get("value", ""))))
    return ""

def pairs(obj):
    """Extract Alpaca, ShareGPT, WizardLM, chat messages, or plain text."""
    if isinstance(obj, str):
        if obj.strip():
            yield "", obj.strip()
        return
    if isinstance(obj, list):
        for x in obj:
            yield from pairs(x)
        return
    if not isinstance(obj, dict):
        return
    for key in ("conversation", "conversations", "messages", "dialogue"):
        conv = obj.get(key)
        if isinstance(conv, list):
            history = []
            for j, turn in enumerate(conv):
                if isinstance(turn, str):
                    role, content = ("user" if j % 2 == 0 else "assistant"), turn
                elif isinstance(turn, dict):
                    role = str(turn.get("role", turn.get("from", turn.get("speaker", "")))).lower()
                    content = text_value(turn.get("content", turn.get("value", turn.get("text", ""))))
                    if not role:
                        role = "user" if j % 2 == 0 else "assistant"
                else:
                    continue
                if not content:
                    continue
                if role in ("human", "user", "instruction", "prompter"):
                    history.append(content)
                elif role in ("assistant", "gpt", "bot", "model", "chatgpt"):
                    if history:
                        yield "\n".join(history[-3:]), content
                    history.append(content)
            return
    q = text_value(obj.get("instruction") or obj.get("prompt") or obj.get("question"))
    inp = text_value(obj.get("input"))
    a = text_value(obj.get("output") or obj.get("response") or obj.get("answer") or obj.get("completion"))
    if a:
        yield "\n".join(x for x in (q, inp) if x), a
        return
    for key in ("data", "records", "examples", "train"):
        if isinstance(obj.get(key), list):
            yield from pairs(obj[key])
            return
    a = text_value(obj.get("text"))
    if a:
        yield "", a

def stream_array(f):
    """Incrementally parse a top-level JSON array, one record at a time."""
    dec = json.JSONDecoder()
    buf, pos, eof = "", 0, False
    def refill():
        nonlocal buf, pos, eof
        buf = buf[pos:]
        pos = 0
        block = f.read(65536)
        eof = not block
        buf += block
    def space():
        nonlocal pos
        while True:
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if pos < len(buf) or eof:
                return
            refill()
    refill()
    space()
    if pos >= len(buf) or buf[pos] != "[":
        raise ValueError("Expected a JSON array")
    pos += 1
    space()
    if pos < len(buf) and buf[pos] == "]":
        return
    while True:
        space()
        while True:
            try:
                value, end = dec.raw_decode(buf, pos)
                pos = end
                break
            except json.JSONDecodeError:
                if eof:
                    raise
                refill()
        yield value
        space()
        if pos >= len(buf):
            raise ValueError("Unterminated JSON array")
        char = buf[pos]
        pos += 1
        if char == "]":
            return
        if char != ",":
            raise ValueError("Expected comma in JSON array")

def raw_records(path):
    """Read JSON arrays incrementally, JSONL line by line, or plain text."""
    with open(path, encoding="utf-8-sig") as f:
        ext = Path(path).suffix.lower()
        if ext in (".jsonl", ".ndjson"):
            for number, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as e:
                        raise ValueError(f"Malformed JSONL line {number}: {e}") from e
        elif ext == ".json":
            first = next((c for c in iter(lambda: f.read(1), "") if not c.isspace()), "")
            f.seek(0)
            if first == "[":
                yield from stream_array(f)
            else:
                yield json.load(f)
        else:
            for line in f:
                if line.strip():
                    yield line.strip()


def records(path):
    """Compatibility loader for WizardLM, ShareGPT and other formats."""
    for obj in raw_records(path):
        yield from pairs(obj)


def alpaca_pairs(obj):
    """Accept Alpaca instruction/input/output records, including wrapped lists."""
    if isinstance(obj, list):
        for entry in obj:
            yield from alpaca_pairs(entry)
        return
    if not isinstance(obj, dict):
        return
    if "instruction" in obj and "output" in obj:
        instruction = text_value(obj["instruction"])
        context = text_value(obj.get("input", ""))
        answer = text_value(obj["output"])
        if instruction and answer:
            prompt = instruction
            if context:
                prompt += "\n" + context
            yield prompt, answer
        return
    for key in ("data", "records", "examples", "train"):
        if isinstance(obj.get(key), list):
            yield from alpaca_pairs(obj[key])
            return


def load_alpaca(path="alpaca_data.json"):
    """Stream local Alpaca pairs, never substitute demonstration data."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Alpaca dataset not found: {path}. "
            "Place alpaca_data.json in the current directory or supply --data PATH."
        )
    if path.suffix.lower() not in (".json", ".jsonl", ".ndjson"):
        raise ValueError("Alpaca dataset must be JSON, JSONL or NDJSON.")
    loaded = 0
    for obj in raw_records(path):
        for prompt, answer in alpaca_pairs(obj):
            loaded += 1
            yield prompt, answer
    if not loaded:
        raise ValueError(
            "No usable Alpaca instruction/output pairs found. "
            "For a different dataset structure, try --format auto."
        )

def overlap(a, b):
    return len(a & b) / max(1, len(a | b))

@dataclass(frozen=True)
class Source:
    id: int
    question: str
    answer: str

@dataclass
class Candidate:
    text: str
    origin: str
    source_ids: tuple[int, ...] = ()

@dataclass
class Evaluation:
    candidate: Candidate
    total: float
    metrics: dict = field(default_factory=dict)

class Corpus:
    def __init__(self, db):
        self.db = sqlite3.connect(db)
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.execute("PRAGMA cache_size=-32768")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS gram(n INTEGER, ctx TEXT, tok TEXT, c INTEGER,
            PRIMARY KEY(n,ctx,tok)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS doc(id INTEGER PRIMARY KEY, question TEXT, answer TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(question, answer);
        """)
        self.db.commit()

    def close(self):
        self.db.close()

    @property
    def order(self):
        row = self.db.execute("SELECT v FROM meta WHERE k='order'").fetchone()
        return int(row[0]) if row else 0

    def train(self, data, order=5, limit=0, batch_limit=150000):
        if not 1 <= order <= 10:
            raise ValueError("Order must be 1–10")
        if self.order or self.db.execute("SELECT 1 FROM doc LIMIT 1").fetchone():
            raise ValueError("Database already contains a model; choose a new database filename.")
        cache = Counter()
        docs = []
        count = 0
        start = time.monotonic()
        def flush():
            self.db.executemany(
                "INSERT INTO gram VALUES(?,?,?,?) ON CONFLICT(n,ctx,tok) DO UPDATE SET c=c+excluded.c",
                ((n, ctx, t, c) for (n, ctx, t), c in cache.items()))
            self.db.executemany("INSERT INTO doc VALUES(?,?,?)", docs)
            self.db.executemany("INSERT INTO search(rowid,question,answer) VALUES(?,?,?)", docs)
            cache.clear()
            docs.clear()
        try:
            self.db.execute("BEGIN")
            for q, a in data:
                if not a.strip():
                    continue
                count += 1
                docs.append((count, q, a))
                # Every answer has an explicit beginning and end; no cross-record leakage.
                seq = [BOS]*(order-1) + tokens(a) + [EOS]
                for i in range(order-1, len(seq)):
                    for n in range(1, order+1):
                        ctx = " ".join(seq[i-n+1:i]) if n > 1 else ""
                        cache[(n, ctx, seq[i])] += 1
                if len(cache) >= batch_limit or len(docs) >= 500:
                    flush()
                if count % 1000 == 0:
                    print(f"Indexed {count:,} records | {count/max(.001,time.monotonic()-start):.1f}/s", file=sys.stderr)
                if limit and count >= limit:
                    break
            if not count:
                raise ValueError("No usable records. Check dataset format.")
            flush()
            self.db.execute("INSERT INTO meta VALUES('order',?)", (str(order),))
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.stats.cache_clear()
        self.count.cache_clear()
        return count

    @lru_cache(maxsize=16000)
    def stats(self, n, ctx):
        total, distinct = self.db.execute(
            "SELECT COALESCE(SUM(c),0),COUNT(*) FROM gram WHERE n=? AND ctx=?", (n, ctx)).fetchone()
        top = self.db.execute(
            "SELECT tok,c FROM gram WHERE n=? AND ctx=? ORDER BY c DESC,tok LIMIT 48", (n,ctx)).fetchall()
        return total, distinct, dict(top)

    @lru_cache(maxsize=50000)
    def count(self, n, ctx, t):
        row = self.db.execute("SELECT c FROM gram WHERE n=? AND ctx=? AND tok=?", (n,ctx,t)).fetchone()
        return row[0] if row else 0

    def levels(self, hist):
        entries = []
        for n in range(1, min(self.order, len(hist)+1)+1):
            ctx = " ".join(hist[-(n-1):]) if n > 1 else ""
            total, distinct, top = self.stats(n, ctx)
            if total:
                # Reliability discounts sparse contexts; higher orders are otherwise favored.
                weight = n*n * total/(total+4*distinct)
                entries.append((n,ctx,total,weight,top))
        return entries

    def probability(self, hist, t, levels=None):
        ls = self.levels(hist) if levels is None else levels
        den = sum(x[3] for x in ls)
        if not den:
            return 1e-12
        p = sum(w * (top[t] if t in top else self.count(n,ctx,t))/total
                for n,ctx,total,w,top in ls)/den
        return max(p, 1e-12)

    def likelihood(self, answer):
        ts = tokens(answer)
        if not ts:
            return 0.0
        hist = [BOS]*(self.order-1)
        loss = 0.0
        # Bounded evaluation for very long retrieved documents.
        for t in ts[:350]:
            loss -= math.log(self.probability(hist,t))
            hist.append(t)
        return math.exp(-loss/min(len(ts),350))

    def retrieve(self, problem, k=7):
        words = sorted(terms(problem), key=lambda x: (-len(x),x))[:32]
        if not words:
            return []
        query = " OR ".join('"'+w.replace('"','""')+'"' for w in words)
        rows = self.db.execute("""
            SELECT d.id,d.question,d.answer FROM search JOIN doc d ON search.rowid=d.id
            WHERE search MATCH ? ORDER BY bm25(search, 2.0, 1.0) LIMIT ?
        """, (query,k)).fetchall()
        return [Source(*r) for r in rows]

    def generate(self, problem, rng, length=100, temperature=.8, prefix=""):
        hint = terms(problem)
        hist = [BOS]*(self.order-1) + tokens(prefix)
        out = tokens(prefix)
        for _ in range(max(0,length-len(out))):
            ls = self.levels(hist)
            choices = set().union(*(set(x[4]) for x in ls)) if ls else set()
            choices.discard(BOS)
            if len(out) < 10:
                choices.discard(EOS)
            if not choices:
                break
            ranked = []
            for t in sorted(choices):
                p = self.probability(hist,t,ls)
                # Relevance bonus, not a claim of truth.
                if t in hint:
                    p *= 1.65
                if t not in (EOS,".",",",";",":") and out[-12:].count(t) >= 3:
                    p *= .12
                if len(out)>=3 and t == out[-1] == out[-2]:
                    p *= .02
                ranked.append((t,p))
            ranked.sort(key=lambda x: (-x[1],x[0]))
            pool = ranked[:24]
            t = rng.choices([x[0] for x in pool],
                            weights=[x[1]**(1/max(.1,temperature)) for x in pool])[0]
            if t == EOS:
                break
            out.append(t)
            hist.append(t)
        result = render(out)
        if result and result[-1] not in ".!?":
            # Prefer a naturally closed sentence instead of fabricating a conclusion.
            j=max(result.rfind("."),result.rfind("!"),result.rfind("?"))
            if j >= 20:
                result=result[:j+1]
        return result

# Restricted arithmetic parser, no eval or arbitrary code execution.
OPS = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
       ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,
       ast.Mod:operator.mod,ast.Pow:operator.pow}
def arithmetic(problem):
    s = problem.strip().rstrip("?").strip()
    s = re.sub(r"^(?:calculate|compute|evaluate|what is|solve)\s+", "", s, flags=re.I)
    s = s.replace("×","*").replace("÷","/").replace("^","**")
    if not re.fullmatch(r"[\d\s+*/%().\-]+",s) or len(s)>150:
        return None
    try:
        tree = ast.parse(s,mode="eval")
        if sum(1 for _ in ast.walk(tree))>80:
            return None
        def visit(n):
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):
                r=n.value
            elif isinstance(n,ast.UnaryOp) and type(n.op) in (ast.UAdd,ast.USub):
                r=visit(n.operand)*(1 if isinstance(n.op,ast.UAdd) else -1)
            elif isinstance(n,ast.BinOp) and type(n.op) in OPS:
                a,b=visit(n.left),visit(n.right)
                if isinstance(n.op,ast.Pow) and abs(b)>100:
                    raise ValueError("Exponent too large")
                r=OPS[type(n.op)](a,b)
            else:
                raise ValueError("Unsupported expression")
            if type(r) not in (int,float) or abs(r)>1e100 or not math.isfinite(r):
                raise ValueError("Result outside numeric bounds")
            return r
        value=visit(tree.body)
        return f"{s} = {value}"
    except (SyntaxError, ValueError, ArithmeticError, TypeError):
        return None

class Solver:
    def __init__(self, corpus, seed=42, width=8, revisions=5, max_tokens=140, temperature=.8):
        self.corpus=corpus
        self.rng=random.Random(seed)
        self.width=max(2,width)
        self.revisions=max(0,revisions)
        self.max_tokens=max(20,max_tokens)
        self.temperature=temperature

    def source_units(self, sources):
        units=[]
        for d in sources:
            for s in sentences(d.answer)[:30]:
                if 5<=len(tokens(s))<=100:
                    units.append((s,d.id,terms(s)))
        return units

    def evaluate(self, candidate, problem, units, sources):
        a=candidate.text
        ss=sentences(a)
        q=terms(problem)
        at=terms(a)
        cover=len(q&at)/max(1,len(q))
        support=[]
        for s in ss:
            st=terms(s)
            support.append(max((len(st&u)/max(1,len(st)) for _,_,u in units),default=0))
        ground=sum(support)/max(1,len(support))
        affinity={d.id: len(q&terms(d.question))/max(1,len(q)) for d in sources}
        relevant_support=[]
        for s in ss:
            st=terms(s)
            relevant_support.append(max((len(st&u)/max(1,len(st)) * affinity.get(sid,0)
                                         for _,sid,u in units),default=0))
        relevance=sum(relevant_support)/max(1,len(relevant_support))
        repeat=0.0
        for i,s in enumerate(ss):
            repeat+=max((overlap(terms(s),terms(other)) for other in ss[:i]),default=0)
        repeat/=max(1,len(ss)-1)
        transition=sum(min(1., 3*overlap(terms(x),terms(y))) for x,y in zip(ss,ss[1:]))/max(1,len(ss)-1) if len(ss)>1 else .5
        end=float(bool(a and a[-1] in ".!?"))
        n=len(tokens(a))
        length=min(1,n/25)*min(1,self.max_tokens/max(1,n))
        # Surface-level consistency: overlap of positive/negative statements, not logical entailment.
        neg={"not","never","no","cannot","n't"}
        conflict=0.0
        for i,s in enumerate(ss):
            for y in ss[:i]:
                sx,sy=set(tokens(s)),set(tokens(y))
                if bool(sx&neg)!=bool(sy&neg) and overlap(sx-neg,sy-neg)>.70:
                    conflict+=1
        conflict=min(1,conflict/max(1,len(ss)))
        likelihood=self.corpus.likelihood(a)
        metrics={"exterior_probability":likelihood,"topic_coverage":cover,
                 "lexical_support":ground,"source_question_relevance":relevance,"transition":transition,
                 "completion":end,"length_fit":length,
                 "redundancy":repeat,"possible_conflict":conflict}
        total=.10*likelihood+.23*cover+.20*ground+.25*relevance+.07*transition+.05*end+.10*length-.20*repeat-.30*conflict
        return Evaluation(candidate,total,metrics)

    def revise(self, current, problem, units, sources):
        a=current.text
        ss=sentences(a)
        missing=terms(problem)-terms(a)
        ranked=sorted(units,key=lambda u:(len(u[2]&missing),len(u[2]&terms(problem)),overlap(u[2],terms(a))),reverse=True)
        # Add a relevant, nonduplicate sentence; or replace one weak sentence.
        for s,sid,st in ranked[:self.width]:
            if not st or max((overlap(st,terms(x)) for x in ss),default=0)>.78:
                continue
            if not (st&terms(problem) or st&terms(a)):
                continue
            ids=tuple(sorted(set(current.source_ids+(sid,))))
            if len(tokens(a+" "+s))<=self.max_tokens:
                yield Candidate(a+" "+s,"evidence-merge",ids)
                # Insert where neighboring sentences share the most vocabulary.
                if len(ss)>1:
                    j=max(range(len(ss)+1),key=lambda i:
                          (overlap(st,terms(ss[i-1])) if i else 0)+
                          (overlap(st,terms(ss[i])) if i<len(ss) else 0))
                    yield Candidate(" ".join(ss[:j]+[s]+ss[j:]),"evidence-insert",ids)
            if len(ss)>1:
                weakest=min(range(len(ss)),key=lambda i:len(terms(ss[i])&terms(problem)))
                revised=" ".join(ss[:weakest]+[s]+ss[weakest+1:])
                if len(tokens(revised))<=self.max_tokens:
                    yield Candidate(revised,"sentence-replacement",ids)
        if len(ss)>1:
            for i in range(len(ss)):
                yield Candidate(" ".join(ss[:i]+ss[i+1:]),"deductive-pruning",current.source_ids)
        # Whole-solution regeneration, including a continuation from the existing first sentence.
        for i in range(2):
            prefix=ss[0] if i and ss and len(tokens(ss[0]))<self.max_tokens//2 else ""
            generated=self.corpus.generate(problem,self.rng,self.max_tokens,self.temperature,prefix)
            if generated:
                yield Candidate(generated,"generative-revision",current.source_ids if prefix else ())

    def solve(self, problem):
        math_result=arithmetic(problem)
        if math_result:
            return {"answer": math_result,"method":"bounded-arithmetic","trace":[],"metrics":{},"sources":[],"status":"computed"}
        sources=self.corpus.retrieve(problem)
        units=self.source_units(sources)
        q=terms(problem)
        candidates=[]
        for d in sources:
            keep=[]
            for s in sentences(d.answer):
                if len(tokens(" ".join(keep+[s])))>self.max_tokens: break
                keep.append(s)
            if keep:
                candidates.append(Candidate(" ".join(keep),"retrieval",(d.id,)))
        for _ in range(self.width):
            a=self.corpus.generate(problem,self.rng,self.max_tokens,self.temperature)
            if a:
                candidates.append(Candidate(a,"ngram-generation"))
        if not candidates:
            return {"answer":"No candidate could be constructed.","method":"abstain","trace":[],"metrics":{},"sources":[],"status":"insufficient"}
        # Without useful corpus overlap, avoid presenting random text as an answer.
        if not sources or not any(terms(d.question+" "+d.answer)&q for d in sources):
            return {"answer":"The indexed dataset does not contain enough relevant context to answer this reliably.","method":"abstain","trace":[],"metrics":{},"sources":[],"status":"insufficient"}
        seen=set()
        def rank(cands):
            results=[]
            for c in cands:
                key=c.text.casefold()
                if key in seen or not c.text.strip(): continue
                seen.add(key)
                results.append(self.evaluate(c,problem,units,sources))
            return sorted(results,key=lambda r:r.total,reverse=True)[:self.width]
        beam=rank(candidates)
        best=beam[0]
        trace=[{"round":0,"score":round(best.total,6),"method":best.candidate.origin,"delta":0.0}]
        for step in range(1,self.revisions+1):
            new=rank(c for parent in beam[:min(3,len(beam))]
                     for c in self.revise(parent.candidate,problem,units,sources))
            if not new:
                break
            merged=sorted(beam+new,key=lambda r:r.total,reverse=True)[:self.width]
            gain=merged[0].total-best.total
            beam=merged
            if gain<=1e-6:
                trace.append({"round":step,"score":round(best.total,6),"method":"converged","delta":0.0})
                break
            best=beam[0]
            trace.append({"round":step,"score":round(best.total,6),"method":best.candidate.origin,"delta":round(gain,6)})
        # Evidence references are actual retrieved text, not verification of its truth.
        matches=[]
        for s in sentences(best.candidate.text):
            st=terms(s)
            if not st: continue
            score,sid,excerpt=max(((len(st&u)/len(st),i,p) for p,i,u in units),default=(0,0,""))
            if score>=.65:
                matches.append({"sentence":s,"source_id":sid,"excerpt":excerpt,"lexical_overlap":round(score,3)})
        status="dataset-supported draft" if best.metrics["lexical_support"]>=.8 else "partly supported draft"
        if best.metrics["possible_conflict"]>0:
            status="unresolved possible conflict"
        return {"answer":best.candidate.text,"method":best.candidate.origin,
                "score":round(best.total,6),"metrics":{k:round(v,6) for k,v in best.metrics.items()},
                "trace":trace,"sources":matches,"status":status,
                "note":"Corpus overlap is not independent fact-checking; coherence and conflict scores are heuristics."}

def display(result, trace=False, show_sources=False, as_json=False):
    if as_json:
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    print("\n"+result["answer"])
    print(f"\n[{result['status']}] {result['method']}")
    if "score" in result: print(f"Objective: {result['score']:.4f}")
    if trace:
        for r in result["trace"]:
            print(f"  Round {r['round']:02d} | objective {r['score']:.6f} | change {r['delta']:+.6f} | {r['method']}")
        for k,v in result["metrics"].items(): print(f"  {k}: {v:.4f}")
    if show_sources:
        for row in result["sources"]:
            print(f"  Record #{row['source_id']} | overlap={row['lexical_overlap']:.3f}: {row['excerpt']}")
    if result.get("note"): print(result["note"])
    print()

def selftest():
    # Synthetic test fixtures are never used for normal model training.
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        data = [
            {"instruction": "How can generative revision reduce fragmentation?",
             "input": "", "output": "Start with a complete candidate answer. Detect redundant sentences and retrieve supporting passages. Recheck the whole answer after each revision."},
            {"instruction": "Summarize the notes.", "input": "Solar energy and storage",
             "output": "Solar panels generate electricity from sunlight. Batteries store electricity for later use."},
            {"instruction": "Explain interpolation.", "input": "",
             "output": "Interpolation combines several estimates into a weighted result."},
            {"instruction": "", "input": "", "output": "Invalid record"},
        ]
        dataset = p / "alpaca_data.json"
        dataset.write_text(json.dumps(data), encoding="utf-8")
        parsed = list(load_alpaca(dataset))
        assert len(parsed) == 3
        assert parsed[1][0] == "Summarize the notes.\nSolar energy and storage"
        jsonl = p / "alpaca_data.jsonl"
        jsonl.write_text("\n".join(json.dumps(row) for row in data), encoding="utf-8")
        assert list(load_alpaca(jsonl)) == parsed
        wrapped = p / "wrapped.json"
        wrapped.write_text(json.dumps({"train": data}), encoding="utf-8")
        assert list(load_alpaca(wrapped)) == parsed
        try:
            list(load_alpaca(p / "missing.json"))
            raise AssertionError("Missing file should fail")
        except FileNotFoundError:
            pass
        invalid = p / "invalid.json"
        invalid.write_text('[{"question":"wrong schema"}]', encoding="utf-8")
        try:
            list(load_alpaca(invalid))
            raise AssertionError("Invalid format should fail")
        except ValueError:
            pass
        db = Corpus(p / "test.sqlite")
        assert db.train(load_alpaca(dataset), order=5) == 3
        assert db.order == 5
        assert db.retrieve("generative revision reduce fragmentation")
        assert arithmetic("Calculate (12 + 4) * 3") == "(12 + 4) * 3 = 48"
        assert arithmetic("2 ** 9999") is None
        assert arithmetic("__import__('os')") is None
        solver = Solver(db, seed=42, width=4, revisions=3, max_tokens=90)
        result = solver.solve("How can generative revision reduce fragmentation?")
        assert result["answer"] and result["trace"]
        assert all(b["score"] >= a["score"] for a, b in zip(result["trace"], result["trace"][1:]))
        assert solver.solve("zzyzxquux")["status"] == "insufficient"
        db.close()
        display(result, True, True)
        print("SELF-TEST PASSED: Alpaca JSON/JSONL, wrapped data, input preservation, missing/invalid data errors, retrieval, arithmetic, revision, abstention.")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    tr=sub.add_parser("train")
    tr.add_argument("--db",default="gpp_alpaca.sqlite")
    tr.add_argument("--data", default="alpaca_data.json", help="Local dataset path (default: alpaca_data.json).")
    tr.add_argument("--format", choices=("alpaca", "auto"), default="alpaca", help="Alpaca instruction/input/output by default; auto enables older supported schemas.")
    tr.add_argument("--order",type=int,default=5)
    tr.add_argument("--limit",type=int,default=0,help="Limit training records; zero means all.")
    for mode in ("chat","solve"):
        p=sub.add_parser(mode)
        p.add_argument("--db",default="gpp_alpaca.sqlite")
        p.add_argument("--width",type=int,default=8)
        p.add_argument("--revisions",type=int,default=5)
        p.add_argument("--max-tokens",type=int,default=140)
        p.add_argument("--temperature",type=float,default=.8)
        p.add_argument("--seed",type=int,default=42)
        p.add_argument("--trace",action="store_true")
        p.add_argument("--sources",action="store_true")
        p.add_argument("--json",action="store_true")
        if mode=="solve": p.add_argument("problem")
    sub.add_parser("selftest")
    a=ap.parse_args()
    if a.command=="selftest":
        selftest(); return
    if a.command=="train":
        if a.limit<0: ap.error("--limit must be nonnegative")
        if not Path(a.data).is_file():
            ap.error(f"Dataset not found: {a.data}. Supply --data PATH.")
        db=Corpus(a.db)
        try:
            loader = load_alpaca if a.format == "alpaca" else records
            print(f"Loading {a.format} dataset: {a.data}", flush=True)
            count=db.train(loader(a.data),a.order,a.limit)
            print(f"Trained {count:,} records | orders 1–{a.order} | {a.db}")
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        finally: db.close()
        return
    if not Path(a.db).is_file(): ap.error("Database missing. Run train first.")
    if not (2<=a.width<=64 and 0<=a.revisions<=50 and 20<=a.max_tokens<=1024 and .1<=a.temperature<=5):
        ap.error("Use width 2–64, revisions 0–50, max-tokens 20–1024 and temperature 0.1–5.")
    db=Corpus(a.db)
    try:
        if not db.order: ap.error("Empty model. Run train first.")
        solver=Solver(db,a.seed,a.width,a.revisions,a.max_tokens,a.temperature)
        if a.command=="solve":
            display(solver.solve(a.problem),a.trace,a.sources,a.json)
        else:
            print(f"GPP | n-gram orders 1–{db.order} | /exit to quit")
            while True:
                try: question=input("YOU: ").strip()
                except (EOFError,KeyboardInterrupt): print(); break
                if question.lower() in ("/exit","/quit"): break
                if question: display(solver.solve(question),a.trace,a.sources,a.json)
    finally: db.close()

if __name__=="__main__":
    main()
