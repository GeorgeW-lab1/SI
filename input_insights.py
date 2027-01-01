"""Dataset-grounded concept and spatial insight retrieval for whole inputs.

Only observed PREVIOUS inputs supply contextual insight features. Target
messages remain separate output classes.
"""
from collections import Counter, defaultdict
import json
import re
from pathlib import Path

from review_neural import tokenize
from spatial_reasoning import FUNCTION_ROLE
from word_reasoning import canonical, GRAMMAR, SEMANTIC

STOP=set("a an the and or of to in on at from by for with as it is was are be been i you he she we they me my your this that these those what which how why who when where can could would should will do does did please show explain tell make give use get help me".split())
WORD=re.compile(r"\w+(?:['’]\w+)*\Z",re.UNICODE)
ROLES=GRAMMAR|SEMANTIC
FILES={"verbs.txt":"desverb","adj.txt":"desadj","adjpeople.txt":"desadjp","adv.txt":"desadv",
       "advtime.txt":"desadvtime","prep.txt":"desprep","qualities.txt":"desqualities",
       "names.txt":"who","objects.txt":"what","actions.txt":"desverb","descriptions.txt":"desadj",
       "bridges.txt":"bridge","places.txt":"where","time.txt":"when","reason.txt":"why",
       "emotion.txt":"feel","Numbers.txt":"count","concept.txt":"concept","Command.txt":"command"}


def normal(text):
    return " ".join(text.casefold().split())


def concepts(text):
    return {w for w in tokenize(text) if WORD.fullmatch(w) and w not in STOP and not w.isdecimal() and len(w)>1}


def jaccard(a,b):
    return len(a&b)/len(a|b) if a|b else 0.


class InsightIndex:
    def __init__(self,category_dir=None):
        self.corpus=set()
        self.contexts=set()
        self.annotations={}
        self.lexicon=defaultdict(set)
        base=Path(category_dir) if category_dir else Path(__file__).resolve().parent
        for name,role in FILES.items():
            path=base/name
            if path.is_file():
                for line in path.read_text(encoding="utf-8-sig",errors="replace").splitlines():
                    if line.strip(): self.lexicon[line.strip().casefold()].add(role)
        self.neighbours={}
        self.postings=defaultdict(set)
        self.cache={}

    def register(self,contexts,corpus=False):
        new={normal(a) for a in contexts if a.strip()}
        self.contexts.update(new)
        if corpus and new-self.corpus:
            self.corpus.update(new)
            self._rebuild_associations()
        for ctx in new:
            for w in concepts(ctx):
                self.postings[w].add(ctx)
        self.cache.clear()

    def _rebuild_associations(self):
        # Distinct previous-input documents count once, regardless of
        # duplicate review rows or repeated import.
        counts=defaultdict(Counter)
        for ctx in self.corpus:
            tokens=tokenize(ctx)
            useful=concepts(ctx)
            pairs=set()
            for i,a in enumerate(tokens):
                if a not in useful: continue
                for b in tokens[i+1:i+5]:
                    if b in useful and a!=b:
                        pairs.add(tuple(sorted((a,b))))
            for a,b in pairs:
                counts[a][b]+=1; counts[b][a]+=1
        # Require repeated cooccurrence evidence to prevent a single
        # arbitrary sentence becoming a universal semantic association.
        self.neighbours={a:tuple((b,n) for b,n in sorted(c.items(),key=lambda x:(-x[1],x[0]))[:12] if n>=2)
                         for a,c in counts.items()}

    def read_annotations(self,path,allowed):
        """Import genuine review/discovery structure from predecessor rows.

        Unaccepted candidate categories remain hypotheses; they never become
        accepted roles or property evidence. Future target rows are excluded
        unless those rows also occur as observed predecessor inputs.
        """
        file=Path(path)
        if file.suffix.lower()==".txt": return 0
        allowed={normal(a) for a in allowed}
        total=0
        with file.open(encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip(): continue
                row=json.loads(line)
                text=row.get("previous_input",row.get("input",row.get("sentence")))
                if not isinstance(text,str): continue
                ctx=normal(text)
                if ctx not in allowed: continue
                spatial=row.get("spatial_structure") or {}
                props=row.get("deduced_properties") or {}
                cats=row.get("categories") or []
                candidates=row.get("candidates") or []
                if not (spatial or props or candidates or cats): continue
                ann=self.annotations.setdefault(ctx,{"relations":set(),"deduced":set(),"roles":defaultdict(set),"hypotheses":set(),"analogs":set()})
                i=row.get("token_index")
                nodes=spatial.get("nodes",[]) if isinstance(spatial,dict) else []
                for node in nodes:
                    if not isinstance(node,dict): continue
                    offset=node.get("x")
                    if isinstance(offset,int) and offset!=0:
                        for role in node.get("roles",[]):
                            if isinstance(role,str):
                                ann["relations"].add(f"offset:{offset:+d}|role:{role}")
                if row.get("status")=="inferred":
                    valid={canonical(c) for c in cats if isinstance(c,str) and canonical(c) in ROLES}
                    if isinstance(i,int) and 0<=i<len(tokenize(ctx)):
                        ann["roles"][i].update(valid)
                    if isinstance(props,dict):
                        for category,entry in props.items():
                            if canonical(category) in valid and isinstance(entry,dict):
                                for value in entry.get("property_intersection",[]):
                                    if isinstance(value,str):
                                        ann["deduced"].add(value)
                                # Witness words are structural analogs, not
                                # established synonyms. Keep the link attached
                                # to this observed predecessor context.
                                for witness in entry.get("witnesses",[]):
                                    if isinstance(witness,str):
                                        for word in concepts(witness):
                                            ann["analogs"].add(word)
                                            self.postings[word].add(ctx)
                else:
                    for candidate in candidates:
                        if isinstance(candidate,dict) and isinstance(candidate.get("category"),str):
                            ann["hypotheses"].add(canonical(candidate["category"]))
                total+=1
        self.cache.clear()
        return total

    def profile(self,ctx):
        ctx=normal(ctx)
        if ctx in self.cache: return self.cache[ctx]
        words=tokenize(ctx)
        core=concepts(ctx)
        expanded={b for a in core for b,_ in self.neighbours.get(a,())}
        ann=self.annotations.get(ctx,{})
        roles=[]
        position=set()
        relations=set(ann.get("relations",()))
        for i,w in enumerate(words):
            row=set(self.lexicon.get(w,()))
            if w in FUNCTION_ROLE: row={FUNCTION_ROLE[w]}
            if i in ann.get("roles",{}): row.update(ann["roles"][i])
            roles.append(row)
            for r in row:
                position.add(f"bin:{min(3,4*i//max(1,len(words)))}|role:{r}")
        # Actual relative token geometry, not a bag of category labels.
        for i,row in enumerate(roles):
            if not row: continue
            for j in range(max(0,i-2),min(len(roles),i+3)):
                if j==i: continue
                for r in roles[j]:
                    relations.add(f"offset:{j-i:+d}|role:{r}")
        result={"core":core,"expanded":expanded,"position":position,
                "relations":relations,"deduced":set(ann.get("deduced",())),
                "hypotheses":set(ann.get("hypotheses",())),
                "analogs":set(ann.get("analogs",()))}
        # Cache only training contexts, not arbitrary typed prompts.
        if ctx in self.contexts: self.cache[ctx]=result
        return result

    def features(self,ctx):
        p=self.profile(ctx)
        # Bounded channels supplement, not replace, original full-input trigrams.
        return [("insight",kind,value) for kind in ("core","expanded","position","relations","deduced","analogs")
                for value in sorted(p[kind])[:64]]

    def compare(self,query,reference):
        a,b=self.profile(query),self.profile(reference)
        common=a["core"]&b["core"]
        bridges=(a["core"]&b["expanded"])|(b["core"]&a["expanded"])|(a["expanded"]&b["expanded"])
        lexical=jaccard(a["core"],b["core"])
        association=jaccard(a["core"]|a["expanded"],b["core"]|b["expanded"])
        role=(jaccard(a["position"],b["position"])+jaccard(a["relations"],b["relations"]))/2
        # Deduced properties add evidence only when observed geometry supports
        # them in the query (and never from unaccepted review hypotheses).
        verified=a["relations"]&b["deduced"]
        property_score=len(verified)/len(b["deduced"]) if b["deduced"] else 0.
        analog_matches=(a["core"]&b["analogs"])|(b["core"]&a["analogs"])
        insight=min(1.,.50*lexical+.25*association+.15*role+.10*property_score+.10*bool(analog_matches))
        eligible=bool(common or bridges or analog_matches) and insight>=.10
        return {"score":float(insight),"eligible":eligible,
                "shared_concepts":sorted(common),"association_bridges":sorted(bridges),
                "shared_spatial_relations":sorted(a["relations"]&b["relations"])[:16],
                "structural_analog_matches":sorted(analog_matches),
                "supported_deduced_properties":sorted(verified),
                "reference_review_hypotheses":sorted(b["hypotheses"]),
                "concept_similarity":round(lexical,4),"association_similarity":round(association,4),
                "spatial_similarity":round(role,4)}

    def candidates(self,query,limit=2000):
        p=self.profile(query)
        found=set()
        keys=sorted(p["core"]|p["expanded"],key=lambda w:(len(self.postings.get(w,())),w))
        for w in keys:
            found.update(sorted(self.postings.get(w,()))[:500])
            if len(found)>=limit: break
        return found

    def record(self):
        return {"corpus":sorted(self.corpus),"annotations":{
            a:{"relations":sorted(v["relations"]),"deduced":sorted(v["deduced"]),
               "roles":{str(i):sorted(r) for i,r in v["roles"].items()},
               "hypotheses":sorted(v["hypotheses"]),"analogs":sorted(v.get("analogs",()))} for a,v in self.annotations.items()}}

    def restore(self,data,contexts):
        self.register(data.get("corpus",()),corpus=True)
        self.register(contexts)
        for a,v in data.get("annotations",{}).items():
            self.annotations[a]={"relations":set(v["relations"]),"deduced":set(v["deduced"]),
                    "roles":{int(i):set(r) for i,r in v["roles"].items()},"hypotheses":set(v["hypotheses"]),
                    "analogs":set(v.get("analogs",()))}
            for witness in self.annotations[a]["analogs"]: self.postings[witness].add(a)
        self.cache.clear()
