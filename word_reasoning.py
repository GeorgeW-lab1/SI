"""Offline, evidence-scored categorical inference for unfamiliar English words."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import tempfile
import os
from set_discovery import UseCaseIndex
from spatial_reasoning import spatial_structure, deduce_properties

# Shared lexical files represent the same grammatical role in this dictionary.
ALIASES = {"desverb": ("desverb", "how"), "desadj": ("desadj", "describe")}
GRAMMAR = {"desverb", "desadj", "desadv", "desprep", "bridge", "what", "who", "count"}
SEMANTIC = {"desadjp", "desadvtime", "desqualities", "where", "when", "why", "feel", "concept", "command"}
UNKNOWN = "unknown"
MODALS = set("can could may might must shall should will would".split())
ARTICLES = {"the", "a", "an", "this", "that", "these", "those", "each", "every"}
DEGREE = {"very", "rather", "quite", "extremely", "too", "fairly", "especially"}
PERSON = {"person", "people", "man", "woman", "friend", "child", "worker", "teacher", "student", "human"}
CUES = {
    "emotion": "feel", "feeling": "feel", "mood": "feel",
    "city": "where", "town": "where", "village": "where", "country": "where", "place": "where", "location": "where",
    "quality": "desqualities", "virtue": "desqualities", "trait": "desqualities",
    "concept": "concept", "theory": "concept", "principle": "concept", "idea": "concept",
    "reason": "why", "cause": "why", "motive": "why", "explanation": "why",
    "period": "when", "season": "when", "month": "when", "day": "when", "era": "when",
    "command": "command", "instruction": "command",
    "person": "who", "name": "who", "number": "count",
    "adverb": "desadv", "adjective": "desadj", "verb": "desverb",
    "preposition": "desprep", "conjunction": "bridge", "object": "what",
    "time-adverb": "desadvtime", "personality-adjective": "desadjp",
}

def canonical(d):
    return {"how": "desverb", "describe": "desadj"}.get(d, d)

def features(seq, i):
    p = seq[i-1] if i else "<start>"
    n = seq[i+1] if i+1 < len(seq) else "<end>"
    yield ("after", p)
    yield ("before", n)
    yield ("between", p, n)

class WordReasoner:
    def __init__(self, categories, threshold=5.0, margin=1.5):
        self.index = defaultdict(set)
        for d, words in categories.items():
            for w in words:
                self.index[w].add(d)
        self.threshold = threshold
        self.margin = margin
        self.patterns = defaultdict(Counter)
        self.support = Counter()
        self.use_cases = UseCaseIndex(self.index, canonical)

    def fit(self, sequences, records=None):
        """Learn directional features from dictionary-labelled tokens only.

        Each feature-word pair counts once; repeated sentences are not proof.
        Ambiguous dictionary words distribute their vote across labels.
        """
        sequences = list(sequences)
        self.patterns.clear()
        self.support.clear()
        seen = set()
        for seq in sequences:
            for i, w in enumerate(seq):
                labels = {canonical(d) for d in self.index.get(w, ())}
                if not labels:
                    continue
                for f in features(seq, i):
                    key = (f, w)
                    if key in seen:
                        continue
                    seen.add(key)
                    self.support[f] += 1
                    for d in labels:
                        self.patterns[f][d] += 1 / len(labels)
        self.use_cases.fit(records if records is not None else
                           (("input", n, seq) for n, seq in enumerate(sequences, 1)),
                           labeler=self.reference_labels)
        return self

    def evidence(self, seq, i):
        w = seq[i]
        p = seq[i-1] if i else ""
        pp = seq[i-2] if i > 1 else ""
        n = seq[i+1] if i+1 < len(seq) else ""
        nn = seq[i+2] if i+2 < len(seq) else ""
        out = []
        def add(d, score, label):
            out.append((d, score, label))
        if re.fullmatch(r"[0-9]+", w):
            add("count", 10, "digits")
            return out
        if len(w) >= 5:
            if w.endswith("ly"):
                add("desadv", 3, "adverb-like -ly ending")
            if w.endswith(("ness", "ity", "tion", "sion", "ment", "ism", "ship", "hood")):
                add("what", 3, "noun-like ending")
            if w.endswith(("ness", "ity", "ship")):
                add("desqualities", 2, "abstract quality-like ending")
            if w.endswith(("ism", "ology", "tion", "ization")):
                add("concept", 2, "abstract concept-like ending")
            if w.endswith(("ous", "ive", "able", "ible", "ful", "less", "ic", "ish")):
                add("desadj", 3, "adjective-like ending")
            if w.endswith(("ize", "ise", "ify", "ate")):
                add("desverb", 3, "verb-like ending")
            if w.endswith(("ed", "ing")):
                add("desverb", 1.5, "possible verb inflection")
        nxt = self.index.get(n, set())
        prev = self.index.get(p, set())
        if p in MODALS:
            add("desverb", 5.5, f"follows modal '{p}'")
        elif p == "to" and pp in {"want", "need", "try", "plan", "able", "began", "intend", "decide"}:
            add("desverb", 5.5, f"infinitive after '{pp} to'")
        if p in DEGREE:
            add("desadj", 3, f"follows degree marker '{p}'")
            add("desadv", 1.5, f"possible modified adverb after '{p}'")
        if n and "what" in nxt and (p in ARTICLES or p in DEGREE):
            add("desadj", 5, "modifier before a dictionary noun")
        if p in ARTICLES and (not n or n in {"is", "was", "were", "has", "had", "can", "will", "of"} or "desverb" in nxt):
            add("what", 5, "noun slot after determiner")
        if "desverb" in prev and w.endswith("ly"):
            add("desadv", 3, "adverb-like form after a verb")
        if n in PERSON and p in DEGREE | ARTICLES:
            add("desadjp", 3, "modifies a person noun")
        if p in {"felt", "feels", "feeling", "experienced", "experiences"}:
            add("feel", 2.5, f"possible feeling after '{p}'")
        if p in {"during", "until", "since"}:
            add("when", 2, f"possible time after '{p}'")
        if p in {"near", "inside", "outside", "visited"}:
            add("where", 2, f"possible place after '{p}'")
        # Explicit category statements: 'the city called X', 'X is a concept'.
        if p in {"called", "named"} and pp in CUES:
            add(CUES[pp], 8, f"explicit {pp} label before word")
        if n in {"is", "was"}:
            tail = seq[i+2:i+5]
            if tail and tail[0] in ARTICLES:
                tail = tail[1:]
            if tail and tail[0] in CUES:
                add(CUES[tail[0]], 8, f"explicit definition as {tail[0]}")
        if p in {"type", "kind"} and n == "of" and nn in CUES:
            add(CUES[nn], 3, "possible category expression")
        for f in features(seq, i):
            support = self.support[f]
            if support < 3:
                continue
            for d, votes in self.patterns[f].items():
                share = votes / support
                if share >= 0.6:
                    add(d, min(3.5, 4 * share), f"learned {f!r}: {votes:.1f}/{support} dictionary votes")
        return out

    def reference_labels(self, seq, i, dictionary_labels):
        """Resolve dictionary senses in reference use cases using rules only.

        Strong local evidence can correct a missing or inappropriate seed
        label, but those corrected reference labels remain weak supervision.
        Never use candidate analogy to label its own comparison references.
        """
        labels = set(dictionary_labels)
        rules = defaultdict(dict)
        notes = []
        for d, points, label in self.evidence(seq, i):
            if not label.startswith("learned "):
                rules[d][label] = max(points, rules[d].get(label, 0))
        scores = {d: sum(v.values()) for d, v in rules.items()}
        for group in (GRAMMAR, SEMANTIC):
            ranked = sorted(group & scores.keys(), key=lambda d: (-scores[d], d))
            if ranked:
                d = ranked[0]
                rival = scores[ranked[1]] if len(ranked) > 1 else 0
                if scores[d] >= self.threshold and scores[d] - rival >= self.margin:
                    labels.difference_update(group)
                    labels.add(d)
                    notes.append({"category": d, "rule_score": scores[d],
                                  "evidence": rules[d], "dictionary_supported": d in dictionary_labels})
        return frozenset(labels), tuple(notes)

    def compare_and_reason(self, seq, i, *, strict=False, min_support=2):
        fs, matches, by_label = self.use_cases.compare(seq, i)
        comparisons = self.use_cases.summarize(by_label, (GRAMMAR, SEMANTIC))
        evidence = defaultdict(dict)
        for d, points, label in self.evidence(seq, i):
            evidence[d][label] = max(points, evidence[d].get(label, 0))
        rule_scores = {d: sum(v.values()) for d,v in evidence.items()}
        spatial_scores = {d: comparison["spatial_points"] for d,comparison in comparisons.items()}
        for d, comparison in comparisons.items():
            if comparison["spatial_points"]:
                evidence[d]["spatial alignment of observed use cases"] = comparison["spatial_points"]
        # Strict dataset mode ranks by geometry, not target spelling or hand rules.
        # The older interactive commands may fall back to rules with no valid geometry.
        scores = {d: spatial_scores.get(d,0) if strict else sum(v.values()) for d,v in evidence.items()}
        ranked = sorted(scores, key=lambda d: (-scores[d], d))
        accepted = []
        methods = {}
        for group in (GRAMMAR, SEMANTIC):
            geometry_ranked = sorted(group & spatial_scores.keys(), key=lambda d: (-spatial_scores[d], d))
            if geometry_ranked:
                d = geometry_ranked[0]
                rival = spatial_scores[geometry_ranked[1]] if len(geometry_ranked)>1 else 0
                support = len(comparisons[d]["exclusive_support"])
                if spatial_scores[d] >= self.threshold and spatial_scores[d]-rival >= self.margin and support >= min_support:
                    accepted.extend(ALIASES.get(d,(d,)))
                    methods[d] = "spatial_deduction"
                    continue
            if strict:
                continue
            # Sparse-context compatibility only: use the original rule evidence,
            # not an ambiguous spatial match to force a category.
            candidates = sorted(group & rule_scores.keys(), key=lambda d: (-rule_scores[d],d))
            if candidates:
                d=candidates[0]
                rival=rule_scores[candidates[1]] if len(candidates)>1 else 0
                if rule_scores[d]>=self.threshold and rule_scores[d]-rival>=self.margin:
                    accepted.extend(ALIASES.get(d,(d,)))
                    methods[d]="rule_fallback"
        return {
            "categories": sorted(set(accepted)) or [UNKNOWN],
            "status": "inferred" if accepted else "review",
            "deduction_methods": methods,
            "deduced_properties": deduce_properties(matches, comparisons, methods),
            "spatial_structure": spatial_structure(seq,i,self.index,canonical).record(),
            "feature_set": fs, "matched_use_cases": matches,
            "category_comparisons": comparisons,
            "candidates": [{"category": d, "score": round(scores[d], 3),
                            "spatial_score": spatial_scores.get(d,0),
                            "rule_score": round(rule_scores.get(d,0),3),
                            "evidence": evidence[d]} for d in ranked],
        }

    def classify(self, sequences):
        """Aggregate per-use-case decisions without forcing a word into one sense."""
        occurrences = Counter()
        cases = defaultdict(dict)
        for seq in sequences:
            for i, w in enumerate(seq):
                if w in self.index:
                    continue
                occurrences[w] += 1
                context = (tuple(seq[max(0, i-4):i]), tuple(seq[i+1:i+5]))
                if context not in cases[w]:
                    cases[w][context] = self.compare_and_reason(seq, i)
        report = {}
        for w, decisions in cases.items():
            rows = list(decisions.values())
            accepted = [set(row["categories"]) - {UNKNOWN} for row in rows]
            union = set.union(*accepted)
            intersection = set.intersection(*accepted)
            evidence = defaultdict(dict)
            for row in rows:
                for candidate in row["candidates"]:
                    for label, points in candidate["evidence"].items():
                        d = candidate["category"]
                        evidence[d][label] = max(points, evidence[d].get(label, 0))
            # Do not globally persist incompatible or unconfirmed categories.
            scores = {d: sum(v.values()) for d, v in evidence.items()}
            report[w] = {
                "categories": sorted(intersection) or [UNKNOWN],
                "status": "inferred" if intersection else "review",
                "occurrences": occurrences[w], "distinct_contexts": len(rows),
                "sample_contexts": [" ".join((*left, w, *right)) for left, right in list(decisions)[:5]],
                "category_union": sorted(union), "category_intersection": sorted(intersection),
                "category_difference": sorted(union-intersection),
                "use_cases": rows[:12], "use_cases_reported": min(12,len(rows)),
                "candidates": [{"category": d, "score": round(scores[d], 3),
                                "evidence": evidence[d]} for d in sorted(scores, key=lambda d: (-scores[d], d))],
            }
        return report

    def labels(self, word, report):
        return sorted(self.index[word]) if word in self.index else report.get(word, {}).get("categories", [UNKNOWN])

def write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def update_categories(report, directory, category_files):
    additions = defaultdict(set)
    for w, item in report.items():
        if item["status"] == "inferred":
            for d in item["categories"]:
                additions[d].add(w)
    changes = {}
    for filename, d in category_files.items():
        if not additions[d]:
            continue
        path = Path(directory) / filename
        existing = path.read_bytes() if path.exists() else b""
        old = {line.strip().lower() for line in existing.decode("utf-8", errors="replace").splitlines()}
        new = sorted(additions[d] - old)
        if not new:
            continue
        data = existing + (b"\n" if existing and not existing.endswith(b"\n") else b"") + ("\n".join(new) + "\n").encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        changes[filename] = len(new)
    return changes
