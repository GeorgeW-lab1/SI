"""Set-theoretic retrieval of observed (not generated) contextual use cases."""
from collections import defaultdict
from dataclasses import dataclass
from spatial_reasoning import spatial_structure, compare_geometry, SpatialStructure

@dataclass(frozen=True)
class UseCase:
    word: str
    tokens: tuple
    index: int
    source: str
    sentence: int
    labels: frozenset
    dictionary_labels: frozenset
    reasoning: tuple
    features: frozenset
    structure: SpatialStructure


def context_set(tokens, i, dictionary, canonical):
    """A target-free set of directional lexical and neighbouring category features."""
    result = set()
    for offset in (-2, -1, 1, 2):
        pos = i + offset
        if 0 <= pos < len(tokens):
            w = tokens[pos]
            # Mask any repetition of the target in its own context.
            if w == tokens[i]:
                continue
            result.add(f"word:{offset:+d}:{w}")
            if abs(offset) == 1:
                for d in dictionary.get(w, ()):
                    result.add(f"role:{offset:+d}:{canonical(d)}")
    if i and i+1 < len(tokens) and tokens[i-1] != tokens[i] != tokens[i+1]:
        result.add(f"frame:{tokens[i-1]}|{tokens[i+1]}")
    return frozenset(result)


class UseCaseIndex:
    def __init__(self, dictionary, canonical, *, candidate_limit=800, match_limit=12):
        self.dictionary = dictionary
        self.canonical = canonical
        self.candidate_limit = candidate_limit
        self.match_limit = match_limit
        self.cases = []
        self.postings = defaultdict(list)

    def fit(self, records, labeler=None):
        self.cases.clear()
        self.postings.clear()
        seen = set()
        for source, sentence, tokens in records:
            tokens = tuple(tokens)
            for i, word in enumerate(tokens):
                labels = frozenset(self.canonical(d) for d in self.dictionary.get(word, ()))
                if not labels:
                    continue
                raw_labels = labels
                labels, reasoning = labeler(tokens, i, raw_labels) if labeler else (raw_labels, ())
                fs = context_set(tokens, i, self.dictionary, self.canonical)
                structure = spatial_structure(tokens, i, self.dictionary, self.canonical)
                key = (word, structure)
                if not structure.nodes or key in seen:
                    continue
                seen.add(key)
                case = UseCase(word, tokens, i, source, sentence, frozenset(labels), raw_labels, tuple(reasoning), fs, structure)
                ident = len(self.cases)
                self.cases.append(case)
                for f in sorted(fs | structure.keys()):
                    self.postings[f].append(ident)
        return self

    def compare(self, tokens, i):
        target = tokens[i]
        features = context_set(tokens, i, self.dictionary, self.canonical)
        structure = spatial_structure(tokens, i, self.dictionary, self.canonical)
        # Retrieve via both positional and abstract structural cues.
        keys = sorted(features | structure.keys(), key=lambda f: (len(self.postings.get(f, ())), f))
        ids = set()
        per_key = max(1, self.candidate_limit // max(1, len(keys)))
        for f in keys:
            posting = self.postings.get(f, ())
            # Evenly sample common postings instead of taking only earliest text.
            step = max(1, (len(posting)+per_key-1)//per_key)
            ids.update(posting[::step][:per_key])
        best_by_word = {}
        for ident in sorted(ids):
            case = self.cases[ident]
            if case.word == target:
                continue
            shared = features & case.features
            union = features | case.features
            geometry = compare_geometry(structure, case.structure)
            similarity = geometry["spatial_similarity"]
            if geometry["matched_nodes"] < 2 or similarity < 0.45:
                continue
            if case.word not in best_by_word or similarity > best_by_word[case.word][0]:
                best_by_word[case.word] = (similarity, case, shared, union, geometry)
        matches = sorted(best_by_word.values(), key=lambda row: (-row[0], row[1].word))[:self.match_limit]
        serial = []
        by_label = defaultdict(list)
        for similarity, case, shared, union, geometry in matches:
            item = {
                "reference_word": case.word, "source": case.source,
                "sentence_index": case.sentence, "token_index": case.index,
                "context": " ".join(case.tokens), "reference_categories": sorted(case.labels),
                "reference_dictionary_categories": sorted(case.dictionary_labels),
                "reference_reasoning": list(case.reasoning),
                "reference_spatial_structure": case.structure.record(),
                "geometry": geometry,
                "intersection": sorted(shared), "union_size": len(union),
                "target_only": sorted(features - case.features),
                "reference_only": sorted(case.features - features),
                "jaccard": round(len(shared)/len(union), 6) if union else 0,
                "target_coverage": round(len(shared)/len(features), 6) if features else 0,
            }
            serial.append(item)
            for d in case.labels:
                by_label[d].append((similarity, case.labels, case.word))
        return sorted(features), serial, by_label

    @staticmethod
    def summarize(by_label, groups):
        """Support sets and competing support sets, with ambiguity-discounted votes."""
        result = {}
        for group in groups:
            scores = {}
            for d in sorted(group & by_label.keys()):
                votes = by_label[d]
                strength = sum(sim / max(1, len(group & labels)) for sim, labels, _ in votes)
                scores[d] = strength
            for d, strength in scores.items():
                own = {word for _, _, word in by_label[d]}
                rivals = set()
                for other in scores:
                    if other != d:
                        rivals.update(word for _, _, word in by_label[other])
                distinct = own - rivals
                competing = rivals - own
                # Credit corroboration, not duplicated or ambiguous examples.
                points = min(8.0, 4.0 * strength) if distinct else 0.0
                result[d] = {
                    "support_words": sorted(own), "exclusive_support": sorted(distinct),
                    "shared_with_rivals": sorted(own & rivals),
                    "competing_support": sorted(competing),
                    "weighted_support": round(strength, 6),
                    "comparison_points": round(points, 6),
                    "spatial_points": round(points, 6),
                }
        return result
