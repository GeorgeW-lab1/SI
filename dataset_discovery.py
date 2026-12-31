"""Construct a domain-specific dataset from observed use cases and evidence."""
from collections import defaultdict
from pathlib import Path
import json
from word_reasoning import WordReasoner, UNKNOWN, update_categories, write_report


def discover(records, references, categories, category_files, output,
             *, words=(), threshold=5.0, min_support=2,
             strict=True, update_directory=None):
    """Each row represents an occurrence, rather than an inferred universal word sense.

    When explicit targets are selected, their dictionary labels are held out
    from the entire index so their old designation cannot validate itself.
    """
    selected = set(words)
    held_out = {d: set(ws) - selected for d, ws in categories.items()}
    reasoner = WordReasoner(held_out, threshold=threshold)
    # A separate reference corpus is used exclusively when supplied.
    ref = references if references is not None else records
    reasoner.fit([tokens for _, _, _, tokens in ref],
                 [(source, n, tokens) for source, n, _, tokens in ref])
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    category_dir = out / "categories"
    category_dir.mkdir(exist_ok=True)
    decisions = defaultdict(list)
    property_decisions = defaultdict(list)
    seen = set()
    accepted_count = review_count = 0
    with (out/"dataset.jsonl").open("w", encoding="utf-8") as accepted, \
         (out/"review.jsonl").open("w", encoding="utf-8") as review:
        for source, n, original, tokens in records:
            for i, w in enumerate(tokens):
                if (selected and w not in selected) or (not selected and w in reasoner.index):
                    continue
                # Identical use cases do not multiply support or exported samples.
                key = tuple(tokens), i
                if key in seen:
                    continue
                seen.add(key)
                result = reasoner.compare_and_reason(tokens, i, strict=strict, min_support=min_support)
                row = {"word": w, "source": source, "sentence_index": n,
                       "token_index": i, "sentence": original, "tokens": tokens, **result}
                labels = set(result["categories"]) - {UNKNOWN}
                decisions[w].append(labels)
                property_decisions[w].append({f"{d}|{prop}" for d,p in result["deduced_properties"].items()
                                              for prop in p["property_intersection"]})
                if labels:
                    accepted_count += 1
                    accepted.write(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    review_count += 1
                    review.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {}
    memberships = defaultdict(set)
    for w, uses in sorted(decisions.items()):
        union = set.union(*uses)
        intersection = set.intersection(*uses)
        for d in intersection:
            memberships[d].add(w)
        prop_union = set.union(*property_decisions[w])
        prop_intersection = set.intersection(*property_decisions[w])
        summary[w] = {
            "category_union": sorted(union),
            "category_intersection": sorted(intersection),
            "category_difference": sorted(union-intersection),
            "spatial_property_union": sorted(prop_union),
            "spatial_property_intersection": sorted(prop_intersection),
            "spatial_property_difference": sorted(prop_union-prop_intersection),
            "distinct_use_cases": len(uses),
            "accepted_use_cases": sum(bool(x) for x in uses),
            "categories": sorted(intersection) or [UNKNOWN],
            "status": "inferred" if intersection else "review",
        }
    for filename, d in category_files.items():
        words_for_file = sorted(memberships[d])
        (category_dir/filename).write_text("\n".join(words_for_file) + ("\n" if words_for_file else ""), encoding="utf-8")
    write_report(summary, out/"word_sets.json")
    manifest = {
        "strict": strict, "classification_mode": "spatial_only" if strict else "spatial_first_rule_fallback",
        "spatial_radius": 4, "minimum_spatial_similarity": 0.45,
        "spatial_category_score_maximum": 8.0,
        "minimum_distinct_exclusive_reference_words": min_support,
        "reasoning_threshold": threshold, "minimum_score_margin": reasoner.margin,
        "reference_mode": "separate_corpus" if references is not None else "input_corpus",
        "reference_sources": sorted({row[0] for row in ref}),
        "target_sources": sorted({row[0] for row in records}),
        "reference_use_cases_indexed": len(reasoner.use_cases.cases),
        "accepted_use_cases": accepted_count, "review_use_cases": review_count,
        "discovered_word_types": len(summary), "stable_word_types": sum(bool(v["category_intersection"]) for v in summary.values()),
        "selected_words_missing": sorted(selected - summary.keys()),
        "category_counts": {f: len(memberships[d]) for f,d in category_files.items()},
        "dictionary_changes": {},
    }
    if update_directory is not None:
        manifest["dictionary_changes"] = update_categories(summary, update_directory, category_files)
    write_report(manifest, out/"manifest.json")
    return manifest
