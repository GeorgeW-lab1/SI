import json
import tempfile
import unittest
from pathlib import Path
from dataset_discovery import discover
from word_reasoning import WordReasoner
from synthreason import CATEGORY_FILES, tokenize

def records(source, sentences):
    return [(source, n, s, tokenize(s)) for n, s in enumerate(sentences, 1)]

class SetDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.cats = {"desverb": {"polish","paint","clean","zorb"},
                     "what": {"stone","brick","surface"}, "desadj": {"smooth"}}
        self.refs = records("references.txt", [
            "We can polish the surface.", "We can paint the surface.",
            "We can clean the surface.", "The stone is smooth.",
            "The brick is smooth.", "We can zorb the surface."])

    def test_strict_use_case_comparison_and_holdout(self):
        targets = records("input.txt", ["We can zorb the surface.", "The zorb is smooth.",
                                         "Xqz.", "We can zorb the surface."])
        with tempfile.TemporaryDirectory() as out:
            result = discover(targets, self.refs, self.cats, CATEGORY_FILES, out, words={"zorb","xqz"})
            self.assertEqual(result["accepted_use_cases"], 2)
            self.assertEqual(result["review_use_cases"], 1)
            rows = [json.loads(line) for line in (Path(out)/"dataset.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["categories"], ["desverb","how"])
            self.assertEqual(rows[1]["categories"], ["what"])
            for row in rows:
                for case in row["matched_use_cases"]:
                    self.assertNotEqual(case["reference_word"], "zorb")
                    self.assertEqual(case["source"], "references.txt")
                    self.assertAlmostEqual(case["jaccard"], len(case["intersection"])/case["union_size"], places=6)
                    self.assertEqual(set(row["feature_set"]), set(case["intersection"])|set(case["target_only"]))
            report = json.loads((Path(out)/"word_sets.json").read_text())
            self.assertEqual(report["zorb"]["category_intersection"], [])
            self.assertEqual(report["zorb"]["category_union"], ["desverb","how","what"])
            self.assertEqual((Path(out)/"categories"/"verbs.txt").read_text(), "")

    def test_strict_requires_distinct_comparisons(self):
        refs = records("refs", ["We can polish the surface."]*10)
        targets = records("input", ["We can quartzify the surface."])
        with tempfile.TemporaryDirectory() as out:
            result = discover(targets, refs, self.cats, CATEGORY_FILES, out, words={"quartzify"})
            self.assertEqual(result["accepted_use_cases"], 0)
            self.assertEqual(result["review_use_cases"], 1)

    def test_reference_reasoning_corrects_dictionary_sense(self):
        r = WordReasoner({"what": {"paint", "polish", "surface"}})
        r.fit([tokenize("We can paint the surface."), tokenize("We can polish the surface.")])
        decision = r.compare_and_reason(tokenize("We can quartzify the surface."), 2, strict=True)
        self.assertIn("desverb", decision["categories"])
        paint = next(c for c in decision["matched_use_cases"] if c["reference_word"]=="paint")
        self.assertEqual(paint["reference_dictionary_categories"], ["what"])
        self.assertEqual(paint["reference_categories"], ["desverb"])
        self.assertFalse(paint["reference_reasoning"][0]["dictionary_supported"])

if __name__ == "__main__":
    unittest.main()
