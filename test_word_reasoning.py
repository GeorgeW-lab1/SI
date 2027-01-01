import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from word_reasoning import WordReasoner
from synthreason import CATEGORY_FILES, tokenize

ROOT = Path(__file__).resolve().parent

class ReasoningTests(unittest.TestCase):
    def test_context_and_uncertainty(self):
        seqs = list(map(tokenize, ["We can quartzify the surface", "the city called Zorvella",
                                  "she moved glimmerly", "xqz"]))
        r = WordReasoner({"desverb": {"moved"}}).fit(seqs).classify(seqs)
        self.assertEqual(r["quartzify"]["categories"], ["desverb","how"])
        self.assertEqual(r["zorvella"]["categories"], ["where"])
        self.assertEqual(r["glimmerly"]["categories"], ["desadv"])
        self.assertEqual(r["xqz"]["status"], "review")

    def test_learned_directional_patterns(self):
        seqs = [["they", v, "together"] for v in ["dance","walk","talk","sing","zorb"]]
        r = WordReasoner({"desverb": {"dance","walk","talk","sing"}}).fit(seqs)
        self.assertIn("desverb", r.classify(seqs)["zorb"]["categories"])
        self.assertEqual(r.support[("between","they","together")], 4)

    def test_repeat_evidence_does_not_inflate(self):
        seqs = [["xqz"]] * 50
        r = WordReasoner({}).fit(seqs).classify(seqs)["xqz"]
        self.assertEqual(r["status"], "review")
        self.assertEqual(r["distinct_contexts"], 1)
        self.assertEqual(r["occurrences"], 50)

    @unittest.skipUnless(all((ROOT/f).is_file() for f in CATEGORY_FILES), "Original category dictionary files not supplied")
    def test_cli_learn_persist_and_live(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            for f in CATEGORY_FILES:
                shutil.copy(ROOT / f, dest / f)
            doc = dest / "text.txt"
            doc.write_text("We can quartzify the surface. The city called Zorvella is beautiful. She moved glimmerly. Xqz.")
            def run(*args):
                return subprocess.run([sys.executable, str(ROOT / "synthreason.py"), *args],
                                      cwd=dest, check=True, capture_output=True, text=True)
            run("learn", "text.txt", "--no-update-dicts")
            self.assertNotIn("quartzify", (dest/"verbs.txt").read_text().splitlines())
            run("learn", "text.txt")
            report = json.loads((dest/"knowledgebase.txt.reasoning.json").read_text())
            self.assertEqual(report["xqz"]["status"], "review")
            self.assertIn("unknown>xqz", (dest/"knowledgebase.txt").read_text())
            for f,w in [("verbs.txt","quartzify"),("actions.txt","quartzify"),
                        ("places.txt","zorvella"),("adv.txt","glimmerly")]:
                self.assertIn(w, (dest/f).read_text().splitlines())
            self.assertTrue(all("xqz" not in (dest/f).read_text().splitlines() for f in CATEGORY_FILES))
            run("learn", "text.txt")
            self.assertEqual((dest/"verbs.txt").read_text().splitlines().count("quartzify"), 1)
            run("live", "surface", "--words", "24", "--delay", "0", "--seed", "7")
            self.assertTrue((dest/"live_lists"/"word_reasoning.json").exists())
            lists = json.loads((dest/"live_lists"/"round_001"/"round_001_lists.json").read_text())
            for w in lists["newword"]:
                self.assertTrue(any(w in ws for label, ws in lists.items() if label != "newword"))

if __name__ == "__main__":
    unittest.main()
