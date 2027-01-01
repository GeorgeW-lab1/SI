import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from input_predictor import InputPredictor, trigram_features, exact_trigrams
from bpe_tokenizer import ByteBPE
from ranked_display import ranked_line


class TrigramRankingTests(unittest.TestCase):
    def test_original_trigram_and_position_features(self):
        tok=ByteBPE.fit(["banana banana bandana"]*3)
        text="banana bandana"
        padded=[-1,-1]+tok.encode(text)+[-2,-2]
        triples=list(zip(padded,padded[1:],padded[2:]))
        expected=[]
        for i,t in enumerate(triples):
            expected.extend([("tri",*t),("pos",str(min(3,4*i//len(triples))),*t)])
        self.assertEqual(trigram_features(text,tok),expected)
        self.assertEqual(exact_trigrams(text,tok),frozenset(triples))

    def test_original_ranking_and_all_in_one_line(self):
        p=InputPredictor()
        previous="copper oxide sensor"
        p.fit([(previous,"Dataset favourite")]*3+[(previous,"Other dataset answer")],
              "dataset",epochs=1)
        p.fit([(previous,"My\npersonal answer")],"personal",epochs=1)
        with patch.object(p.network,"forward",return_value=(np.zeros((1,3)),None)):
            r=p._rank_observed(previous)
            self.assertEqual(r["ranking"],"original_trigram")
            self.assertEqual([v["input"] for v in r["suggestions"]],
                             ["My\npersonal answer","Dataset favourite","Other dataset answer"])
            expected=[.70+.10/3,.20*.75+.10/3,.20*.25+.10/3]
            np.testing.assert_allclose([v["score"] for v in r["suggestions"]],expected,atol=1e-6)
            self.assertEqual(len(p._rank_observed(previous,top=1)["suggestions"]),1)
        line=ranked_line(r["suggestions"])
        self.assertEqual(len(line.splitlines()),1)
        self.assertEqual(line.count(" | "),2)
        self.assertIn("My personal answer",line)

    def test_older_bpe_checkpoint_keeps_observed_transitions(self):
        p=InputPredictor()
        p.fit([("copper oxide","Read sensor")]*3,"dataset",epochs=2)
        p.fit([("copper oxide","Show plot")],"personal",epochs=2)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"older.npz"
            p.save(path)
            with np.load(path,allow_pickle=False) as z:
                arrays={name:z[name] for name in z.files}
            meta=json.loads(str(arrays["metadata"].item()))
            meta["format"]="whole_input_bpe_v2"
            arrays["metadata"]=np.asarray(json.dumps(meta))
            np.savez_compressed(path,**arrays)
            q=InputPredictor.open(path)
            self.assertEqual(q.dataset,p.dataset)
            self.assertEqual(q.personal,p.personal)
            self.assertEqual(q.tokenizer.record(),p.tokenizer.record())
            self.assertEqual(q._rank_observed("copper oxide")["suggestions"][0]["input"],"Show plot")
            q.save(path)
            self.assertEqual(InputPredictor.open(path)._rank_observed("copper oxide"),q._rank_observed("copper oxide"))

if __name__=="__main__":
    unittest.main()
