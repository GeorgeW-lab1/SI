import tempfile
import unittest
from pathlib import Path
from collections import Counter
import numpy as np
from bpe_tokenizer import ByteBPE, CHUNKS, BASE, merge_pair
from input_predictor import InputPredictor, feature_ids
from synthreason import MarkovModel
import random


class BPETests(unittest.TestCase):
    def test_lossless_unicode_and_fallback(self):
        model=ByteBPE.fit(["copper copper Cu₂O 123!"]*4)
        self.assertGreater(len(model.merges),0)
        sample="Unseen 🧪\tCu₂O\n東京  900?!"
        self.assertEqual(model.decode(model.encode(sample)),sample)
        self.assertNotIn(2,model.encode(sample))
        self.assertLess(len(model.encode("copper")),len("copper".encode()))
        restored=ByteBPE.restore(model.record())
        self.assertEqual(restored.encode(sample),model.encode(sample))

    def test_frequency_merges_match_reference(self):
        texts=["banana bandana","banana ban","band banana","banned band"]
        tok=ByteBPE.fit(texts,280)
        seqs=[tuple(BASE+b for b in chunk.encode()) for text in texts for chunk in CHUNKS.findall(text)]
        expected=[]
        while True:
            freq=Counter(p for row in seqs for p in zip(row,row[1:]))
            if not freq: break
            pair,n=min(freq.items(),key=lambda p:(-p[1],p[0]))
            if n<2 or len(expected)>=21: break
            seqs=[merge_pair(row,pair,259+len(expected)) for row in seqs]
            expected.append(pair)
        self.assertEqual(tok.merges,expected)

    def test_whole_input_dataset_bpe_and_checkpoint(self):
        p=InputPredictor(bpe_vocab=512)
        p.submit("Prior personal input")
        p.submit("My personal next input")
        pairs=[("calibrate copper sensor","Show complete graph."),("calibrate copper array","Print raw results.")]
        p.fit(pairs,"dataset",epochs=3)
        self.assertTrue(p.bpe_trained)
        self.assertGreater(len(p.tokenizer.merges),0)
        self.assertEqual(p._rank_observed("Prior personal input")["suggestions"][0]["input"],"My personal next input")
        self.assertEqual(p._rank_observed("calibrate copper sensor")["suggestions"][0]["input"],"Show complete graph.")
        self.assertFalse(np.array_equal(feature_ids("copper sensor",tokenizer=p.tokenizer),feature_ids("copper sensor")))
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/"bpe.npz"
            p.save(file)
            q=InputPredictor.open(file)
            self.assertEqual(p.tokenizer.record(),q.tokenizer.record())
            self.assertEqual(p._rank_observed("calibrate copper array"),q._rank_observed("calibrate copper array"))
            merges=q.tokenizer.record()
            q.fit([("other corpus input","Another input.")],"dataset",epochs=1)
            self.assertEqual(q.tokenizer.record(),merges)
            self.assertEqual(q._rank_observed("other corpus input")["suggestions"][0]["input"],"Another input.")

    def test_live_markov_uses_token_ids(self):
        model=MarkovModel()
        model.train_segments([[("what","copper"),("what","sensor")]]*3)
        self.assertGreater(len(model.tokenizer.merges),0)
        self.assertTrue(all(isinstance(k,int) for k in model.order1))
        self.assertEqual(model.next_word(["copper"],{"sensor":1.},random.Random(42)),"sensor")

if __name__=="__main__":
    unittest.main()
