import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from review_neural import (read_sentences, TrigramTokenizer, train_model,
                           generate, save_model, load_model, tokenize)

class ReviewNeuralTests(unittest.TestCase):
    def test_jsonl_sentence_only_and_deduplication(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"review.jsonl"
            p.write_text("\n".join(json.dumps(row) for row in [
                {"sentence":"Alpha beta gamma delta","word":"ignored"},
                {"sentence":"Alpha beta gamma delta","word":"other"},
                {"sentence":"Beta gamma delta alpha","word":"also ignored"},
            ]),encoding="utf8")
            rows,stats=read_sentences(p)
            self.assertEqual(len(rows),2)
            self.assertEqual(stats["duplicate_sentences_skipped"],1)
            self.assertNotIn("ignored",rows[0])
            self.assertEqual(len(read_sentences(p,True)[0]),3)

    def test_trigram_indexes_are_ordered_and_causal(self):
        rows=[tokenize("alpha beta gamma delta"),tokenize("delta beta gamma alpha")]
        t=TrigramTokenizer.fit(rows)
        x,tri,y=t.examples(rows)
        a,b,c,d=t.encode(["alpha","beta","gamma","delta"])
        i=3
        self.assertEqual(tuple(x[i]),(a,b,c))
        self.assertEqual(y[i],d)
        self.assertEqual(tri[i],t.trigram_ids[(a,b,c)])
        self.assertNotEqual(t.feature([a,b,c])[1],t.feature([d,b,c])[1])
        self.assertEqual(y[4],t.eos)
        self.assertEqual(tuple(x[5]),(t.bos,t.bos,t.bos))

    def test_training_checkpoint_and_generate(self):
        rows=[tokenize("spatial structure reveals properties")]*8+[tokenize("spatial structure reveals categories")]*2
        model,tok,stats=train_model(rows,epochs=90,batch_size=10,dim=12,hidden=24,lr=.3,seed=2,progress=False)
        self.assertLess(stats["training_loss"][-1],stats["training_loss"][0]*0.6)
        result=generate(model,tok,"spatial structure reveals",max_new_tokens=4,temperature=0)
        self.assertEqual(result,"spatial structure reveals properties")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.npz"
            save_model(p,model,tok,stats)
            loaded,ltok,lstats=load_model(p)
            self.assertEqual(ltok.trigram_ids,tok.trigram_ids)
            self.assertEqual(lstats,stats)
            self.assertEqual(generate(loaded,ltok,"spatial structure reveals",4,0),result)
            self.assertTrue(np.array_equal(model.params["w2"],loaded.params["w2"]))

    def test_invalid_input_and_empty_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"review.jsonl"
            for text in ("", '{"word":"missing"}', "bad json"):
                p.write_text(text,encoding="utf8")
                with self.assertRaises(ValueError):
                    read_sentences(p)

if __name__=="__main__":
    unittest.main()
