import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from bpe_tokenizer import ByteBPE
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
        encoded=t.encode(rows[0])
        self.assertEqual(tuple(x[3]),tuple(encoded[:3]))
        self.assertEqual(y[3],encoded[3])
        self.assertEqual(tri[3],t.trigram_ids[tuple(encoded[:3])])
        self.assertNotEqual(t.feature(encoded[:3])[1],t.feature(list(reversed(encoded[:3])))[1])
        self.assertEqual(y[len(encoded)],t.eos)
        self.assertEqual(tuple(x[len(encoded)+1]),(t.bos,t.bos,t.bos))

    def test_training_checkpoint_and_generate(self):
        rows=[tokenize("spatial structure reveals properties")]*8+[tokenize("spatial structure reveals categories")]*2
        model,tok,stats=train_model(rows,epochs=90,batch_size=10,dim=12,hidden=24,lr=.3,seed=2,progress=False)
        self.assertLess(stats["training_loss"][-1],stats["training_loss"][0]*0.6)
        result=generate(model,tok,"spatial structure reveals",max_new_tokens=4,temperature=0,single_sentence=True)
        self.assertEqual(result,"spatial structure reveals properties")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.npz"
            save_model(p,model,tok,stats)
            loaded,ltok,lstats=load_model(p)
            self.assertEqual(ltok.trigram_ids,tok.trigram_ids)
            self.assertEqual(lstats,stats)
            self.assertEqual(generate(loaded,ltok,"spatial structure reveals",4,0,single_sentence=True),result)
            self.assertTrue(np.array_equal(model.params["w2"],loaded.params["w2"]))
            passage=generate(loaded,ltok,"spatial structure reveals",20,0,max_sentences=3)
            self.assertEqual(len(passage.splitlines()),1)
            self.assertEqual(passage.count("."),3)
            self.assertIn("spatial structure reveals properties",passage)
            unlimited=generate(loaded,ltok,"spatial structure reveals",13,0)
            self.assertEqual(len(unlimited.splitlines()),1)
            self.assertGreaterEqual(unlimited.count("."),2)
            self.assertGreater(len(unlimited),len(result))

    def test_no_empty_sentence_loop_and_exact_token_budget(self):
        # A fake network always favours EOS, then the sole content token.
        # EOS must be masked on a blank sentence, preventing an infinite loop.
        tok=TrigramTokenizer(ByteBPE.fit(["word"]*3),[])
        wid=tok.encode("word")[0]
        class EosModel:
            def forward(self,x,t):
                logits=np.full((1,len(tok.vocab)),-10.)
                logits[0,tok.eos]=10.
                logits[0,wid]=5.
                return logits,None,None
        text=generate(EosModel(),tok,"",5,0)
        self.assertEqual(text,"word. word. word. word. word")

    def test_invalid_input_and_empty_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"review.jsonl"
            for text in ("", '{"word":"missing"}', "bad json"):
                p.write_text(text,encoding="utf8")
                with self.assertRaises(ValueError):
                    read_sentences(p)

if __name__=="__main__":
    unittest.main()
