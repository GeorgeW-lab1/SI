import tempfile
import copy
import json
import unittest
from pathlib import Path
import numpy as np
from bpe_tokenizer import ByteBPE
from typing_predictor import PersonalPredictor,typing_context
from review_neural import TrigramNetwork,TrigramTokenizer,save_model,SPECIAL

class TypingPredictionTests(unittest.TestCase):
    def test_no_prediction_from_unobserved_dataset(self):
        tok=TrigramTokenizer(ByteBPE.fit(["dataset example"]*2),[])
        model=TrigramNetwork(len(tok.vocab),1,dim=8,hidden=12)
        pred=PersonalPredictor(model,tok)
        self.assertEqual(pred.predict("dataset ")["suggestions"],[])
        pred.observe("I type personal words.")
        suggested={x["word"] for x in pred.predict("")["suggestions"]}
        self.assertNotIn("dataset",suggested)
        self.assertNotIn("example",suggested)

    def test_context_and_prefix(self):
        pred=PersonalPredictor()
        for sentence in ("I will type tomorrow.","I will type tomorrow.","I will type later.",
                         "We should go outside.","We should go outside."):
            pred.observe(sentence)
        p=pred.predict("I will type ")
        self.assertEqual(p["suggestions"][0]["word"],"tomorrow")
        self.assertEqual(p["matched_context_length"],3)
        self.assertEqual(pred.predict("We should go ")["suggestions"][0]["word"],"outside")
        p=pred.predict("I will type to")
        self.assertEqual(p["prefix"],"to")
        self.assertEqual(p["replace_chars"],2)
        self.assertTrue(all(x["word"].startswith("to") for x in p["suggestions"]))
        self.assertEqual(typing_context("First sentence. I will type to")[0],["i","will","type"])

    def test_predictions_do_not_train_on_themselves(self):
        pred=PersonalPredictor()
        pred.observe("I choose blue.")
        old=pred.observed_tokens
        saved=pred.model.params["w2"].copy()
        for _ in range(10): pred.predict("I choose ")
        self.assertEqual(pred.observed_tokens,old)
        self.assertTrue(np.array_equal(saved,pred.model.params["w2"]))
        for _ in range(5): pred.observe("I choose orange.")
        self.assertEqual(pred.predict("I choose ")["suggestions"][0]["word"],"orange")

    def test_save_load_and_add_new_personal_words(self):
        pred=PersonalPredictor()
        pred.observe("I type original.")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"personal.npz"
            pred.save(p)
            loaded=PersonalPredictor.open(p)
            self.assertEqual(loaded.predict("I type "),pred.predict("I type "))
            original_index=loaded.tokenizer.encode("original")
            loaded.observe("I type newword.")
            self.assertIn("newword",loaded.counts[()])
            self.assertEqual(loaded.tokenizer.encode("original"),original_index)
            loaded.save(p)
            self.assertIn("newword",PersonalPredictor.open(p).counts[()])

    def test_import_dataset_trains_and_preserves_personal_priority(self):
        pred=PersonalPredictor()
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/"review.jsonl"
            entries=[{"sentence":"I will type tomorrow.","word":"ignorethis"},
                     {"sentence":"I will type tomorrow.","word":"anotherignored"},
                     {"sentence":"I will type tomorrow morning."},
                     {"sentence":"I will type tomorrow afternoon."}]
            file.write_text("\n".join(json.dumps(row) for row in entries),encoding="utf-8")
            events=[]
            stats=pred.learn_dataset(file,epochs=3,progress=lambda *v:events.append(v))
            self.assertEqual(stats["training_sentences"],3)
            self.assertEqual(stats["duplicate_sentences_skipped"],1)
            self.assertEqual(pred.observed_tokens,0)
            self.assertGreater(pred.dataset_tokens,0)
            self.assertNotIn("ignorethis",pred.dataset_counts[()])
            self.assertEqual(pred.predict("I will type ")["suggestions"][0]["word"],"tomorrow")
            self.assertEqual(events[-1][0],3)
            pred.observe("I will type later.")
            self.assertEqual(pred.predict("I will type ")["suggestions"][0]["word"],"later")
            model=Path(d)/"personal.npz"
            pred.save(model)
            loaded=PersonalPredictor.open(model)
            self.assertEqual(loaded.dataset_tokens,pred.dataset_tokens)
            self.assertEqual(loaded.predict("I will type "),pred.predict("I will type "))

    def test_text_dataset_and_cancelled_copy(self):
        pred=PersonalPredictor()
        pred.observe("I like blue.")
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/"notes.txt"
            file.write_text("I like orange. I like green.",encoding="utf8")
            updated=copy.deepcopy(pred)
            with self.assertRaises(InterruptedError):
                updated.learn_dataset(file,cancel=lambda:True)
            self.assertEqual(pred.dataset_tokens,0)
            self.assertNotIn("orange",pred.dataset_counts[()])
            stats=pred.learn_dataset(file,epochs=2)
            self.assertEqual(stats["training_sentences"],2)
            self.assertIn("orange",pred.dataset_counts[()])
            self.assertEqual(pred.predict("I like ")["suggestions"][0]["word"],"blue")

if __name__=="__main__":
    unittest.main()
