import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from input_predictor import InputPredictor,feature_ids,read_pairs

class WholeInputTests(unittest.TestCase):
    def test_complete_input_prediction_not_token_generation(self):
        pred=InputPredictor()
        pred.fit([("explain spatial reasoning","Show me the full mathematical model."),
                  ("train a neural network","Generate a complete dataset."),
                  ("explain spatial reasoning","Show me the full mathematical model.")],"dataset")
        self.assertEqual(pred._rank_observed("explain spatial reasoning")["suggestions"][0]["input"],"Show me the full mathematical model.")
        self.assertEqual(pred._rank_observed("train a neural network")["suggestions"][0]["input"],"Generate a complete dataset.")
        self.assertEqual(pred._rank_observed("unrelated phrase")["suggestions"],[])
        self.assertEqual(pred._rank_observed("")["suggestions"],[])
        self.assertEqual(len(pred.network.b),2)
        self.assertEqual(pred._rank_observed("explain spatial reasoning")["mode"],"whole_input")

    def test_submission_only_learns_actual_input_and_personal_priority(self):
        pred=InputPredictor()
        pred.fit([("explain spatial reasoning","Show a diagram.")],"dataset")
        self.assertEqual(pred.submit("explain spatial reasoning")["pairs"],0)
        self.assertEqual(pred.last_input,"explain spatial reasoning")
        pred._rank_observed(); pred._rank_observed()
        self.assertEqual(pred.personal_pairs,0)
        pred.submit("Show the full code.")
        pred.submit("explain spatial reasoning")
        self.assertEqual(pred._rank_observed()["suggestions"][0]["input"],"Show the full code.")
        self.assertEqual(pred.personal_pairs,2)
        self.assertEqual(pred.submitted,3)

    def test_dataset_pair_order_and_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"review.jsonl"
            rows=[
                {"source":"a","sentence_index":1,"sentence":"first input","word":"a"},
                {"source":"a","sentence_index":1,"sentence":"first input","word":"b"},
                {"source":"a","sentence_index":3,"sentence":"second input","word":"c"},
                {"source":"b","sentence_index":1,"sentence":"other source"},
                {"source":"b","sentence_index":2,"sentence":"next other input"},
                {"previous_input":"explicit previous","next_input":"explicit complete response"}
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows),encoding="utf8")
            pairs,stats=read_pairs(path)
            self.assertEqual(pairs,[("first input","second input"),("other source","next other input"),("explicit previous","explicit complete response")])
            self.assertEqual(stats["duplicate_review_rows_skipped"],1)
            self.assertEqual(stats["index_gaps"],1)
            self.assertEqual(stats["explicit_pairs"],1)

    def test_whole_input_indexes_order_and_checkpoint(self):
        self.assertFalse(np.array_equal(feature_ids("one two three four"),feature_ids("four three two one")))
        pred=InputPredictor()
        pairs=[("first submitted input","My complete next input."),("different prior context","Another complete input.")]
        pred.fit(pairs,"dataset",epochs=10)
        pred.submit("first submitted input")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.npz"
            pred.save(p)
            reloaded=InputPredictor.open(p)
            self.assertEqual(reloaded._rank_observed(),pred._rank_observed())
            self.assertTrue(np.array_equal(reloaded.network.w,pred.network.w))
            reloaded.submit("A personal next input.")
            self.assertEqual(reloaded.personal_pairs,1)

if __name__=="__main__":
    unittest.main()
