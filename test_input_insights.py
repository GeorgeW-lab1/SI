import json
import tempfile
import unittest
from pathlib import Path
from input_predictor import InputPredictor,exact_trigrams
from input_insights import InsightIndex

class InsightTests(unittest.TestCase):
    def test_reordered_concepts_without_exact_trigrams(self):
        p=InputPredictor()
        p.fit([("copper oxide laboratory","Calibrate the copper sensor."),
               ("copper oxide measurement","Measure the copper sensor.")],"dataset",epochs=2)
        q="calibration oxide copper"
        self.assertFalse(exact_trigrams(q)&exact_trigrams("copper oxide laboratory"))
        result=p.predict(q)
        self.assertTrue(result["suggestions"])
        self.assertIn("copper",result["matched_contexts"][0]["insights"]["shared_concepts"])
        self.assertEqual(result["matched_contexts"][0]["insights"]["trigram_similarity"],0)
        self.assertEqual(p.predict("unrelated phrase")["suggestions"],[])

    def test_associations_learned_from_distinct_dataset_inputs(self):
        p=InputPredictor()
        p.fit([("copper oxide laboratory","Calibrate copper."),
               ("copper oxide measurement","Measure copper."),
               ("cuprous oxide electrode","Check electrode."),
               ("cuprous oxide spectroscopy","Measure spectrum.")],"dataset",epochs=2)
        r=p.predict("cuprous testing",top=5)
        copper=[x for x in r["matched_contexts"] if x["input"].startswith("copper")]
        self.assertTrue(copper)
        self.assertIn("oxide",copper[0]["insights"]["association_bridges"])
        self.assertFalse(copper[0]["insights"]["shared_concepts"])
        # Repeating an observed context does not multiply corpus association evidence.
        before=p.insights.neighbours["copper"]
        p.fit([("copper oxide laboratory","Calibrate copper.")]*3,"dataset",epochs=1)
        self.assertEqual(before,p.insights.neighbours["copper"])

    def test_structured_annotations_and_no_unaccepted_labels(self):
        rows=[
            {"previous_input":"copper oxide sensor","next_input":"Measure the sensor.",
             "word":"oxide","token_index":1,"status":"inferred","categories":["what"],
             "spatial_structure":{"nodes":[{"x":-1,"roles":["what"]}]},
             "deduced_properties":{"what":{"property_intersection":["offset:-1|role:what"],"witnesses":["semiconductor"]}}},
            {"previous_input":"cuprous oxide electrode","next_input":"Check the electrode.",
             "word":"cuprous","token_index":0,"status":"review","categories":["unknown"],
             "candidates":[{"category":"feel","score":3}],
             "deduced_properties":{"feel":{"property_intersection":["offset:+1|role:feel"]}}}
        ]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"data.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows),encoding="utf8")
            p=InputPredictor()
            stats=p.learn_dataset(path,epochs=2)
            self.assertEqual(stats["insight_rows"],2)
            note=p.insights.annotations["cuprous oxide electrode"]
            self.assertEqual(note["hypotheses"],{"feel"})
            self.assertEqual(note["deduced"],set())
            self.assertEqual(note["roles"],{})
            result=p.predict("copper oxide sensor")
            self.assertIn("offset:-1|role:what",result["matched_contexts"][0]["insights"]["supported_deduced_properties"])
            analogy=p.predict("semiconductor testing")
            self.assertTrue(analogy["suggestions"])
            self.assertIn("semiconductor",analogy["matched_contexts"][0]["insights"]["structural_analog_matches"])
            cp=Path(d)/"model.npz"
            p.save(cp)
            reopened=InputPredictor.open(cp)
            self.assertEqual(reopened.predict("copper oxide sensor"),result)
            # Only predecessor records are indexed; targets are not query features.
            self.assertNotIn("measure the sensor .",p.insights.corpus)

if __name__=="__main__":
    unittest.main()
