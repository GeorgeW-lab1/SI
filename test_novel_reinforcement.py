import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from input_predictor import InputPredictor
from novel_input import OriginalityGuard, signature
from reinforcement import curve

CONTEXT="explain the experiment with the model"
TARGETS=[
    "Please describe the experiment and compare the numerical results.",
    "Explain the model with a diagram and discuss possible errors.",
    "Please summarize the results with a clear explanation.",
    "Explain the physical process and provide a numerical example.",
    "Provide a concise explanation with a diagram of the experiment.",
    "Discuss the experimental results and describe the physical process.",
    "Please compare the model and provide the raw measurements.",
    "Describe the experiment with a clear diagram and explain the assumptions.",
]

def trained():
    p=InputPredictor()
    p.fit([(CONTEXT,t) for t in TARGETS],"dataset",epochs=2)
    return p


class NovelReinforcementTests(unittest.TestCase):
    def test_copy_and_near_copy_guard(self):
        g=OriginalityGuard(["Please provide the complete circuit diagram with dimensions.",
                            "Measure the sensor and explain the electrical response."])
        self.assertFalse(g.accepts("PLEASE provide the complete circuit diagram with dimensions!"))
        self.assertFalse(g.accepts("Please provide the complete circuit diagram with annotations."))
        self.assertFalse(g.accepts("The complete circuit diagram"))
        self.assertFalse(g.accepts("Measure the device and explain the electrical response."))
        self.assertTrue(g.accepts("Describe the diagram and measure the voltage."))

    def test_public_output_never_exposes_training_messages_or_evidence(self):
        p=trained(); r=p.predict(CONTEXT)
        self.assertTrue(r["suggestions"])
        g=OriginalityGuard([CONTEXT,*TARGETS])
        for suggestion in r["suggestions"]:
            self.assertEqual(set(suggestion),{"input","score"})
            self.assertTrue(g.accepts(suggestion["input"]))
            self.assertNotIn(signature(suggestion["input"]),{signature(t) for t in TARGETS})
        self.assertNotIn("matched_contexts",r)
        self.assertNotIn("previous_input",r)
        self.assertNotIn("insight_evidence",json.dumps(r))
        self.assertEqual(p.predict("unrelated phrase")["suggestions"],[])

    def test_insufficient_diversity_abstains(self):
        p=InputPredictor()
        p.fit([(CONTEXT,TARGETS[0])]*20,"dataset",epochs=1)
        r=p.predict(CONTEXT)
        self.assertEqual(r["suggestions"],[])
        self.assertEqual(r["status"],"insufficient_distinct_evidence")

    def test_explicit_feedback_curves_attempts_and_persists(self):
        p=trained(); first=p.predict(CONTEXT)
        rejected=first["suggestions"][0]["input"]
        original_pairs=p.dataset_pairs
        p.feedback(rejected,-1,CONTEXT,first["search_stage"])
        again=p.predict(CONTEXT)
        self.assertGreater(again["reinforcement_stage"],first["reinforcement_stage"])
        self.assertGreater(again["attempts"],first["attempts"])
        self.assertTrue(again["suggestions"])
        self.assertNotIn(signature(rejected),{signature(v["input"]) for v in again["suggestions"]})
        negative=p.feedback_memory.reward_map(CONTEXT,p.tokenizer)
        self.assertTrue(any(v<0 for v in negative.values()))
        approved=again["suggestions"][0]["input"]
        p.feedback(approved,1,CONTEXT)
        positive=p.feedback_memory.reward_map(CONTEXT,p.tokenizer)
        self.assertTrue(any(v>0 for v in positive.values()))
        self.assertEqual(p.feedback_memory.stages[CONTEXT],0)
        self.assertEqual(p.dataset_pairs,original_pairs)
        self.assertEqual(p.personal_pairs,0)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.npz"
            p.save(path)
            q=InputPredictor.open(path)
            self.assertEqual(q.feedback_memory.record(),p.feedback_memory.record())
            self.assertEqual(q.predict(CONTEXT),p.predict(CONTEXT))

    def test_attempt_curve_is_bounded_and_escalates(self):
        p=trained()
        self.assertEqual([curve(i) for i in range(7)],[64,80,128,208,320,464,640])
        with patch("input_predictor.NovelTrigramGenerator.generate",return_value=[]) as fake:
            r=p.predict(CONTEXT,max_attempts=300)
            self.assertEqual(r["attempts"],300)
            self.assertEqual(r["suggestions"],[])
            self.assertEqual([c.args[2] for c in fake.call_args_list],[64,80,128,28])

if __name__=="__main__":
    unittest.main()
