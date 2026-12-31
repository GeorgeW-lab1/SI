import unittest
from spatial_reasoning import spatial_structure, compare_geometry
from word_reasoning import WordReasoner, canonical
from synthreason import tokenize

class SpatialTests(unittest.TestCase):
    def test_same_bag_reordered_is_not_same_geometry(self):
        dictionary = {"red":{"desadj"}, "birds":{"what"}, "fly":{"desverb"}, "high":{"desadv"}}
        a = spatial_structure(tokenize("red birds target fly high"),2,dictionary,canonical)
        b = spatial_structure(tokenize("red birds unknown fly high"),2,dictionary,canonical)
        reversed_sides = spatial_structure(tokenize("fly high unknown red birds"),2,dictionary,canonical)
        self.assertAlmostEqual(compare_geometry(a,b)["spatial_similarity"],1)
        self.assertLess(compare_geometry(a,reversed_sides)["spatial_similarity"],0.2)

    def test_role_analogy_without_shared_words(self):
        dictionary = {"birds":{"what"}, "fish":{"what"}, "fly":{"desverb"}, "swim":{"desverb"},
                      "high":{"desadv"}, "deep":{"desadv"}}
        a = spatial_structure(tokenize("birds target fly high"),1,dictionary,canonical)
        b = spatial_structure(tokenize("fish unknown swim deep"),1,dictionary,canonical)
        similarity = compare_geometry(a,b)
        self.assertGreater(similarity["spatial_similarity"],0.75)
        self.assertEqual(similarity["matched_nodes"],3)
        self.assertTrue(all(p["target_token"]!=p["reference_token"] for p in similarity["alignment"]))

    def test_spatial_only_deduction_without_target_rules(self):
        r = WordReasoner({"what":{"stone","brick"}, "desverb":{"drifts"}, "desadv":{"slowly"}})
        refs=[tokenize("Stone drifts slowly."),tokenize("Brick drifts slowly.")]
        r.fit(refs)
        seq=tokenize("Zorb drifts slowly.")
        self.assertEqual(r.evidence(seq,0),[])
        decision=r.compare_and_reason(seq,0,strict=True)
        self.assertEqual(decision["categories"],["what"])
        self.assertEqual(decision["deduction_methods"]["what"],"spatial_deduction")
        self.assertIn("offset:+1|role:desverb",decision["deduced_properties"]["what"]["property_intersection"])
        self.assertIn("offset:+2|role:desadv",decision["deduced_properties"]["what"]["property_intersection"])

    def test_shifted_structure_retains_order_but_penalizes_distance(self):
        d={"red":{"desadj"},"birds":{"what"},"fly":{"desverb"}}
        a=spatial_structure(tokenize("red birds target fly"),2,d,canonical)
        b=spatial_structure(tokenize("red birds unknown noise fly"),2,d,canonical)
        s=compare_geometry(a,b)
        self.assertGreater(s["spatial_similarity"],0.5)
        self.assertLess(s["spatial_similarity"],1)
        self.assertLess(s["relation_preservation"],1)

if __name__=="__main__":
    unittest.main()
