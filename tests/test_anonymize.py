import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from anonymize import (  # noqa: E402
    RingFence, assess_risk, detect, generate_records, replace, ridr,
    run_pipeline, strip_metadata,
)


class TestPipeline(unittest.TestCase):
    def test_metadata_stripped(self):
        rec = generate_records(5, seed=1)[0]
        text = strip_metadata(rec)
        for value in rec.metadata.values():
            self.assertNotIn(str(value), text)

    def test_generation_is_seeded(self):
        a = [r.text for r in generate_records(20, seed=42)]
        b = [r.text for r in generate_records(20, seed=42)]
        self.assertEqual(a, b)

    def test_direct_identifiers_detected(self):
        text = ("Hi, my name is Priya Sharma. Reach me at "
                "priya.sharma@example.com or (713) 555-0123.")
        kinds = {s.kind for s in detect(text)}
        self.assertTrue({"name", "email", "phone"} <= kinds)

    def test_obfuscated_forms_need_second_sweep(self):
        text = ("my car rattles. Reach me at priya dot sharma at example "
                "dot com. priya sharma here.")
        baseline = {s.kind for s in detect(text)}
        sweep = {s.kind for s in detect(text, second_sweep=True)}
        self.assertNotIn("email", baseline)
        self.assertIn("email", sweep)
        self.assertIn("name", sweep)

    def test_single_indirect_kept_combination_removed(self):
        lone = detect("Hello from Houston. My car rattles.")
        fix, keep = assess_risk(lone)
        self.assertEqual(fix, [])
        combo = detect("I live in Houston and I am 34 years old. "
                       "I work at Acme Logistics.")
        fix, _ = assess_risk(combo)
        self.assertGreaterEqual(len(fix), 3)

    def test_public_entity_kept(self):
        detected = detect("We meet at the Houston Public Library on "
                          "Saturdays.")
        fix, keep = assess_risk(detected)
        self.assertEqual(fix, [])
        self.assertTrue(keep)

    def test_replacement_removes_original(self):
        text = "Hi, my name is Priya Sharma and my car rattles."
        fix, _ = assess_risk(detect(text))
        out = replace(text, fix, random.Random(0))
        self.assertNotIn("Priya Sharma", out)
        self.assertIn("car rattles", out)

    def test_ridr_falls_with_recall(self):
        before = ridr([(3, 0)] * 100)
        after = ridr([(0, 3)] * 100)
        self.assertGreater(before, 0.5)
        self.assertEqual(after, 0.0)

    def test_ring_fence_blocks_high_risk(self):
        fence = RingFence(threshold=0.01)
        admitted, _ = fence.admit(["some text"], residual_risk=0.03)
        self.assertFalse(admitted)
        admitted, _ = fence.admit(["some text"], residual_risk=0.005)
        self.assertTrue(admitted)
        self.assertFalse(fence.manifest["mapping_stored"])

    def test_experiment_direction(self):
        records = generate_records(500, seed=42)
        base = run_pipeline(records, second_sweep=False)
        sweep = run_pipeline(records, second_sweep=True)
        self.assertGreater(sweep["detection_recall"],
                           base["detection_recall"])
        self.assertLess(sweep["residual_risk_after"],
                        base["residual_risk_after"])
        self.assertGreater(base["residual_risk_before"], 0.5)
        self.assertEqual(sweep["keyword_retention"], 1.0)


if __name__ == "__main__":
    unittest.main()
