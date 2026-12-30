import unittest

from loop_results import generation as gen


class GenerationEvidence(unittest.TestCase):
    def test_verified(self):
        gen.audit(gen.load(), gen.published())

    def test_wrong_part(self):
        r = gen.load()
        r["sources"]["generation"]["part"] = "16384"
        with self.assertRaises(ValueError):
            gen.verify(r)

    def test_wrong_arm(self):
        r = gen.load()
        r["results"]["linked"]["overall"]["exact"]["arms"]["two"]["estimate"] += 1 / 512
        with self.assertRaises(ValueError):
            gen.verify(r)

    def test_wrong_token_counts(self):
        r = gen.load()
        r["results"]["linked"]["tasks"]["math"]["tokens"] += 1
        with self.assertRaises(ValueError):
            gen.verify(r)

    def test_no_missing_counterfactuals(self):
        r = gen.load()
        r["results"]["single"]["removed"]["overall"]["first"]["contrasts"].pop("one_minus_project")
        with self.assertRaises(ValueError):
            gen.verify(r)

    def test_discordances(self):
        t = gen.published()
        rec = t["groups"]["linked"]["exact"]["two_minus_one"]
        rec["gains"] += 1
        rec["ties"] -= 1
        with self.assertRaises(ValueError):
            gen.audit(gen.load(), t)

    def test_identical_counts_can_mask_different_cases(self):
        pairs = [(0, 1), (1, 0), (1, 1), (0, 0)]
        rows = [
            dict(
                scores={
                    q: dict(first=x, exact=x) for q, x in zip(gen.ARMS, [a, a, b, b], strict=True)
                }
            )
            for a, b in pairs
        ]
        result = gen.count(rows)["exact"]["one_minus_project"]
        self.assertEqual(result, dict(gains=1, losses=1, ties=2))
