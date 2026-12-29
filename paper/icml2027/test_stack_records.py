"""Anonymous paper checks for eight endpoints, paired contrasts and synthetic operators."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import stack_records as records


class FullDesign(unittest.TestCase):
    def setUp(self):
        self.data, self.pins = records.inputs()
        self.factorial = self.data["factorial-full.json"]
        self.summary = self.data["summary.json"]

    def rejects(self, message):
        with self.assertRaisesRegex(ValueError, message):
            records.render(self.data, self.pins)

    def test_clean_and_stale_generation(self):
        result = records.render(self.data, self.pins)
        self.assertEqual(result, records.render(*records.inputs()))
        self.assertEqual(len(result["flat_rows.tex"].splitlines()), 4)
        self.assertIn("-0.0848 [-0.1071, -0.0620]", result["stack.tex"])
        self.assertIn("-0.0143 [-0.0194, -0.0091]", result["stack_detail.tex"])
        self.assertIn("0.0023 [-0.0070, 0.0121]", result["stack_detail.tex"])
        self.assertNotRegex("".join(result.values()), r"@[A-Z]+@")
        with TemporaryDirectory() as folder:
            path = Path(folder)
            for name, text in result.items():
                (path / name).write_text(text)
            records.verify(path=path)
            (path / "flat_rows.tex").write_text(result["flat_rows.tex"].splitlines()[0])
            with self.assertRaisesRegex(ValueError, "stale stack"):
                records.verify(path=path)

    def test_orientation_using_direct_means(self):
        rows = {i: records.state.endpoint(self.data[records.NAMES[i]]) for i in records.BITS}
        score = lambda i: rows[i]["causal"]
        effect = lambda i: rows[i]["metrics"]["short"]["nll"] - score(i)
        stack = lambda v: (v(30) - v(29)) - (v(28) - v(27)) - (v(26) - v(25)) + (v(21) - v(17))
        late = self.factorial["steps"]["512"]
        self.assertAlmostEqual(stack(score), late["long_nll"]["flat:ar:loop"]["estimate"])
        self.assertAlmostEqual(stack(effect), late["context_benefit"]["flat:ar:loop"]["estimate"])
        self.assertEqual(len(records.TERMS), 19)
        self.assertEqual(
            sum(len(terms) for q in self.factorial["steps"].values() for terms in q.values()), 399
        )
        self.assertEqual(len(records.PAIRS) * sum(map(len, self.factorial["steps"].values())), 252)

    def test_pooled_design_cannot_substitute_for_subset(self):
        self.factorial["members"][0]["endpoint_hours"] += 0.01
        self.rejects("hierarchical subset")

    def test_stack_swap(self):
        self.factorial["members"][4]["bits"][0] = 0
        self.rejects("unmatched factorial member")

    def test_omit_incomplete_arm(self):
        self.data[records.FLAT[30]]["status"] = "partial"
        self.rejects("stack comparison")

    def test_not_equal_weights(self):
        self.data[records.state.INITIAL]["arms"]["29"]["fingerprint"] = "altered"
        self.rejects("stack comparison")

    def test_changed_retrieval(self):
        self.data[records.FLAT[30]]["recipe"]["architecture"]["retrieval"] = "indexed"
        self.rejects("stack comparison")

    def test_changed_exposure(self):
        self.data[records.FLAT[30]]["positions"] -= 524288
        self.rejects("stack comparison")

    def test_single_key_denominator(self):
        doc = self.data[records.FLAT[29]]["intervals"][-1]["development"]
        doc["domains"]["english"]["net"] += 1
        self.rejects("unmatched answers")

    def test_wrong_coverage(self):
        doc = self.data[records.FLAT[28]]["intervals"][-1]["development"]
        doc["linked"]["overall"]["complete_hits"] += 1
        self.rejects("unmatched answers")

    def test_invert_three_way(self):
        a = self.factorial["coefficients"]["flat:ar:loop"]
        a[:] = [-v for v in a]
        self.rejects("factorial design")

    def test_changed_effect_within_interval(self):
        self.factorial["steps"]["512"]["context_benefit"]["flat:ar:loop"]["estimate"] += 0.0002
        self.rejects("paired estimate")

    def test_changed_early_ic(self):
        self.factorial["steps"]["256"]["long_nll"]["loop-30-29"]["ci95"][1] += 0.01
        self.rejects("simple contrast")

    def test_changed_clock(self):
        self.data["timing-full.json"]["records"][5]["validation_and_sync_seconds"] += 5
        self.rejects("clock mismatch")

    def test_claims_training(self):
        self.summary["plan"]["optimizer_updates"] = 1
        self.rejects("incomplete synthetic")

    def test_missing_failure(self):
        self.summary["derived"]["checks"]["correction-contrast"] = True
        self.rejects("correction result")

    def test_missed_warning(self):
        self.summary["records"]["correction-contrast"]["stats"]["sum_flagged"] = 1
        self.rejects("stress result")

    def test_invalid_runtime(self):
        rows = self.summary["records"]["kv-shared-grouped"]["intervals"]
        for r in rows:
            r["max_wall_ms"] *= 2
        self.rejects("timing or allocation")

    def test_forward_only_is_insufficient(self):
        self.summary["records"]["kv-prior-sparse"]["stats"]["sum_gradient_diff"] = 0
        self.rejects("archive parity")


if __name__ == "__main__":
    unittest.main()
