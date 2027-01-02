"""Exercise the reader blend using only the public aggregate release."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import blend_records as b
from verify import inventory


class BlendRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = b.load()

    def reject(self, path, value):
        d = deepcopy(self.data)
        obj = d
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            b.render(d)

    def test_render_and_verify(self):
        text = b.render(self.data)
        self.assertEqual(inventory(text), (1, 6))
        self.assertNotRegex(text, r"@[A-Z_]+@|github\.com|LaLand|Relay|;")
        for phrase in ("137 rules", "8,834", "4,096", "11,778", "172 development",
                       "2.640240 & 8,252 & 50.366", "2.624100 & 8,314 & 50.745",
                       "2.622000 & 8,340 & 50.903", "[0.012272,0.025311]",
                       "0.537 percentage points", "[0.342,0.739]", "195", "107",
                       r"88.5\%", "0.002100", "[0.000751,0.003533]", "26 extra", "p=0.284"):
            self.assertIn(phrase, text)
        with patch.object(b, "TEX") as artifact:
            artifact.read_bytes.return_value = text.encode()
            b.verify()
            artifact.read_bytes.return_value = text.replace("pointwise", "joint").encode()
            with self.assertRaises(ValueError):
                b.verify()

    def test_pins_and_joins(self):
        for name in b.SOURCES:
            with patch.dict(b.SOURCES, {name: "0" * 64}), self.assertRaises(ValueError):
                b.load()
        with patch.object(b, "CONTEXT_PIN", "0" * 64), self.assertRaises(ValueError):
            b.load()
        for name, key in ((b.CHOICE, "identity"), (b.PRIMARY, "reference"),
                          (b.CONTEXT, "checkpoint"), (b.CONTEXT, "target_hash"),
                          (b.FIXED, "protocol"), (b.GREEDY, "source")):
            self.reject((name, key), "f" * 64)
        self.reject((b.HEADS, "heads", "credit"), self.data[b.HEADS]["heads"]["plain"])

    def test_selection_stays_on_training_side(self):
        alternative = "credit.final.constant3"
        self.assertLess(self.data[b.PRIMARY]["means"][alternative], self.data[b.PRIMARY]["means"][b.PICK])
        self.reject((b.PRIMARY, "chosen"), alternative)
        self.reject((b.CHOICE, "validation", alternative), 3.59)
        self.reject((b.CHOICE, "validation", "plain.initial.constant4"), 4.)
        self.reject((b.CHOICE, "n"), b.N)
        self.reject((b.CONTEXT, "step"), 8834)
        self.reject((b.CONTEXT, "split"), "test")
        self.reject((b.GREEDY, "documents"), 172)

    def test_domain_identity_even_if_mean_matches(self):
        path = (b.PRIMARY, "comparisons", b.PICK + " vs native", "domains")
        values = self.data[b.PRIMARY]["comparisons"][path[2]]["domains"]
        self.reject(path, {**values, "0": values["1"], "1": values["0"]})
        self.reject((b.CONTEXT, "results", "domain_counts"), [15, 16, 16, 17])

    def test_families_and_pointwise_intervals(self):
        a, k = b.PICK + " vs contextual", b.ARM + " vs contextual"
        original = self.data[b.PRIMARY]["comparisons"][a]
        later = self.data[b.FIXED]["loss"][k]
        self.assertEqual(original["ci95"], later["ci95"])
        self.assertNotEqual(original["adjusted"], later["adjusted"])
        self.reject((b.FIXED, "loss", k, "adjusted"), original["adjusted"])
        self.reject((b.PRIMARY, "comparisons", a, "ci95"), [.012, .025])
        self.reject((b.GREEDY, "loss", k, "ci95"), [.012, .025])
        self.reject((b.GREEDY, "accuracy", k, "ci95"), [.01, .02])
        self.reject((b.GREEDY, "accuracy", k, "p"), .00001)
        self.reject((b.FIXED, "loss", b.ARM + " vs plain.final", "meets"), True)

    def test_support_and_counts(self):
        k = b.ARM + " vs contextual"
        self.reject((b.GREEDY, "records", b.ARM, "right"), 8339)
        self.reject((b.GREEDY, "records", b.PLAIN, "nll"), 2.6241)
        self.reject((b.GREEDY, "accuracy", k, "ties"), 12)
        self.reject((b.GREEDY, "errors", k, "lost"), 106)
        self.reject((b.GREEDY, "errors", k), {"rescued": 9000, "lost": 8912})
        self.reject((b.PRIMARY, "comparisons", b.PICK + " vs contextual", "mean"), float("nan"))
