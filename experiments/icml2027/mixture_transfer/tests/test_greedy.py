"""Synthetic mutations of released aggregate fields. No histories or predictions."""

from copy import deepcopy
import math
import unittest

from mixture_transfer import greedy as g


CONTEXT = "credit.final vs contextual"
CREDIT = "credit.final vs credit.initial"
PLAIN = "plain.final vs plain.initial"


class GreedyAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = g.entries()

    def reject(self, field, value, fixed=False):
        args = deepcopy(self.original)
        node = args[int(fixed)]
        for k in field[:-1]:
            node = node[k]
        node[field[-1]] = value
        with self.subTest(field=field, value=value), self.assertRaises(ValueError):
            g.verify(*args)

    def test_order_coverage_and_report(self):
        report = g.verify(*self.original)
        self.assertEqual(len(g.FORECASTS), 16)
        self.assertEqual(len(g.PAIRS), 18)
        self.assertEqual(sum(v["meets"] for v in report["loss"].values()), 8)
        self.assertEqual(sum(v["meets"] for v in report["accuracy"].values()), 7)
        self.assertEqual(report["records"][g.ARM]["right"], 8340)
        self.assertEqual(report["errors"][CONTEXT], {"rescued": 195, "lost": 107})
        self.assertEqual(report["errors"][CREDIT], {"rescued": 69, "lost": 39})
        self.assertFalse(report["accuracy"][CREDIT]["meets"])
        self.assertFalse(report["loss"][CREDIT]["meets"])
        text = g.render()
        self.assertEqual(text.encode(), (g.HERE / "GREEDY.md").read_bytes())
        self.assertIn("+0.537", text)
        self.assertIn("0.144899", text)
        self.assertIn("0.005523", text)
        self.assertEqual(text.count(" | Yes |"), 7)
        self.assertEqual(text.count(" | No |"), 11)
        with self.assertRaisesRegex(ValueError, "changed input"):
            g.pinned("mix-dense-primary.json", g.FIXED)

    def test_changed_or_missing_fields(self):
        for field, value in (("source", g.STUDY), ("id", "0" * 64), ("reader", "plain.final"),
                             ("documents", 64.), ("mean_seconds", [0, 1, 2, -1]),
                             ("mean_seconds", [0, 1, 2]), ("maximum", 0.), ("maximum", 1.6e-5)):
            self.reject((field,), value)
        for field in ("records", "loss", "accuracy", "errors"):
            data, fixed = deepcopy(self.original)
            data[field]["extra"] = data[field].pop(next(iter(data[field])))
            with self.subTest(field=field), self.assertRaises(ValueError):
                g.verify(data, fixed)
        self.reject(("accuracy", CONTEXT, "domains"), {"0": 0., "1": 0., "2": 0.})
        self.reject(("records", g.ARM, "right"), True)
        self.reject(("records", g.ARM, "accuracy"), 0.50903)
        self.reject(("records", g.ARM, "nll"), math.inf)
        self.reject(("errors", CONTEXT, "lost"), False)
        self.reject(("accuracy", CONTEXT, "meets"), 1)

    def test_fixed_cross_checks(self):
        self.reject(("protocol",), g.PRIMARY, fixed=True)
        self.reject(("means", "follow.final"), 2.624, fixed=True)
        self.reject(("loss", CONTEXT, "ci95", 0), .011, fixed=True)
        self.reject(("loss", CONTEXT, "adjusted"), .00078, fixed=True)
        self.reject(("loss", CONTEXT, "p"), math.nan, fixed=True)
        self.reject(("loss", CONTEXT, "without_best"), .017, fixed=True)

    def test_correction_coverage_and_overlapping_triples(self):
        self.reject(("errors", CONTEXT, "rescued"), 196)
        self.reject(("errors", CONTEXT), dict(rescued=8252, lost=8164))
        self.reject(("errors", CONTEXT), dict(rescued=89, lost=1))
        # This preserves both marginals and leaves a valid pair in isolation,
        # but cannot overlap with the two Credit-vs-Plain correctness tables.
        data, fixed = deepcopy(self.original)
        data["errors"][PLAIN] = dict(rescued=410, lost=400)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            g.verify(data, fixed)

    def test_history_and_domain_arithmetic(self):
        self.reject(("accuracy", CONTEXT, "ties"), 12)
        self.reject(("accuracy", CONTEXT, "mean"), 0.00537)
        self.reject(("accuracy", CONTEXT, "without_best"), .00508)
        self.reject(("accuracy", CONTEXT, "without_best"), .005370)
        self.reject(("accuracy", CONTEXT, "ci95"), [.007, .002])
        self.reject(("accuracy", CONTEXT, "ci95", 0), .00341)
        self.reject(("accuracy", CONTEXT, "ci95", 0), math.nan)
        data, fixed = deepcopy(self.original)
        data["accuracy"]["credit.final vs edit"].update(wins=14, ties=44)
        with self.assertRaisesRegex(ValueError, "domain sign"):
            g.verify(data, fixed)
        for step in (1 / 4096, .5 / 4096):
            data, fixed = deepcopy(self.original)
            d = data["accuracy"][PLAIN]["domains"]
            d["0"] += step
            d["1"] -= step
            with self.assertRaises(ValueError):
                g.verify(data, fixed)
        data, fixed = deepcopy(self.original)
        d = data["accuracy"][CONTEXT]["domains"]
        d["0"] += .5 / 4096
        d["1"] -= .5 / 4096
        with self.assertRaisesRegex(ValueError, "domain counts"):
            g.verify(data, fixed)

    def test_holm_two_groups_sign_grid_and_decisions(self):
        for metric in ("accuracy", "loss"):
            for field, value in (("p", 0.), ("p", .00001), ("holm", .00036),
                                 ("adjusted", .00018), ("meets", False)):
                self.reject((metric, CONTEXT, field), value)
            self.reject((metric, CREDIT, "meets"), True)
        self.reject(("accuracy", PLAIN, "adjusted"), 1.76)
        self.reject(("accuracy", CREDIT, "adjusted"), .144899)
        # The later, larger raw p inherits the earlier Holm maximum.
        key = "credit.final vs credit.final.sparse"
        self.reject(("accuracy", key, "holm"), self.original[0]["accuracy"][key]["p"] * 5)


if __name__ == "__main__":
    unittest.main()
