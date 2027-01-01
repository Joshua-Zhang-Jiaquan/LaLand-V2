"""Exercise the three frozen report schemas with generated in-memory JSON only."""
from copy import deepcopy
from math import exp, log1p
from struct import pack, unpack
import unittest

from equality_probe import binding, design
from page_comparison.tests.test_summary import Blob, digest, fit as original, row
from edit_contrast import summary as s, table


def f32(x):
    return unpack("f", pack("f", x))[0]


def fixture(name, seals):
    arm, reader, loss = name.split()
    raw = original(arm, "product" if reader == "Product" else "original", *seals)
    if loss == "CE":
        return raw
    raw.pop("operation", None)
    raw.update(reader=reader.lower(), variant=loss.lower(), design=s.DESIGN, after=digest(name))
    if reader == "plain":
        raw["extra"] = [row(q.q, "no_feedback") for i in range(12) for q in binding.panel(i)
                        if arm == "P2"]
    logs, totals = [], []
    for i, ce in enumerate(raw["training"]["losses"]):
        spread = 0. if i % 2 else f32((i // 32 + 1) / 100)
        temp = 1. if loss == "Unit" else max(f32(.001), spread)
        aux = f32(log1p(exp(-spread / temp)))
        logs.append(dict(ce=ce, temperature=temp, spread=spread, signed=spread, auxiliary=aux))
        totals.append(f32(ce + f32(f32(.1) * aux)))
    raw["training"].update(contrast=logs, total=totals)
    if arm == "P2" and reader == "Product":
        wins = {2, 3, 4, 5} if loss == "Unit" else {0, 1, 2, 4, 6}
        for i in range(12):
            for j, q in enumerate(binding.panel(i)):
                raw["binding"]["rows"][8*i + 2*j] = row(
                    q.q, "intact", i in wins, layout=i, query=j)
        if loss == "Scaled":
            # Swap one successful and one failed background while preserving totals.
            for k, cell in enumerate(raw["records"]):
                n, i = cell["length"], cell["family"]
                swap = {(640, 7): False, (640, 23): True, (1280, 0): False, (1280, 10): True}
                if cell["mode"] == "intact" and (n, i) in swap:
                    raw["records"][k] = row(design.quartet(False, i, n), "intact",
                                             swap[n, i], arm=arm, length=n, family=i)
    return raw


class Reports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seals = design.inventory(), binding.inventory()
        cls.files = {fit: Blob(fixture(fit, seals)) for fit in s.FITS}
        inputs = list(reversed(cls.files.values()))
        cls.result = s.report(inputs, [x.pin for x in inputs])

    def test_primary_and_tied_alternatives(self):
        p = self.result["four_record"]
        q = p["questions"]["P2 Product"]
        self.assertEqual(q["greedy"], dict(more_than_both=True, scaled_only=1))
        self.assertEqual(q["strict"], dict(more_than_both=True, scaled_only=2))
        self.assertFalse(p["questions"]["P1 plain"]["greedy"]["more_than_both"])
        x = p["contrasts"]["P2 Product Scaled - P2 Product CE"]
        self.assertEqual(x["greedy"], dict(both=3, left_only=2, right_only=0, neither=7))
        self.assertEqual(x["strict"], dict(both=2, left_only=3, right_only=1, neither=6))
        self.assertEqual(len(p["contrasts"]), 47)
        self.assertIn("P2 plain Unit - P1 plain Unit", p["contrasts"])
        self.assertIn("P1 Product CE - P1 plain CE", p["contrasts"])

    def test_pairing_survives_equal_counts_and_length_changes(self):
        x = self.result["two_record"]["640"]["contrasts"]
        self.assertEqual(len(x), 72)
        p = x["P2 Product Scaled - P2 Product CE"]
        self.assertEqual(p["delta"]["correct"], 0)
        self.assertEqual(p["greedy"], dict(both=11, left_only=1, right_only=1, neither=11))
        y = self.result["length_change"]["P2 Product Scaled"]["intact"]
        self.assertEqual(y["greedy"], dict(both=7, left_only=1, right_only=5, neither=11))

    def test_available_controls_only(self):
        four = self.result["four_record"]["scores"]
        self.assertEqual(set(four["P2 plain CE"]), {"intact", "no_memory"})
        self.assertIn("no_feedback", self.result["two_record"]["640"]["scores"]["P2 plain CE"])
        self.assertIn("no_feedback", four["P2 plain Unit"])
        self.assertNotIn("residual_off", four["P2 plain Scaled"])
        for loss in s.LOSSES:
            controls = four["P2 Product " + loss]
            self.assertEqual(controls["residual_off"]["greedy"], 0)
            self.assertEqual(controls["no_feedback"]["greedy"], 2)

    def test_block_diagnostics_and_seals(self):
        t = self.result["training"]
        x = t["P1 plain Scaled"]
        self.assertEqual(x["sha256"], self.files["P1 plain Scaled"].pin)
        self.assertEqual(x["clipped"], 96)
        self.assertEqual([b["clipped"] for b in x["blocks"]], [16] * 6)
        self.assertEqual([b["floored"] for b in x["blocks"]], [16] * 6)
        self.assertAlmostEqual(x["blocks"][-1]["temperature"], 0.0305)
        self.assertAlmostEqual(x["blocks"][-1]["signed"], 0.03)
        self.assertEqual(t["P1 plain Unit"]["blocks"][0]["temperature"], 1.)
        self.assertEqual(set(t["P1 plain CE"]["blocks"][0]), {"ce", "clipped"})
        inputs = list(self.files.values())
        pins = [x.pin for x in inputs]
        with self.assertRaises(ValueError):
            s.report(inputs, pins[::-1])
        with self.assertRaises(ValueError):
            s.report(inputs[:-1], pins[:-1])

    def test_invalid_training_and_temperature(self):
        raw = s.pages.read(self.files["P2 plain Scaled"], self.files["P2 plain Scaled"].pin)
        for change in (
            lambda x: x.update(before=digest("mismatch")),
            lambda x: x.update(design=digest("other-registration")),
            lambda x: x["training"]["contrast"][0].update(temperature=1.),
            lambda x: x["training"]["contrast"][1].update(temperature=0.),
            lambda x: x["training"]["contrast"][0].update(ce=0.),
            lambda x: x["training"]["total"].__setitem__(0, 0.),
            lambda x: x["training"]["contrast"].pop(),
            lambda x: x["max_error"].update(no_memory=3e-5),
        ):
            obj = deepcopy(raw)
            change(obj)
            with self.assertRaises(ValueError):
                fit, item = s._normalize(obj)
                s._training(fit, item, Blob(obj).pin, self.result)

    def test_extra_stream_and_memory_guards(self):
        ordinary = [(n, i, design.quartet(False, i, n).digest())
                    for n in design.LENGTHS for i in range(design.FAMILIES)]
        questions = [(i, j, q.q.digest()) for i in range(12) for j, q in enumerate(binding.panel(i))]
        for fit, change in (
            ("P2 plain CE", lambda x: x.update(extra=[])),
            ("P2 plain Scaled", lambda x: x["extra"].reverse()),
            ("P2 Product Unit", lambda x: x["extra"][96].update(mode="intact")),
            ("P2 Product CE", lambda x: x["extra"].pop()),
            ("P1 plain CE", lambda x: x["records"][0].update(hits=[False] * 4)),
            ("P1 plain Unit", lambda x: x["binding"]["rows"][1].update(margin=[0., -1., 0., 0.])),
        ):
            data = s.pages.read(self.files[fit], self.files[fit].pin)
            change(data)
            with self.assertRaises(ValueError):
                _, item = s._normalize(data)
                s._ordered(fit, item, ordinary, questions, {})

    def test_case_free_table_and_inconsistent_counts(self):
        blob = Blob(self.result)
        md = table.render(s.pages.read(blob, blob.pin))
        self.assertIn("P2 Product met the primary criterion.", md)
        self.assertIn("| P2 Product | greedy | 3 | 4 | 5 | yes | 1 |", md)
        self.assertIn("unavailable for plain P2", md)
        for value in ('"digest":', '"minimum_signed_margin":', '"ci95":',
                      binding.panel(5)[1].q.digest(), design.quartet(False, 3, 640).digest()):
            self.assertNotIn(value, blob.text + md)
        bad = deepcopy(self.result)
        bad["four_record"]["contrasts"]["P2 Product Scaled - P2 Product CE"]["strict"]["both"] += 1
        with self.assertRaises(ValueError):
            table.render(bad)


if __name__ == "__main__":
    unittest.main()
