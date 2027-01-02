"""Keep the calibrated claims tied to the right histories, effects and families."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import calibration_records as c
from verify import inventory


class Calibration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = c.load()

    def reject(self, path, value):
        d = deepcopy(self.data)
        obj = d
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            c.render(d)

    def test_build(self):
        text = c.render(self.data)
        self.assertEqual(c.TEX.read_text(), text)
        self.assertEqual(inventory(text), (1, 12))
        for part in ("3.266350", "27,130", "+0.093404", "-0.057808", "61,440",
                     "[+0.023702,+0.091984]", "[+0.029353,+0.097549]", "96/120",
                     "[-0.001003,+0.009788]", "[+0.001825,+0.012718]",
                     "265,969", "266,241", "[-0.000263,+0.013573]", "18/20",
                     "[+0.001974,+0.032077]", "[-0.013581,+0.016521]", "0.542195"):
            self.assertIn(part, text)
        main = (c.ROOT / "main.tex").read_text()
        c.verify(main)
        with self.assertRaises(ValueError):
            c.verify(main.replace("beyond 262K remained uncertain", "at all distances"))
        for nats in ("0.058", "0.063"):
            with self.assertRaises(ValueError):
                c.verify(main.replace(nats, "0.10"))

    def test_commitments(self):
        for key in c.SOURCES:
            with patch.dict(c.SOURCES, {key: "0" * 64}), self.assertRaises(ValueError):
                c.load()
        self.reject((c.CACHE, "parent"), c.SOURCES[c.PACKED])
        self.reject((c.CHANGE, "parent"), c.SOURCES[c.SHARED_TEXT])
        self.reject((c.TAILS, "metadata", "checkpoint"), "f" * 64)
        self.reject((c.QUALIFIED, "inputs"), "a" * 64)

    def test_distinct_controls(self):
        history = self.data[c.CACHE]["contrasts"]["history"]
        self.reject((c.CACHE, "contrasts", "history", "band95"), history["ci95"])
        self.reject((c.CACHE, "decision", "extra_history"), False)
        self.reject((c.CACHE, "views", "intact", "cost", "supported"), 61440)
        effects = self.data[c.CHANGE]["effects"]
        self.reject((c.CHANGE, "effects", "crop C minus A", "mean"), history["mean"])
        self.reject((c.CHANGE, "effects", "swap C minus A", "band95"),
                    effects["swap C minus A"]["unscaled95"])

    def test_populations_and_distances(self):
        self.reject((c.STATUS, "domains"), {"math": 10, "zh": 10})
        self.reject((c.STATUS, "distance"), 265969)
        self.reject((c.PACKED, "minimum_lag"), 266241)
        self.reject((c.PACKED, "contrasts", "recent", "trimmed"), 0.1)
        self.reject((c.TAILS, "simultaneous", "passed"), True)
        self.reject((c.TAILS, "simultaneous", "stratified"), True)

    def test_shared_units_and_uncertainty(self):
        self.reject((c.SHARED_TEXT, "bytes"), 4096)
        self.reject((c.SHARED_TEXT, "decision", "all_positive"), True)
        self.reject((c.SHARED_TEXT, "gap", "mean"), -0.542195)
        gain = self.data[c.SHARED_TEXT]["readers"]["Qwen"]["gain"]
        self.reject((c.SHARED_TEXT, "readers", "Qwen", "gain", "band95"), gain["ci95"])
