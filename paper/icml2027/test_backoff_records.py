"""Public aggregate and manuscript checks for both continuation panels."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import backoff_records as b
from verify import inventory


class Backoff(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = b.load()

    def reject(self, path, value):
        d = deepcopy(self.data)
        node = d
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with self.assertRaises(ValueError):
            b.render(d)

    def test_render(self):
        text = b.render(self.data)
        self.assertEqual(text, b.TEX.read_text())
        self.assertEqual(inventory(text), (1, 9))
        self.assertIn("[+0.07059,+0.11428]", text)
        self.assertIn("[-0.00639,+0.03730]", text)
        self.assertIn("[-0.01411,+0.01550]", text)
        self.assertIn("[+0.46507,+0.67259]", text)
        self.assertIn("1,728 targets", text)
        self.assertIn("16 texts", text)
        self.assertIn("Neither panel met its criterion", text)

    def test_pin_and_parent(self):
        for key in b.SOURCES:
            with patch.dict(b.SOURCES, {key: "0" * 64}), self.assertRaises(ValueError):
                b.load()
            self.reject((key, "parent"), "a" * 64)

    def test_no_pointwise_substitution(self):
        packed = self.data[b.PACKED]["results"]["all"]
        pointwise = packed["contrasts"]["fixed"]["ci95"]
        self.assertGreater(pointwise[0], 0)
        self.reject((b.PACKED, "results", "all", "contrasts", "fixed", "band95"), pointwise)
        self.reject((b.PACKED, "results", "all", "radius"), 0.01)
        self.reject((b.SHARED_TEXT, "radius"), packed["radius"])
        self.reject((b.SHARED_TEXT, "decision", "all_positive"), True)
        self.reject((b.PACKED, "criteria", "joint"), True)

    def test_denominators_and_orientation(self):
        self.reject((b.PACKED, "targets"), 8390)
        self.reject((b.PACKED, "results", "all", "contrasts", "exchange", "better"), 10)
        self.reject((b.PACKED, "activity", "all", "effects", "base", "negative"), 0.)
        self.reject((b.SHARED_TEXT, "documents"), 64)
        self.reject((b.SHARED_TEXT, "units"), "nats per target")
        self.reject((b.SHARED_TEXT, "readers", "F2", "gain", "by_domain", "math"), 0.)
        self.reject((b.SHARED_TEXT, "gaps", "adaptive", "mean"), -0.55775)
        self.reject((b.SHARED_TEXT, "readers", "Qwen", "levels", "adaptive", "mean"), 2.0)
