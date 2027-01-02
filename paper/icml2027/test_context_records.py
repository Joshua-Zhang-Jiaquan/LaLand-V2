"""Check the public contextual reader table without writing a generated insert."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import context_records as c
from verify import inventory


class Context(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = c.load()

    def reject(self, path, value):
        data = deepcopy(self.data)
        slot = data[c.TRIAL]
        for k in path[:-1]:
            slot = slot[k]
        slot[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            c.render(data)

    def test_render(self):
        text = c.render(self.data)
        self.assertEqual(inventory(text), (1, 7))
        for part in (r"\label{app:context}", r"\label{tab:context}", "768 tokens",
                     "2.640240", r"50.366\%", "3.040960", "+0.400720",
                     "[+0.354115,+0.449251]", "+4.3518", "[+3.7415,+4.9866]",
                     "1,254 / 541", "2.642820", "+0.002580", "[-0.001963,+0.007158]",
                     "0.284547", "236 / 228", "8 correct tokens", "[-0.1770,+0.2687]",
                     r"20\,MiB", r"3.4917\,s", "25 external forecasts"):
            self.assertIn(part, text)
        self.assertEqual(text.count("0.000070"), 6)
        self.assertNotIn("@@", text)
        with patch.object(c, "TEX") as output:
            output.read_bytes.return_value = text.encode()
            c.verify()
            output.read_bytes.return_value = text.replace("0.400720", "0.14").encode()
            with self.assertRaises(ValueError):
                c.verify()

    def test_panel_and_protocol(self):
        with patch.dict(c.SOURCES, {c.TRIAL: "0" * 64}), self.assertRaises(ValueError):
            c.load()
        for k in ("protocol", *c.BINDINGS):
            self.reject((k,), "a" * 64)
        self.reject(("positions_trained",), 5_000_000_000)
        self.reject(("results", "domain_counts"), [15, 17, 16, 16])
        self.reject(("results", "positions"), 240 * 256)
        self.reject(("methods_checked",), 1)

    def test_reproduction_and_multiplicity(self):
        current = self.data[c.TRIAL]["results"]
        earlier = current["reproduction"]
        for metric in ("comparison", "accuracy_differences"):
            self.assertNotEqual(current[metric]["native"]["holm"], earlier[metric]["native"]["holm"])
            self.reject(("results", metric, "native", "holm"), earlier[metric]["native"]["holm"])
            self.reject(("results", "reproduction", metric, "native", "holm"),
                        current[metric]["native"]["holm"])
            self.reject(("results", "reproduction", metric, "native", "ci95"), [.01, .02])
        self.reject(("results", "reproduction", "domain_counts"), [16, 17, 15, 16])
        self.reject(("results", "comparison", c.ALTERNATIVE, "passes"), True)
        self.reject(("results", "comparison", c.COPY, "wins"), 63)
        self.reject(("results", "comparison", c.COPY, "p"), .00001)

    def test_directions_and_top_one(self):
        self.reject(("domains", c.COPY, "math", "correct"), 4096)
        self.reject(("domains", c.ALTERNATIVE, "chinese", "nll"), 2.642820)
        self.reject(("results", "change", c.ALTERNATIVE, "lost"), 236)
        self.reject(("results", "accuracy_points", c.COPY, "domains", 0), .0276)
        self.reject(("results", "accuracy_points", c.COPY, "mean"), .043518)
        self.reject(("results", "comparison", c.COPY, "mean"), -.400720)
        self.reject(("lookup", c.COPY, "ambiguous"), 713)
        self.reject(("offline", "external_all_25_cpu", "median_seconds"), 11.6114)
