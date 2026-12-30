"""Exercise the scope, sign and provenance of the anonymous gate comparison."""

import copy
import json
import unittest

import gate_records as g
from verify import inventory


class TestGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = g.load()

    def test_table(self):
        g.verify()
        self.assertEqual(inventory(g.TEX.read_text()), (1, 7))
        self.assertEqual(len(g.NEW), 7)

    def test_gate_sign(self):
        data = copy.deepcopy(self.data)
        term = data[g.GATES]["effects"]["memory_adjustment"]["long_nll"]["interaction"]
        term["estimate"] *= -1
        with self.assertRaises(ValueError):
            g.render(data)

    def test_exploratory_design(self):
        data = copy.deepcopy(self.data)
        data[g.GATES]["protocol"]["forget_write_post_hoc"] = False
        with self.assertRaises(ValueError):
            g.render(data)

    def test_inference_direction(self):
        data = copy.deepcopy(self.data)
        gated = data[g.GATES]["effects"]["memory_adjustment"]["long_nll"]["S13-S11"]
        gated["ci95"][0] = 0.001
        with self.assertRaises(ValueError):
            g.render(data)

    def test_reader_pair(self):
        for key, value in (("retrieval", "recent"), ("supervision", "evidence")):
            data = copy.deepcopy(self.data)
            data[g.LEXICAL]["recipe"]["architecture"][key] = value
            with self.assertRaises(ValueError):
                g.render(data)

    def test_linked_count_and_units(self):
        data = copy.deepcopy(self.data)
        new = data[g.LEXICAL]["intervals"][-1]["development"]["linked"]["overall"]["learned"]
        new["exact"] -= 1 / 512
        with self.assertRaises(ValueError):
            g.render(data)
        data = copy.deepcopy(self.data)
        data[g.PAIRED]["linked"]["learned_causal_nll"]["unit"] = "answers"
        with self.assertRaises(ValueError):
            g.render(data)

    def test_short_minus_long_direction(self):
        data = copy.deepcopy(self.data)
        term = data[g.PAIRED]["language"]["change_in_context_benefit"]
        term["estimate"] = 0
        with self.assertRaises(ValueError):
            g.render(data)

    def test_paired_growth_and_interval_commitment(self):
        panel = json.loads((g.SCREENS / g.PAIRED).read_bytes())
        panel["contrasts"]["future"] = {}
        self.assertEqual(g.selected(panel, self.data), self.data[g.PAIRED])
        panel["contrasts"]["17-15"]["language"]["long_nll"]["ci95"][0] += 1e-5
        with self.assertRaises(ValueError):
            g.selected(panel, self.data)

    def test_replaced_pairing(self):
        panel = json.loads((g.SCREENS / g.PAIRED).read_bytes())
        for number in ("15", "17"):
            panel["runs"][number]["data"]["part-00129"] = "0" * 64
        with self.assertRaises(ValueError):
            g.selected(panel, self.data)
