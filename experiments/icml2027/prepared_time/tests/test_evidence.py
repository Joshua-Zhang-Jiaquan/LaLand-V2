"""Public evidence checks including order, warmups and loss agreement."""

from copy import deepcopy
import unittest

from prepared_time import HERE, read, verify
from prepared_time.table import tables

PIN = "58c3dead749e14e84f32ff9cf9de6101aee6edcbcf06fb507a354bae12c6cf93"


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.doc = read(HERE / "trained-11394.json", PIN)

    def test_file(self):
        self.assertEqual("\n".join(tables(self.doc)) + "\n", (HERE / "TABLES.md").read_text())

    def test_modified_data(self):
        for key in ("order", "decisions", "work", "casts", "setup", "elapsed", "report", "trace"):
            d = deepcopy(self.doc)
            group = d["audit"]["clean"]["BD"]
            if key == "order":
                d["trials"][4].reverse()
            if key == "decisions":
                d["trials"][0][1]["observed"]["observed"]["posterior_nll"] += 0.1
            if key == "work":
                group["counts"]["B"]["body"] *= 2
            if key == "casts":
                group["counts"]["B"]["forward"]["table_casts"] -= 1
            if key == "setup":
                group["counts"]["D"]["setup"]["weight_cast_values"] += 1
            if key == "elapsed":
                d["trials"][3][2]["wall"][0] = -1
            if key == "report":
                d["report"]["cpu"]["ratios"]["AD"]["total"]["median"] *= 2
            if key == "trace":
                group["traces"]["D"] = "0" * 64
            with self.assertRaises(ValueError, msg=key):
                verify(d)
