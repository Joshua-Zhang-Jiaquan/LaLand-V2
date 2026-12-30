"""Exercise membership, pairing, design and numerical caveats in the memory table."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import correction_records as c
from verify import inventory


class TestCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = c.load()

    def test_table(self):
        c.verify()
        self.assertEqual(inventory(c.TEX.read_text()), (1, 4))
        self.assertEqual(c.NEW, {c.ROWS[i][0] for i in ("18", "19", "20")})

    def test_screen_bytes(self):
        original = c.Path.read_bytes
        target = c.SCREENS / c.ROWS["19"][0]

        def changed(path):
            raw = original(path)
            return raw + b" " if path == target else raw

        with patch.object(c.Path, "read_bytes", changed), self.assertRaises(ValueError):
            c.load()

    def test_paired_growth_and_frozen_entries(self):
        panel = json.loads((c.SCREENS / c.PAIRED).read_bytes())
        panel["runs"]["future"] = {}
        panel["contrasts"]["future"] = {}
        self.assertEqual(c.selected(panel, self.data), self.data[c.PAIRED])
        for change in ("member", "bootstrap", "interval"):
            altered = deepcopy(panel)
            if change == "member":
                altered["runs"]["08"]["data"]["part-00129"] = "0" * 64
            elif change == "bootstrap":
                altered["bootstrap"]["language_seed"] += 1
            else:
                altered["contrasts"]["18-08"]["language"]["short_nll"]["ci95"][0] += 1e-8
            with self.subTest(change=change), self.assertRaises(ValueError):
                c.selected(altered, self.data)

    def test_recipe_or_audit(self):
        for i in c.ROWS:
            data = deepcopy(self.data)
            report = data[c.ROWS[i][0]]
            if i == "08":
                report["profiles"][0]["cost"]["mass_audit"]["nonpositive"] += 1
            elif i == "18":
                report["profiles"][0]["replay"]["step"] += 1
            elif i == "19":
                report["profiles"][0]["cost"]["mass_audit"] = {}
            else:
                report["recipe"]["architecture"]["correction"] = "surviving"
            with self.subTest(i=i), self.assertRaises(ValueError):
                c.render(data)

    def test_probe_and_loss(self):
        for field in ("short", "long", "net", "region_hit", "linked"):
            data = deepcopy(self.data)
            dev = data[c.ROWS["20"][0]]["intervals"][-1]["development"]
            if field in ("short", "long"):
                dev["domains"]["math"][field]["nll"] += 0.1
            elif field == "linked":
                dev["linked"]["overall"]["learned"]["exact"] = 1 / 512
            else:
                dev["domains"]["chinese"][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.render(data)

    def test_paired_direction_and_domain_replay(self):
        for term in ("long_nll", "short_nll"):
            for field in ("estimate", "domains"):
                data = deepcopy(self.data)
                effect = data[c.PAIRED]["19-08"]["language"][term]
                if field == "estimate":
                    effect[field] *= -1
                    effect["ci95"] = [-x for x in reversed(effect["ci95"])]
                else:
                    effect[field]["english"], effect[field]["math"] = (
                        effect[field]["math"],
                        effect[field]["english"],
                    )
                with self.subTest(term=term, field=field), self.assertRaises(ValueError):
                    c.render(data)
