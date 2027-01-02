from copy import deepcopy
from unittest import TestCase

import numpy as np

from ordinary_backoff import LEVELS, stats, table, wire
from ordinary_backoff.identity import header


class Projection(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(17)
        panel = rng.uniform(1., 3., (240,len(LEVELS),256))
        panel[:,1] = panel[:,0] - .06
        panel[:,2] = panel[:,1] - .02
        panel[:,4] = panel[:,2] - .01
        longer = (panel[:,5].mean(1)+.2)
        checks = np.zeros((240,4))
        counts = np.zeros((240,3,3),int)
        res = stats.analyze(panel,longer,checks,counts)
        cls.example = dict(header("9"*64),deviation=0.,**res)

    def test_round_trip(self):
        r = deepcopy(self.example)
        self.assertEqual(wire(r),wire(table.validate(r)))
        page = table.render(r)
        self.assertIn("61,440",page)
        self.assertIn("Native 16K",page)
        self.assertIn("Keyed 4K",page)
        self.assertIn("Additional index history",page)

    def test_aggregate_changes_fail(self):
        cases = [
            ("seed", 0), ("documents", 16), ("selection",0), ("private_endpoint","1"*64),
            ("support.local.short",100000), ("prefix.online",1.),
            ("prefix.error",.1), ("deviation",.1), ("radius",.12),
            ("levels.online4.by_domain.math",0.),
            ("estimates.short_keys.mean",.2), ("estimates.opening.ties",120),
            ("estimates.neural.ci95",[1.,-2.]), ("slots.first.short_keys.mean",.9),
            ("decision.short_keys",False), ("prefix.tracker",float("nan"))]
        for path,wrong in cases:
            with self.subTest(path=path):
                result=deepcopy(self.example)
                loc=result
                *parts, key=path.split(".")
                for p in parts:
                    loc=loc[p]
                if type(loc[key]) is type(wrong):
                    self.assertNotEqual(loc[key],wrong)
                loc[key]=wrong
                with self.assertRaises(ValueError):
                    table.validate(result)
        with self.assertRaises(ValueError):
            table.validate(dict(self.example,records=[]))

    def test_individual_terms_do_not_enter_projection(self):
        self.assertFalse({"record","ids","ce","entries","keys","indices","rows"} & set(self.example))
