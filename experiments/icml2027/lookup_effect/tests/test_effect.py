"""Counterexamples and paired algebra on synthetic costs."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from calibrated_cache.schema import ORDER
from calibrated_cache.stats import level
from lookup_effect import contrasts, meta
from lookup_effect.run import summarize
from lookup_effect.table import render, validate


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = np.random.default_rng(1002).uniform(.8,2,(240,len(ORDER)))
        cls.rows = [dict(levels=v) for v in cls.matrix]
        cls.out = dict(meta(),**summarize(cls.rows))
        cls.source = {"levels":dict(zip(ORDER,map(level,cls.matrix.T),strict=True))}

    def test_interactions(self):
        x = {k:10. for k in ORDER}
        x.update(adaptive4=13.,exchange=11.,calibrated4=10.,calibrated16=9.,
                 calibrated_exchange=12.,constant4=11.,constant16=8.,constant_exchange=9.)
        z = contrasts(x)
        self.assertEqual(len(z),12)
        self.assertEqual([z[k] for k in ("crop C minus A","swap C minus A")],[-2.,2.])
        self.assertEqual([z[k] for k in ("crop C minus F","swap C minus F")],[-2.,2.])
        self.assertEqual(z["intact F minus C"],-1.)
        self.assertEqual(z["intact A minus C"],1.)

    def test_common_draws(self):
        s = summarize([dict(levels=w) for w in self.matrix.reshape(120,2,-1)[:,::-1].reshape(self.matrix.shape)])
        self.assertEqual(s["effects"],self.out["effects"])
        x = self.matrix.copy()
        x[:,ORDER.index("adaptive4")] = x[:,ORDER.index("intact")]+.0625
        q = summarize([dict(levels=v) for v in x])["effects"]["crop A"]
        self.assertIsNone(q["band95"])
        self.assertEqual(q["positive"],120)

    def test_pair_determinism(self):
        # Opposite perturbations within every pair have no sampling uncertainty.
        x = self.matrix.copy()
        x[:,ORDER.index("adaptive4")] = x[:,ORDER.index("intact")]+np.tile([.125,-.125],120)
        q = summarize([dict(levels=v) for v in x])["effects"]["crop A"]
        self.assertEqual((q["positive"],q["negative"],q["ties"],q["scale"]),(0,0,120,0.))
        with self.assertRaises(ValueError):
            summarize(self.rows[2:])

    def test_schema(self):
        with patch("lookup_effect.table.parent",return_value=self.source):
            self.assertIn("crop C minus A",render(self.out))
            for key,value in (("positive",True),("ties",119),("band95",None),("mean",0.),
                              ("scale",float("inf")),("unscaled95",[0.,0.])):
                d = deepcopy(self.out)
                d["effects"]["crop C minus A"][key] = value
                with self.subTest(field=key),self.assertRaises(ValueError):
                    validate(d)
            for key,value in (("parent","a"*64),("critical",0.),("pairs",117),("seed",43)):
                with self.assertRaises(ValueError):
                    validate(dict(self.out,**{key:value}))
