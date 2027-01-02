"""Generated histories and fabricated aggregate commitments only."""

from copy import deepcopy
from math import log
import unittest
from unittest.mock import patch

import numpy as np

from backoff_state import EMPTY
from ordinary_backoff import LEVELS, SOURCES

from repeat_contribution import EFFECTS, FIELDS, header
from repeat_contribution.measure import FIRST, OPENING, State, explain, inputs
from repeat_contribution.run import Panel
from repeat_contribution.table import reconcile, render


class Attribution(unittest.TestCase):
    def test_support_and_distance(self):
        t = FIRST
        x = inputs(((t-1, 7, 4), (OPENING+1, 8, 5), (OPENING-1, 7, 5)), EMPTY, t)
        # A newer four-key candidate does not vote if a longer key wins.
        self.assertEqual(x.classify(7, t, {7}), ("four", "four_plus", "earlier"))
        self.assertEqual(x.classify(8, t, {8})[2], "local257_plus")
        self.assertEqual(x.classify(9, t, {9})[1:], ("unsupported", "missed"))
        self.assertEqual(x.classify(9, t, {7})[2], "absent")
        # The longest support and the newest support may be different votes.
        short = (((t-32, 5), (t-33, 6)), ((t-256, 7),), ((OPENING-1, 5), (100, 5)))
        y = inputs((), short, t)
        self.assertEqual(y.classify(5, t, {5}), ("short", "three", "local1_32"))
        for token in (6, 7):
            self.assertEqual(y.classify(token, t, {token})[2], "local33_256")
        self.assertEqual(inputs((), EMPTY, t).classify(2,t,{2}), ("none","unsupported","missed"))

    def test_illegal_postings(self):
        t = FIRST
        for row, group in ((((t, 1, 4),), EMPTY), (((10, 1, 12),), EMPTY),
                           ((), (((t, 1),), (), ())), (((12,1,4),), (((8,1),),(),()))):
            with self.assertRaises(ValueError):
                inputs(row, group, t)

    def test_absolute_credit_and_carry(self):
        t, p = FIRST, 600
        a = inputs(((p, 2, 4),), EMPTY, t, OPENING)
        b = inputs(((OPENING+p+1, 3, 5),), EMPTY, t+1)
        c = inputs(((OPENING+p+2, 3, 5),), EMPTY, t+1)
        self.assertEqual(a.signature, inputs(((OPENING+p,2,6),),EMPTY,t).signature)
        (_, _, pred), after = State().observe(a,t,8.,2)
        # Independently compute the very first 1/4 online vote and 1/64 keyed vote.
        online = .75*np.exp(-8.) + .25
        self.assertAlmostEqual(pred, -log(online*63/64+1/64))
        self.assertEqual(after.tracker.active[0][0], OPENING+p)
        copied = after.observe(b,t+1,8.,3)[0]
        nearby = after.observe(c,t+1,8.,3)[0]
        self.assertEqual(copied[0], nearby[0])
        self.assertLess(copied[2], nearby[2])
        self.assertGreater(State().observe(b,t+1,8.,3)[0][2], copied[2])
        self.assertEqual(after.observe(b,t+1,8.,3)[0], copied)

    def test_short_posterior_only(self):
        t = FIRST
        a = inputs((), (((80, 8), (77, 8)), (), ()), t)
        b = inputs((), (((81, 8),), (), ()), t+1)
        self.assertEqual(a.signature,b.signature)
        first, after = State().observe(a,t,8.,8)
        self.assertAlmostEqual(first[2], -log((191*np.exp(-8.)+1)/192))
        self.assertEqual(first[2], State().observe(b,t+1,8.,8)[0][2])
        self.assertLess(after.observe(b,t+1,8.,8)[0][2], first[2])
        self.assertEqual(after.observe(inputs((),EMPTY,t+1),t+1,8.,8)[0][2], 8.)


def synthetic():
    rng = np.random.default_rng(12)
    a,b = rng.integers(0,17,(2,16384),dtype="<u4")
    native = rng.uniform(1,8,256)
    a[-99:] = a[:99]
    return a, b, native


def enlarged(panel, m):
    out = deepcopy(panel)
    out["support"] = {v:{k:q*m for k,q in row.items()} for v,row in panel["support"].items()}
    for effect in out["effects"].values():
        for name, margin in effect.items():
            for c in ([margin] if name == "total" else margin.values()):
                c["n"] *= m
    return out


class Projection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = Panel()
        cls.rows = []
        def emit(*item):
            cls.rows.append(item)
            x.emit(*item)
        cls.terms, coverage = explain(*synthetic(), emit)
        x.add(cls.terms, coverage)
        domain = enlarged(x.finish(), 60)
        pool = enlarged(x.finish(), 240)
        def both(v):
            return dict(mean=v, by_domain=dict.fromkeys(SOURCES,v))
        cls.old = dict(terms="a"*64, arm="F2", step=11778, seed=42, split="development",
                       documents=240, targets=61440, units="nats per target", selection=False,
                       levels={k:both(v) for k,v in pool["levels"].items()},
                       estimates={k:both(v["total"]["gain"]) for k,v in pool["effects"].items()},
                       slots={s:{k:both(q) for k,q in c.items()} for s,c in pool["slots"].items()},
                       support=deepcopy(pool["support"]))
        cls.out = dict(header(cls.old), pooled=pool,
                       by_domain={k:deepcopy(domain) for k in SOURCES})

    def test_reconcile(self):
        out = reconcile(self.out, self.old)
        self.assertEqual(len(self.rows), 256*5)
        for i,(name, (a,b)) in enumerate(EFFECTS.items()):
            for j,(k,tags,terms) in enumerate(self.rows[i::5]):
                self.assertEqual(name,k)
                self.assertAlmostEqual(terms[0], terms[1]+terms[2])
                self.assertEqual(terms[0], self.terms[LEVELS.index(a),j]-self.terms[LEVELS.index(b),j])
                if j == 0:
                    self.assertAlmostEqual(terms[2], 0.)
            effect = out["pooled"]["effects"][name]
            for f in FIELDS:
                self.assertAlmostEqual(effect["total"][f], sum(x[f] for x in effect["distance"].values()))
        carried = out["pooled"]["effects"]["opening"]["inputs"]["same"]
        self.assertNotEqual(carried["carried"], 0.)
        self.assertEqual(carried["current"], 0.)

    def test_prefix_mutation_and_exchange(self):
        a,b,n = synthetic()
        a[-100:] = 37
        seen = []
        terms, _ = explain(a,b,n,lambda *x:seen.append(x))
        self.assertEqual(seen[:156*5], self.rows[:156*5])
        np.testing.assert_array_equal(terms[:,:156],self.terms[:,:156])
        same = Panel()
        same.add(*explain(a,a,n,same.emit))
        x = same.finish()["effects"]["opening"]
        self.assertEqual(x["inputs"]["same"]["n"], 256)
        self.assertEqual(x["total"]["gain"], 0.)

    def test_render_uses_generated_records(self):
        with patch("repeat_contribution.table.parent", return_value=self.old):
            text = render(self.out)
        self.assertEqual(text.count("Directly supported"), 5)
        self.assertEqual(text.count("| english |"), 5)
        self.assertNotIn("records", text)

    def test_changed_public_margins_fail(self):
        for key,v in (("parent","b"*64), ("pooled.effects.sparse4.total.current",.98),
                      ("pooled.levels.native4",float("nan")), ("pooled.slots.first.short_keys", .9),
                      ("pooled.support.exchange.short",0), ("pooled.effects.opening.inputs.same.n",True),
                      ("by_domain.qa.effects.short_keys.gate.short.carried",.2), ("records",[])):
            example = deepcopy(self.out)
            path = example
            *head, last = key.split(".")
            for k in head:
                path = path[k]
            path[last] = v
            with self.assertRaises(ValueError):
                reconcile(example,self.old)
