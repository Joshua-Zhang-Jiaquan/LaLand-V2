"""Invented requests with interleaved domains, explicit timestamp and order controls."""
from copy import deepcopy
import json
from unittest import TestCase

import numpy as np

from calibrated_latency import stats as s


ORDERS = (("N4", "N16", "C16", "C4"), ("N16", "C4", "N4", "C16"),
          ("C4", "C16", "N16", "N4"), ("C16", "N4", "C4", "N16"))


def fixture():
    blocks = []
    for j, order in enumerate(("0123", "2301", "0123", "2301")):
        for d in map(int, order):
            i = 4*d + j
            runs = []
            for p in ORDERS[(d+j) % 4]:
                factor = {"N4": 3, "N16": 5 + i, "C4": 8, "C16": 3 + (i % 5)**2}[p]
                runs.append(dict(path=p, cpu=[factor*n*10**6 for n in (1,2,3,10,20,100)],
                                 wall=[(i+2)*n*10**6 for n in (1,2,4,12,25,32)],
                                 nll=float(33*(i+1)), hits=i, index_bytes=s.INDEX[p],
                                 receipt="never publish"))
            blocks.append(dict(slot=j, domain=d, runs=runs, secret="never publish"))
    return blocks


def primary_data():
    data = fixture()
    for b in data:
        runs = {x["path"]: x for x in b["runs"]}
        late = 2 if b["domain"] else 1
        # Early has 12 wins and four losses. Late has 12 wins and four ties.
        early = 3 if b["slot"] else 1
        runs["N16"]["cpu"] = [early, early*2, early*3, 200, 210, late*400]
        runs["C16"]["cpu"] = [2, 4, 6, 200, 210, 400]
    return data


class Stats(TestCase):
    def test_clock_units_order_and_serial_totals(self):
        d = s.summarize(fixture())
        self.assertIs(s.validate(d), d)
        text = json.dumps(d, sort_keys=True, allow_nan=False)
        self.assertNotIn("never publish", text)
        self.assertNotIn('"runs"', text)
        self.assertEqual(s.render(json.loads(text)), s.render(d))
        for row in d["paths"].values():
            self.assertEqual(row["mean_nll"],8.5)
            self.assertEqual(row["hits"],120)
            self.assertEqual(row["accuracy"],120/528)
        self.assertEqual(d["paths"]["N16"]["cpu"]["first"],25_000_000.)
        self.assertEqual(d["ratios"]["cpu"]["N4/C4"]["33"]["median"], 3/8)
        self.assertEqual(d["ratios"]["wall"][s.FOCUS]["closed"]["ci95"], [1.,1.])
        self.assertIn("97.5%", s.render(d))

    def test_same_stratified_draws_and_paired_median(self):
        d = s.summarize(fixture())
        v = np.array([(5+i)/(3+(i % 5)**2) for i in range(16)]).reshape(4,4)
        idx = np.random.default_rng(42).integers(4, size=(10000,4,4))
        values = np.concatenate([row[idx[:,k,:]] for k,row in enumerate(v)], axis=1)
        values.sort(axis=1)
        boot = (values[:,7]+values[:,8])/2
        for cut in s.PHASES:
            x = d["ratios"]["cpu"][s.FOCUS][cut]
            self.assertAlmostEqual(x["median"],np.median(v))
            self.assertNotEqual(x["median"],d["paths"]["N16"]["cpu"][cut] /
                                d["paths"]["C16"]["cpu"][cut])
            q = .0125 if cut in ("eight","closed") else .025
            key = "ci975" if q == .0125 else "ci95"
            self.assertEqual(x[key],np.quantile(boot,(q,1.-q)).tolist())

    def test_independent_strict_limits_and_counts(self):
        blocks = primary_data()
        d = s.summarize(blocks)
        ratios = d["ratios"]["cpu"][s.FOCUS]
        self.assertEqual(ratios["eight"]["ci975"][0],1.)
        self.assertEqual(ratios["eight"]["faster"],12)
        self.assertEqual(ratios["closed"]["faster"],12)
        self.assertEqual(d["decision"], dict(eight=False,closed=True))
        next(r for r in blocks[1]["runs"] if r["path"] == "N16")["cpu"][-1] = 400
        d = s.summarize(blocks)
        self.assertGreater(d["ratios"]["cpu"][s.FOCUS]["closed"]["ci975"][0],1.)
        self.assertFalse(d["decision"]["closed"])

    def test_invalid_blocks(self):
        blocks = fixture()
        for path, value in (((0,"slot"),False), ((1,"domain"),0), ((0,"runs",1,"path"),"N4"),
                            ((0,"runs",0,"cpu",1),1), ((0,"runs",0,"wall",0),True),
                            ((0,"runs",0,"nll"),float("nan")), ((0,"runs",0,"hits"),34),
                            ((0,"runs",0,"index_bytes"),False),
                            ((0,"runs",2,"index_bytes"),65536)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                s.summarize(changed(blocks,path,value))
        with self.assertRaises(ValueError):
            s.summarize(blocks[:-1])

    def test_bad_public_projections(self):
        d = s.summarize(primary_data())
        f = ("ratios","cpu",s.FOCUS,"eight")
        for path,value in ((("cases",),[]), (("unit",),"ms"), (("decision","eight"),True),
                           (("decision","closed"),1), (("paths","N4","accuracy"),1.),
                           (("paths","C4","cpu","first"),0.), (f+("ci975",),[2.,1.]),
                           (f+("ci95",),[1.,1.]), (f+("faster",),17), (f+("median",),float("inf"))):
            with self.subTest(path=path), self.assertRaises(ValueError):
                s.validate(changed(d,path,value))


def changed(d, path, value):
    out = node = deepcopy(d)
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    return out
