"""No models or development inputs. Shared public IDs and Toy neural emissions."""
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from itertools import pairwise
import unittest

import numpy as np

from adaptive_greedy.tests.test_greedy import Toy
from calibrated_latency import PATHS,header,schedule
from calibrated_latency.request import audit,measure,run_block
from calibrated_latency.table import check_setup
from frozen_reader import account
from joint_postings import built


class Fixtures(unittest.TestCase):
    def test_balanced(self):
        rows = list(schedule())
        self.assertEqual(header()["requests"],64)
        self.assertEqual(len(rows),16)
        self.assertEqual(len({r[2]//2 for r in rows}),16)
        self.assertEqual(Counter(p for d,_,_,_ in rows for p in [d]),dict.fromkeys(range(4),4))
        for d in range(4):
            orders = [r[3] for r in rows if r[0]==d]
            self.assertTrue(all(set(col)==set(PATHS) for col in zip(*orders)))
            adj = Counter(pair for order in orders for pair in pairwise(order))
            self.assertEqual(len(adj),12)
            self.assertTrue(all(v==1 for v in adj.values()))

    def test_storage(self):
        model = account("200m",0)
        layout = {k:model[k] for k in ("source_storage_bytes","additional_storage_bytes",
                                         "prepared_bf16_values","retained_fp32_values")}
        layout.update(parameter_objects=5,buffer_objects=0)
        setup = dict(at=0,layout=layout,cpu=100,wall=121)
        check_setup([setup,dict(setup,at=7)])
        with self.assertRaises(ValueError):
            check_setup([setup,setup])
        with self.assertRaises(ValueError):
            check_setup([dict(setup,layout=dict(layout,additional_storage_bytes=99))])

    def test_block(self):
        rng = np.random.default_rng(691)
        doc = rng.integers(0,13,16384,dtype="<u4")
        doc[16124:16149] = doc[500:525]
        ident = next(schedule())
        reader = lambda:nullcontext(Toy())
        with built() as lib:
            b = run_block(ident,doc,reader,reader,lib,None)
            self.assertLess(audit(b,ident,doc),1e-11)
            for row in b["runs"]:
                self.assertEqual(len(row["serial"]),33)
                self.assertTrue(all(a<b for a,b in pairwise(row["cpu"])))
            y = doc[16128:16161].copy()
            y[-1] = (int(y[-1])+1)%13
            c = measure(reader,lib,"C16",doc[:16128],y)
            prev = next(row for row in b["runs"] if row["path"]=="C16")
            self.assertEqual(prev["serial"][:-1],c["serial"][:-1])
            self.assertEqual(prev["serial"][-1][::2],c["serial"][-1][::2])
        for i in range(4):
            z = deepcopy(b)
            z["runs"][i]["serial"][-1][1] += .01
            with self.assertRaisesRegex(ValueError,"changed output"):
                audit(z,ident,doc)
        z = deepcopy(b)
        v = next(r for r in z["runs"] if r["path"]=="C4")
        labels = doc[16128:16161]
        ix = next(j for j,t in enumerate(v["serial"]) if t[2]!=labels[j])
        v["serial"][ix][2] = next(q for q in range(13) if q not in (v["serial"][ix][2],labels[ix]))
        with self.assertRaisesRegex(ValueError,"changed calibrated greedy"):
            audit(z,ident,doc)
        z = deepcopy(b)
        v = next(r for r in z["runs"] if r["path"]=="C4")
        v["serial"][1][3] += 1
        v["nll"] = __import__("math").fsum(t[3] for t in v["serial"])
        with self.assertRaisesRegex(ValueError,"sparse audit"):
            audit(z,ident,doc)
