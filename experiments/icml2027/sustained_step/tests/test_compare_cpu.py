"""Invented records to check clock removal and preservation of training observables."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from sustained_step.compare_cpu import compare


class Controls(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.a = Path(scratch.name) / "control"
        self.b = Path(scratch.name) / "timed"
        d = dict(version="sustained-step-v1", backend="gloo", synthetic=True,
                 approved=False, credit_hours=0, allocation=None, arm="D2", width=256,
                 world=2, seed=42, teacher_seed=42, teacher_source="fresh",
                 workers=[{}, {}], torch="fixture", updates=[])
        for i in range(1, 121):
            workers = [dict(rank=r, seconds=2., memory=None, capacity=None) for r in range(2)]
            d["updates"].append(dict(
                count=i, step=10882+i, data=f"{i:064x}", metrics=dict(objective=4.5),
                state=dict(count=i) if i in (1, 2, 120) else None,
                sections=None, workers=workers, seconds=2., elapsed_ns=i*3*10**9,
                throughput=512.,
            ))
        self.a.write_text(json.dumps(d))
        self.timed = deepcopy(d)
        for i, row in enumerate(self.timed["updates"], 1):
            row["elapsed_ns"] += 10000000
            if 9 <= i <= 16:
                row["sections"] = [[.1]*10, [.15]*10]
        self.b.write_text(json.dumps(self.timed))

    def test_clocks_only(self):
        self.assertEqual(compare(self.a, self.b)["checked_state_counts"], [1, 2, 120])
        with self.assertRaises(ValueError):
            compare(self.b, self.a)

    def test_tamper(self):
        for field, i, value in (("state", 120, {"count": 120, "changed": True}),
                                ("metrics", 20, {"objective": 4.6}),
                                ("data", 19, "a"*64),
                                ("sections", 11, None),
                                ("sections", 12, [[.1]*10, [1.]*10])):
            with self.subTest(field=field, i=i):
                wrong = deepcopy(self.timed)
                wrong["updates"][i - 1][field] = value
                self.b.write_text(json.dumps(wrong))
                with self.assertRaises(ValueError):
                    compare(self.a, self.b)
