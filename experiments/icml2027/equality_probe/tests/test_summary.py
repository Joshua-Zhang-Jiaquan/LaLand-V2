from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from equality_probe import binding
from equality_probe.design import ARMS, FAMILIES, LABELS, LENGTHS, UPDATES, inventory, modes, quartet
from equality_probe.summary import report
from equality_probe.table import render


def pin(x):
    return sha256(str(x).encode()).hexdigest()


def perfect(mode):
    if mode == "no_memory":
        return dict(greedy=[90] * 4, margin=[0.] * 4, nll=[1.1] * 4, hits=[False] * 4)
    return dict(greedy=list(LABELS), margin=[1., -1., -1., 1.], nll=[0.4] * 4, hits=[True] * 4)


def fixtures():
    noise = inventory()
    secondary = binding.inventory()
    rows = {(i, n): quartet(False, i, n).digest() for i in range(FAMILIES) for n in LENGTHS}
    runs = []
    for arm in ARMS:
        records = [dict(arm=arm, mode=m, digest=q, family=i, length=n, **perfect(m))
                   for (i, n), q in rows.items() for m in modes(arm)]
        transfer = [dict(layout=i, query=j, mode=m, digest=t.q.digest(), **perfect(m))
                    for i in range(binding.LAYOUTS)
                    for j, t in enumerate(binding.panel(i)) for m in ("intact", "no_memory")]
        check = dict(future=0.0, no_memory=0.0)
        runs.append(dict(
            arm=arm, torch="test", before=pin(0), after=pin(arm), parameters=123,
            seed=42, generated=noise, max_error=dict(check, permutation=0.0),
            training=dict(misses=0, norms=[2.] * UPDATES, losses=[2.] * UPDATES),
            records=records, binding=dict(rows=transfer, panel=secondary, max_error=check),
        ))
    return runs, [pin(k) for k in range(1, 5)]


class Reports(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs, cls.pins = fixtures()

    def test_counts_and_threshold(self):
        a = report(self.runs, self.pins)
        b = a["binding"]["P1"]
        self.assertEqual((b["intact"]["fixed_queries"], b["intact"]["correct"],
                          b["intact"]["fixed_archives"], b["intact"]["perfect_layouts"]),
                         (48, 192, 48, 12))
        self.assertEqual(b["no_memory"]["correct"], 96)
        self.assertEqual(b["no_memory"]["strict_layouts"], 0)
        self.assertIn("D2 minus D1", render(a))
        self.assertIn("Feedback off", render(a))

    def test_query_specific_errors(self):
        runs = deepcopy(self.runs)
        row = runs[0]["binding"]["rows"][0]
        row["greedy"][0] = 21
        row["greedy"][1] = 35
        b = report(runs, self.pins)["binding"]["P1"]["intact"]
        self.assertEqual((b["fixed_queries"], b["fixed_archives"], b["correct"]), (47, 46, 190))
        self.assertEqual((b["perfect_layouts"], b["strict_layouts"]), (11, 12))

    def test_mismatch(self):
        for field, value in (("before", pin("x")), ("generated", pin("changed")),
                             ("parameters", 124), ("torch", "changed"), ("seed", 2)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                report([dict(self.runs[0], **{field: value}), *self.runs[1:]], self.pins)
        for change in ("error", "digest", "mode", "sign"):
            runs = deepcopy(self.runs)
            first = runs[0]["binding"]
            if change == "error":
                first["max_error"]["no_memory"] = 0.00003
            elif change == "digest":
                first["rows"][1]["digest"] = pin("bad")
            elif change == "mode":
                first["rows"][0]["mode"] = "no_memory"
            else:
                first["rows"][0]["margin"][2] = float("nan")
            with self.subTest(change=change), self.assertRaises(ValueError):
                report(runs, self.pins)
