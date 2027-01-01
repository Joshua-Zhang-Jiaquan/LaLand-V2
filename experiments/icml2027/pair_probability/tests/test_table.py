"""Synthetic aggregates with a mocked inventory. No registered fits or model imports."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from math import exp
from unittest import TestCase
from unittest.mock import patch

from equality_probe.design import Quartet
from pair_probability import table


def sample():
    report = dict(table.PINS, version="pair-probability-v1", primary="binding.add_minus_aligned",
                  seed=42, generated=True, select=False, training_credit=0, torch="2.6.0+cpu",
                  checks=dict(direct=2112, audited_quartets=27, moves_verified=True), panels={})
    ledgers = {}
    for key in ("fit", *table.PANELS):
        fitting = key == "fit"
        four = not fitting and key not in ("640", "1280")
        n = 768 if fitting else 192 if four else 96
        groups = 12 if four else 24
        inventory = sha256(key.encode()).hexdigest()
        block = dict(rows=n, inventory=inventory, both_pages=n, audited_quartets=4 if four else 1)
        ref = dict(inventory=inventory, both_pages=n, work={}, fitted={})
        ledgers[key] = ref
        heads = {}
        for m, cost in zip(table.MODES, (32, 16, 16, 256)):
            ref["work"][m] = dict(rows=n, visits=n*cost, coordinates=n*cost,
                                  visits_per_row=float(cost), coordinates_per_row=float(cost))
            work = ref["work"][m].copy()
            if fitting:
                ref["fitted"][m] = cost
                heads[m] = dict(updates=192, fitted_coordinates=cost, scalars=96*(cost+1),
                                digest=sha256(m.encode()).hexdigest(), work=work)
                continue
            solved = m in ("cross", "aligned")
            loss = dict(add=0.9, aligned=0.2, cross=0.3, shifted=0.9)[m]
            row = dict(rows=n, groups=groups, accuracy=1. if solved else 0.5, work=work,
                       correct=n if solved else n//2, strict=n if solved else 0,
                       near_ties=0 if solved else n, nll=loss, geometric_probability=exp(-loss),
                       complete=groups if solved else 0, complete_strict=groups if solved else 0)
            if four:
                row.update(sets=48, fixed_archive=48 if solved else 0,
                           fixed_question=48 if solved else 0, name_changes=dict(
                               single=dict(edges=192, changed=192 if solved else 0,
                                           both_correct=192 if solved else 0),
                               double=dict(edges=96, changed=0, both_correct=96 if solved else 48)))
            heads[m] = row
        if fitting:
            report["fitting"] = dict(block, fits=4, heads=heads)
        else:
            contrasts = {k: dict(mean=heads[a]["nll"]-heads[b]["nll"],
                                 positive=groups, negative=0, tied=0)
                         for k, (a, b) in table.PAIRS.items()}
            report["panels"][key] = dict(block, contrasts=contrasts, scores=heads)
    return report, ledgers


class TestTable(TestCase):
    def setUp(self):
        self.data, self.ledgers = sample()
        p = patch.object(table, "expected", return_value=self.ledgers)
        p.start()
        self.addCleanup(p.stop)

    def reject(self, path, value):
        copy = deepcopy(self.data)
        fields = path.split("/")
        row = copy
        for name in fields[:-1]:
            row = row[name]
        row[fields[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            table.verify(copy)

    def test_digest_replay_and_render(self):
        raw = json.dumps(self.data).encode()
        pin = sha256(raw).hexdigest()
        old = table.Path
        with patch.object(table, "Path", side_effect=lambda x: old(x) if x != "mock" else self):
            self.raw = raw
            text = table.report("mock", pin)
            for token in (pin, "+0.700000", "12/12", "2,112", "256.0 / 256.00",
                          "training variability", "Unseen", "Distractors"):
                self.assertIn(token, text)
            with self.assertRaises(ValueError):
                table.report("mock", "f"*64)
            self.raw = b'{"seed":42,"seed":42}'
            with self.assertRaises(ValueError):
                table.report("mock", sha256(self.raw).hexdigest())

    def open(self, mode):
        self.assertEqual(mode, "rb")
        return BytesIO(self.raw)

    def test_identity_work_and_fit(self):
        for key, val in (("select", 0), ("version", "other"), ("checks/direct", 2111),
                         ("design", "0"*64), ("primary", "fresh.add_minus_aligned"),
                         ("fitting/fits", 5), ("fitting/both_pages", 767),
                         ("fitting/heads/add/updates", 191), ("fitting/heads/add/scalars", 96),
                         ("fitting/heads/cross/digest", self.data["fitting"]["heads"]["add"]["digest"]),
                         ("fitting/heads/aligned/work/visits", 0),
                         ("panels/640/extra", {}), ("panels/1280/inventory", "a"*64),
                         ("panels/unseen/audited_quartets", 0),
                         ("panels/fresh/scores/add/work/visits_per_row", 32),
                         ("panels/distractors/scores/cross/work/coordinates", 99)):
            self.reject(key, val)

    def test_scores_and_graph(self):
        for key, val in (("add/accuracy", 0.), ("shifted/nll", float("nan")),
                         ("add/near_ties", 191), ("aligned/strict", 0),
                         ("cross/complete_strict", 11), ("aligned/geometric_probability", 1.0),
                         ("add/name_changes/single/edges", 193),
                         ("add/name_changes/single/changed", 4),
                         ("shifted/name_changes/double/changed", 2),
                         ("aligned/name_changes/double/both_correct", 95),
                         ("aligned/fixed_question", 47), ("aligned/fixed_archive", True)):
            self.reject("panels/binding/scores/" + key, val)

    def test_contrast_signs_and_matching(self):
        stem = "panels/binding/contrasts/add_minus_aligned"
        for fld, val in (("mean", 1.), ("positive", 11), ("negative", False)):
            self.reject(stem + "/" + fld, val)
        self.reject(stem, dict(mean=0.7, positive=0, negative=12, tied=0))
        self.reject("panels/common/contrasts/add_minus_cross",
                    dict(mean=0.6, positive=11, negative=1, tied=0))
        self.reject("panels/split/scores/cross/near_ties", 1)

    def test_oracle_counts_for_repeated_keys_and_missing_page(self):
        q = Quartet((bytes([3])*16 + bytes([7])*16 + bytes(64),)*4, (0, 1, 2, 3), 7)
        with patch.object(table, "direct", side_effect=[(1, 0), (1, 0), (1, -1), (-1, -1)]):
            counts = table._ledger([(q, (0, 1))])
        self.assertEqual(counts["both_pages"], 2)
        self.assertEqual(counts["work"]["add"]["coordinates"], 5)
        self.assertEqual(counts["work"]["cross"]["visits"], 512)
        self.assertEqual(counts["work"]["aligned"]["visits"], 32)
        self.assertEqual(counts["fitted"], dict(add=2, aligned=1, shifted=1, cross=1))
