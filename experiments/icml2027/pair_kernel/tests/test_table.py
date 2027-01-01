"""Synthetic aggregate identities and corruptions, with an isolated parent fixture."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from math import exp
from unittest import TestCase
from unittest.mock import patch

from pair_kernel import table


def digest(key):
    return sha256(key.encode()).hexdigest()


def work(name, n):
    cost = table.OLD.get(name, 32)
    w = dict(rows=n, visits=n*cost, visits_per_row=float(cost))
    if name in table.OLD:
        return dict(w, coordinates=n*cost, coordinates_per_row=float(cost))
    return dict(w, active=n if name in ("raw", "centered", "pooled") else 0,
                bins=n*32, bins_per_row=32.)


def panel(tag, n, solved):
    groups = 12 if n == 192 else 24
    scores, gains = {}, {}
    for key in table.HEADS:
        win = key == "aligned" or (key == "centered" and solved)
        loss = 0.1 if win else 0.9
        row = dict(rows=n, groups=groups, correct=n if win else n//2, accuracy=1. if win else .5,
                   strict=n if win else 0, near_ties=0 if win else n,
                   complete=groups if win else 0, complete_strict=groups if win else 0,
                   nll=loss, geometric_probability=exp(-loss), work=work(key, n))
        if n == 192:
            row.update(sets=48, fixed_question=48 if win else 0, fixed_archive=48 if win else 0,
                       name_changes=dict(single=dict(edges=192, changed=192 if win else 0,
                                                     both_correct=192 if win else 0),
                                         double=dict(edges=96, changed=0,
                                                     both_correct=96 if win else 48)))
        scores[key] = row
        if key != "centered":
            d = loss - scores["centered"]["nll"]
            gains[key] = dict(mean=d, positive=groups*int(d > 0), negative=groups*int(d < 0),
                              tied=groups*int(d == 0))
    return dict(rows=n, both_pages=n, inventory=digest(tag), symmetry_checks=n, scores=scores, gains=gains)


def fixture():
    heads = {m: dict(updates=192, fitted_coordinates=1, scalars=192, digest=digest(m),
                     work=work(m, 768)) for m in table.HEADS}
    fit = dict(rows=768, both_pages=768, symmetry_checks=768, fits=9, inventory=digest("fit"), heads=heads)
    data = dict(version="pair-kernel-v1", design=table.DESIGN, parent=table.PARENT,
                seed=42, direct=3072, generated=True, select=False, primary="replica",
                training_credit=0, fitting=fit, decisions=dict(joint=False), displacement={})
    for name, keys in table.PANELS.items():
        tests = {}
        data[name] = {}
        for key in keys:
            win = (name, key) != ("replica", "distractors")
            data[name][key] = panel(name+key, 96 if key in ("640", "1280") else 192, win)
            if key in table.CHALLENGES:
                tests[key] = dict(strict_majority=win, recovery=win, both_tables=False, roles=win)
        data["decisions"][name] = dict(challenges=tests, recovered=name == "reused")
        data["displacement"][name] = dict(rows=192, matched_additions=192, changed_selection=0,
                                          missing=0, unequal_additions=0, same=4, different=188,
                                          norm_lower=0, norm_higher=180, norm_same=12)
    prior = {k: dict(inventory=v["inventory"], both_pages=v["both_pages"],
                     scores={m: v["scores"][m] for m in table.OLD}) for k, v in data["reused"].items()}
    parent = dict(fitting=dict(inventory=fit["inventory"], heads={m: heads[m] for m in table.OLD}),
                  panels=prior)
    return data, (parent, {k: digest("replica"+k) for k in table.VIEWS})


class TestTable(TestCase):
    def setUp(self):
        self.data, sources = fixture()
        p = patch.object(table, "_sources", return_value=sources)
        p.start()
        self.addCleanup(p.stop)

    def reject(self, path, value):
        data = deepcopy(self.data)
        x = data
        fields = path.split("/")
        for k in fields[:-1]:
            x = x[k]
        x[fields[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            table.verify(data)

    def test_pinned_report(self):
        raw = json.dumps(self.data).encode()
        pin = sha256(raw).hexdigest()
        with patch.object(table.Path, "open", return_value=BytesIO(raw)):
            report = table.report("unused", pin)
        for word in ("New layouts (primary) fail", "Reused layouts pass", "Joint screen fail",
                     "0.8000 (12/0/0)", "3,072", "Vector changed", pin):
            self.assertIn(word, report)
        for blob, expected in ((raw, "0"*64), (b'{"a":0,"a":0}', None)):
            with patch.object(table.Path, "open", return_value=BytesIO(blob)), self.assertRaises(ValueError):
                table.report("unused", expected or sha256(blob).hexdigest())

    def test_registration_and_work(self):
        for key, wrong in (("generated", 1), ("select", 0), ("training_credit", False),
                           ("primary", "reused"), ("direct", 2112), ("parent", "0"*64),
                           ("fitting/fits", 8), ("fitting/heads/null/scalars", 96),
                           ("fitting/heads/add/digest", digest("different")),
                           ("replica/fresh/inventory", "0"*64),
                           ("reused/640/symmetry_checks", 95), ("replica/extra", {}),
                           ("replica/unseen/scores/raw/work/bins", 4),
                           ("replica/split/scores/null/work/active", 1),
                           ("fitting/heads/pooled/work/active", 700)):
            self.reject(key, wrong)

    def test_identity_and_sign_errors(self):
        for k, v in (("scores/centered/geometric_probability", .99),
                     ("scores/centered/strict", 193), ("scores/centered/accuracy", float("nan")),
                     ("scores/within/strict", 1), ("scores/pooled/name_changes/single/edges", 191),
                     ("gains/pooled/mean", 0.), ("gains/raw/tied", True),
                     ("gains/shifted", dict(mean=.8, positive=0, negative=12, tied=0)),
                     ("scores/centered/near_ties", 1)):
            self.reject("replica/common/" + k, v)
        self.reject("reused/binding/scores/aligned/near_ties", 1)

    def test_displacement_and_registered_decisions(self):
        for k, v in (("same", 3), ("missing", 1), ("norm_lower", True), ("norm_same", 0)):
            self.reject("displacement/replica/" + k, v)
        for k, v in (("joint", True), ("replica/recovered", 0), ("reused/recovered", False),
                     ("replica/challenges/distractors/recovery", True),
                     ("replica/challenges/split/roles", False),
                     ("reused/challenges/unseen/both_tables", True)):
            self.reject("decisions/" + k, v)
