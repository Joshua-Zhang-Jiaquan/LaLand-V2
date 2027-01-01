"""Artificial aggregate fixtures only. Never calls the selector or fitter."""

from hashlib import sha256
from io import BytesIO
import json
from math import log
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from pair_access import table


def fixture():
    data = dict(table.PINS, version="pair-access-v1", torch="2.8.0-test", seed=42,
                generated=True, select=False, training_credit=0,
                checks=dict(direct=1152, audited_quartets=7),
                fitting=dict(rows=768, both_pages=768,
                             coordinates=dict(pair=3200, add=900, pair_shared=600,
                                              add_shared=82, shift=2900)), panels={})
    for name in ("640", "1280", "binding"):
        four = name == "binding"
        n, g = (192, 12) if four else (96, 24)
        scores = {}
        data["panels"][name] = dict(rows=n, both_pages=n, scores=scores)
        for method in table.LABELS:
            joint = method in ("pair", "pair_shared")
            hidden = method.startswith("pair_drop")
            c = n if joint else 0 if hidden else n // 2
            loss = log(96) if hidden else 3.5 if joint else 4.2
            z = scores[method] = dict(rows=n, groups=g, nll=loss, correct=c, accuracy=c/n,
                                      complete=g if joint else 0, complete_strict=g if joint else 0,
                                      strict=n if joint else 0)
            if four:
                z.update(fixed_archive=48 if joint else 0, fixed_question=48 if joint else 0,
                         sets=48, name_changes=dict(
                             single=dict(edges=192, changed=192 if joint else 0,
                                         both_correct=192 if joint else 0),
                             double=dict(edges=96, changed=0, both_correct=c//2)))
    return data


class Tables(TestCase):
    def test_complete_output(self):
        data = fixture()
        text = table.render(data)
        for label in table.LABELS.values():
            self.assertEqual(text.count("| " + label + " |"), 4)
        self.assertIn("| 3.500000 | 192/192 | 192/192 | 12/12 | 12/12 |", text)
        self.assertIn("| 48/48 | 48/48 | 192/192 | 192/192 | 0/96 | 96/96 |", text)
        self.assertIn("| 4.564348 | 0/96 | 0/96 | 0/24 | 0/24 |", text)
        self.assertIn("other 94 IDs", text)
        self.assertIn("lowest ID", text)
        self.assertEqual(data, fixture())

    def test_authenticated_bytes(self):
        raw = json.dumps(fixture()).encode()
        digest = sha256(raw).hexdigest()
        original = Path.open

        def source(path, *args, **kwargs):
            return BytesIO(raw) if path.name == "fixture.json" else original(path, *args, **kwargs)

        with patch.object(Path, "open", source):
            self.assertIn(digest, table.report("fixture.json", digest))
            with self.assertRaises(ValueError):
                table.report("fixture.json", "0" * 64)
            raw = b'{"select":true,' + raw[1:]
            with self.assertRaises(ValueError):
                table.report("fixture.json", sha256(raw).hexdigest())

    def reject(self, path, value):
        with self.subTest(path=path):
            d = fixture()
            node = d
            *keys, leaf = path.split("/")
            for key in keys:
                node = node[key]
            node[leaf] = value
            with self.assertRaises(ValueError):
                table.render(d)

    def test_binding_and_scope(self):
        for k in table.PINS:
            self.reject(k, "1" * 64)
        for k, v in (("training_credit", False), ("select", 0), ("generated", False),
                     ("checks/direct", 1151), ("checks/audited_quartets", 6),
                     ("fitting/rows", 770), ("fitting/coordinates/add_shared", 97),
                     ("panels/640/both_pages", 97), ("panels/1280/rows", 95),
                     ("panels/640/scores/extra", {}), ("torch", "untrusted\n# title")):
            self.reject(k, v)

    def test_separate_accuracy_strict_and_completeness(self):
        key = "panels/binding/scores/"
        for k, v in (("pair/accuracy", 0.5), ("pair/complete", 11), ("pair/fixed_archive", 47),
                     ("pair/fixed_question", 47), ("pair/complete_strict", 11),
                     ("add/strict", 1), ("pair_drop_first/correct", True),
                     ("pair_drop_both/nll", log(2)), ("pair/nll", float("inf")),
                     ("pair_shared/nll", 3.7), ("add_drop_second/nll", 3.9),
                     ("shift/nll", float("nan")), ("add/nll", 0.3)):
            self.reject(key + k, v)

    def test_alignment_and_double_flips(self):
        for k, v in (("pair/name_changes/single/changed", 0),
                     ("pair/name_changes/double/changed", 96),
                     ("pair/name_changes/double/both_correct", 95),
                     ("shift/name_changes/single/edges", 96),
                     ("shift/name_changes/single/both_correct", 1),
                     ("shift/name_changes/double/changed", 1),
                     ("add_drop_first/name_changes/double/changed", 1),
                     ("pair_drop_first/name_changes/single/changed", 10)):
            self.reject("panels/binding/scores/" + k, v)

    def test_retrieval_misses_remain_in_totals(self):
        d = fixture()
        p = d["panels"]["binding"]
        p["both_pages"] = 0
        p["scores"]["pair"] = p["scores"]["add"].copy()
        self.assertIn("0/192 rows", table.render(d))
        # A graph with exactly two successes per archive on average has
        # at least one edge with two successes per archive on average.
        p["scores"]["pair"]["name_changes"]["double"]["both_correct"] = 47
        with self.assertRaises(ValueError):
            table.verify(d)
