"""The public aggregate contains no per-query IDs or predictions."""

from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase

from short_index import HERE
from short_index.bench import encode
from short_index.table import _check_pair, render, stats, verify


class Evidence(TestCase):
    def test_result_and_replay(self):
        raw = (HERE / "result.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         "8b5752758039cf323d047511c529c352b93c1172cdeca8a8ad9b76ec8c037540")
        result = json.loads(raw)
        self.assertEqual(encode(result) + b"\n", raw)
        self.assertEqual(render(result) + "\n", (HERE / "TABLES.md").read_text())
        bad = deepcopy(result)
        bad["cases"][0]["output"] = "1"*64
        with self.assertRaises(ValueError):
            verify(bad)

    def test_pair_order_clocks_and_ratio(self):
        a = dict(first="packed", numpy=[2]*4, packed=[4]*4)
        b = dict(first="numpy", numpy=[6]*4, packed=[2]*4)
        _check_pair(a, 0)
        _check_pair(b, 1)
        self.assertEqual(stats([a, b], 0), (4e-6, 3e-6, 1.75, .5, 3., 1))
        for bad in (b, dict(a, packed=[1, 2, 3]), dict(a, numpy=[1, 2, 3, False]),
                    dict(a, packed=[1, 1, 1, 0])):
            with self.assertRaises(ValueError):
                _check_pair(bad, 0)
