"""Exercise all four paths, both clean commits and two free continuations on tiny weights."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from confirmation_training.binding import bind
from fixed_attention import Session
from prepared_incremental import Native, _Session
from prepared_incremental.tests.test_prepared import generated, tiny, ids
from prepared_time.run import inspect as base
from aligned_time import check_free
from aligned_time.run import generate
from aligned_time.session import trial, _Aligned


def make(net, x, key, incremental):
    return tiny(Session if incremental else Native, net, x, key)


class TestEndToEnd(TestCase):
    def test_generated(self):
        net = generated()
        compare = bind(base, trial=bind(trial, original=lambda m, x, k: make(m, x, "D", k)))
        free = bind(generate, Native=lambda m, x, k: make(m, x, k, False))
        with patch.object(_Aligned, "__init__", bind(_Session.__init__, _start=make)):
            repeat = ids(512)
            clean = np.random.default_rng(16).integers(0, 96, 576).tolist()
            for x, y, flag in ((repeat, repeat[48:112], True), (clean[:512], clean[512:], False)):
                a = compare(net, x, y, "AC", flag)
                d = compare(net, x, y, "BD", flag)
                self.assertEqual(a["traces"]["A"], d["traces"]["D"])
                self.assertEqual(a["common"]["observed"], d["common"]["observed"])
                self.assertEqual(free(net, x, "A"), free(net, x, "D"))

    def test_free_guard(self):
        row = dict(signature="0" * 64, ids="1" * 64, decisions=64, cursor=130880, queries=4)
        evidence = {name: {k: deepcopy(row) for k in "AD"} for name in ("clean", "repeat")}
        check_free(evidence)
        evidence["clean"]["D"]["ids"] = "0" * 64
        with self.assertRaises(ValueError):
            check_free(evidence)
