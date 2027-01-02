"""Audit the pinned summary with no training dependency or private source access."""

from copy import deepcopy
import json
import unittest

from sketch_fit import ROOT, load, verify
from sketch_fit.report import render


class AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT/"frozen.json").read_bytes())

    def reject(self, path, value):
        x = deepcopy(self.data)
        node = x["body"]
        for field in path[:-1]:
            node = node[field]
        self.assertIn(path[-1], node)
        node[path[-1]] = value
        with self.assertRaises(ValueError):
            verify(x)

    def test_full(self):
        self.assertEqual(render(load()).encode(), (ROOT/"README.md").read_bytes())

    def test_training(self):
        self.reject(["meta", "threads"], 4)
        self.reject(["details", "F", "candidates"], 0)
        self.reject(["details", "R", "loss"], float("nan"))
        self.reject(["details", "S_even", "rows"], 192)
        self.reject(["batches", "FR", "first", "S_even"],
                    self.data["body"]["batches"]["FR"]["first"]["S_odd"])

    def test_validation(self):
        self.reject(["validation", "documents"], 47)
        self.reject(["validation", "readers", "R", "accuracy"], -1.)
        self.reject(["validation", "readers", "F", "wins"], 100000)
        self.reject(["validation", "controls", "answers"], 0)

    def test_limits(self):
        path = ["validation", "controls", "controls"]
        self.reject(path+["S", "postings"], 65*12288)
        self.reject(path+["R", "maximum_candidates"], 112)
        self.reject(path+["L", "maximum_loss_error"], .01)
        self.reject(path+["F", "maximum_repair"], .01)
        self.reject(path+["R", "index_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
