import copy
from pathlib import Path
import unittest

from neural_pairs import table as t


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(t.__file__).with_name("result.json")
        cls.pin = "12d0e39e799c339aa1256ed103c56eae3d3c3713eb076cd5c4d1136246fcd369"
        cls.data = t.read(cls.path, cls.pin)

    def test_bad_pin(self):
        with self.assertRaises(ValueError):
            t.read(self.path, "a"*64)

    def test_panels(self):
        for path in (("fits","cross","scalars"),
                     ("panels","binding","minus_aligned","pooled_pair","mean"),
                     ("panels","long","scores","add","complete"),
                     ("panels","short","scores","squares","rows"),
                     ("panels","binding","scores","shifted","name_changes","single","edges")):
            data = copy.deepcopy(self.data)
            obj = data
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] = 30000
            with self.subTest(path=path), self.assertRaises(ValueError):
                t.verify(data)

    def test_output(self):
        report = self.path.with_name("TABLES.md").read_text()
        self.assertEqual(t.table(self.data, self.pin) + "\n", report)
