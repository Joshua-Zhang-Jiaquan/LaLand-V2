import unittest
from joint_ddp.verify import read, validate


class Record(unittest.TestCase):
    def test_complete(self):
        result = validate(read())
        self.assertEqual(sum(x["updates"] for x in result.values()), 16)
        self.assertEqual(sum(x["restarts"] for x in result.values()), 8)

    def test_wrong_pair(self):
        for f in (
            lambda d: d.pop("H2"),
            lambda d: d["H1"].update(backend="nccl"),
            lambda d: d["F2"].update(source="wrong"),
            lambda d: d["F1"]["modes"].pop("both"),
            lambda d: d["F2"]["modes"]["cast"]["calls"][1].update(layouts=67),
            lambda d: d["F1"]["modes"]["cast"].update(start="1" * 64),
            lambda d: d["H2"]["modes"]["both"]["updates"].pop(),
        ):
            values = read()
            f(values)
            with self.assertRaises(ValueError):
                validate(values)
