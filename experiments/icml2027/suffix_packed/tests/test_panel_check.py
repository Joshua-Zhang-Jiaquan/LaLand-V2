"""Public coverage checks do not need a neural model, compiler or corpus."""

from unittest import TestCase
from copy import deepcopy
from suffix_packed.panel_check import metadata, validate


class Coverage(TestCase):
    def sample(self):
        parent = "a" * 64
        study = dict(step=11650, width=262144, activity={"all": {"match": 37}})
        counts = dict(
            histories=80,
            queries=20480,
            active=90,
            intact=37,
            postings=170,
            appends=80 * 262144,
        )
        return dict(**metadata(study, parent), counts=counts), study, parent

    def test_parent_and_shape(self):
        x, s, p = self.sample()
        self.assertEqual(validate(x, s, p), x["counts"])
        for k, v in (
            ("tracking", "b" * 64),
            ("seed", 0),
            ("exact", 1),
            ("array_bytes", 1),
            ("implementation", p),
            ("path", "delayed"),
            ("split", "other"),
        ):
            y = deepcopy(x)
            y[k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                validate(y, s, p)

    def test_corruption(self):
        x, s, p = self.sample()
        for k, n in (
            ("histories", 79),
            ("intact", 36),
            ("queries", 20479),
            ("active", 36),
            ("active", 10278),
            ("postings", 89),
            ("postings", 361),
            ("active", True),
            ("appends", 4096),
            ("unrequested_key", 0),
        ):
            y = deepcopy(x)
            y["counts"][k] = n
            with self.subTest(field=k), self.assertRaises(ValueError):
                validate(y, s, p)
