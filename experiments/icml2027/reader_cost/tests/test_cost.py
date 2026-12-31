import unittest
from copy import deepcopy

from reader_cost import (
    ACCEPT,
    CONFIG,
    ORDERS,
    PREFIX,
    Local,
    balanced,
    durations,
    fields,
    fixture,
    summarize,
)


class Dummy:
    vocab = 8192
    position = 0

    def prefill(self, prefix):
        self.data = list(prefix)
        self.position = len(self.data)

    def append(self, token):
        self.data.append(token)
        self.position += 1

    def emit(self):
        return self.data[-1]


def synthetic():
    observed, raw = {}, []
    for a, (w, n) in CONFIG.items():
        observed[a] = dict(
            prefix=w,
            lexical=PREFIX,
            accepted=ACCEPT,
            active=ACCEPT,
            prefill_queries=0,
            decode_queries=2 * n,
            posterior_nll=2.0,
            signature=a * 64,
        )
    for order in ORDERS:
        raw.append(
            [
                dict(key=k, signature=k * 64, cpu=[i + 1] * 3, wall=[i + 1] * 3)
                for k in order
                for i in ["ABCD".index(k)]
            ]
        )
    return observed, raw


class CostTest(unittest.TestCase):
    def test_crop_retains_lexical_ids(self):
        full, tail = fixture()
        self.assertEqual(len(tail), 64)
        self.assertEqual(tail, full[48:112])
        self.assertEqual(full[-16:], full[32:48])
        for width, _ in CONFIG.values():
            log = []

            def visible():
                for token in full:
                    log.append(token)
                    yield token

            reader = Local(Dummy(), width)
            reader.prefill(visible())
            self.assertEqual(log, full)
            self.assertEqual(reader.position, PREFIX)
            self.assertEqual(reader.emit(), full[-1])
            self.assertEqual(reader.base.data, full[-width:])
            reader.append(tail[0])
            self.assertEqual(reader.position, PREFIX + 1)
            self.assertEqual(reader.base.position, width + 1)
            with self.assertRaises(ValueError):
                reader.prefill([])

    def test_balance(self):
        balanced(ORDERS)
        with self.assertRaises(ValueError):
            balanced(("ABCD", "BCDA", "CDAB", "DABC"))
        with self.assertRaises(ValueError):
            balanced(ORDERS[:-1])

    def test_clock_units(self):
        self.assertEqual(durations((1, 3, 6, 10)), [2, 3, 4])
        self.assertEqual(
            fields([2, 3, 4]),
            dict(prefill=2, first=3, first_including_prefill=5, next63=4, total=9),
        )
        with self.assertRaises(ValueError):
            durations((1, 1, 2, 3))
        with self.assertRaises(ValueError):
            fields([1, 0, 1])

    def test_comparisons(self):
        data, times = synthetic()
        row = summarize(data, times)["cpu"]
        self.assertEqual(row["pairs"]["D_over_A"]["total"]["values"], [4] * 4)
        self.assertEqual(row["nanoseconds"]["C"]["total"]["median"], 9)
        for mutate in (
            lambda x: x[0].reverse(),
            lambda x: x[2][1].update(signature="b"),
            lambda x: x.pop(),
        ):
            bad = deepcopy(times)
            mutate(bad)
            with self.assertRaises(ValueError):
                summarize(data, bad)
        for k in ("active", "decode_queries", "prefix", "lexical"):
            bad = deepcopy(data)
            bad["A"][k] = 0
            with self.assertRaises(ValueError):
                summarize(bad, times)
