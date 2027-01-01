"""Generated ID checks for recency, abstention, alignment and distance."""

from random import Random
from unittest import TestCase
from struct import pack
from literal_control import geometry, latest, validate_levels


def stream(tokens):
    return pack("<" + "I" * len(tokens), *tokens)


class Rule(TestCase):
    def test_choose_last_complete(self):
        key = list(range(1, 9))
        a, b = [1, 2, 3, 4], [7, 8, 9, 10]
        self.assertEqual(latest(stream(key + a + key + b + key)), stream(b))
        self.assertEqual(latest(stream(key + a + key + b[:3] + key)), stream(a))
        self.assertIsNone(latest(stream(key + a[:3] + key)))
        self.assertIsNone(latest(stream(key)))

    def test_alignment_and_overlap(self):
        key = stream(list(range(1, 9)))
        payload = key + stream([11] * 4) + b"X" + key + stream([99] * 4) + b"YYY" + key
        self.assertEqual(latest(payload), stream([11] * 4))
        with self.assertRaises(ValueError):
            latest(payload + b"\x00")
        self.assertEqual(latest(stream([1] * 20)), stream([1] * 4))

    def test_naive(self):
        rng = Random(42)
        for _ in range(200):
            key = [rng.randrange(2) for _ in range(8)]
            history = [rng.randrange(2) for _ in range(rng.randrange(2, 400))]
            if rng.random() < 0.7:
                history += key + [1, 3, 4, 2]
            ok = [
                history[i + 8 : i + 12]
                for i in range(len(history) - 11)
                if history[i : i + 8] == key
            ]
            self.assertEqual(
                latest(stream(history + key)), stream(ok[-1]) if ok else None
            )

    def test_geometry(self):
        g = geometry()
        self.assertEqual(g["latest"], 108)
        self.assertEqual(g["unrelated"], 236)
        self.assertEqual(g["original"], [275660, 511180])

    def test_bad_counters(self):
        d = dict(
            exact=20,
            removed=0,
            latest=20,
            unrelated=20,
            net=20,
            stale=0,
            skip_exact=0,
            skip_removed=20,
            skip_latest=0,
            skip_unrelated=0,
        )
        validate_levels(d, 20)
        for field in ("skip_exact", "stale", "net", "removed", "extra"):
            with self.assertRaises(ValueError):
                validate_levels({**d, field: 1}, 20)
