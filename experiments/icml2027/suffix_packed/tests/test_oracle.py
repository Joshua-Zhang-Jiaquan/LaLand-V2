"""Generated streams only. The oracle has no index, hash, ring or native dependencies."""

from itertools import repeat
from random import Random
from tempfile import TemporaryDirectory
import unittest

LIMIT = 1 << 18
HIGH = LIMIT - 1
MAX_H = 1 << 19


def scan(history, horizon):
    """Search the visible text directly for the four latest observed successors."""
    start = max(len(history) - horizon, 0)
    text = history[start:]
    out = []
    for p in range(len(text) - 1, 3, -1):
        if text[p - 4 : p] == text[-4:]:
            length = next(
                k for k in range(min(p, 16), 3, -1) if text[p - k : p] == text[-k:]
            )
            out.append((start + p, text[p], length))
            if len(out) == 4:
                break
    return tuple(out)


def interleaved():
    # The two keys differ by one high bit. With a single bucket the fifth
    # posting must unlink the fourth predecessor without losing the other key.
    for i in range(70):
        yield from (0, 1, 2, HIGH, 100 + i, 1 << 17, 1, 2, HIGH, 200 + i)


def rerank():
    # The oldest of five had the longest continuation. It is already gone
    # by the time we measure the four lengths, which remain in recency order.
    return [
        8,
        9,
        1,
        2,
        3,
        4,
        31,
        5,
        1,
        2,
        3,
        4,
        32,
        9,
        1,
        2,
        3,
        4,
        33,
        5,
        1,
        2,
        3,
        4,
        34,
        5,
        1,
        2,
        3,
        4,
        35,
        8,
        9,
        1,
        2,
        3,
        4,
    ]


class Scan(unittest.TestCase):
    """Hand-computed controls for the reference itself."""

    def test_overlap_and_crop(self):
        self.assertEqual(scan([7] * 4, 16), ())
        self.assertEqual(scan([7] * 5, 16), ((4, 7, 4),))
        self.assertEqual(
            scan([7] * 64, 16), tuple((p, 7, p - 48) for p in range(63, 59, -1))
        )
        self.assertEqual(
            scan([7] * 64, 20), tuple((p, 7, 16) for p in range(63, 59, -1))
        )
        text = [9, 1, 2, 3, 4, 11] + [8] * 6 + [9, 1, 2, 3, 4]
        self.assertEqual(scan(text, 17), ((5, 11, 5),))
        self.assertEqual(scan(text, 16), ((5, 11, 4),))
        self.assertEqual(scan([0] * 4 + [1] + [7] * 7 + [0] * 5, 16), ((16, 0, 4),))

    def test_interleaved_eviction_and_length_order(self):
        text = list(interleaved())
        self.assertEqual(
            scan(text[:44], 59), ((34, 103, 4), (24, 102, 4), (14, 101, 4), (4, 100, 4))
        )
        self.assertEqual(
            scan(text[:49], 59), ((39, 203, 4), (29, 202, 4), (19, 201, 4), (9, 200, 4))
        )
        self.assertEqual(
            scan(text[:54], 59),
            ((44, 104, 4), (34, 103, 4), (24, 102, 4), (14, 101, 4)),
        )
        self.assertEqual(
            scan(rerank(), 64), ((30, 35, 4), (24, 34, 4), (18, 33, 5), (12, 32, 4))
        )


class Packed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from suffix_packed import Index, Library, binding

        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.Index = Index
        cls.libraries = [
            Library(binding(directory.name, collisions=c)) for c in (False, True)
        ]

    def check(self, index, horizon, history):
        expected = scan(history, horizon)
        observed = index.lookup()
        self.assertEqual(observed, expected, f"H={horizon}, prefix={len(history)}")
        self.assertTrue(all(type(v) is int for entry in observed for v in entry))
        self.assertEqual(index.lookup(), observed)
        self.assertEqual(index.position, len(history))
        self.assertEqual(index.storage_bytes, 8 * horizon + 24)

    def every_prefix(self, horizon, tokens):
        for collision, library in enumerate(self.libraries):
            with (
                self.subTest(h=horizon, collision=collision),
                self.Index(horizon, library=library) as index,
            ):
                history = []
                self.check(index, horizon, history)
                for token in tokens:
                    index.append(token)
                    history.append(token)
                    self.check(index, horizon, history)

    def test_overlap_and_expiry(self):
        for h in (16, 17, 20, 31, 64):
            self.every_prefix(h, [HIGH] * (3 * h) + [0, HIGH] * (2 * h))
            self.every_prefix(h, [0] * 4 + [1] + [7] * (h - 9) + [0] * 5)
            self.every_prefix(h, [9, 1, 2, 3, 4, 11] + [8] * 6 + [9, 1, 2, 3, 4])
        self.every_prefix(64, rerank())

    def test_unlink_and_shared_word_across_wrap(self):
        # 59 is coprime to the spacing of ten. Every key visits every slot,
        # including the forced bucket's own head word, as its successor wraps.
        self.every_prefix(59, list(interleaved()))
        # All colliding keys churn through singletons before repeats return.
        rng = Random(732)
        self.every_prefix(47, list(range(151)) + [rng.randrange(3) for _ in range(900)])

    def test_skew_and_rare_survivors(self):
        text = []
        for i in range(80):
            text.extend([0] * (22 + i % 5))
            text.extend((HIGH - (i % 3 == 0), 0, 0, 0, i % 11))
        self.every_prefix(127, text)

    def test_maximum_horizon_and_slot(self):
        # Transcript is sparse enough to predict the absolute positions by
        # inspection. The final two overlapping postings use slots H-1 and 0.
        def stream():
            pos = 0
            for stop, value in (
                (4, 17),
                (LIMIT - 1, 23),
                (LIMIT + 5, 29),
                (MAX_H - 1, HIGH),
            ):
                yield from repeat(0, stop - 4 - pos)
                yield from repeat(HIGH, 4)
                yield value
                pos = stop + 1

        with self.Index(MAX_H, library=self.libraries[0]) as idx:
            idx.extend(stream())
            last = (MAX_H - 1, HIGH, 4)
            middle = ((LIMIT + 5, 29, 4), (LIMIT - 1, 23, 4))
            self.assertEqual(idx.position, MAX_H)
            self.assertEqual(idx.lookup(), (last, *middle, (4, 17, 4)))
            idx.append(HIGH)
            self.assertEqual(idx.lookup(), ((MAX_H, HIGH, 5), last, *middle))
            self.assertEqual(idx.position, MAX_H + 1)
            self.assertEqual(idx.storage_bytes, 8 * MAX_H + 24)

    def test_exact_types_and_domains(self):
        class Integer(int):
            pass

        library = self.libraries[0]
        for h in (True, 16.0, Integer(16), "16", 0, 15, MAX_H + 1, 2**64 + 17):
            with self.subTest(h=h), self.assertRaises(ValueError):
                self.Index(h, library=library)
        with self.Index(17, library=library) as idx:
            text = [0, HIGH] * 16
            idx.extend(iter(text))
            for bad in (False, True, Integer(1), 2.0, "3", None, -1, LIMIT, 2**64 + 1):
                with self.subTest(token=bad):
                    with self.assertRaises(ValueError):
                        idx.append(bad)
                    self.check(idx, 17, text)
                    with self.assertRaises(ValueError):
                        idx.extend([1, bad])
                    self.check(idx, 17, text)

    def test_extend_commits_only_whole_prior_batches(self):
        for stop in (4095, 4096, 4097, 8191, 8192, 8193):

            def broken():
                yield from (i % 9 for i in range(stop))
                yield LIMIT
                self.fail("read past invalid ID")

            with (
                self.subTest(stop=stop),
                self.Index(37, library=self.libraries[0]) as idx,
            ):
                idx.append(HIGH)
                with self.assertRaises(ValueError):
                    idx.extend(broken())
                committed = [HIGH] + [i % 9 for i in range(stop // 4096 * 4096)]
                self.check(idx, 37, committed)
                idx.extend(iter((0, 1, 2, 3, 4)))
                self.check(idx, 37, committed + [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
