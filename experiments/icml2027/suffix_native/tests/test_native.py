"""No corpus input. Each comparison uses the unmodified reference index."""

from random import Random
from tempfile import TemporaryDirectory
import unittest

from suffix_cache.index import Index as Reference
from suffix_native.build import binding
from suffix_native.native import Index, Library


def stream(pattern, count):
    rng = Random(20261231)
    for p in range(count):
        if pattern == "cyclic":
            yield p % 257
        elif pattern == "constant":
            yield 0
        elif pattern == "random":
            yield rng.randrange(248070)
        else:
            if p % 64 == 0:
                group = [rng.randrange(248070) for _ in range(32)]
            yield group[p % 32]


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.library = Library(binding(directory.name))
        cls.collide = Library(binding(directory.name, collisions=True))

    def compare(self, horizon, tokens, *, collisions=False):
        python = Reference(horizon)
        with Index(horizon, library=self.collide if collisions else self.library) as native:
            before = native.storage_bytes
            self.assertGreater(before, 28 * horizon)
            self.assertLess(before, 28 * horizon + 128)
            for token in tokens:
                a, b = python.lookup(), native.lookup()
                if a != b:
                    self.fail(
                        f"lookup mismatch at {python.position} for horizon {horizon}: {a} vs {b}"
                    )
                python.append(token)
                native.append(token)
            self.assertEqual(python.lookup(), native.lookup())
            self.assertEqual(native.position, python.position)
            self.assertEqual(before, native.storage_bytes)

    def test_registered_widths_and_multiple_wraps(self):
        for h in (4096, 16384, 65536):
            for name in ("constant", "random", "doubled", "cyclic"):
                with self.subTest(h=h, name=name):
                    self.compare(h, stream(name, 2 * h + 97))

    def test_generated_half_million_width(self):
        for name in ("random", "cyclic"):
            with self.subTest(name=name):
                self.compare(524288, stream(name, 524288 + 257))

    def test_single_collision_chain_and_exact_expiry(self):
        rng = Random(249)
        for h in (16, 17, 31, 64, 129):
            prefixes = [rng.randrange(4) for _ in range(2000)]
            prefixes += list(range(3 * h)) + [9] * (4 * h) + [0, 15, 2, 3, 7] * 50
            self.compare(h, prefixes, collisions=True)
        # Simultaneously resident distinct keys with the same three trailing IDs.
        a, b = [0, 8, 9, 10], [(1 << 64) - 1, 8, 9, 10]
        self.compare(17, [*a, 42, *b, 41, *a, 1, *b, 2] * 40, collisions=True)

    def test_before_and_after_one_append(self):
        with Index(16, library=self.library) as index:
            for _ in range(4):
                index.append(7)
                self.assertEqual(index.lookup(), ())
            index.append(7)
            self.assertEqual(index.lookup(), ((4, 7, 4),))
            index.extend([7] * 99)
            observed = index.lookup()
            self.assertEqual(observed, ((103, 7, 15), (102, 7, 14), (101, 7, 13), (100, 7, 12)))
            self.assertEqual(index.lookup(), observed)
            self.assertTrue(all(type(x) is int for row in observed for x in row))

    def test_latest_four_precede_suffix_reranking(self):
        cue = [1, 2, 3, 4]
        prefix = [8, 9, *cue, 41]
        for earlier, successor in ((0, 42), (9, 43), (0, 44), (0, 45)):
            prefix.extend([earlier, *cue, successor])
        prefix.extend([8, 9, *cue])
        with Index(64, library=self.collide) as index:
            index.extend(prefix)
            self.assertEqual(index.lookup(), ((30, 45, 4), (24, 44, 4), (18, 43, 5), (12, 42, 4)))

    def test_chunked_prefill_and_per_stream_ownership(self):
        for h in (17, 65536):
            with Index(h, library=self.library) as index:
                with Index(h, library=self.library) as blank:
                    reference = Reference(h)
                    for n in (0, 1, 8, 4095, 4096, 4097, 65555):
                        seq = list(stream("doubled", n))
                        for token in seq:
                            reference.append(token)
                        index.extend(iter(seq))
                        self.assertEqual(index.position, reference.position)
                        self.assertEqual(index.lookup(), reference.lookup())
                    self.assertEqual(blank.position, 0)
                    self.assertEqual(blank.lookup(), ())
                self.assertEqual(index.lookup(), reference.lookup())

    def test_invalid_inputs_and_lifetime(self):
        for invalid in (15, -1, 16.1, True, 1 << 32, "16"):
            with self.assertRaises(ValueError):
                Index(invalid, library=self.library)
        with Index(31, library=self.library) as index:
            index.extend([0] * 40)
            before = index.lookup()
            for invalid in (-1, True, 1 << 64, None, 1.0):
                with self.assertRaises(ValueError):
                    index.append(invalid)
                self.assertEqual(before, index.lookup())
                self.assertEqual(index.position, 40)
        index.close()
        with self.assertRaises(RuntimeError):
            index.lookup()
        with self.assertRaises(RuntimeError):
            index.append(1)


if __name__ == "__main__":
    unittest.main()
