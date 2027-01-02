"""Generated, visible prefixes only. Direct scans share no native index logic."""

from copy import copy, deepcopy
from itertools import product
from pathlib import Path
from unittest import TestCase

import numpy as np

from backoff_state import EMPTY, lookup
from copy_path import LIMIT, restrict
from joint_postings import Index, array_bytes, built
from suffix_cache.index import Index as Four


def ids(values):
    return np.asarray(values, dtype="<u4")


def scan(x, left, j):
    """Filter every legal start. Independently test whole slices, longest first."""
    n = len(x)
    count = n-left-j
    if count <= 0:
        return ()
    ok = np.ones(count, dtype=bool)
    for k in range(j):
        ok &= x[left+k:left+k+count] == x[n-j+k]
    result = []
    for start in np.flatnonzero(ok)[:-5:-1].tolist():
        p = start + left + j
        fields = (p, int(x[p]))
        if j == 4:
            length = next(m for m in range(min(16, p-left), 3, -1)
                          if np.array_equal(x[p-m:p], x[n-m:]))
            fields += (length,)
        result.append(fields)
    return tuple(result)


def direct(x, left=0):
    exact = scan(x, left, 4)
    short = tuple(scan(x, left, j) for j in (1, 2, 3))
    return exact, short


class TestJoint(TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parent
        cls.lib = cls.enterClassContext(built(parent=folder))
        cls.single = cls.enterClassContext(built(parent=folder, collisions=True))

    def test_generated_4k_16k_all_arrivals(self):
        rng = np.random.default_rng(42)
        for width in (4096, 16384):
            all_ids = rng.integers(0, LIMIT, size=width, dtype="<u4")
            start = width-256
            # Alternate frequent keys and extremely sparse keys across the boundary.
            all_ids[0:96] = np.arange(96) % 7
            all_ids[start-16:start+80] = all_ids[0:96]
            all_ids[-96:] = rng.integers(0, 4, size=96)
            prefix = all_ids[:start].copy()
            earlier = Four(width)
            for value in prefix.tolist():
                earlier.append(value)
            short = lookup.Index(prefix)
            with self.lib.index(prefix) as r, self.single.index(prefix) as clash:
                prefix[:] = 42
                hits = misses = fallback = 0
                for n in range(start, width+1):
                    visible = all_ids[:n]
                    left = int(rng.integers(n+1))
                    exact, rows = direct(visible)
                    cropped, near = direct(visible, left)
                    self.assertEqual(earlier.lookup(), exact)
                    self.assertEqual(short.lookup(), rows)
                    self.assertEqual(cropped, restrict(exact, left))
                    self.assertEqual(near, lookup.crop(rows, left))
                    hits += bool(exact)
                    misses += not exact
                    fallback += not exact and any(rows)
                    for index in (r, clash):
                        self.assertEqual(index.position, n)
                        self.assertEqual(index.capacity, width)
                        self.assertEqual(index.array_bytes, width*16)
                        self.assertEqual(index.storage_bytes, width*16+200)
                        self.assertEqual(index.lookup(), (exact, EMPTY if exact else rows))
                        if exact:
                            self.assertEqual(index.last_probes[:3], (0, 0, 0))
                        self.assertEqual(index.lookup(left), (cropped, EMPTY if cropped else near))
                        self.assertEqual(index.lookup(short_left=left), (exact, EMPTY if exact else near))
                        self.assertEqual(index.short(left), near)
                        self.assertEqual(index.last_probes[-1], 0)
                        if n < width:
                            index.append(int(all_ids[n]))
                    if n < width:
                        earlier.append(int(all_ids[n]))
                        short.append(int(all_ids[n]))
                self.assertTrue(hits and misses and fallback)
                for index in (r, clash):
                    with self.assertRaises(ValueError):
                        index.append(0)
                    self.assertEqual(index.position, width)
                    self.assertEqual(index.lookup(), (exact, EMPTY if exact else rows))

    def test_all_binary_boundaries_through_eight_ids(self):
        with self.lib.index(ids([0]*4)) as a, self.single.index(ids([0]*4)) as b:
            for n in range(4, 9):
                for pattern in product((0, LIMIT-1), repeat=n):
                    x = ids(pattern)
                    a.reset(x)
                    b.reset(x)
                    for left in range(n+1):
                        exact, rows = direct(x, left)
                        for r in (a, b):
                            self.assertEqual(r.lookup(left), (exact, EMPTY if exact else rows))
                            self.assertEqual(r.short(left), rows)

    def test_first_link_crosses_the_14_bit_split(self):
        # Unlike the 16K total capacity case, here the initial prefix itself is 16K.
        x = ids([LIMIT-1]*16384)
        with self.lib.index(x) as r:
            for _ in range(10):
                r.append(LIMIT-1)
            newest = tuple((p, LIMIT-1) for p in range(16393, 16389, -1))
            self.assertEqual(r.short(), (newest,)*3)
            self.assertEqual(r.lookup()[0], tuple((*pair, 16) for pair in newest))
            self.assertEqual(r.array_bytes, 260 << 10)

    def test_overlap_newest_and_extension(self):
        for lib in (self.lib, self.single):
            x = ids([LIMIT-1]*36)
            with lib.index(x) as r:
                self.assertEqual(r.lookup()[0], tuple((p, LIMIT-1, 16) for p in (35,34,33,32)))
                self.assertEqual(r.lookup(29)[0], ((35, LIMIT-1, 6), (34, LIMIT-1, 5), (33, LIMIT-1, 4)))
                self.assertEqual(r.lookup(32), ((), (((35, LIMIT-1), (34, LIMIT-1), (33, LIMIT-1)),
                                                     ((35, LIMIT-1), (34, LIMIT-1)), ((35, LIMIT-1),))))
                self.assertEqual(r.lookup(short_left=32)[1], EMPTY)
                for edge in range(37):
                    exact, rows = direct(x, edge)
                    self.assertEqual(r.lookup(edge), (exact, EMPTY if exact else rows))
                    self.assertEqual(r.short(edge), rows)
                r.reset(ids([0, 0, 0, 0]))
                self.assertEqual(r.lookup()[0], ())
                r.append(0)
                self.assertEqual(r.lookup(), (((4, 0, 4),), EMPTY))

    def test_ranking_before_extension_and_repeated_successors(self):
        key = [1, 2, 3, 4]
        query = list(range(90, 102)) + key
        # The oldest 16-ID match must lose its place to the newest four.
        x = ids(query + [67] + sum(([q, *key, 8] for q in (77, 78, 79, 80)), []) + query)
        with self.single.index(x) as r:
            expected = tuple((p, 8, 4) for p in (40, 34, 28, 22))
            self.assertEqual(r.lookup(), (expected, EMPTY))
            self.assertEqual(r.lookup()[0], scan(x, 0, 4))
            self.assertGreater(r.last_probes[-1], 4)
            # A long match plus a newer short match must preserve *both*.
            x = ids(query + [67, 9] + key + [8] + query)
            r.reset(x)
            self.assertEqual(r.lookup(), (((22, 8, 4), (16, 67, 16)), EMPTY))
            self.assertEqual(r.lookup(7)[0][1], (16, 67, 9))

    def test_collision_bound_and_missing_short_gate(self):
        x = ids([0]*4095 + [LIMIT-1])
        with self.single.index(x) as r:
            for left in (0, 5, 127, 4090, 4095, 4096):
                self.assertEqual(r.lookup(left), ((), EMPTY))
                self.assertEqual(r.last_probes,
                                 tuple(max(0, len(x)-left-j) for j in (1, 2, 3, 4)))
            # Interleave distinct keys with the same suffix in the same bucket.
            x = ids(sum(([q, 11, 12, 13, 7+q%2] for q in range(10)), []) + [99, 11, 12, 13])
            r.reset(x)
            exact, rows = r.lookup()
            self.assertFalse(exact)
            self.assertEqual(rows, (((49, 8), (44, 7), (39, 8), (34, 7)),)*3)
            for edge in range(len(x)+1):
                self.assertEqual(r.lookup(edge), direct(x, edge))

    def test_future_isolation_and_reset(self):
        rng = np.random.default_rng(43)
        source = rng.integers(0, 9, size=540, dtype="<u4")
        prefix = source[1:23:2]
        saved = prefix.copy()
        with Index(prefix, library=self.lib) as r:
            source[:] = LIMIT
            self.assertEqual(r.capacity, 267)
            self.assertEqual(r.array_bytes, 12*267 + 16*66)
            with self.lib.index(saved) as other:
                first = rng.integers(0, 12, size=256)
                second = first.copy()
                second[112:] += 50
                for i in range(256):
                    if i <= 112:
                        self.assertEqual(r.lookup(), other.lookup())
                    r.append(int(first[i]))
                    other.append(int(second[i]))
            old = r.lookup()
            r.reset(ids([9, 9, 9, 9]))
            self.assertEqual(r.last_probes, (0, 0, 0, 0))
            self.assertEqual(r.position, 4)
            for i in range(256):
                r.append(9)
            self.assertNotEqual(old, r.lookup())
            self.assertEqual(r.lookup()[0][0], (259, 9, 16))

    def test_invalid_input_preserves_state(self):
        data = ids([0, 0, 0, 0, 0])
        data.flags.writeable = False
        r = self.lib.index(data)
        self.addCleanup(r.close)
        before = r.lookup()
        for prefix in (None, [1, 2, 3, 4], ids([1]*3), ids([3]*4+[LIMIT]),
                       data[None, :], data.astype("i4"), data.astype(">u4")):
            with self.assertRaises(ValueError):
                r.reset(prefix)
        for y in (-1, False, np.uint32(7), LIMIT, 1 << 32, 1.5):
            with self.assertRaises(ValueError):
                r.append(y)
        for left in (-1, True, 6, 1 << 32, np.uint32(1)):
            with self.assertRaises(ValueError):
                r.lookup(left)
            with self.assertRaises(ValueError):
                r.short(left)
        with self.assertRaises(ValueError):
            r.lookup(3, short_left=2)
        with self.assertRaises(ValueError):
            r.lookup(short_left=6)
        for dup in (copy, deepcopy):
            with self.assertRaises(TypeError):
                dup(r)
        self.assertEqual(r.position, 5)
        self.assertEqual(r.lookup(), before)
        r.close()
        r.close()
        for op in (r.lookup, r.short, lambda: r.append(0), lambda: r.reset(data), lambda: r.storage_bytes):
            with self.assertRaises(RuntimeError):
                op()

    def test_memory_formula_without_wide_stream(self):
        self.assertEqual(array_bytes(4096), 64 << 10)
        self.assertEqual(array_bytes(16384), 256 << 10)
        self.assertEqual(array_bytes(524288), 8 << 20)
        for cap in (259, 524289, 16.0, False):
            with self.assertRaises(ValueError):
                array_bytes(cap)
