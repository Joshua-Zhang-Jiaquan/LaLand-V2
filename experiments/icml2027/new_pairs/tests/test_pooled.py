"""Generated page-local scans for the pooled all-successor baseline."""

from collections import Counter
from dataclasses import FrozenInstanceError
from gc import collect
from unittest import TestCase
from weakref import ref

import numpy as np

from new_pairs.pooled import Index

SIZE = 12_288
MAX_ID = 248_069
WORD = np.dtype("<u4")


def blank(n=22):
    return tuple(np.zeros(SIZE, dtype=WORD) for _ in range(n))


def exhaustive(pages, context):
    """Compare every complete key and successor separately inside each page."""
    result = 0, (), 0
    for width in (4, 8, 16):
        counts = Counter()
        for page in pages:
            rows = np.lib.stride_tricks.sliding_window_view(page, width + 1)
            matched = np.all(rows[:, :-1] == context[-width:], axis=1)
            counts.update(rows[matched, -1].tolist())
        if width == 4:
            scanned = sum(counts.values())
        if counts:
            result = width, tuple(sorted(counts.items())), scanned
    return result


class Pooled(TestCase):
    def check(self, index, context, expected):
        answer = index.lookup(context)
        self.assertEqual(answer, expected)
        width, counts, scanned = answer
        self.assertIs(type(answer), tuple)
        self.assertIs(type(width), int)
        self.assertIs(type(scanned), int)
        self.assertIs(type(counts), tuple)
        for item in counts:
            self.assertIs(type(item), tuple)
            self.assertEqual(tuple(map(type, item)), (int, int))

    def test_all_occurrences_and_longest_suffix(self):
        q = np.arange(101, 117, dtype=WORD)
        pages = blank(23)
        # The four-token group has more than four occurrences and distinct IDs.
        # Each narrower group has its own duplicates and a different winner.
        groups = {4: (9, 9, 8, 7, 6, 5, 4), 8: (38, 37, 37, 39, 36, 35),
                  16: (MAX_ID, 7, 1, MAX_ID, 0, 7, 7)}
        for block, (width, successors) in enumerate(groups.items()):
            for j, token in enumerate(successors):
                page = pages[(2*j + block) % len(pages)]
                end = 100*(j+1) + 20*block
                page[end-width:end] = q[-width:]
                page[end] = token
        index = Index(pages)
        self.check(index, q, (16, ((0, 1), (1, 1), (7, 3), (MAX_ID, 2)), 20))
        for width in (8, 4):
            context = q.copy()
            context[-width-1] = MAX_ID
            full = Counter(y for k, values in groups.items() if k >= width for y in values)
            self.check(index, context, (width, tuple(sorted(full.items())), 20))
        reverse = Index(pages[::-1])
        self.check(reverse, q, exhaustive(pages, q))

    def test_exhaustive_oracle_nonuniform_keys_and_page_order(self):
        rng = np.random.default_rng(7317)
        alphabet = np.array([0, 1, 256, 65536, MAX_ID], dtype=WORD)
        pages = tuple(rng.choice(alphabet, size=SIZE) for _ in range(22))
        index = Index(pages)
        shuffled = Index(tuple(pages[i] for i in rng.permutation(len(pages))))
        for i, end in ((0, 16), (3, 1234), (16, SIZE-1)):
            for width in (4, 8, 16):
                query = pages[i][end-16:end].copy()
                query[:-width] = 813
                expected = exhaustive(pages, query)
                self.assertEqual(expected[0], width)
                self.check(index, query, expected)
                self.check(shuffled, query, expected)
        for token in (2, 255, 65537):
            q = np.full(16, token, dtype=WORD)
            self.check(index, q, exhaustive(pages, q))

    def test_repeated_pages_maximum_fanout_and_storage(self):
        for n, token in ((22, 0), (23, MAX_ID)):
            page = np.full(SIZE, token, dtype=WORD)
            x = Index((page,)*n)
            self.assertEqual(x.nbytes, 4*n*(SIZE + SIZE-4))
            self.assertEqual(x.nbytes, x._words.nbytes + x._posts.nbytes)
            self.assertLessEqual(x.nbytes, 2_260_624)
            self.check(x, page[:16], (16, ((token, n*(SIZE-16)),), n*(SIZE-4)))
            self.check(x, np.full(16, MAX_ID-token, dtype=WORD), (0, (), 0))

    def test_no_successors_or_partial_keys_across_seams(self):
        q = np.arange(1001, 1017, dtype=WORD)
        pages = blank()
        for start in range(4):
            # The four-token key ends on or just after the page boundary.
            pages[2*start][-(4-start):] = q[-4:][:4-start]
            pages[2*start+1][:start] = q[-4:][4-start:]
            pages[2*start+1][start] = 11
        pages[-1][-16:] = q
        self.check(Index(pages), q, (0, (), 0))
        for pos, width in ((4, 4), (7, 4), (8, 8), (15, 8), (16, 16)):
            pages = blank()
            if pos < 16:
                pages[0][-(16-pos):] = q[:-pos]
            pages[1][:pos] = q[-pos:]
            pages[1][pos] = MAX_ID
            self.check(Index(pages), q, (width, ((MAX_ID, 1),), 1))

    def test_immutable_storage_and_no_source_aliases(self):
        source = np.arange(2*SIZE, dtype=WORD)
        pages = (source[::2], *blank(21))
        pages[-1].setflags(write=False)
        refs = [ref(page) for page in pages]
        q = source[0:32:2].copy()
        index = Index(pages)
        source.fill(49)
        del pages, source
        collect()
        self.assertTrue(all(weak() is None for weak in refs))
        self.check(index, q, (16, ((32, 1),), 1))
        self.assertEqual(set(Index.__slots__), {"_words", "_posts"})
        for buf in (index._words, index._posts):
            self.assertEqual((buf.dtype, buf.ndim), (WORD, 1))
            self.assertTrue(buf.flags.c_contiguous)
            self.assertFalse(buf.flags.writeable)
            with self.assertRaises(ValueError):
                buf[0] = 0
            with self.assertRaises(ValueError):
                buf.setflags(write=True)
        with self.assertRaises(FrozenInstanceError):
            index._words = np.zeros(1, dtype=WORD)
        expected = np.arange(22*SIZE, dtype=WORD).reshape(22, SIZE)[:, 4:].ravel()
        np.testing.assert_array_equal(np.sort(index._posts), expected)

    def test_lookups_keep_distinct_four_id_keys_and_strided_context(self):
        pages = blank()
        # The last ordering coordinate and the oldest coordinate both matter.
        # These IDs need 18 bits and a four-token key exceeds 64 bits.
        variants = [(0, 256, MAX_ID, 1), (0, 256, MAX_ID, 2), (65536, 256, MAX_ID, 1),
                    (0, 256, 65536, 1), (0, 1, MAX_ID, 1), (0, 0, 0, 1)]
        for i, key in enumerate(variants):
            pages[i][-5:] = (*key, i + 1)
        index = Index(pages)
        for i, key in enumerate(variants):
            ctx = np.full(32, 12, dtype=WORD)[::-2]
            ctx[-4:] = key
            ctx.setflags(write=False)
            expected = exhaustive(pages, ctx)
            self.check(index, ctx, expected)
            # The last key also occurs before MAX_ID on the preceding page,
            # where the two leading zeros come from that page's background.
            if key == (0, 0, 0, 1):
                self.assertEqual(expected, (4, ((6, 1), (MAX_ID, 1)), 2))
            else:
                self.assertEqual(expected, (4, ((i + 1, 1),), 1))

    def test_input_shape_dtype_and_vocabulary(self):
        pages = blank()
        for bad in (None, list(pages), iter(pages), pages[:-1], pages + pages[:2], pages[0]):
            with self.assertRaises(ValueError):
                Index(bad)
        index = Index(pages)

        def invalid(n):
            a = np.zeros(n, dtype=WORD)
            yield None
            yield a.tolist()
            yield memoryview(a)
            yield np.ma.array(a)
            yield a[:-1]
            yield a.reshape(1, n)
            yield np.zeros(n+1, dtype=WORD)
            for dtype in ("<u8", "<i4", ">u4", "<f4", "bool"):
                yield a.astype(dtype)
            for value in (MAX_ID+1, 2**32-1):
                b = a.copy()
                b[-1] = value
                yield b

        for page in invalid(SIZE):
            with self.assertRaises(ValueError):
                Index((*pages, page))
        for ctx in invalid(16):
            with self.assertRaises(ValueError):
                index.lookup(ctx)
