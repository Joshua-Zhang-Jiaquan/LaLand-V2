"""Small synthetic inputs only. The reference is the unchanged serial reader."""

from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import sketch_features as sf
from sketch_clock import rows
from sketch_index import VOCAB


def example(width=96, t=16383):
    top = np.arange(16, dtype=np.uint32)[None]
    native = rows.Native(top, -6.-np.arange(16)[None] / 16., np.array([7.]),
                         np.arange(128, dtype=np.int32), np.linspace(-8., -22., 128, dtype=np.float32))
    ids = np.r_[top[0, :15], np.arange(16, 16+width, dtype=np.uint32)]
    pos = np.arange(width, dtype=np.int32)
    exact = np.minimum(pos, 16)
    agree = (pos % 65) if width > 32 else pos*0
    data = rows.Read(ids, pos, np.arange(width, dtype=np.uint64), exact, agree,
                     np.full(len(ids), min(t, 128), np.uint32), np.full(len(ids), t-1, np.int32))
    return data, native, np.linspace(0., 1., 128), t, 7424072, width > 32


class Packing(TestCase):
    @classmethod
    def setUpClass(cls):
        sf.warm()

    def same(self, *args):
        ref = rows._propose(*args)
        out = sf.propose(*args)
        self.assertIs(type(out), type(ref))
        self.assertIs(type(out.batch), type(ref.batch))
        self.assertEqual(out.capacity_bytes, ref.capacity_bytes)
        self.assertEqual(out.batch.n, ref.batch.n)
        for obj, other in ((out, ref), (out.batch, ref.batch)):
            for field, a in vars(other).items():
                if isinstance(a, np.ndarray):
                    b = getattr(obj, field)
                    self.assertEqual((b.dtype, b.shape), (a.dtype, a.shape), field)
                    self.assertEqual(b.tobytes(), a.tobytes(), field)
        return out

    def test_no_evidence_initial_prefix_and_max_candidates(self):
        out = self.same(*example(0, 0))
        self.assertEqual(len(out.batch.words), 15)
        for width in (32, 64, 96):
            d, *rest = example(width)
            out = self.same(d, *rest)
            self.assertEqual(len(out.batch.words), 15 + width)
            for field in (out.supported, out.postings, out.unique):
                self.assertEqual(field[0], width)
            d.positions.fill(-1)
            self.assertEqual(self.same(d, *rest).supported[0], 0)
            d.positions.fill(0)
            d.ids[15:] = 15
            self.assertEqual(self.same(d, *rest).postings[0], 0)

    def test_collision_duplicate_channels_priority_and_ties(self):
        d, n, *rest = example()
        d.positions.fill(-1)
        # First occurrence at each position wins before computing summaries.
        # Channels must still be present even when a posting is a duplicate.
        for k, pos, exact, agree in ((5, 86, 3, 64), (9, 43, 4, 1), (19, 39, 4, 2),
                                     (22, 41, 4, 2), (32, 86, 3, 64), (64, 43, 4, 1)):
            d.ids[15+k], d.positions[k], d.exact[k], d.agree[k] = 0, pos, exact, agree
        n.rank[0] = -1  # a listed native word never uses the approximate dictionary
        out = self.same(d, n, *rest)
        self.assertEqual((out.postings[0], out.unique[0], out.supported[0]), (6, 4, 1))
        np.testing.assert_array_equal(out.batch.X[0, 24:29], [1, 1, 1, 0, 0])
        self.assertEqual(out.representative[0], 41)
        self.assertEqual(out.batch.X[0, 22], (64+1+2+2)/4/32.-1.)
        self.assertEqual(out.batch.X[0, 23], 1.)
        # Only feedback needs the original codes. Feature construction must ignore them.
        hidden = d._replace(prior=object())
        self.assertEqual(self.same(hidden, n, *rest).batch.X.tobytes(), out.batch.X.tobytes())
        d.ids[15:] = 16
        self.assertEqual(self.same(d, n, *rest).batch.words[-1], 16)

    def test_vocabulary_end_leading_ties_and_high_counts(self):
        d, n, _, t, cap, ctx = example(96, 524288)
        d.ids[-1] = VOCAB-1
        rank = np.full(VOCAB, -1, np.int32)
        rank[:128] = n.rank
        rank[-1] = 127
        n = n._replace(rank=rank)
        n.lp.fill(-6.5)
        n.entropy.fill(0.)
        n.top[0, :15] = n.top[0, :15][::-1]
        d.ids[:15] = n.top[0, :15]
        d.count[:] = t
        d.count[:5] = 0
        d.last[:5] = -1
        d.last[5:15] = 0
        out = self.same(d, n, np.linspace(0., 1., VOCAB), t, cap, ctx)
        self.assertEqual(out.batch.words[-1], VOCAB-1)
        self.assertEqual(out.batch.X[14, 3], 1.)

    def test_random_rows_sorting_channel_reuse_and_ages(self):
        rng = np.random.default_rng(713408)
        for i in range(180):
            w = (32, 64, 96)[i % 3]
            t = int(rng.integers(16128, 16385))
            d, n, f, *rest = example(w, t)
            # A small word set yields repeated positions and IDs in every channel.
            pos = rng.integers(-5, w, w).clip(min=-1)
            history = rng.integers(0, (20, 128)[i % 2], w)
            d.positions[:] = pos
            d.ids[15:] = history[pos]
            d.exact[:] = np.minimum(pos, rng.integers(0, 17, w)[pos])
            if w > 32:
                d.agree[:] = rng.integers(0, 65, w)[pos]
            n.top[0] = rng.permutation(16)
            n.rank[:] = rng.permutation(128)
            d.ids[:15] = n.top[0, :15]
            d.count[:] = rng.integers(w, t//2, 128)[d.ids]
            d.last[:] = rng.integers(t//2, t, 128)[d.ids]
            n.scores[:] = rng.uniform(-50., -8., 128)
            f[:] = rng.random(128)
            self.same(d, n, f, *rest)

    def test_unaligned_strided_and_read_only(self):
        def odd(a):
            out = np.ndarray(a.shape, a.dtype, buffer=bytearray(1 + a.nbytes), offset=1)
            out[:] = a
            out.flags.writeable = False
            return out

        def every_other(a):
            out = np.empty(a.shape + (2,), dtype=a.dtype)[..., 1]
            out[:] = a
            out.flags.writeable = False
            return out

        for transform in (odd, every_other):
            d, n, f, *rest = example()
            self.same(rows.Read(*map(transform, d)), rows.Native(*map(transform, n)),
                      transform(f), *rest)

    def test_invalid_evidence_native_scores_and_counts(self):
        def bad(field, key, value):
            d, n, f, *rest = example()
            obj = d if field in d._fields else n
            getattr(obj, field)[key] = value
            for fn in (rows._propose, sf.propose):
                with self.subTest(field=field, key=key, value=value, fn=fn.__name__):
                    with self.assertRaises(ValueError):
                        fn(d, n, f, *rest)
        bad("positions", 5, 16383)
        bad("exact", 5, 6)
        bad("exact", 19, 17)
        bad("agree", 0, 65)
        bad("agree", 0, -1)
        bad("count", 0, 16384)
        bad("count", 15, 0)
        bad("last", 0, -1)
        bad("last", 22, 6)
        bad("last", 0, 16383)
        bad("rank", 16, -1)
        bad("rank", 16, 128)
        bad("scores", 16, np.nan)
        bad("scores", 16, -1.)
        bad("lp", (0, 1), np.nan)
        bad("lp", (0, 15), -5.)
        bad("entropy", 0, np.nan)
        for fn in (rows._propose, sf.propose):
            d, n, f, t, cap, ctx = example(32)
            d.agree[2] = 1
            with self.assertRaises(ValueError):
                fn(d, n, f, t, cap, ctx)
            d.agree[2] = 0
            d.ids[15:] = 16
            d.count[15:] = 2
            with self.assertRaises(ValueError):
                fn(d, n, f, t, cap, ctx)

    def test_bounded_buffers_before_pointer_use(self):
        d, n, f, t, cap, ctx = example()
        for bad in (d._replace(exact=d.exact[:-1]), d._replace(positions=d.positions[None]),
                    d._replace(last=np.ma.array(d.last)), d._replace(ids=d.ids.astype(">u4")),
                    d._replace(agree=d.agree.astype(np.int64)), d._replace(count=d.count[1:])):
            with self.assertRaises((TypeError, ValueError)):
                sf.propose(bad, n, f, t, cap, ctx)
        for bad in (n._replace(top=n.top[0]), n._replace(scores=n.scores[None]),
                    n._replace(rank=n.rank[:12]), n._replace(lp=n.lp[:, :-1])):
            with self.assertRaises((TypeError, ValueError)):
                sf.propose(d, bad, f, t, cap, ctx)
        for bad in (-1, 2**32, None, 1.25, True):
            with self.assertRaises((ValueError, TypeError)):
                sf.propose(d, n, f, bad, cap, ctx)
        with self.assertRaises(ValueError):
            sf.propose(*example(97))
        with self.assertRaises(ValueError):
            sf.propose(d, n, f[:10], t, cap, ctx)
        d.ids[-1] = np.iinfo(np.uint32).max
        with self.assertRaises(ValueError):
            sf.propose(d, n, f, t, cap, ctx)

    def test_source_and_schema_pins_before_compilation(self):
        self.assertEqual(sf.CPP_SHA256,
                         sha256(Path(sf.__file__).with_name("pack.cpp").read_bytes()).hexdigest())
        with patch.object(sf.features, "FEATURES", ()), self.assertRaises(ValueError):
            sf.propose(*example())
        for key in ("CPP_SHA256", "_SCHEMA"):
            with patch.object(sf, key, "0"*64), self.assertRaises(RuntimeError):
                sf._library.__wrapped__()
