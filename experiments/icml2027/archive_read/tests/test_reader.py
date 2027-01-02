"""Generated, CPU-only checks on closed archive pages."""

from types import SimpleNamespace
import unittest

import numpy as np

import archive_pack as enc
import archive_read as ar
import archive_report


def surprise(x, insider):
    return np.minimum(np.maximum(np.where(insider, x, np.logaddexp(x, np.float32(0.))), 0.), 16.)


def keys(x, kind):
    if kind != "dot":
        raise ValueError("unexpected key")
    return x/np.float32(np.sqrt(x.shape[1]))


def local_address(hidden, words, ordinal, n, matrices):
    # This address supplies deliberately simple recent marks for testing the adapter.
    vectors = keys(hidden, "dot")
    indices = ordinal.copy()
    indices[-1] = 0
    return dict(dot=vectors[-n-2:] @ vectors.T,
                old=np.arange(len(ordinal), dtype=np.float32)/100,
                now=np.full((n, len(words)), .25, np.float32), indices=indices)


class ArchiveRead(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2235)
        self.old, self.recent = (rng.standard_normal((n, 640), dtype=np.float32)
                                 for n in (256, 192))
        self.seen = rng.integers(0, 9, 448, np.int32)
        self.seen[-1] = -1
        self.words = np.array([7, 5, 8, 6, 4, 1, 0, 9, 2], dtype=np.int32)
        self.labels = self.words[self.seen[:256]]
        self.proj = rng.standard_normal((640, 16), dtype=np.float32)*.02
        self.table = rng.standard_normal((10, 16), dtype=np.float32)
        self.short = self.table[:6].T.copy()
        self.inside = np.arange(10) < 6
        self.matrices = self.proj, self.short, self.inside, self.table
        self.aligned = ar.write(self.old, self.labels, self.matrices, surprise)
        self.rotated = ar.write(self.old, self.labels, self.matrices, surprise, rotate=True)
        self.t = SimpleNamespace(cc=SimpleNamespace(keys=keys), address=local_address)

    def test_write_from_actual_word(self):
        for hidden, reported in [(self.old, self.aligned), (np.roll(self.old, 128, 0), self.rotated)]:
            logits = hidden @ self.proj @ self.table.T
            expected = []
            for row, word in zip(logits, self.labels, strict=True):
                keep = self.inside.copy()
                keep[word] = True
                expected.append(min(16., np.logaddexp.reduce(row[keep].astype(np.float64))-row[word]))
            np.testing.assert_allclose(reported, expected, rtol=0., atol=2.e-6)
        self.assertGreater(np.max(abs(self.aligned-self.rotated)), .5)
        self.assertFalse(np.array_equal(self.rotated, np.roll(self.aligned, 128)))

    def test_closed_pages(self):
        later = self.old.copy()
        later[128:] += .5
        changed = ar.write(later, self.labels, self.matrices, surprise)
        np.testing.assert_array_equal(changed[:128], self.aligned[:128])
        for mode in ("time", "cluster"):
            a = enc.pack(self.old, self.aligned, mode)
            b = enc.pack(later, changed, mode)
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x[:len(x)//2], y[:len(y)//2])

    def test_two_independent_rotations(self):
        shapes = {}
        for name in ar.EXACT:
            s = ar.reference(name, self.old, self.aligned, self.rotated)
            res = ar._address(self.t, self.recent, s, self.matrices, self.words, self.seen, 64)
            shapes[name] = res
            desired = np.roll(self.old, 128, 0) if name in ("V", "B") else self.old
            expected = keys(self.recent[-66:], "dot") @ keys(desired, "dot").T
            np.testing.assert_allclose(res["dot"][:, :256], expected, atol=1e-6, rtol=0.)
        for a, b in [("D", "W"), ("V", "B"), ("D", "Q")]:
            np.testing.assert_array_equal(shapes[a]["dot"], shapes[b]["dot"])
        for a, b in [("D", "V"), ("W", "B")]:
            np.testing.assert_array_equal(shapes[a]["old"], shapes[b]["old"])
        for name in ar.EXACT:
            for k in ("now", "indices"):
                np.testing.assert_array_equal(shapes[name][k], shapes["D"][k])
        self.assertLessEqual(abs(shapes["Q"]["old"]-shapes["D"]["old"]).max(), 8/255+1e-6)

    def test_packed_scores_match_explicit(self):
        self.assertEqual(archive_report.PATHS[7:], (*ar.EXACT, *ar.MODES))
        for mode, kind in ar.MODES.items():
            archive = enc.pack(self.old, self.aligned, kind)
            s = ar.decoded(archive, mode)
            self.assertEqual(s.global_opportunities, mode.endswith("All"))
            y = ar._address(self.t, self.recent, s, self.matrices, self.words, self.seen, 64)
            dense = np.concatenate((s.keys[s.index], self.recent), axis=0)
            expected = keys(dense[-66:], "dot") @ keys(dense, "dot").T
            np.testing.assert_allclose(y["dot"], expected, rtol=0., atol=1e-6)
            np.testing.assert_array_equal(y["old"][:256], ar.quantized(self.aligned))
            self.assertEqual(int(y["indices"][-1]), 0)
            if mode.startswith("Swap"):
                before = ar.decoded(archive, "Cluster")
                np.testing.assert_array_equal(s.index, np.roll(before.index.reshape(-1, 128),
                                                              64, axis=1).reshape(-1))
                np.testing.assert_array_equal(s.keys, before.keys)
                np.testing.assert_array_equal(s.old, before.old)

    def test_corruption(self):
        with self.assertRaises(ValueError):
            ar.write(self.old, np.full(256, -1, np.int32), self.matrices, surprise)
        with self.assertRaises(ValueError):
            ar.quantized(np.array([np.nan], np.float32))
        with self.assertRaises(ValueError):
            ar.write(self.old, self.labels, self.matrices, surprise, rotate=1)
        with self.assertRaises(ValueError):
            ar.reference("arbitrary", self.old, self.aligned, self.rotated)

    def test_opportunity_gathers(self):
        ids = np.tile(np.arange(62)%len(self.words), (64, 1)).astype(np.int32)
        parent = dict(ordinal=self.seen, r=dict(words=self.words))
        self.t.diversity = SimpleNamespace(extract=lambda o, cols: (cols, ("counts",)))
        self.t.pack = SimpleNamespace(prescriptions=lambda *args: {})

        def shortlist(projected, short):
            return np.max(projected @ short, axis=1)

        def inspect(latent, norm, inside, table, words, o, sim, columns, end, rows, style):
            seen.append((end, style))
            index = np.stack([np.argsort(-sim[k, :end+k], kind="stable")[:128] for k in rows])
            self.assertTrue((index < (end+rows)[:, None]).all())
            index = np.column_stack((index, end+rows))
            np.testing.assert_allclose(latent[index], expanded_latent[index], atol=2.e-6, rtol=0.)
            np.testing.assert_allclose(norm[index], expanded_norm[index], atol=5.e-6, rtol=0.)
            expected = scaled[end+rows] @ scaled.T
            np.testing.assert_allclose(sim, expected, atol=1.e-6, rtol=0.)
            self.assertEqual(sim.shape, (32, 448))
            return np.zeros((len(rows), 64, 1), dtype=np.int8), ("ok",)

        self.t.op = SimpleNamespace(STYLES=("nearest", "recent"), calculate=inspect, shortlist=shortlist)
        for path in ("TimeAll", "ClusterAll", "SwapAll"):
            s = ar.decoded(enc.pack(self.old, self.aligned, ar.MODES[path]), path)
            dense = np.concatenate((s.keys[s.index], self.recent), axis=0)
            expanded_latent = dense @ self.proj
            expanded_norm = shortlist(expanded_latent, self.short)
            scaled = keys(dense, "dot")
            seen = []
            _, result = ar._expanded_opportunity(self.t, parent, self.recent, s, ids, "val",
                                                 {}, self.matrices)
            self.assertEqual(seen, [(384, "nearest"), (416, "nearest")])
            self.assertEqual(result["nearest"].shape, (64, 64, 1))


if __name__ == "__main__":
    unittest.main()
