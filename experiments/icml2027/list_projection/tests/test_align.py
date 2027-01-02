"""Generated prefix alignment checks."""

import unittest

import numpy as np

from list_projection.align import assemble, repeated_list


class Prefix(unittest.TestCase):
    def setUp(self):
        self.size = np.array([2, 3, 3], np.int32)
        p = np.array([[.25, .5, 0], [.1, .2, .3], [.1, .25, .25]])
        self.logp = np.log(p, where=p > 0, out=np.full_like(p, -np.inf))
        self.unseen = 1. - p.sum(1)
        self.slots = np.array([[1, -1], [2, 0], [1, 0]], np.int32)
        self.posterior = np.array([[.2, .5, 0, .3], [.5, .2, .2, .1], [.3, .2, .2, .3]])
        self.remaining = np.array([[.3, 0, 0], [0, .1, 0], [0, 0, .3]])

    def args(self):
        return tuple(x.copy() for x in (self.logp, self.size, self.unseen, self.slots,
                                         self.posterior, self.remaining))

    def test_posterior(self):
        p, q, u, v = assemble(*self.args())
        np.testing.assert_allclose(p.sum(1)+u, 1.)
        np.testing.assert_array_equal(q, [[.3, .5, 0], [.2, .1, .2], [.2, .2, .3]])
        np.testing.assert_array_equal(v, [.2, .5, .3])
        # The shorter prefix reconstructs its own row with no future columns.
        lp, n, new, s, m, r = self.args()
        prior = assemble(lp[:1, :2], n[:1], new[:1], s[:1], m[:1], r[:1, :2])
        for j, a in enumerate((p, q, u, v)):
            np.testing.assert_array_equal(prior[j], a[:1, :2] if j < 2 else a[:1])

    def test_reject_alterations(self):
        for arg, where, value in [
                (0, (0, 2), 0.), (0, (0, 0), -np.inf), (1, 1, 4),
                (2, 1, .41), (3, (0, 0), 2), (3, (2, 1), 1), (4, (0, 2), .1),
                (4, (1, 1), np.nan), (5, (0, 1), .3), (5, (0, 2), .01)]:
            with self.subTest(arg=arg, where=where):
                args = self.args()
                args[arg][where] = value
                with self.assertRaises(ValueError):
                    assemble(*args)

    def test_prefix_only(self):
        ids = np.array([20, 2, 70, 13])
        ptr = np.array([0, 3, 6, 8])
        w = np.array([70, 20, 13, 70, 13, 2, 3, 13])
        actual = repeated_list(ids, self.size, ptr, w)
        np.testing.assert_array_equal(actual.astype(int),
                                      [[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
        ids[2:] = [13, -1]
        w[3:] = [1, 2, 3, 2, 3]
        np.testing.assert_array_equal(repeated_list(ids, self.size, ptr, w)[0], actual[0])
        w[1] = w[0]
        with self.assertRaises(ValueError):
            repeated_list(ids, self.size, ptr, w)

    def test_invalid_offsets_and_dictionary(self):
        ptr = np.array([0, 0, 0, 0], np.uint32)
        words = np.array([], np.uint32)
        for ids in ([5, 6, 5], [5, -1, 8]):
            with self.assertRaises(ValueError):
                repeated_list(np.array(ids), self.size, ptr, words)
        with self.assertRaises(ValueError):
            repeated_list(np.arange(3), self.size, np.array([0, 2, 1, 0], np.uint32), words)


if __name__ == "__main__":
    unittest.main()
