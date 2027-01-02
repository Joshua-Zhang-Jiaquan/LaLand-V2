"""Direct enumeration on short generated prefix streams."""

from unittest import TestCase

import numpy as np

from backoff_state import EMPTY, State, lookup


def direct(seq, left=0):
    return tuple(tuple((p, seq[p]) for p in range(len(seq)-1, left+j-1, -1)
                       if seq[p-j:p] == seq[-j:])[:4] for j in (1, 2, 3))


class Lookup(TestCase):
    def test_encodings_wrap_and_overlap(self):
        rng = np.random.default_rng(142)
        for alphabet in (1, 2, 3, 9, 248070):
            seq = rng.integers(0, alphabet, 96).tolist()
            seq[:6] = [0, 248069, 13, 0, 248069, 13]
            idx = lookup.Index(np.array(seq[:32], dtype="<u4"))
            for i in range(32, len(seq)):
                row = idx.lookup()
                self.assertEqual(row, direct(seq[:i]))
                self.assertEqual(row, lookup.scan(np.array(seq[:i], dtype="<u4")))
                for left in (1, 15, i-5):
                    self.assertEqual(lookup.crop(row, left), direct(seq[:i], left))
                idx.append(seq[i])

    def test_crop_crossing_and_exchange(self):
        self.assertEqual(lookup.crop((((21, 3), (20, 5)), ((21, 3),), ((23, 1),)), 20),
                         (((21, 3),), (), ((23, 1),)))
        tail = np.arange(80, dtype="<u4")
        tail[-4:] = [8, 9, 10, 11]
        other = tail.copy()
        other[:12] += 30
        panels = []
        for seq in (tail, other):
            panels.append(lookup.verified(seq, (0,)*256, [()]*256, 12))
        self.assertNotEqual(panels[0][0][0], panels[1][0][0])
        self.assertEqual(panels[0][1], panels[1][1])
        self.assertEqual(panels[0][1][0], EMPTY)

    def test_current_and_later_mutation(self):
        prefix = np.arange(64, dtype="<u4") % 5
        labels = tuple(i % 7 for i in range(256))
        gates = [((9, 1, 4),) if i%6 == 1 else () for i in range(256)]
        def forecasts(ys, stop):
            full, _ = lookup.verified(prefix, ys, gates, 32)
            out, state = [], State()
            for i in range(stop):
                f = state.predict(gates[i], full[i])
                out.append(f)
                state = f.observe(ys[i], 2.)[1]
            return out
        old = forecasts(labels, 256)
        for k in (0, 1, 31, 32, 255):
            y = labels[:k] + (21,)*(256-k)
            self.assertEqual(old[:k+1], forecasts(y, k+1))

    def test_invalid_ids(self):
        with self.assertRaises(ValueError):
            lookup.Index(np.arange(20))
        idx = lookup.Index(np.arange(20, dtype="<u4"))
        for v in (True, -1, 248070):
            with self.assertRaises(ValueError):
                idx.append(v)
