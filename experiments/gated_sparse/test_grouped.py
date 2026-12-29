"""Standalone CPU checks for grouped inference and deterministic routing."""

import unittest
import torch
import grouped
import low_precision as lp


class GroupedTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(1719)

    def sample(self, *shape):
        return torch.randn(*shape, generator=self.gen, dtype=torch.bfloat16)

    def test_grouped_matches_scalar(self):
        # Different key and value widths, odd reduction lengths, multiple heads.
        for history, active, empty in [(4, 3, False), (0, 3, False), (3, 0, True)]:
            state = self.sample(2, 3, 10, 8)
            state[..., -1].abs_()
            if empty:
                state.zero_()
            k, v = self.sample(2, 3, history, 5), self.sample(2, 3, history, 7)
            p = grouped.packed_bank(state, k, v)
            self.assertEqual(p.nbytes(), 6 * (10 * (8 + 2) + history * (6 + 8)))
            q, c = self.sample(2, 3, 11, 5), self.sample(2, 3, 11, 1)
            ak, av = self.sample(2, 3, active, 5), self.sample(2, 3, active, 7)
            for strict in (False, True):
                result = grouped.read(p, q, ak, av, c, strict=strict)
                self.assertTrue(torch.isfinite(result.unpack()).all())
                for i in range(2):
                    for h in range(3):
                        one = lp.PackedPlan(
                            *(lp.Block8(u[i, h], e[i, h]) for u, e in p)
                        )
                        expected = lp.read(
                            one,
                            *(lp.pack(t[i, h]) for t in (q, ak, av, c)),
                            round_reductions=strict,
                        )
                        for full, single in zip(result, expected):
                            self.assertTrue(torch.equal(full[i, h], single))
                perm = torch.randperm(11, generator=self.gen)
                shuffled = grouped.read(
                    p, q[:, :, perm], ak, av, c[:, :, perm], strict=strict
                )
                for full, other in zip(result, shuffled):
                    self.assertTrue(torch.equal(full[:, :, perm], other))

    def test_tiled_matmul(self):
        x, y = self.sample(1, 2, 513, 64), self.sample(1, 2, 64, 32)
        full = grouped._matmul(x, y, False)
        for h in range(2):
            self.assertTrue(torch.equal(full[0, h], lp._mm(x[0, h], y[0, h], False)))

    def test_invalid(self):
        k, v = self.sample(1, 2, 3, 4), self.sample(1, 2, 3, 5)
        s = self.sample(1, 2, 8, 6).abs()
        for t in (s[..., :-1], -s, s * torch.nan, s.float()):
            with self.assertRaises(ValueError):
                grouped.packed_bank(t, k, v)
        p = grouped.packed_bank(s, k[:, :, :0], v[:, :, :0])
        c = k[..., :1]
        for args in (
            (k, k[:, :, :0], v[:, :, :0], c),
            (k, k, v, c[:, :1]),
            (k, k[:, :1], v, c),
        ):
            with self.assertRaises(ValueError):
                grouped.read(p, *args)

    def test_rank(self):
        ids = torch.arange(19).expand(512, -1).clone()
        ids[::3, -2:] = -1
        scores = self.sample(*ids.shape)
        scores[ids < 0] = torch.nan
        scores[0, :3] = 10
        scores[1, :3] = torch.tensor([64.0, 0.25, 0.375])
        scores[1, 3:] = -1
        for count in (1, 2, 17):
            pick, flag = grouped.select(scores, ids, count)
            idx = scores.masked_fill(ids < 0, -torch.inf).argsort(
                dim=-1, descending=True, stable=True
            )
            self.assertTrue(torch.equal(pick, ids.gather(1, idx[:, :count])))
            if count == 2:
                self.assertTrue(flag[:2].all())
                self.assertEqual(pick[1].tolist(), [0, 2])
            self.assertFalse(flag.all())
        with self.assertRaises(ValueError):
            grouped.select(scores, ids, 19)
        scores[0, 0] = torch.nan
        with self.assertRaises(ValueError):
            grouped.select(scores, ids)


if __name__ == "__main__":
    unittest.main()
