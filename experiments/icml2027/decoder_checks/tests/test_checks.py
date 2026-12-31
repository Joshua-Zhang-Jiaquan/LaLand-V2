import unittest

from decoder_checks import run


class Check(unittest.TestCase):
    def test_causal_motif(self):
        for n in run.ALIGNED:
            x, y = run.build(n)
            self.assertEqual(len(x), n + 28)
            self.assertEqual(x[-16:], x[32:48])
            self.assertEqual(y, x[48:52])
            self.assertEqual(len(y), 4)
            self.assertEqual((x, y), run.build(n))
            if n > 4096:
                self.assertNotIn(
                    x[-16:], [x[i : i + 16] for i in range(len(x) - 16384, len(x) - 16)]
                )

    def test_eligible_lengths(self):
        for length in [4096.0, True, 4095, 65536]:
            with self.assertRaises(ValueError):
                run.build(length)

    def test_score_gate(self):
        good = dict(
            native_base_disagreements=0,
            sparse_disagreements=0,
            max_native_nats=2e-4,
            max_dense_nats=1e-10,
            max_prior_error=1e-10,
            replay_equal=True,
            forced_match=True,
        )
        self.assertTrue(run.decision(good))
        for k in good:
            x = good.copy()
            x[k] = False if type(x[k]) is bool else 1
            self.assertFalse(run.decision(x), k)
