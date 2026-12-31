import unittest
import numpy as np
import torch

from adaptive_postings.unigram import reader as adaptive
from cycle_four import model
from evaluation import linked
from one_index.tests.test_reader import tokens
from relay_alignment import mass, reader


class TestCopyMass(unittest.TestCase):
    @torch.inference_mode()
    def test_cross_identity(self):
        for arm in ("F1", "F2"):
            torch.manual_seed(42)
            x = tokens()
            # Generate duplicate candidate IDs without changing the relay.
            x[0, 104:108] = torch.tensor([22, 22, 23, 22])
            m = model.make(arm, "tiny").eval()
            m.copy_head.reliability.bias.fill_(0.7)
            variant = adaptive.view(m)
            prefix = m.commit(x[:, :192])
            prepared = reader.prepare(
                m, variant, prefix, 35, [2, 6], [-1] * 8 + list(range(9, 17))
            )
            for n in (3, 4):
                target = x[0, 104 : 104 + n]
                metrics = {
                    k: linked._score(m, prepared[k], 35, target, None)
                    for k in ("actual", "intermediate")
                }
                z = mass.decompose(m, prepared, target, metrics)
                self.assertEqual(z.shape, (n, 8))
                self.assertGreater(abs(z[0, 4] - z[0, 5]), 1e-5)
                self.assertGreater(abs(z[0, 6] - z[0, 7]), 1e-5)
                f = mass.factors(z)
                np.testing.assert_allclose(f[:, 0], f[:, 4] + f[:, 5])
                metrics["actual"]["causal_nll"] += 0.001
                with self.assertRaises(ValueError):
                    mass.decompose(m, prepared, target, metrics)

    def test_paired_denominators(self):
        samples = []
        # One active question and 127 no-ops.
        for domain in ("english", "chinese"):
            for i in range(4):
                rows = [[4, None] for _ in range(16)]
                samples.append((dict(id=i, domain=domain), rows))
        entry = [5, 2, 4, 1.5, 0.1, 0.2, 0.25, 0.5]
        samples[0][1][0] = [3, [entry] * 3]
        result = mass.aggregate(samples)
        self.assertEqual(result["targets"], 511)
        self.assertEqual(result["eligible"], 1)
        self.assertAlmostEqual(result["effects"]["total_gain"]["mean"], 10.5 / 511)
        self.assertAlmostEqual(result["effects"]["interaction"]["mean"], -1.5 / 511)
        self.assertEqual(result["effects"]["mass_shift"]["interval"][0], 0)
        first = mass.aggregate(samples, True)
        self.assertAlmostEqual(first["effects"]["total_gain"]["mean"], 3.5 / 128)
        self.assertEqual(first["eligible_targets"], 1)
        with self.assertRaises(ValueError):
            mass.aggregate(samples[:-1])

    def test_no_change(self):
        x = np.array([[5, 5, 5, 5, 0.3, 0.3, 0.1, 0.1]])
        np.testing.assert_allclose(mass.factors(x), np.zeros((1, 8)), atol=1.0e-12)
        x[0, 4] = float("inf")
        with self.assertRaises(ValueError):
            mass.factors(x)
