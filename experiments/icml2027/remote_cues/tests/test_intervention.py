import unittest

import torch

from cycle_four import model
from evaluation.development import score_suffix
from remote_cues.intervention import score, buckets, prepare


class TestIntervention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_cue_visible_only(self):
        x = torch.randint(0, 64, (2, 256))
        x[:, 64:69] = torch.tensor([90, 91, 92, 93, 94])
        x[:, -36:-32] = x[:, 64:68].clone()
        x[1, 64:80] = torch.arange(78, 94)
        pos = torch.tensor([[[4, 9]], [[4, 9]]])
        # The match ending at the final slot offers no continuation.
        self.assertEqual(buckets(x, pos, 128, 32).tolist(), [[1], [2]])
        x[:, -32:] = 0
        x[:, 68] = 88
        self.assertEqual(buckets(x, pos, 128, 32).tolist(), [[1], [2]])
        self.assertEqual(
            buckets(x, pos + torch.tensor([4, 3]), 128, 32).tolist(), [[0], [0]]
        )
        with self.assertRaises(ValueError):
            buckets(x, pos + 6, 128, 32)

    @torch.inference_mode()
    def test_native_nll_and_forcing(self):
        for arm in model.ARMS:
            m = model.make(arm, "tiny").eval()
            x = torch.randint(48, 96, (2, 544))
            x[:, 32:40] = torch.arange(2, 10)
            x[:, 280:288] = x[:, 32:40]
            groups, changed, loss = score(m, x, 384, 256)
            self.assertTrue((groups[:, 0] == 1).all())
            self.assertTrue(changed[:, 0].all())
            for k, w in enumerate((384, 544)):
                independent = score_suffix(m, x[:, -w:], head_off=True)
                for i, row in enumerate(independent):
                    for j, head in enumerate(("", "head_off_")):
                        self.assertAlmostEqual(
                            row[head + "nll"],
                            float(loss[i, :, k, :, j].mean()),
                            places=5,
                        )
                        self.assertAlmostEqual(
                            row[head + "first"],
                            float(loss[i, :, k, 0, j].mean()),
                            places=5,
                        )
            # Fresh independent C on the translated short addresses.
            _, near, _, _ = prepare(m, x[:, -384:], 256)
            _, _, bank, h = prepare(m, x, 256, force=near + 10)
            y = x[:, -256:].view(2, 8, 32)
            pick = torch.ones_like(y, dtype=torch.bool)
            ce = torch.nn.functional.cross_entropy(
                m.score_slots(h, bank, pick), y[pick], reduction="none"
            ).view_as(y)
            torch.testing.assert_close(ce, loss[:, :, 2, :, 0])
            self.assertTrue(
                torch.equal(loss[:, :, 2][~changed], loss[:, :, 1][~changed])
            )

    @torch.inference_mode()
    def test_causality_and_unchanged_addresses(self):
        m = model.make("F2", "tiny").eval()
        x = torch.randint(96, (1, 512))
        x[:, :128] = x[:, 128:256]
        y = x.clone()
        y[:, 288:] = 0
        a = score(m, x, 384, 256)
        b = score(m, y, 384, 256)
        for left, right in zip(a, b, strict=True):
            torch.testing.assert_close(left[:, 0], right[:, 0])
        z = torch.zeros_like(x)
        groups, edits, scores = score(m, z, 384, 256)
        self.assertFalse(groups.any())
        self.assertFalse(edits.any())
        self.assertTrue(torch.equal(scores[:, :, 1], scores[:, :, 2]))
