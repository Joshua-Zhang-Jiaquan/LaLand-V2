import unittest

import torch
from cycle_four import model
from evaluation.development import score_suffix
from one_index.reader import view
from one_index.text import paired


class TextParity(unittest.TestCase):
    @torch.inference_mode()
    def test_same_as_independent_prefills(self):
        torch.manual_seed(42)
        x = torch.randint(96, (1, 544))
        x[:, 32:48] = torch.arange(1, 17)
        x[:, 96:104] = x[:, 40:48]
        x[:, 280:288] = x[:, 32:40]
        for arm in ("F1", "H2"):
            native = model.make(arm, "tiny").eval()
            scores, changed = paired(native, x)
            self.assertGreater(changed, 0)
            for result, net in zip(scores, (native, view(native)), strict=True):
                self.assertEqual(result, score_suffix(net, x, head_off=True)[0])
