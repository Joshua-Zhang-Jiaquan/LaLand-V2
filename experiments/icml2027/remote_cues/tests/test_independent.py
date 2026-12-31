from copy import deepcopy
import unittest

import torch

from cycle_four import model
from remote_cues import paired
from remote_cues.intervention import score
from remote_cues.tests.test_summary import example


class Review(unittest.TestCase):
    def test_checks_and_paired_drift(self):
        a = example(1)
        paired.strict(a)
        b = deepcopy(a)
        b["changed"][2] = True
        with self.assertRaises(ValueError):
            paired.strict(b)
        b = deepcopy(a)
        b["first"][2][0][0] = 200.0
        with self.assertRaises(ValueError):
            paired.strict(b)
        rows = [a] * paired.N
        d = paired.drift(rows, [[5.5, 4.5 + 0.5 / 32]] * paired.N)
        self.assertEqual(d["absolute_max"], 0.0)
        b = deepcopy(a)
        b["group"][0] = 2
        with self.assertRaises(ValueError):
            paired.compare(rows, [b] * paired.N)

    def test_paired_address_and_context(self):
        a, b = example(1), example(1)
        b["mean"][0][1][0] -= 0.25
        b["mean"][0][2][0] += 0.5
        result = paired.compare([a] * paired.N, [b] * paired.N)
        self.assertEqual(
            result["cue"]["mean"]["extra_context"]["interval"], [0.25, 0.25]
        )
        self.assertEqual(
            result["cue"]["mean"]["extra_address"]["interval"], [0.75, 0.75]
        )
        self.assertEqual(result["all"]["mean"]["extra_remaining"]["estimate"], -0.5 / 8)
        self.assertEqual(result["other_remote"]["documents"], 0)
        self.assertNotIn("mean", result["other_remote"])
        self.assertEqual(result["local"]["mean"]["extra_context"]["estimate"], 0.0)
        self.assertEqual(
            result["cue"]["first"]["extra_address"]["interval"], [0.0, 0.0]
        )

    @torch.inference_mode()
    def test_earlier_predictions_ignore_later_tokens_inside_the_same_block(self):
        torch.manual_seed(43)
        x = torch.randint(40, 96, (1, 544))
        x[:, 32:40] = torch.arange(1, 9)
        x[:, 280:288] = x[:, 32:40].clone()
        for arm in ("F1", "F2"):
            m = model.make(arm, "tiny").eval()
            a, b, left = score(m, x, 384, 256)
            self.assertTrue(bool(b[0, 0]) and int(a[0, 0]) == 1)
            for k in (1, 15, 31):
                y = x.clone()
                y[:, 288 + k :] = 17
                p, q, right = score(m, y, 384, 256)
                self.assertTrue(torch.equal(a[:, 0], p[:, 0]))
                self.assertTrue(torch.equal(b[:, 0], q[:, 0]))
                self.assertTrue(torch.equal(left[:, 0, :, :k], right[:, 0, :, :k]))
