import unittest

import torch

from cycle_four import model
from revision_order import lookup
from revision_order.__main__ import finalize
from revision_order.probe import answers, language, summarize, grade
from evaluation.development import score_suffix


class TestProbe(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.m = model.make("F2", "tiny").eval()
        src = torch.randint(24, 92, (1, 32, 16))
        for k in (2, 6):
            src[:, k, :4] = torch.arange(1, 5)
        src[:, 15, -4:] = torch.arange(1, 5)
        src[:, 2, 5:13] = src[:, 15, :8]
        self.seq = src.flatten(1)

    @torch.inference_mode()
    def test_predictions(self):
        x = self.seq[:, :256]
        result = answers(self.m, x, 9)
        state = self.m.commit(x)
        paths = lookup(x.int().view(1, -1, 16), torch.tensor([16]))
        self.assertTrue(paths[1].item())
        self.assertEqual(paths[2][0, 0].tolist(), [6, 2])
        for name, order in zip(
            ("native", "later", "earlier"), (None, paths[2], paths[3]), strict=True
        ):
            diag = {} if order is None else {"force": order}
            check = self.m.predict(state, seed=9, diagnostics=diag)[1][0, :4].tolist()
            self.assertEqual(result[name], check)

    @torch.inference_mode()
    def test_language(self):
        result = language(self.m, self.seq)
        self.assertGreaterEqual(result["changed"], 1)
        self.assertEqual(result["earlier"], [0.0, 0.0])
        empty = language(self.m, torch.zeros_like(self.seq))
        self.assertEqual(empty, dict(changed=0, later=[0.0, 0.0], earlier=[0.0, 0.0]))
        self.assertEqual(len(score_suffix(self.m, self.seq)), 1)

    def test_stale_is_separate_from_other_misses(self):
        language = [
            dict(changed=int(i < 123), later=[0.0, 0.0], earlier=[0.0, 0.0])
            for i in range(236)
        ]
        gpu = [dict(latest=int(i < 22), stale=int(i >= 22)) for i in range(40)]
        rows = [
            dict(
                updated={
                    n: dict(exact=int(i < 22), stale=int(i >= 23))
                    for n in ("native", "later", "earlier")
                }
            )
            for i in range(40)
        ]
        report = finalize(language, gpu, [i < 28 for i in range(40)], rows)["revisions"]
        self.assertEqual(report["outcome_disagreements"], 1)
        self.assertEqual(report["exact_disagreements"], 0)
        self.assertEqual(report["stale_disagreements"], 1)

    def test_counting(self):
        a, b = [1] * 4, [2] * 4
        s = grade(dict(native=a, later=b, earlier=a), b, a)
        t = grade(dict(native=b, later=b, earlier=a), b, a)
        out = summarize([dict(updated=s)] * 20 + [dict(updated=t)] * 20)
        self.assertEqual(out["exact"]["later_over_native"]["interval"], [0.5, 0.5])
        self.assertEqual(out["stale"]["later_over_native"]["gain"], 0.5)
        self.assertEqual(out["exact"]["later_over_earlier"]["english"], 20)
        self.assertEqual(out["stale"]["earlier_over_native"]["losses"], 20)
        with self.assertRaises(ValueError):
            summarize([dict(updated=t)] * 39)
