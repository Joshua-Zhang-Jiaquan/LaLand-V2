import copy
import unittest
import torch

from cycle_four import model
from evaluation import linked
from revision_intervention import grade, generate, verify_bank, validate
from revision_intervention.__main__ import FILES


class TestOrder(unittest.TestCase):
    @torch.inference_mode()
    def test_native_greedy_and_switch(self):
        self.assertEqual(len(FILES), 9)
        x = torch.arange(1, 193).remainder(90).view(1, -1)
        # Two exact and unique alternatives for the latest cue.
        x[0, 32:40] = torch.arange(110, 118)
        x[0, 96:104] = x[0, 32:40]
        x[0, -8:] = x[0, 32:40]
        x[0, 40:44] = torch.arange(12, 16)
        x[0, 104:108] = torch.arange(75, 79)
        for arm in ("F1", "F2", "H1", "H2"):
            torch.manual_seed(42)
            m = model.make(arm, "tiny").eval()
            x = x.remainder(m.cfg.text_vocab)
            state = m.commit(x)
            pair, active, result = generate(m, state, 99)
            self.assertTrue(active)
            self.assertEqual(set(pair), {2, 6})
            for k, order in [("native", pair), ("later", [6, 2]), ("earlier", [2, 6])]:
                bundle, _ = linked._read(m, state, 99, "forced", order)
                pred, logit, _ = linked._predict(m, bundle, 67)
                self.assertTrue(torch.equal(pred, result[k][0]))
                self.assertTrue(torch.equal(logit, result[k][1]))
                with self.assertRaises(ValueError):
                    verify_bank(bundle[2], bundle[2])
            a = grade(result["native"], x[0, 104:108], x[0, 40:44])
            self.assertTrue(a["contrast"] is not None)
            with self.assertRaises(ValueError):
                grade(result["native"], x[0, 40:44], x[0, 40:44])

    def test_unchanged(self):
        vals = dict(latest=1, stale=0, latest_first=1, stale_first=0, contrast=1.0)
        row = dict(
            new=1,
            old=0,
            same_first=False,
            eligible=False,
            later_first=False,
            predictions={k: dict(vals) for k in ("native", "later", "earlier")},
        )
        meta = {"domain": "english", "id": 23, "task": "update", "fingerprint": "f"}
        record = dict(meta=meta, rows=[copy.deepcopy(row) for _ in range(16)])
        reference = dict(
            **meta, answers=[dict(selected=1, stale_page=0) for _ in range(16)]
        )
        validate(record, meta, reference)
        record["rows"][0]["predictions"]["later"]["latest"] = 0
        with self.assertRaises(ValueError):
            validate(record, meta, reference)
        record["rows"][0]["eligible"] = True
        validate(record, meta, reference)
        reference["answers"][0]["selected"] = 0
        with self.assertRaises(ValueError):
            validate(record, meta, reference)
