import unittest

import torch

from adaptive_postings.unigram import reader as restored
from cycle_four import model
from one_index import development as original, reader as old
from one_index.tests.test_reader import tokens

from relay_alignment import MODES, effects, study


class Study(unittest.TestCase):
    @torch.inference_mode()
    def test_live_question_and_validation(self):
        torch.manual_seed(24)
        m = model.make("F2", "tiny").eval()
        prefix = tokens().numpy()[0].astype("uint32")
        meta = dict(domain="english", id=1, task="related")
        annotation = [dict(answer=(192, 196), evidence=(32, 96))]
        source = original.document(m, old.view(m), meta, prefix, annotation)
        info = study.verify_source(prefix, annotation, source)
        self.assertEqual(info[0][0], [2, 6])
        self.assertTrue(info[0][2]["eligible"])
        result = study.generate(m, restored.view(m), meta, prefix, annotation, info)
        self.assertEqual(set(result["rows"][0]["values"]), set(MODES))
        for mode, v in result["rows"][0]["values"].items():
            effects.valid(v, False)
        self.assertEqual(
            result["rows"][0]["values"]["actual"], info[0][2]["values"]["actual"]
        )
        result["rows"] *= 16
        study.verify_result(result, meta, info * 16)
        result["rows"][0]["values"]["actual"]["exact"] ^= 1
        with self.assertRaises(ValueError):
            study.verify_result(result, meta, info * 16)

    def test_bootstrap(self):
        a = dict(first=0, exact=0, first_nll=5.0, causal_nll=3.0)
        b = dict(first=1, exact=1, first_nll=0.3, causal_nll=2.0)
        rows = []
        for lang in ("english", "chinese"):
            for j in range(4):
                items = []
                for k in range(16):
                    hit = k % 2 == 0
                    values = {name: a for name in MODES}
                    if hit:
                        values.update(intermediate=b, both=b)
                    items.append(
                        dict(
                            tokens=4 if hit else 3,
                            eligible=hit,
                            reversal_changes=hit,
                            values=values,
                        )
                    )
                rows.append(
                    dict(meta=dict(domain=lang, task="related", id=j), rows=items)
                )
        summary = effects.aggregate(rows, "related")
        self.assertEqual(summary["eligible"], 64)
        self.assertEqual(summary["exact"]["observed"]["actual"], 0)
        self.assertEqual(summary["exact"]["cue_gain"]["interval"], [0.5, 0.5])
        self.assertAlmostEqual(summary["causal_nll"]["cue_gain"]["gain"], 4 / 7)
        self.assertEqual(summary["first"]["interaction"]["gain"], 0.0)
        with self.assertRaises(ValueError):
            effects.aggregate(rows[:-1], "related")
        rows[0]["rows"][1]["values"]["intermediate"] = b
        with self.assertRaises(ValueError):
            effects.aggregate(rows, "related")
