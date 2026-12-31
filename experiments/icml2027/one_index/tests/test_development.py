import tempfile
from pathlib import Path
import unittest
import torch

from architecture.archive import Pages
from cycle_four import model
from distant_sums.custody import emit
from one_index import development as d
from one_index import reader, training
from one_index.lookup import lookup
from one_index.tests.test_reader import tokens


class TestLinks(unittest.TestCase):
    @torch.inference_mode()
    def test_inference_paths(self):
        torch.manual_seed(42)
        m = model.make("F2", "tiny").eval()
        v = reader.view(m)
        x = tokens().numpy()[0]
        meta = {"domain": "english", "id": 21, "task": "related"}
        annotations = [dict(answer=(192, 196), evidence=(32, 96))]
        result = d.document(m, v, meta, x, annotations)
        r = result["scores"][0]
        self.assertTrue(r["changed"])
        self.assertEqual(
            (r["lexical"]["all_pages"], r["conditional"]["all_pages"]), (0, 1)
        )
        self.assertIn("copy_off", r["conditional"])

    @torch.inference_mode()
    def test_sparse_cut_interpretation(self):
        x = tokens().int().view(1, -1, 16)
        cuts = torch.tensor([2, 6, 12, 16])
        native, first, second = training.decide(x, cuts)
        info = {}
        data = lookup(
            x, torch.arange(0, x.size(1), 2), 0, None, Pages((x,)), 1, diagnostics=info
        )[0]
        self.assertTrue(torch.equal(data[:, cuts // 2, :2], second))
        self.assertTrue(torch.equal(info["first_pass"][:, cuts // 2, :], first))
        self.assertEqual(native[0, 2, 0], 2)
        self.assertEqual(second[0, 2, 1], 6)

    def test_bootstrap(self):
        a = {
            "all_pages": 0,
            "first": 0,
            "exact": 0,
            "causal_nll": 3.0,
            "first_nll": 2.0,
        }
        b = dict(a, all_pages=1, first=1, exact=1, causal_nll=2.0)
        docs = []
        for lang in d.linked.LANGUAGES:
            for j in range(4):
                r = dict(
                    tokens=4,
                    changed=True,
                    reduced=False,
                    redirected=True,
                    direct46=dict(a, copy_off=a),
                    lexical=dict(a, copy_off=a),
                    conditional=dict(b, copy_off=a),
                )
                doc = dict(
                    meta=dict(domain=lang, task="related", id=j), scores=[r] * 16
                )
                d.validate(doc, doc["meta"], [dict(answer=(192, 196))] * 16)
                docs.append(doc)
        result = d.aggregate(docs, "related")
        self.assertEqual(result["copy_off_exact"]["gain"], 0.0)
        self.assertEqual(result["exact"]["gain"], 1.0)
        self.assertEqual(result["causal_nll"]["interval"], [1.0, 1.0])
        with self.assertRaises(ValueError):
            d.aggregate(docs[:-1], "related")
        docs[0]["scores"][0]["changed"] = False
        with self.assertRaises(ValueError):
            d.validate(docs[0], docs[0]["meta"], [dict(answer=(192, 196))] * 16)

    def test_partial_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            emit(root / d.FILES[0], {})
            saved, pin = d.snapshot(root, None, True)
            self.assertEqual(saved, [{}])
            with self.assertRaises(ValueError):
                d.snapshot(root, pin.hexdigest(), False)
            emit(root / d.FILES[1], dict(changed=True))
            with self.assertRaises(ValueError):
                d.snapshot(root, pin.hexdigest(), True)
            emit(root / d.FILES[3], {})
            with self.assertRaises(ValueError):
                d.snapshot(root, None, True)
