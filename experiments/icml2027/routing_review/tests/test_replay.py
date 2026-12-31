import copy
import unittest

import torch

from adaptive_postings.unigram import reader as late, training as end
from cycle_four import model
from one_index import development as parent
from one_index import reader
from one_index.tests.test_reader import tokens
from one_index.tests.test_lookup import fixture
from routing_review import linked, natural, training


class Replay(unittest.TestCase):
    def test_paired_byte_denominator(self):
        records = {k: [] for k in natural.POLICIES}
        for domain in natural.shared_text.BYTES:
            for nbytes in (200, 400, 800, 1600):
                meta = dict(domain=domain, nbytes=nbytes)
                for i, key in enumerate(natural.POLICIES):
                    nll = 10.0 - i * nbytes / 1000.0
                    records[key].append((meta, dict(nll=nll, head_off_nll=1.0)))
        result = natural.bootstrap(records)
        import math

        for i, k in enumerate(natural.POLICIES[1:], 1):
            for val in result[k]["live"]["interval"]:
                self.assertAlmostEqual(val, i * 256 / 1000 / math.log(2))
            self.assertEqual(result[k]["without_pointer"]["interval"], [0.0, 0.0])
        records["native"].reverse()
        with self.assertRaises(ValueError):
            natural.bootstrap(records)

    def test_threshold(self):
        steps = {
            task: dict(
                queries=n,
                lexical_all_required_top2=200,
                direct46_all_required_top2=150,
                conditional_all_required_top2=200,
            )
            for task, n in training.SIZES.items()
        }
        altered = copy.deepcopy(steps)
        altered["math"][training.STAT] = 191
        self.assertTrue(all(training.admission(steps, altered).values()))
        altered["math"][training.STAT] = 190
        altered["related"][training.STAT] = 199
        self.assertEqual(
            training.admission(steps, altered),
            dict(math=False, span=True, related=False, update=True),
        )
        altered["update"][training.DIRECT] = 151
        with self.assertRaises(ValueError):
            training.admission(steps, altered)

    @torch.inference_mode()
    def test_direct_and_adaptive(self):
        torch.manual_seed(42)
        for arm in ("F2", "F1"):
            m = model.make(arm, "tiny").eval()
            policies, selectors = natural.readers()
            models = [m, *[p.view(m) for p in policies]]
            for x in (tokens(), torch.randint(1, 16, (1, 512))):
                rows, counts = natural.paired(models, selectors, x)
                for net, row in zip(models, rows, strict=True):
                    self.assertEqual(
                        row, natural.score_suffix(net, x, head_off=True)[0]
                    )
                for k in ("unigrams_deferred", "bigrams_deferred"):
                    r = counts[k]
                    self.assertEqual(r["attempted"] + r["bypassed"], 8)
                    self.assertEqual(r["changed_set"] + r["reorder"], r["changed"])
                    self.assertEqual(
                        r["failed_changed"] + r["redirected_changed"], r["changed"]
                    )

    @torch.inference_mode()
    def test_segmented(self):
        data = fixture(80)
        positions = torch.tensor([4, 12, 30, 64, 80])
        paths, active = linked.check_paths(data, positions, end, late)
        self.assertEqual(paths[3][2, 2].tolist(), [10, 20])
        self.assertTrue(active[2, 2])
        self.assertTrue(torch.equal(paths[3][~active], paths[0][~active]))
        changed = data.clone()
        changed[:, 30:] = 0
        others, mask = linked.check_paths(changed, positions, end, late)
        self.assertTrue(torch.equal(active[:, :3], mask[:, :3]))
        for a, b in zip(paths, others, strict=True):
            self.assertTrue(torch.equal(a[:, :3], b[:, :3]))

    @torch.inference_mode()
    def test_score_reuse(self):
        torch.manual_seed(42)
        x = tokens()
        positions = torch.tensor([12])
        paths, active = linked.check_paths(
            x.int().view(1, -1, 16), positions, end, late
        )
        m = model.make("F2", "tiny").eval()
        meta = {"domain": "english", "id": 21, "task": "related"}
        annotations = [dict(answer=(192, 196), evidence=(32, 96))]

        def collect(variant):
            return parent.document(m, variant, meta, x.numpy()[0], annotations)[
                "scores"
            ][0]

        left, right = collect(reader.view(m)), collect(late.view(m))
        pairs = [p[0, 0].tolist() for p in paths]
        replay = linked.map_answer(left, pairs, bool(active[0, 0]), [2, 6])
        self.assertEqual(replay["conditional"], right["conditional"])
        self.assertEqual(replay["direct46"], left["conditional"])
        with self.assertRaises(ValueError):
            linked.map_answer(left, pairs, False, [2, 6])
        with self.assertRaises(ValueError):
            linked.map_answer(left, pairs, True, [1, 5])
        with self.assertRaises(ValueError):
            linked.map_answer(dict(left, changed=False), pairs, True, [2, 6])

    def test_bypass_and_bootstrap(self):
        good = dict(first=1, exact=1, first_nll=0.1, causal_nll=0.2, all_pages=1)
        bad = dict(first=0, exact=0, first_nll=1.0, causal_nll=3.0, all_pages=0)
        row = dict(
            tokens=4,
            reduced=True,
            redirected=False,
            changed=True,
            lexical=good,
            direct46=bad,
            conditional=bad,
        )
        actual = linked.map_answer(row, [[2, 3], [9, 8], [9, 8], [2, 3]], False, [2])
        self.assertEqual(actual["conditional"], good)
        docs = [
            dict(meta=dict(domain=d, task="span", id=i), scores=[actual] * 16)
            for d in linked.linked.LANGUAGES
            for i in range(4)
        ]
        result = linked.aggregate(docs, "span")
        self.assertEqual(result["exact"]["adaptive_over_native"]["gain"], 0.0)
        self.assertEqual(result["exact"]["conditional_over_native"]["gain"], -1.0)
        self.assertEqual(
            result["exact"]["adaptive_over_conditional"]["interval"], [1.0, 1.0]
        )
        self.assertAlmostEqual(
            result["causal_nll"]["adaptive_over_conditional"]["gain"], 2.8
        )
        self.assertEqual(result["changes_conditional_to_adaptive"], 128)
