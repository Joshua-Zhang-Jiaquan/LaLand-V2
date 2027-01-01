"""Generated JSON fixtures only. Run with Python -BS from experiments/icml2027."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from equality_probe import binding, design, summary as old
from page_comparison import summary as s, table


def digest(text):
    return sha256(text.encode()).hexdigest()


class Blob:
    def __init__(self, obj):
        self.text = json.dumps(obj, sort_keys=True, allow_nan=False)
        self.pin = digest(self.text)

    def read_bytes(self):
        return self.text.encode()


def row(q, mode, success=False, **coords):
    return dict(**coords, digest=q.digest(), mode=mode,
                hits=[mode not in ("no_memory", "no_sparse")] * 4,
                greedy=list(design.LABELS) if success else [90] * 4,
                margin=[1., -1., -1., 1.] if success else [0.] * 4,
                nll=[0.5 if success else 1.] * 4)


def fit(arm, op, design_pin, panel_pin):
    records, rows, extra, feedback = [], [], [], []
    for n in design.LENGTHS:
        for i in range(design.FAMILIES):
            q = design.quartet(False, i, n)
            limit = (12 if n == 640 else 8) if arm == "P2" else 6
            for mode in design.modes(arm):
                perfect = op == "product" and mode == "intact" and i < limit
                records.append(row(q, mode, perfect, arm=arm, family=i, length=n))
            extra.append(row(q, "intact"))
    # Include a greedy success with a binary tie and a strict success lost
    # to a third token. The two rules have different sets of winning layouts.
    wins = {"sum": {0, 4}, "squares": {1, 4}, "product": {0, 1, 2, 3}, "original": set()}
    for i in range(binding.LAYOUTS):
        for j, q in enumerate(binding.panel(i)):
            x = row(q.q, "intact", i in wins[op] and arm == "P2", layout=i, query=j)
            if arm == "P2" and op == "product" and j == 0:
                if i == 0:
                    x["margin"][1], x["nll"][1] = 0., 1.
                if i == 3:
                    x["greedy"][0], x["nll"][0] = 82, 1.
            rows.extend([x, row(q.q, "no_memory", layout=i, query=j)])
            extra.append(row(q.q, "intact"))
            feedback.append(row(q.q, "no_feedback", i in (4, 5)))
    obj = dict(arm=arm, seed=42, torch="generated", parameters=58851, generated=design_pin,
               before=digest("start"), after=digest(arm + op), records=records,
               training=dict(misses=0, losses=[1.] * 192, norms=[1., 2.] * 96),
               max_error=dict(future=0., permutation=0., no_memory=0.),
               binding=dict(panel=panel_pin, rows=rows, max_error=dict(future=0., no_memory=0.)))
    if op != "original":
        obj.update(operation=op, extra=extra + (feedback if arm == "P2" else []))
    return obj


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seals = design.inventory(), binding.inventory()
        original = [fit(a, "original", *seals) for a in design.ARMS]
        cls.base = Blob(old.report(original, [Blob(x).pin for x in original]))
        cls.panels = [binding.panel(i) for i in range(12)]
        cls.ordinary = [(n, i, design.quartet(False, i, n).digest())
                        for n in design.LENGTHS for i in range(design.FAMILIES)]
        cls.raw = [fit(a, op, *seals) for a in s.ARMS for op in s.OPS]
        cls.inputs = [Blob(x) for x in cls.raw]
        cls.pins = [x.pin for x in cls.inputs]
        with patch.object(s, "BASELINE", cls.base.pin):
            cls.report = s.report(cls.inputs[::-1], cls.pins[::-1], cls.base)

    def test_joint_layout_counts_and_controls(self):
        four = self.report["four_record"]
        x = four["scores"]["P2 product"]
        ref = old._binding(self.raw[-1]["binding"])
        for mode in ("intact", "no_memory"):
            self.assertEqual(x[mode], s._compact(ref[mode]))
        self.assertEqual(x["residual_off"]["perfect_layouts"], 0)
        self.assertEqual(x["no_feedback"]["perfect_layouts"], 2)
        self.assertNotIn("no_feedback", four["scores"]["P1 product"])
        self.assertNotIn("residual_off", four["scores"]["P1 original"])
        p = four["contrasts"]["P2 product - P2 sum"]
        self.assertEqual(p["greedy"], dict(both=1, left_only=2, right_only=1, neither=8))
        self.assertEqual(p["strict"], dict(both=0, left_only=3, right_only=2, neither=7))
        self.assertEqual(four["questions"]["greedy"], dict(more_than_both=True,
                         more_than_one_step=True, product_only=1))
        self.assertEqual(four["questions"]["strict"]["product_only"], 2)
        self.assertEqual(self.report["training"]["P2 product"]["clipped"], 96)

    def test_assignment_index_is_not_query_index(self):
        rows = []
        for panel in self.panels:
            for j, q in enumerate(panel):
                r = row(q.q, "intact")
                r["greedy"] = [82] * 4
                r["greedy"][j] = design.LABELS[j]
                rows.append(r)
        result, _ = s._layouts(rows, self.panels, True)
        self.assertEqual((result["fixed_archives"], result["fixed_queries"]), (12, 0))

    def test_two_lengths_and_paired_differences(self):
        small, big = (self.report["two_record"][k] for k in ("640", "1280"))
        scores = small["scores"]["P2 product"]
        self.assertEqual(scores["intact"]["greedy_correct"], 72)
        self.assertEqual(scores["residual_off"]["greedy_families"], 0)
        self.assertEqual(big["scores"]["P2 product"]["intact"]["greedy_correct"], 64)
        effect = small["contrasts"]["P2 product - P1 product"]["accuracy"]
        self.assertEqual(effect["mean"], 0.125)
        self.assertEqual(effect["ci95"], [2 / 48, 10 / 48])
        self.assertEqual(small["delta_original"]["P2 product"]["accuracy"], 0.25)
        self.assertEqual(small["contrasts"]["P2 original - P1 original"]["nll"]["ci95"], [0., 0.])

    def test_case_free_and_table(self):
        payload = Blob(self.report)
        with patch.object(s, "BASELINE", self.base.pin):
            md = table.render(s.read(payload, payload.pin))
            self.assertIn("| greedy | 2 | 2 | 3 | yes | 1 | 0 | yes |", md)
            self.assertIn("| P2 product - P2 sum | 1/2/1/8 | 0/3/2/7 |", md)
            self.assertNotIn(";", md)
            bad = deepcopy(self.report)
            bad["four_record"]["contrasts"]["P2 product - P2 sum"]["strict"]["both"] += 1
            with self.assertRaises(ValueError):
                table.render(bad)
        for forbidden in ("minimum_signed_margin", '"greedy": [', '"digest":',
                          design.quartet(False, 0, 640).digest(), binding.panel(0)[0].q.digest()):
            self.assertNotIn(forbidden, payload.text + md)

    def test_tied_layout_counts_remain_unresolved(self):
        rows = self.raw[0]["binding"]["rows"][::2]
        cells = {(fit, m): s._layouts(rows, self.panels, m == "intact")
                 for fit in s.FITS for m in s.modes(fit, True)}
        four = s._four(cells, json.loads(self.base.text))
        self.assertFalse(four["questions"]["greedy"]["more_than_both"])
        self.assertFalse(four["questions"]["strict"]["more_than_one_step"])
        with patch.object(s, "BASELINE", self.base.pin):
            md = table.render(dict(self.report, four_record=four))
        self.assertIn("mechanism remains unresolved", md)

    def test_a_common_miss_stays_in_the_denominator(self):
        raw = deepcopy(self.raw[-1])
        for cell in (*raw["records"][:5], raw["extra"][0]):
            cell["hits"][0] = False
        two, _ = s._ordered(raw, self.ordinary, self.panels, {})
        columns = tuple(zip(*two[640, "intact"], strict=True))
        observed = s.stats._describe(columns, True)
        self.assertEqual(observed["miss_rows"], 1)
        self.assertEqual(observed["accuracy"], 72 / 96)

    def test_seals_and_duplicate_fields(self):
        with self.assertRaises(ValueError):
            s.report(self.inputs, self.pins, self.base)
        with self.assertRaises(ValueError):
            s.read(self.inputs[0], self.pins[1])
        x = Blob(None)
        x.text = '{"seed": 1, "seed": 42}'
        with self.assertRaises(ValueError):
            s.read(x, digest(x.text))

    def test_invalid_fits_even_after_repinning(self):
        with patch.object(s, "BASELINE", self.base.pin):
            for edit in (dict(after=self.raw[0]["after"]), dict(operation="sum")):
                x = Blob(dict(self.raw[-1], **edit))
                with self.assertRaises(ValueError):
                    s.report([x, *self.inputs[:-1]], [x.pin, *self.pins[:-1]], self.base)
        ref = json.loads(self.base.text)
        for change in (
            lambda x: x.update(before=digest("wrong")),
            lambda x: x["max_error"].update(future=0.00003),
            lambda x: x["training"]["norms"].pop(),
        ):
            obj = deepcopy(self.raw[-1])
            change(obj)
            with self.assertRaises(ValueError):
                s._training(obj, Blob(obj).pin, ref)

    def test_invalid_extra_order_modes_and_pairings(self):
        hits = {}
        s._ordered(self.raw[0], self.ordinary, self.panels, hits)
        for change in (
            lambda x: x["extra"].reverse(),
            lambda x: x["extra"].pop(),
            lambda x: x["extra"][48].update(mode="no_feedback"),
            lambda x: x["extra"][96].update(mode="intact"),
            lambda x: x["extra"][96].update(digest=x["extra"][97]["digest"]),
            lambda x: x["records"][0].update(family=False),
            lambda x: x["records"][3].update(margin=[0., 0., -1., 0.]),
            lambda x: x["binding"]["rows"][0].update(hits=[False] * 4),
            lambda x: x["binding"]["rows"][1].update(hits=[True] * 4),
            lambda x: x["records"][0].update(greedy=[96] * 4),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                obj = deepcopy(self.raw[-1])
                change(obj)
                with self.assertRaises(ValueError):
                    s._ordered(obj, self.ordinary, self.panels, hits)


if __name__ == "__main__":
    unittest.main()
