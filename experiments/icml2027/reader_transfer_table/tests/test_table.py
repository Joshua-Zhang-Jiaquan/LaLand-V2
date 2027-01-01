"""All readers, scores and reference receipts below are generated fixtures."""

from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import Mock, patch

import reader_transfer_table as tables
from reader_transfer_table.__main__ import render


def pin(text):
    return sha256(text.encode()).hexdigest()


def scores(primary, h2_offset=0):
    """Constant pair observations within domain with different block-start costs."""
    data = {}
    for mode in ("live", "off"):
        native = dict(
            F1=(4.25, 4, 4.125),
            F2=(3, 2, 2.75),
            H1=(3.5, 3, 3.5),
            H2=(2.5 + h2_offset, 2 + h2_offset, 2.5 + h2_offset),
        )
        if not primary or mode == "off":
            native = dict.fromkeys(native, (4, 4, 4))
        for arm, (short, intact, exchange) in native.items():
            data[arm] = (short, intact, exchange, short - intact, exchange - intact)
        for i, field in enumerate(tables.FIELDS):
            for arm in native:
                data[f"{mode}.{arm}.native.{field}"] = data[arm][i]
            for group, (left, right) in tables.GROUPS.items():
                sign = 1 if i < 3 else -1
                # Prediction using only the first query lies one quarter of the way
                # from the fitted two-query prediction back to the one-query model.
                single = (3 * data[right][i] + data[left][i]) / 4
                vals = (
                    data[left][i] - data[right][i],
                    data[left][i] - single,
                    single - data[right][i],
                )
                for term, x in zip(tables.TERMS, vals):
                    data[f"{mode}.{group}.{term}.{field}"] = sign * x
            for term in tables.TERMS:
                data[f"{mode}.hierarchy_minus_flat.{term}.{field}"] = (
                    data[f"{mode}.hierarchy.{term}.{field}"] - data[f"{mode}.flat.{term}.{field}"]
                )
    return {k: float(v) for k, v in data.items() if "." in k}


def metric(x):
    mean = (2 * x + 11 * x) / 12
    return dict(
        by_domain=dict(en=2 * x, math=x),
        mean=mean,
        ci95=[mean, mean],
        positive=36 if x > 0 else 0,
        negative=36 if x < 0 else 0,
        ties=36 if x == 0 else 0,
    )


def generated(h2_offset=0):
    d = dict(
        version="reader-transfer-131-summary-v1",
        design=tables.DESIGN,
        implementation=tables.digest(
            [tables.file_hash(tables.SRC / n) for n in ("report.py", "effects.py", "capture.py")]
        ),
        split="training",
        seed=42,
        domains=dict(en=3, math=33),
        pairs=36,
        targets=18432,
        paired_draws=10000,
        precision="CPU BF16",
        numpy="synthetic",
        anchors={},
        eligible_for_selection=False,
        exploratory_criteria={},
    )
    first, last = scores(False), scores(True, h2_offset)
    earlier = {
        "first": first,
        "primary": last,
        "change": {k: last[k] - v for k, v in first.items()},
    }
    refs = {}
    readers = {}
    for name, step in tables.DATES.items():
        d[name] = {
            s: {k: metric(v * f) for k, v in earlier[name].items()}
            for s, f in (("all", 33 / 32), ("first", 2), ("later", 1))
        }
        prior = {}
        for slot, values in d[name].items():
            prior[slot] = {}
            for mode in ("live", "off"):
                for key, old in tables.FIELDS.items():
                    for model, prefix in (("F2.native", ""), ("flat.inference", "feedback_")):
                        x = values[f"{mode}.{model}.{key}"]
                        prior[slot][f"{mode}_{prefix}{old}"] = deepcopy(x)
        tag = f"step-{step}.json" if step else "change-11394.json"
        refs[tag] = dict(
            results=dict(effects=prior),
            receipt=pin(tag),
            ordered=pin("order"),
            binding=dict(checkpoint=pin("F2" + tag)),
        )
        if step:
            arms = {}
            readers[str(step)] = {}
            for arm in tables.ARMS:
                key = arm + tag
                r = dict(checkpoint=pin(key), boundary=pin("b" + key), decision=pin("d" + key))
                readers[str(step)][arm] = r
                a = arms[arm] = dict(arm=arm, step=step, checkpoint=r["checkpoint"])
                if arm == "F2":
                    a.update(source=tables.PINS[step], receipt=refs[tag]["receipt"])
                else:
                    a.update(
                        boundary=r["boundary"],
                        chain=r["decision"],
                        evidence=pin("s" + key),
                        receipt=pin("r" + key),
                    )
            d["anchors"][str(step)] = dict(ordered=pin("order"), arms=arms)
    for group in tables.GROUPS:
        tests = tables.criteria(group)
        r = {key: group == "flat" or i < 3 for i, key in enumerate(tests)}
        d["exploratory_criteria"][group] = dict(r, all_five=group == "flat")

    def read(path, expected):
        if path.parent.parent.name == "fixed_131":
            return dict(readers=readers)
        return refs[path.name]

    return d, read


class Report(TestCase):
    def setUp(self):
        self.d, data = generated()
        context = patch.object(tables, "read", side_effect=data)
        context.start()
        self.addCleanup(context.stop)

    def run_table(self, raw=None, witness=None, details=False):
        raw = raw or json.dumps(self.d).encode()
        path = Mock()
        path.is_file.return_value = True
        path.is_symlink.return_value = False
        path.read_bytes.return_value = raw
        return render(path, witness or sha256(raw).hexdigest(), details)

    def test_five_registered_checks(self):
        text = self.run_table()
        self.assertIn("F2 vs F1 comparison met **5 of 5**", text)
        self.assertIn("H2 vs H1 comparison met **3 of 5**", text)
        for label in (
            "Paired change",
            "pointer off",
            "English",
            "Math",
            "H minus F",
            "Both use one query",
        ):
            self.assertIn(label, text)
        # A zero lower bound fails even with a positive mean.
        k = "live.flat.trained.identity"
        self.d["primary"]["all"][k].update(positive=18, negative=18)
        self.d["primary"]["all"][k]["ci95"][0] = 0.0
        with self.assertRaisesRegex(ValueError, "five-way"):
            self.run_table()
        flags = self.d["exploratory_criteria"]["flat"]
        flags[k] = flags["all_five"] = False
        self.assertIn("F2 vs F1 comparison met **4 of 5**", self.run_table())

    def test_details(self):
        text = self.run_table(details=True)
        self.assertEqual(text.count("| live.F2.native.identity |"), 9)
        self.assertEqual(text.count("| off.hierarchy.shared_one.short |"), 9)

    def test_witness_and_coverage(self):
        with self.assertRaises(ValueError):
            self.run_table(witness=pin("other"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_table(raw=b'{"step":1,"step":2}')
        for key, value in (
            ("pairs", 35),
            ("domains", dict(en=33, math=3)),
            ("eligible_for_selection", 0),
            ("eligible_for_selection", True),
            ("paired_draws", 100),
            ("precision", "FP32"),
        ):
            with self.subTest(key=key), patch.dict(self.d, {key: value}), self.assertRaises(
                ValueError
            ):
                self.run_table()

    def test_anchors(self):
        a = self.d["anchors"]["10882"]
        for obj, k, v in (
            (a, "ordered", pin("drift")),
            (a["arms"]["F2"], "source", pin("new")),
            (a["arms"]["F1"], "chain", pin("fake")),
            (a["arms"]["H1"], "evidence", a["arms"]["H2"]["evidence"]),
        ):
            with self.subTest(key=k), patch.dict(obj, {k: v}), self.assertRaises(ValueError):
                self.run_table()

    def test_statistics(self):
        x = self.d["change"]["all"]["off.flat.inference.intact"]
        for k, v in (
            ("ci95", [-0.01, 0.01]),
            ("ci95", [1.0, -1.0]),
            ("positive", False),
            ("mean", float("nan")),
            ("ties", 35),
        ):
            with self.subTest(k=k), patch.dict(x, {k: v}), self.assertRaises(ValueError):
                self.run_table()
        for phase, slot, k in (
            ("first", "later", "live.hierarchy.trained.intact"),
            ("primary", "all", "live.H2.native.short"),
            ("change", "first", "off.hierarchy_minus_flat.shared_one.identity"),
        ):
            chart = self.d[phase][slot]
            with self.subTest(key=k), patch.dict(chart, {k: metric(-0.5)}), self.assertRaises(
                ValueError
            ):
                self.run_table()

    def test_wholly_plausible_but_unpaired_change(self):
        self.d["change"] = generated(0.25)[0]["change"]
        with self.assertRaises(ValueError):
            self.run_table()
