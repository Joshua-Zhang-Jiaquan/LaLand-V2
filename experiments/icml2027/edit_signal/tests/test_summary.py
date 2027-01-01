"""Synthetic medians and public source fingerprints only."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from edit_signal import summary as s, table


def record(name):
    start, fits = s.parents()
    source, end = fits[name]
    rows = {k: dict(total=2., main=0.6, joint=0.8, main_ratio=0.3, joint_ratio=0.4)
            for k in s.POINTS if name != "plain" or k != "comparison"}
    rows["edited"].update(joint=0., joint_ratio=0.)
    rows["historical"].update(main=0.15, main_ratio=0.075, joint=0., joint_ratio=0.)
    panel = dict(median=rows, spread=1., signed=-0.5, strict=0)
    return dict(version="two-edit-signal-v1", condition=name, protocol=s.PINS["edit_signal/DESIGN.md"],
                start=start, source=source, end=end, families=24, initial=panel, final=deepcopy(panel))


class TestSummary(TestCase):
    def setUp(self):
        self.inputs = {k: s.canonical(record(k)) for k in s.CONDITIONS}
        original = s.Path

        def path(key):
            if key in self.inputs:
                return SimpleNamespace(open=lambda mode: BytesIO(self.inputs[key]))
            return original(key)

        patcher = patch.object(s, "Path", path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.pins = [sha256(self.inputs[k]).hexdigest() for k in s.CONDITIONS]
        self.data = s.report(s.CONDITIONS, self.pins)

    def test_anonymous_replay(self):
        raw = s.canonical(self.data)
        self.inputs["out"] = raw
        pin = sha256(raw).hexdigest()
        rendered = table.report("out", pin)
        for phrase in ("P2 Product with scaled contrast", "24 generated", "-0.5",
                       "Corrected plan", pin):
            self.assertIn(phrase, rendered)
        self.assertEqual(rendered.count("Product before projection"), 2)
        with self.assertRaises(ValueError):
            table.report("out", "0"*64)

    def test_source_pins_and_order(self):
        with self.assertRaises(ValueError):
            s.report(s.CONDITIONS[::-1], self.pins[::-1])
        with self.assertRaises(ValueError):
            s.report(s.CONDITIONS, self.pins[::-1])
        self.inputs["plain"] += b"\n"
        with self.assertRaises(ValueError):
            s.read("plain", sha256(self.inputs["plain"]).hexdigest())

    def reject(self, path, value):
        data = deepcopy(self.data)
        item = data["records"]["scaled"]
        target = item
        *names, key = path.split("/")
        for k in names:
            target = target[k]
        target[key] = value
        with self.subTest(key=path), self.assertRaises(ValueError):
            data["captures"]["scaled"] = sha256(s.canonical(item)).hexdigest()
            s.verify(data)

    def test_independent_parent_and_panel_checks(self):
        for k, v in (("source", "a"*64), ("end", "1"*64), ("families", 24.),
                     ("start", False), ("protocol", "b"*64), ("condition", "product"),
                     ("initial/signed", 0.25), ("final/strict", False), ("final/strict", 1),
                     ("final/extra", {}), ("final/spread", 0.1), ("final/signed", -0.9),
                     ("final/median/edited/main", 0.8), ("final/median/historical/joint", 0.2),
                     ("final/median/velocity1/main", -1.), ("final/median/condition/total", 0.2),
                     ("final/median/hidden/main_ratio", 1.2), ("final/median/exact/joint_ratio", None),
                     ("final/median/comparison", None)):
            self.reject(k, v)

    def test_digest_prevents_unconstrained_median_edit(self):
        self.data["records"]["plain"]["final"]["signed"] = -0.25
        with self.assertRaises(ValueError):
            s.verify(self.data)

    def test_missing_ratios_and_marginal_medians(self):
        r = self.data["records"]["scaled"]["final"]
        for total in (0., 2.):
            # One zero denominator suffices even when median total stays positive.
            r["median"]["condition"].update(total=total, main=0., joint=0.,
                                            main_ratio=None, joint_ratio=None)
            s.validate_panel(r, True)
        r["median"]["margin"].update(joint=0.7, main=0.9)
        r["spread"] = 1.
        s.validate_panel(r, True)  # A median of norms differs from the norm of medians.
        r["spread"] = float("nan")
        with self.assertRaises(ValueError):
            s.validate_panel(r, True)
