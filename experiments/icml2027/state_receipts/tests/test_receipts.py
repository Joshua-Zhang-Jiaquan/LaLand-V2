"""CPU-only toy model and synthetic execution receipts from the actual disposable controller."""

from copy import deepcopy
import unittest

from state_controller.tests.test_controller import Generated
import state_measure as m
from state_receipts import compare


def verify(plan, first, second, a, b, parent):
    return compare(
        plan,
        first,
        second,
        pins=tuple(map(m.digest, (plan, first, second))),
        audits=(a, b),
        audit_pins=tuple(map(m.digest, (a, b))),
        parent_meta=parent,
    )


class Joined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modes = []
        for slot in range(2):
            t = Generated(262144, slot)
            body, proof = t.run()
            body.update({k: t.template[k] for k in ("start_ns", "end_ns", "duration_ns")})
            modes.append((body, proof))
        (first, a), (second, b) = modes
        cls.traces = t.plan, first, second, a, b, a["parent_meta_sha256"]

    def test_joint(self):
        value = verify(*self.traces)
        self.assertFalse(value["approved"])
        self.assertEqual(set(value["controller"]), set(m.MODES))
        self.assertTrue(value["summary"]["observed_exact"])
        for part in value["controller"].values():
            self.assertEqual(part["max_restart_sample"], 0)
            self.assertEqual(part["max_trace_sample"], 0)
            self.assertGreater(part["matrix_flops"], 0)

    def test_change_binding_and_repin(self):
        plan, first, second, a, b, parent = self.traces
        for edit in (
            "wrong-order",
            "parent",
            "before",
            "clock",
            "body",
            "first-credit",
            "mode",
            "start",
            "ranks",
            "positions",
            "scalar",
            "drift",
            "execution",
            "trace",
            "op",
            "mass",
            "sample",
        ):
            with self.subTest(edit=edit):
                x = deepcopy(a)
                old = deepcopy(first)
                origin = parent
                if edit == "wrong-order":
                    x = deepcopy(b)
                elif edit == "parent":
                    origin = m.digest("different")
                elif edit == "before":
                    x["parent_meta_sha256"] = m.digest("other")
                elif edit == "clock":
                    x["body_sha256"] = m.digest(old)
                elif edit == "body":
                    old["events"][6]["scores"]["grad"] += 0.001
                elif edit == "first-credit":
                    x["snapshot_meta"]["credit"] = m.digest(old["events"][0])
                elif edit == "mode":
                    x["snapshot_meta"]["mode"] = b["mode"]
                elif edit == "start":
                    x["restart"]["start"] += 1
                elif edit == "ranks":
                    x["restart"]["updates"][0]["checks"].pop()
                elif edit == "positions":
                    x["credited_positions"] += 1
                elif edit == "scalar":
                    for r in x["trace_replay"]["checks"]:
                        r["loss_differences"]["grad"] = 1e-6
                elif edit == "drift":
                    for r in x["trace_replay"]["checks"]:
                        r["max_abs"] = 1e-6
                elif edit == "sample":
                    for r in x["restart"]["updates"][0]["checks"]:
                        r["values"] -= 1
                else:
                    e = x["execution"]
                    if edit == "execution":
                        e["step"] += 1
                    if edit == "trace":
                        e["instrumented_seconds"] += 1
                    if edit == "op":
                        e["total"]["matrix_flops"] -= 1
                    if edit == "mass":
                        e["workers"][0]["mass_audit"]["flagged"] = 1
                    x["trace_replay"]["execution_canonical_sha256"] = m.digest(e)
                with self.assertRaises(ValueError):
                    verify(plan, old, second, x, b, origin)

    def test_no_audit_authority(self):
        plan, first, second, a, b, parent = self.traces
        with self.assertRaisesRegex(ValueError, "controller witness"):
            compare(
                plan,
                first,
                second,
                pins=tuple(map(m.digest, (plan, first, second))),
                audits=(a, b),
                audit_pins=(m.digest(a), m.digest(a)),
                parent_meta=parent,
            )
