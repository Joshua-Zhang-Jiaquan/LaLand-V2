"""Synthetic receipt choreography, rank failure and monitor arithmetic."""

from copy import deepcopy
from unittest import TestCase

import state_measure as m
from state_measure.tests.test_pair import fixture
from state_trial import Trial, _assemble, _exchange
from state_trial.order import Order


def gather_event(record, index):
    row = deepcopy(record["events"][index])
    workers = row.pop("workers")
    elapsed = row.pop("elapsed_ns")
    observed = [
        (
            dict(
                plan=record["plan"],
                mode=record["mode"],
                index=index,
                worker=w,
                common=deepcopy(row),
            ),
            elapsed + rank,
        )
        for rank, w in enumerate(workers)
    ]
    return observed, [[w["inputs"], w["labels"]] for w in workers]


class TestOrder(TestCase):
    def test_both_chronologies(self):
        for reverse in (True, False):
            plan, *pair = fixture("D2", 524288, reverse)
            for slot, source in enumerate(pair):
                order = Order(plan, slot, source["identity"])
                for i, event in enumerate(source["events"]):
                    if i in (0, 2):
                        order.load(
                            source["loaded"][i // 2], source["initial" if not i else "reset"]
                        )
                    elif i == 3:
                        order.save(source["snapshot"]["saved"])
                    elif i == 4:
                        order.load(source["snapshot"]["loaded"], source["snapshot"]["restored"])
                    self.assertEqual(
                        order.expect(event["step"], event["kind"] == "trace"), (i, m.EVENTS[i][1])
                    )
                    order.append(deepcopy(event))
                body = order.finish(source["teacher_after"])
                body.update({k: source[k] for k in ("start_ns", "end_ns", "duration_ns")})
                self.assertEqual(body, source)
                m._audit(body, plan, source["mode"])
                with self.assertRaises(ValueError):
                    order.finish(source["teacher_after"])

    def test_wrong_boundary(self):
        plan, source, _ = fixture()
        with self.assertRaises(ValueError):
            Trial(
                plan,
                plan_pin=m.digest(plan),
                slot=0,
                identity=None,
                schedule=None,
                releases=None,
                clock=None,
                net=None,
                opt=None,
                recipe=None,
                extra=None,
            )
        with self.assertRaisesRegex(ValueError, "observed identity"):
            Order(plan, 0, dict(source["identity"], release="1" * 64))
        seq = Order(plan, 0, source["identity"])
        rows = source["events"]

        def load():
            seq.load(source["loaded"][0], source["initial"])

        with self.assertRaises(ValueError):
            seq.append(rows[0])
        load()
        with self.assertRaises(ValueError):
            load()
        with self.assertRaises(ValueError):
            seq.append(rows[2])
        seq.append(rows[0])
        seq.append(rows[1])
        with self.assertRaises(ValueError):
            seq.append(rows[2])
        with self.assertRaises(ValueError):
            seq.load(source["loaded"][1], dict(source["reset"], groups="0" * 64))
        load()
        seq.append(rows[2])
        with self.assertRaises(ValueError):
            seq.append(rows[3])
        with self.assertRaises(ValueError):
            seq.save(source["loaded"][0])
        snap = source["snapshot"]
        seq.save(snap["saved"])
        with self.assertRaises(ValueError):
            seq.append(rows[4])
        seq.append(rows[3])
        with self.assertRaises(ValueError):
            seq.load(snap["saved"], rows[2]["state"])
        with self.assertRaises(ValueError):
            seq.load("f" * 64, snap["restored"])
        with self.assertRaises(ValueError):
            seq.finish(source["teacher_after"])

    def test_assembly(self):
        plan, _, source = fixture()
        parts, expected = gather_event(source, 3)

        def assemble():
            return _assemble(plan, source["mode"], 3, parts, expected)

        event, metrics = assemble()
        self.assertEqual(event, source["events"][3])
        self.assertEqual(metrics["board_gib"], 47.0)
        self.assertEqual(metrics["mean_gpu_busy"], 0.92)
        with self.assertRaisesRegex(ValueError, "invalid rank timing"):
            _assemble(plan, source["mode"], 3, [*parts[:7], (parts[-1][0], 0)], expected)
        parts[1][0]["worker"]["memory"]["busy"] = None
        self.assertIsNone(assemble()[1]["mean_gpu_busy"])
        parts[0], parts[1] = parts[1], parts[0]
        with self.assertRaises(ValueError):
            assemble()
        parts[0], parts[1] = parts[1], parts[0]
        first = parts[0][0]
        first["worker"]["sample"] = "a" * 64
        with self.assertRaises(ValueError):
            assemble()
        first["worker"]["sample"] = parts[1][0]["worker"]["sample"]
        first["common"]["scores"]["grad"] *= 2
        with self.assertRaises(ValueError):
            assemble()
        first["common"]["scores"]["grad"] /= 2
        first["worker"]["memory"]["reserved"] = 78 * 2**30
        with self.assertRaisesRegex(ValueError, "headroom"):
            assemble()

    def test_consensus(self):
        self.assertEqual(_exchange("save", lambda: 1, gather=lambda p: [p] * 8), 1)
        for bad in (None, ("other", 1), ("save", True)):
            with self.assertRaises(ValueError):
                _exchange("save", lambda: 1, gather=lambda p: [p] * 7 + [bad])
        failures = []
        with self.assertRaises(ZeroDivisionError):
            _exchange("load", lambda: 1 / 0, gather=failures.append)
        self.assertEqual(failures, [None])
