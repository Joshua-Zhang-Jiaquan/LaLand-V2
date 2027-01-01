"""Offline validation of fabricated observations only."""

from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from refresh_unit import validate as v


def _fake(rank=1, mode=v.GPU):
    row = dict(version=v.VERSION, design=v.DESIGN, mode=mode, seed=42, rank=rank,
               shape=v.shape(mode), cuda_policy=None, checks=v.checks(mode), setup=None,
               verification_memory=None, paired=[], summary=None)
    if mode == v.CPU:
        return row
    mem = dict(peak_allocated_bytes=12 << 30, peak_reserved_bytes=21 << 30,
               live_allocated_bytes=6 << 30, live_reserved_bytes=20 << 30)
    row.update(cuda_policy=v.policy(), verification_memory=mem,
               setup={k: dict(mem, wall_ms=101.0) for k in ("common", "graph", "refresh")})
    for i, order in enumerate(v.orders(rank)):
        g = (4., 9., 20., 6.)[i]
        r = (8., 3., 10., 6.)[i]
        row["paired"].append(dict(order=list(order), row=i % 2,
                                  graph=dict(mem, wall_ms=g, event_ms=g / 2),
                                  refresh=dict(mem, wall_ms=r, event_ms=r / 2)))
    row["summary"] = v.summary(row["paired"])
    return json.loads(json.dumps(row, allow_nan=False))


class Verify(TestCase):
    def test_design_and_inventory(self):
        design = Path(v.__file__).with_name("DESIGN.md")
        self.assertEqual(sha256(design.read_bytes()).hexdigest(), v.DESIGN)
        self.assertEqual(v.shape(v.GPU)["payload_bytes"], 269352960)
        self.assertEqual(v.shape(v.CPU)["payload_bytes"], 73728)
        self.assertEqual(v.checks(v.GPU)["counts"],
                         dict(rows=10, initial=320, backward=320, refreshes=1120))
        self.assertEqual(v.checks(v.GPU)["compared_gradients"], 128 * 201)

    def test_balance_and_arithmetic(self):
        for rank in (1, 3, 5, 7):
            row = _fake(rank)
            self.assertIs(v.validate(row, rank), row)
            self.assertEqual(row["paired"][0]["order"][0],
                             "graph" if rank in (1, 5) else "refresh")
            self.assertEqual({(p["row"], p["order"][0]) for p in row["paired"]},
                             {(i, k) for i in (0, 1) for k in v.ARMS})
            self.assertEqual(row["summary"]["wall_ms"],
                             dict(graph_median=7.5, refresh_median=7.,
                                  median_graph_over_refresh=1.5, median_graph_minus_refresh=3.,
                                  total_graph_over_refresh=39. / 27., wins=2, ties=1, losses=1))
            self.assertEqual(row["summary"]["event_ms"]["median_graph_minus_refresh"], 1.5)

    def test_losses_allowed_and_cpu_has_no_measured_windows(self):
        row = _fake()
        for pair in row["paired"]:
            for k in v.TIMERS:
                pair["refresh"][k] = 2 * pair["graph"][k]
        row["summary"] = v.summary(row["paired"])
        self.assertEqual(v.validate(row, 1)["summary"]["wall_ms"]["losses"], 4)
        cpu = _fake(mode=v.CPU)
        self.assertIs(v.validate(cpu, 1), cpu)
        cpu["summary"] = row["summary"]
        with self.assertRaises(ValueError):
            v.validate(cpu, 1)

    def test_fail_closed(self):
        for rank in (True, 0, 1.0, 2, 3, 8, -1):
            with self.assertRaises(ValueError):
                v.validate(_fake(), rank)
        edits = [
            lambda r: r.update(extra=True),
            lambda r: r.update(design="0" * 64),
            lambda r: r.update(seed=42.),
            lambda r: r["shape"].update(width=131071),
            lambda r: r["checks"].update(updated_read=False),
            lambda r: r["checks"].update(exact_input_gradients=1),
            lambda r: r["checks"]["counts"].update(initial=319),
            lambda r: r["cuda_policy"].update(fill=False),
            lambda r: r["setup"]["common"].update(peak_allocated_bytes=1),
            lambda r: r["setup"]["graph"].update(live_allocated_bytes=100),
            lambda r: r["setup"]["refresh"].update(wall_ms=float("inf")),
            lambda r: r["verification_memory"].update(peak_reserved_bytes=1),
            lambda r: r["paired"].pop(),
            lambda r: r["paired"][1].update(row=True),
            lambda r: r["paired"][1]["order"].reverse(),
            lambda r: r["paired"][0]["graph"].update(event_ms=0.),
            lambda r: r["paired"][0]["refresh"].update(wall_ms=float("nan")),
            lambda r: r["paired"][2]["refresh"].update(wall_ms=4.),
            lambda r: r["summary"]["event_ms"].update(wins=3),
        ]
        for i, edit in enumerate(edits):
            row = _fake()
            edit(row)
            with self.subTest(index=i), self.assertRaises(ValueError):
                v.validate(row, 1)
