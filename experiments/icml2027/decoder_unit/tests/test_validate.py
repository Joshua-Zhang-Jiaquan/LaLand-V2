"""Fabricated reports only. This suite has no Torch dependency."""

from copy import deepcopy
import json
import unittest

from decoder_unit.validate import CHECKS, GPU, policy, shape, verify


def fixture():
    memory = dict(peak_allocated_bytes=90, peak_reserved_bytes=120,
                  live_allocated_bytes=40, live_reserved_bytes=50)
    pairs = []
    for i, (a, b) in enumerate(((10, 5), (12, 4), (14, 2), (16, 1))):
        row = dict(order=["eager", "graph"][::(-1 if i % 2 else 1)])
        for name, ms in (("eager", a), ("graph", b)):
            row[name] = dict(memory, calls=4, wall_ms_per_unit=float(ms),
                             event_ms_per_unit=ms * 0.5)
        pairs.append(row)
    summary = {}
    for key, k in (("event_ms_per_unit", 0.5), ("wall_ms_per_unit", 1.0)):
        summary[key] = dict(eager_median=13 * k, graph_median=3 * k,
                            median_eager_over_graph=5.0, median_eager_minus_graph=10 * k,
                            hypothetical_decoder_only_ms_saved_64_units=640 * k)
    return dict(
        version="decoder-unit-v1", mode=GPU, seed=42, shape=shape(GPU),
        precision="fp32_masters_uncached_bf16", cuda_policy=policy(),
        checks=dict(CHECKS, preclip_norms=[11.0, 12.0]),
        setup=dict(capture_warmups=3, paired_warmups=3, eager_before_graph=memory.copy(),
                   capture=dict(memory, wall_ms=40.0)),
        paired=pairs, summary=summary, verification_memory=memory.copy(),
    )


class Evidence(unittest.TestCase):
    def test_rederive_paired_summary(self):
        example = json.loads(json.dumps(fixture(), allow_nan=False))
        self.assertIs(verify(example, expected_mode=GPU), example)
        with self.assertRaises(ValueError):
            verify(example, expected_mode="cpu_mirror")

    def test_reject_partial_or_mutated(self):
        for path, value in (
            (("seed",), 42.0), (("shape", "parameter_tensors"), 196),
            (("paired",), fixture()["paired"][:3]),
            (("paired", 0, "order"), ["graph", "eager"]),
            (("paired", 1, "graph", "wall_ms_per_unit"), float("inf")),
            (("paired", 2, "graph", "calls"), 3),
            (("paired", 3, "eager", "event_ms_per_unit"), 0.0),
            (("setup", "capture_warmups"), True),
            (("setup", "capture", "peak_reserved_bytes"), 80),
            (("verification_memory", "live_allocated_bytes"), 55),
            (("cuda_policy", "fill"), False), (("cuda_policy", "tf32"), True),
            (("checks", "exact"), 1), (("checks", "restored_second"), False),
            (("checks", "preclip_norms", 0), 1.0),
            (("checks", "replay_exact"), False), (("checks", "updated_read"), False),
            (("precision",), "fp16"),
            (("summary", "wall_ms_per_unit", "median_eager_over_graph"), 4.0),
            (("summary", "event_ms_per_unit", "hypothetical_decoder_only_ms_saved_64_units"), 1.0),
            (("raw",), None),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                report = deepcopy(fixture())
                parent = report
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                verify(report)

    def test_reject_cpu_with_timing(self):
        raw = fixture()
        raw.update(mode="cpu_mirror", cuda_policy=None, shape=shape("cpu_mirror"))
        with self.assertRaises(ValueError):
            verify(raw)
        raw.update(setup=None, verification_memory=None, summary=None, paired=[])
        self.assertEqual(verify(raw), raw)
