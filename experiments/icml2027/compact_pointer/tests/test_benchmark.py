"""Generated comparisons only. No timing thresholds."""

import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from compact_pointer import benchmark as bench
from cycle_four.model import make
from scope_mix import observation as shared
from source_131 import observation as previous
from window_gain import digest


def fixture():
    torch.default_generator.manual_seed(601)
    net = make("F2", "tiny").eval()
    pages = torch.full((2, 768, 16), 9)
    pages[1].fill_(5)
    pages[0, 100] = pages[0, 751] = torch.arange(32, 48)
    pages[0, 750] = torch.arange(6, 22)
    pages[0, 752, 0] = 6
    ids = pages.flatten(1)
    loss, _, ordered = previous.measure(net, ids, tail=4096)
    return net, ids, loss.reshape(2, 18, 8, 32), digest(ordered)


class TestTimings(TestCase):
    def test_counterbalance(self):
        sequence = []
        row = dict(full_ns=[], compact_ns=[])

        def run(name):
            sequence.append(name)
            return (torch.zeros(1),)

        with patch.object(bench, "perf_counter_ns", side_effect=range(24)) as timer:
            bench._pairs(lambda: run("F"), lambda: run("C"), row)
        self.assertEqual("".join(sequence), "FC" + "FCCF" * 3)
        self.assertEqual(timer.call_count, 24)
        self.assertEqual(row, dict(full_ns=[1] * 6, compact_ns=[1] * 6))
        with (
            patch.object(bench, "perf_counter_ns", return_value=11),
            self.assertRaisesRegex(ValueError, "clock"),
        ):
            bench._pairs(lambda: run("F"), lambda: run("C"), row)

    def test_limits(self):
        changed = torch.tensor([[True, False]])
        raw = torch.zeros(1, 2, 2)
        altered = torch.tensor([[[1e-6, 3e-6], [1e-8, 0.0]]])
        checked = bench._compare(raw, altered, changed)
        self.assertEqual(
            (checked["different"], checked["violations"], checked["elements"]), (3, 2, 4)
        )
        self.assertEqual(bench._compare(raw.bool(), altered.bool(), changed)["violations"], 3)
        self.assertEqual(
            bench._compare(raw.long(), altered.bool().long(), changed)["violations"], 3
        )
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            bench._compare(raw, altered * float("inf"), changed)

    @torch.inference_mode()
    def test_generated_audits_untimed(self):
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            args = fixture()
            expected, flags, audits = shared.measure(*args, tail=4096, audit=True)
            with patch.object(bench, "perf_counter_ns", wraps=bench.perf_counter_ns) as timer:
                raw, changed, actual, report = bench.measure(*args, audit=True)
        self.assertTrue(report["passed"])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual([row["changed"] for row in report["views"]], [1, 0, 0, 0])
        self.assertEqual(timer.call_count, 24)
        for row in report["views"]:
            if row["changed"]:
                self.assertEqual(
                    set(row["fields"]),
                    {"ids", "keys", "valid", "recent", "bias", "pointer", "log_keep", "log_copy"},
                )
                for name in ("full_ns", "compact_ns"):
                    self.assertEqual(len(row[name]), 6)
                    self.assertTrue(all(type(t) is int and t > 0 for t in row[name]))
            else:
                self.assertEqual(row, dict(changed=0, full_ns=[], compact_ns=[], fields={}))
        np.testing.assert_array_equal(flags, changed)
        np.testing.assert_array_equal(raw[:, :, [0, 2, 3]], expected[:, :, [0, 2, 3]])
        np.testing.assert_allclose(raw[:, :, 1], expected[:, :, 1], rtol=1e-5, atol=2e-6)
        self.assertEqual(len(actual), len(audits))
        self.assertEqual(len(actual), 4)
        self.assertTrue(all(a["verified_primary"] and a["mutations_checked"] == 1 for a in actual))

    @torch.inference_mode()
    def test_global_failure_blocks_timing(self):
        args = fixture()

        def drift(*args):
            primary = shared.ptr.rebuild(*args)
            bias = primary.bias.clone()
            bias[0, 0, 0, 0] += 1e-6
            return primary._replace(bias=bias)

        context = SimpleNamespace(**{**vars(shared), "ptr": SimpleNamespace(rebuild=drift)})
        with (
            patch.object(bench, "original", context),
            patch.object(bench, "perf_counter_ns", side_effect=AssertionError("timer started")),
            self.assertRaisesRegex(ValueError, "query reconstruction"),
        ):
            bench.measure(*args)
        self.assertTrue(all(k not in vars(args[0]) for k in ("denoise", "logits")))

    def test_warmup_replay_required(self):
        full = iter([torch.ones(1)] + [torch.zeros(1)] * 6)
        with self.assertRaisesRegex(ValueError, "nondeterministic"):
            bench._pairs(
                lambda: (next(full),), lambda: (torch.ones(1),), dict(full_ns=[], compact_ns=[])
            )

    @torch.inference_mode()
    def test_keep_failed_scores(self):
        args = fixture()
        expected, flags, _ = shared.measure(*args, tail=4096)
        original = bench.compact

        def wrong(*args, **kwargs):
            value = original(*args, **kwargs)
            altered = value.bias.clone()
            altered[0, 0, 0, 0] += 9
            return value._replace(bias=altered)

        with patch.object(bench, "compact", wrong):
            raw, changed, audits, report = bench.measure(*args)
        self.assertFalse(report["passed"])
        first = report["views"][0]["fields"]
        self.assertEqual(first["bias"]["violations"], 1)
        self.assertGreater(first["bias"]["max_absolute"], 8.99)
        self.assertGreater(first["pointer"]["violations"], 0)
        self.assertEqual(audits, [])
        np.testing.assert_array_equal(flags, changed)
        np.testing.assert_array_equal(raw[:, :, [0, 2, 3]], expected[:, :, [0, 2, 3]])
        self.assertNotEqual(raw[0, 0, 1, 0, 0], expected[0, 0, 1, 0, 0])
