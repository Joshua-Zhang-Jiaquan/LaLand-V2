"""Measured aliases, cumulative work and positive-mass stress cases."""

from random import Random
import json
from pathlib import Path
import unittest

import torch

from positive_online import Prefix
from positive_online.accounting import inventory, nodes, profile, schedule, interval_count
from positive_online.audit import compare
from positive_scan.cost import exact_pages
from positive_scan.plan import cover
from positive_online.stream import sample, traces, readout, relative


def generated(p, heads, d, gated):
    k, v = (torch.randn(1, p, heads, 16, d, dtype=torch.bfloat16) for _ in range(2))
    f, w = (0.9 + 0.1 * torch.rand(1, p, heads, d * 2, 1) for _ in range(2))
    return [x.requires_grad_() for x in ((k, v, f, w) if gated else (k, v))]


def extend(t, data):
    kw = dict(zip(("forget", "write"), data[2:]))
    return t.append(*data[:2], **kw)


def positions(p, local):
    rng = Random(44117)
    at = torch.arange(0, p, 2)
    selected = torch.tensor([[exact_pages(x, local, rng)[1:] for x in at.tolist()]])
    return at, selected


class TestResources(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)
        torch.manual_seed(1987)

    def test_interval_counts(self):
        for right in range(100):
            for left in range(right + 1):
                self.assertEqual(interval_count(left, right), sum(1 for _ in cover(left, right)))

    def test_interleaved_append_read_and_backward(self):
        for gated in (False, True):
            data = sample(32, 4, gated)
            cuts = list(traces(32, 4))

            def run(native):
                out = readout(data, cuts, 8, native=native)
                loss = sum(t.square().mean() for t in out[:3])
                return out, torch.autograd.grad(loss, data)

            a, da = run(True)
            b, db = run(False)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a[1:], b[1:], strict=True)))
            self.assertLess(relative(a[0], b[0]), 5.0e-6)
            self.assertLess(max(relative(x, y) for x, y in zip(da, db, strict=True)), 1.0e-4)

    def test_live_nodes_and_cost(self):
        for p, chunk in ((1, 2), (8, 2), (39, 5), (73, 16)):
            for gated in (False, True):
                data = generated(p, 2, 4, gated)
                state = extend(Prefix(chunk=chunk), data)
                measured = inventory(state)
                self.assertEqual(
                    measured["kv_bytes"] + measured["gate_bytes"], measured["raw_storage_bytes"]
                )
                self.assertEqual(measured["summary_bytes"], measured["summary_storage_bytes"])
                for local in (True, False):
                    trace = schedule(p, chunk, local)
                    theory = profile(p, chunk, 2, 4, gated, trace)
                    self.assertEqual(measured["nodes"], theory["completed_nodes"])
                    for field in ("kv_bytes", "gate_bytes", "summary_bytes"):
                        self.assertEqual(measured[field], theory[field])
                    out = state.partition(*positions(p, local))
                    self.assertEqual(theory["query_tensor_references"], out.work["inputs"])
                    self.assertEqual(theory["state_outputs_bytes"], 4 * out.state.numel())
                    self.assertEqual(
                        theory["exact_outputs_bytes"], 2 * (out.keys.numel() + out.values.numel())
                    )
                    self.assertEqual(
                        theory["raw_and_summaries_bytes"],
                        measured["raw_storage_bytes"] + measured["summary_storage_bytes"],
                    )
                    for key in (
                        "queries",
                        "summaries",
                        "partials",
                        "visible_local_pages",
                        "contracted_local_pages",
                        "exact_pages",
                    ):
                        self.assertEqual(trace[key], out.work[key])
                    self.assertLessEqual(trace["max_contracted_per_query"], 3 * (chunk - 1))

    def test_saved_raw_views_and_node_aliases(self):
        data = generated(44, 2, 4, True)
        records = []

        def ptr(t):
            return t.untyped_storage().data_ptr()

        def save(t):
            records.append((ptr(t), t.nelement()))
            return t

        with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
            tree = Prefix(chunk=4)
            for start, stop in ((0, 5), (5, 19), (19, 25), (25, 44)):
                tree = extend(tree, [t[:, start:stop] for t in data])
            base = len(records)
            result = tree.read(*positions(44, False))
        inputs = {ptr(t) for t in data}
        summaries = {ptr(t) for n in nodes(tree) for t in n.summary}
        self.assertFalse(inputs & summaries)
        self.assertTrue(all(p in inputs | summaries for p, n in records if n))
        self.assertEqual(len(records) - base, result.work["inputs"])
        derivatives = torch.autograd.grad(result.state.square().mean(), data)
        for t, g in zip(data, derivatives, strict=True):
            self.assertEqual(t.dtype, g.dtype)
            self.assertTrue(g.isfinite().all())
            self.assertTrue(g.count_nonzero())
            self.assertFalse(g[:, 42:].count_nonzero())

    def test_complete_chunks_created_once(self):
        data = generated(44, 2, 4, True)
        snapshots = []
        prior = set()
        t = Prefix(chunk=4)
        for i in range(44):
            t = extend(t, [x[:, i : i + 1] for x in data])
            snapshots.append(t)
            all_nodes = {id(n) for n in nodes(t)}
            self.assertTrue(prior <= all_nodes)
            self.assertEqual(len(all_nodes), 2 * ((i + 1) // 4) - ((i + 1) // 4).bit_count())
            prior = all_nodes
        self.assertEqual(len({id(n) for p in snapshots for n in nodes(p)}), len(prior))
        partials = t.read(*positions(44, True)).work
        self.assertEqual(partials["pieces"], partials["visible_local_pages"])

    def test_projected_payload_large_shape_only(self):
        trace = schedule(32768, 16, False)
        costs = profile(32768, 16, 2, 64, True, trace)
        self.assertEqual(trace["queries"], 16384)
        self.assertEqual(trace["max_contracted_per_query"], 45)
        self.assertEqual(costs["completed_nodes"], 4095)
        self.assertEqual(costs["summary_bytes"], 4095 * 66 * 1024)
        for key, mib in (
            ("kv_bytes", 256),
            ("gate_bytes", 64),
            ("full_tree_bytes", 4224),
            ("state_outputs_bytes", 1040),
            ("exact_outputs_bytes", 384),
        ):
            self.assertEqual(costs[key], mib * 1024**2)

    def test_receipt_matches_original_fixtures(self):
        src = Path(__file__).resolve().parents[1]
        original = json.loads((src.parent / "positive_scan/numerical.json").read_text())["cases"]
        new = json.loads((src / "numerical.json").read_text())["cases"]
        self.assertEqual(sum(len(c["seeds"]) for c in new), 47)
        for a, b in zip(original, new, strict=True):
            for key in ("case", "policy", "seeds", "native"):
                self.assertEqual(a[key], b[key])
            obs = b["online"]
            self.assertEqual(obs["nonpositive_queries"] + obs["nonpositive_features"], 0)
            self.assertLess(obs["mass_max_rel"], 5.0e-6)
            self.assertLess(obs["mixed_max_abs"], 1.0e-6)
            self.assertLess(obs["kv_grad_l2"], 5.0e-6)

    def test_counterexample_and_stress(self):
        for case in ("contrast", "adversarial", "remote"):
            pair = compare(case, "gated", 341)
            x, y = pair["native"], pair["online"]
            self.assertLess(y["mass_max_rel"], 5.0e-6)
            self.assertLess(y["mass_max_rel"], x["mass_max_rel"])
            self.assertLess(y["kv_grad_l2"], 8.0e-6)
            self.assertEqual(y["nonpositive_features"] + y["nonpositive_queries"], 0)
            self.assertLess(y["mixed_max_abs"], 1.0e-6)


if __name__ == "__main__":
    unittest.main()
