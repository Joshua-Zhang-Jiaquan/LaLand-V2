"""Generated CPU rows and the real block, checkpoint, alignment and loss paths."""

import ast
from dataclasses import FrozenInstanceError
import inspect
from textwrap import dedent
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from architecture import network
from data import Bundle
import stream_c4
from stream_cast.replay import exact, gradients
from target_offsets import inputs
from target_offsets.model import make, _Indexed
from training import objective


def fixture(width=288, segment=64, labels=None):
    # Use the actual Bundle.get conversion. No files, real rows or tokenizer.
    data = object.__new__(Bundle)
    rng = np.random.default_rng(42)
    data.x = rng.integers(96, size=(5, width), dtype=np.uint32)
    data.rows = [dict(task="plain", answers=[]) for _ in data.x]
    if labels is None:
        labels = [[width - 32, width - 29], [96, 116], [128, 135]]
    data.rows[4] = dict(task="related", answers=labels)
    recipe = SimpleNamespace(
        seed=42,
        model="research",
        architecture={"decoder": "ar"},
        stream={str(width): [segment, 2]},
        answer_weight=0.05,
        answer_norm=True,
        router_norm=True,
        router_weight=0,
        state_weight=0,
    )
    return data, recipe


def load(pair, members, adapter=inputs):
    data, recipe = pair
    return adapter(data, 1, members, 7, torch.device("cpu"), recipe)


class Indexing(unittest.TestCase):
    def test_full_width_and_tail_offsets(self):
        for width, segment in ((288, 64), (15936, 4096), (524288, 4096)):
            pair = fixture(width, segment)
            for j in (0, 3):
                row, linked, seeds = load(pair, [j])
                native, flag, rng = load(pair, [j], objective.inputs)
                plan = row[-1]
                exact(
                    (row[:3], plan.weight, linked, seeds),
                    (native[:3], native[3], flag, rng),
                    "inputs",
                )
                self.assertEqual(seeds, [42 + 64 * 7 + j])
                self.assertEqual(plan.index.numel(), 30 if j else segment)
                kept = []
                for offset in range(0, width, segment):
                    end = min(offset + segment, width)
                    x = plan[:, offset // 32 : end // 32]
                    want = native[-1].flatten()[offset:end].nonzero().flatten()
                    self.assertTrue(torch.equal(x.index, want))
                    self.assertEqual(x.offset, offset)
                    self.assertEqual(
                        x.index.untyped_storage().data_ptr(),
                        plan.index.untyped_storage().data_ptr(),
                    )
                    kept.extend((x.index + offset).tolist())
                self.assertEqual(
                    kept, native[-1].flatten().nonzero().flatten().tolist()
                )
                self.assertEqual(kept, sorted(set(kept)))

    def test_empty_chunks_and_union(self):
        data, recipe = fixture(labels=[[128, 131], [96, 101], [96, 103]])
        row, _, _ = load((data, recipe), [3])
        plan = row[-1]
        self.assertEqual(plan.bounds, (0, 0, 7, 10, 10, 10))
        self.assertEqual(plan.index.tolist(), [*range(32, 39), 0, 1, 2])
        self.assertEqual(plan[:, 0:2].index.numel(), 0)
        self.assertEqual(plan[:, 8:9].index.numel(), 0)

    def test_changed_metadata_rejected(self):
        pair = fixture()
        plan = load(pair, [3])[0][-1]
        with self.assertRaises(FrozenInstanceError):
            plan.segment = 128
        for sl in (slice(1, 3), slice(0, 1), slice(0, 3), slice(8, 10)):
            with self.assertRaises(ValueError):
                plan[:, sl]
        for name in ("weight", "index"):
            fresh = load(pair, [3])[0][-1]
            getattr(fresh, name).zero_()
            with self.assertRaises(ValueError):
                fresh[:, 0:2]
        for segment in (False, 0, -32, 48):
            with self.assertRaises(ValueError):
                load(fixture(segment=segment), [3])

    def test_masked_and_packed_use_original_inputs(self):
        data, recipe = fixture()
        for decoder, members in (
            ("ar", [0, 1, 2, 3]),
            ("diffusion", [3]),
            ("diffusion", [0]),
        ):
            recipe.architecture["decoder"] = decoder
            pair = data, recipe
            exact(
                load(pair, members), load(pair, members, objective.inputs), "fallback"
            )

    def test_segment_operations_remain_native(self):
        def body(fn):
            parsed = ast.parse(dedent(inspect.getsource(fn))).body[0].body
            return [ast.unparse(node) for node in parsed]

        original = body(network.Model._segment)
        original.remove("idx = weight.flatten().nonzero().flatten()")
        adapted = body(_Indexed._segment)
        self.assertEqual(adapted[adapted.index(original[0]) :], original)


def run(net, pair, j, adapter):
    data, recipe = pair
    batch = objective.Batch.from_rows(data.rows[1:], data.x.shape[1])
    rows, linked, seeds = load(pair, [j], adapter)
    # TorchFunctionMode does not see checkpoint recomputations in backward.
    # Count this specific Python call in the isolated, single-thread test only.
    searches = 0
    native = torch.Tensor.nonzero

    def count(x, *args, **kwargs):
        nonlocal searches
        searches += 1
        return native(x, *args, **kwargs)

    with (
        patch.object(torch.Tensor, "nonzero", count),
        stream_c4.row_scope(net) as lease,
    ):
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            output = net(*rows, segment=64, group=2, seeds=seeds)
            loss, stats = objective.combine(output, linked, batch, recipe, 2)
        forward = searches
        loss.backward()
    return (
        tuple(x.detach() for x in (*output, loss, stats)),
        gradients(net),
        vars(lease) if lease else None,
    ), (forward, searches)


class Network(unittest.TestCase):
    def test_forward_backward_replay(self):
        pair = fixture()
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            cases = (
                ("F1", "native", 0),
                ("F2", "native", 3),
                ("H1", "retain", 3),
                ("H2", "cast", 0),
                ("F2", "both", 0),
                ("H2", "both", 3),
            )
            for arm, mode, j in cases:
                with self.subTest(arm=arm, mode=mode, j=j):
                    old = stream_c4.make(arm, mode, ce_chunk=13)
                    new = make(arm, mode, ce_chunk=13)
                    new.load_state_dict(old.state_dict(), strict=True)
                    baseline, before = run(old, pair, j, objective.inputs)
                    trial, after = run(new, pair, j, inputs)
                    exact(baseline, trial, "outputs, objective, gradients and lease")
                    self.assertEqual(before[0], 5)
                    self.assertGreater(before[1], before[0])
                    self.assertEqual(after, (0, 0))

    def test_no_future_dependence(self):
        pair = fixture(labels=[[96, 97]])
        net = make("F2")
        first, _ = run(net, pair, 3, inputs)
        net.zero_grad(set_to_none=True)
        x = pair[0].x[4]
        x[97:] = (x[97:] + 17) % 96
        second, _ = run(net, pair, 3, inputs)
        # Mass is a whole-row diagnostic. The objective scores only slot 96.
        exact(first[0][0], second[0][0], "loss at first predicted ID")
        exact(first[1], second[1], "prefix gradients")


if __name__ == "__main__":
    unittest.main()
