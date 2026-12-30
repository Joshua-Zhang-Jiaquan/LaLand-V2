"""Generated single-example CPU checks of the last-token intervention."""

from unittest import TestCase
from unittest.mock import patch

import torch

from boundary_read import decode, fork, native_pair
from controls import build_model, preset
from evaluation.controls import _next


def _fixture(family):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        cfg = preset("tiny", family, layers=2, max_seq=512)
        model = build_model(cfg).eval()
        prompt = torch.randint(cfg.text_vocab, (1, 160))
    source = model.commit(prompt[:, :-1])
    pair = native_pair(source)
    legal = range((source.length - 31) // 16 - 1)
    other = tuple(page for page in legal if page not in pair)[:2]
    return model, prompt, source, pair, other


def _copy(value):
    if isinstance(value, tuple):
        return tuple(map(_copy, value))
    return value.clone() if isinstance(value, torch.Tensor) else value


class Boundary(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def same(self, a, b):
        if isinstance(a, tuple):
            for x, y in zip(a, b, strict=True):
                self.same(x, y)
        elif isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        else:
            self.assertEqual(a, b)

    @torch.inference_mode()
    def test_native_split_commit_and_whole_prompt(self):
        for family in ("sparse", "hybrid"):
            with self.subTest(family=family):
                model, prompt, source, pair, _ = _fixture(family)
                last = prompt[:, -1:]
                split = model.commit(last, source)
                actual = fork(model, source, last, pair)
                self.same(actual, split)
                ids, first = decode(model, actual, seed=9342)
                deployed, logits, route = _next(model, split, 9342)
                self.same((ids, first), (deployed, logits[0]))
                self.assertEqual(tuple(route["pages"]), pair)
                # A single prefill changes GEMM shapes, so only compare its logits numerically.
                whole, logits, route = _next(model, model.commit(prompt), 9342)
                self.assertEqual(tuple(route["pages"]), pair)
                self.same(ids, whole)
                torch.testing.assert_close(first, logits[0], atol=2e-5, rtol=2e-4)

    @torch.inference_mode()
    def test_only_one_visible_token_recomputed_in_either_order(self):
        for family in ("sparse", "hybrid"):
            with self.subTest(family=family):
                model, prompt, source, native, other = _fixture(family)
                last = prompt[:, -1:]
                saved = _copy(source)
                outputs = {}
                for pair in (native, other, other, native):
                    with patch.object(model, "commit", wraps=model.commit) as call:
                        end = fork(model, source, last, pair)
                    self.assertEqual(call.call_count, 1)
                    (visible, branch), options = call.call_args
                    self.same(visible, last)
                    self.assertIsNot(branch, source)
                    self.assertIsNot(branch.index, source.index)
                    self.assertIs(branch.layers, source.layers)
                    self.assertIs(branch.index.pending, source.index.pending)
                    self.assertIs(branch.index.buckets, source.index.buckets)
                    self.assertIs(branch.index.keys, source.index.keys)
                    self.assertEqual(branch.length, source.length)
                    selected = branch.index.selected
                    self.assertNotEqual(selected.data_ptr(), source.index.selected.data_ptr())
                    self.assertEqual(tuple(selected[0, 0].tolist()), pair)
                    self.same(options["diagnostics"]["force"], selected)
                    self.same(end.index.selected, selected)
                    self.same(end.index.shortlist, source.index.shortlist)
                    self.same(end.index.candidates, source.index.candidates)
                    for before, after in zip(source.layers, end.layers, strict=True):
                        for old, partial, new in (
                            (before.keys, before.partial_k, after.keys),
                            (before.values, before.partial_v, after.values),
                        ):
                            self.same(new.dense()[:, :-2], old.dense())
                            block = new.dense()[:, -2:].transpose(1, 2).flatten(2, 3)
                            self.same(block[:, :, :-1], partial)
                    snapshot = _copy(end)
                    result = decode(model, end)
                    self.same(end, snapshot)
                    self.same(source, saved)
                    if pair in outputs:
                        self.same(result, outputs[pair])
                    outputs[pair] = _copy(result)
                self.assertFalse(torch.equal(outputs[native][1], outputs[other][1]))

    @torch.inference_mode()
    def test_continuation_consumes_only_its_own_greedy_ids(self):
        for family in ("sparse", "hybrid"):
            with self.subTest(family=family):
                model, prompt, _, _, other = _fixture(family)
                outputs = []
                for sentinel in (0, model.cfg.text_vocab - 1):
                    row = torch.cat((prompt, prompt.new_full((1, 4), sentinel)), 1)
                    n = prompt.size(1)
                    source = model.commit(row[:, : n - 1])
                    end = fork(model, source, row[:, n - 1 : n], other)
                    with patch.object(model, "commit", wraps=model.commit) as call:
                        ids, first = decode(model, end)
                    self.assertEqual(call.call_count, 3)
                    self.assertEqual(ids[0].item(), first.argmax().item())
                    for k, (args, kwargs) in enumerate(call.call_args_list, 1):
                        self.same(args[0], ids[None, :k])
                        self.assertIs(args[1], end)
                        self.assertIsNone(kwargs.get("diagnostics"))
                    outputs.append((ids, first))
                self.same(*outputs)

    @torch.inference_mode()
    def test_invalid_pages_bad_offset_and_future_input_fail_closed(self):
        for family in ("sparse", "hybrid"):
            with self.subTest(family=family):
                model, prompt, source, native, other = _fixture(family)
                last = prompt[:, -1:]
                boundary = (source.length - 31) // 16
                upper = (boundary - 2, 0)
                self.same(
                    fork(model, source, last, upper).index.selected, last.new_tensor([[upper]])
                )
                forced = last.new_tensor([[other]])
                with self.assertRaisesRegex(ValueError, "already open"):
                    model.commit(last, source, diagnostics={"force": forced})
                bad = source.index._replace(selected=forced)
                short = source.index._replace(pending=source.index.pending[:, 1:])
                closed = model.commit(last, source)
                with patch.object(model, "commit", side_effect=AssertionError):
                    for invalid in (
                        (0, 0),
                        (-1, 0),
                        (0, boundary - 1),
                        (0, boundary),
                        (0, boundary + 1),
                        (False, 1),
                        (0.0, 1),
                        (1,),
                        [0, 1],
                    ):
                        with self.assertRaises(ValueError):
                            fork(model, source, last, invalid)
                    for state in (
                        source._replace(index=bad),
                        source._replace(index=short),
                        source._replace(length=source.length - 32),
                        closed,
                    ):
                        with self.assertRaises(ValueError):
                            fork(model, state, last, native)
                    for invalid in (
                        torch.cat((last, last), 1),
                        last.int(),
                        last[0],
                        last.new_full((1, 1), model.cfg.text_vocab),
                        last.new_full((1, 1), -1),
                    ):
                        with self.assertRaises(ValueError):
                            fork(model, source, invalid, native)
                    with self.assertRaises(ValueError):
                        decode(model, source)
                    with self.assertRaises(ValueError):
                        fork(model.train(), source, last, native)
