"""Exercise resident inference against native controls at identical commit boundaries."""

import unittest
from contextlib import contextmanager
from copy import deepcopy

import torch

import controls
from architecture.archive import Pages
from evaluation import inference
from resident_cache import Reader

FAMILIES = ("dense", "sparse", "hybrid")


@contextmanager
def example(family, batch, bf16):
    cfg = controls.preset("tiny", family, layers=2, max_seq=128)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(5912)
        model = controls.Control(cfg).eval()
        ids = torch.randint(cfg.text_vocab, (batch, 128))
    reader = Reader(deepcopy(model), capacity=128)
    with torch.inference_mode(), torch.autocast(
        "cpu", enabled=bf16, dtype=torch.bfloat16, cache_enabled=False
    ):
        yield model, reader, ids


class TestResidentOracle(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)

    def same(self, expected, observed):
        """Check every native field, allowing different physical archive chunk boundaries."""
        self.assertIs(type(observed), type(expected))
        if isinstance(expected, Pages):
            self.assertEqual(observed.start, expected.start)
            self.same(expected.dense(), observed.dense())
        elif isinstance(expected, torch.Tensor):
            self.assertFalse(observed.requires_grad)
            self.assertEqual(observed.dtype, expected.dtype)
            if not torch.equal(expected, observed):
                torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        elif isinstance(expected, tuple):
            for a, b in zip(expected, observed, strict=True):
                self.same(a, b)
        elif isinstance(expected, dict):
            self.assertEqual(expected.keys(), observed.keys())
            for key in expected:
                self.same(expected[key], observed[key])
        else:
            self.assertEqual(expected, observed)

    def check_prefix(self, model, reader, pair):
        native, resident = pair
        self.same(native, reader.export(resident))
        left, right = {}, {}
        self.same(
            model.predict(native, generate=False, diagnostics=left),
            reader.predict(resident, generate=False, diagnostics=right),
        )
        self.same(left, right)

    def commit(self, model, reader, tokens, past=(None, None)):
        left, right = {}, {}
        native = model.commit(tokens, past[0], diagnostics=left)
        resident = reader.commit(tokens, past[1], diagnostics=right)
        self.same(left, right)
        self.check_prefix(model, reader, (native, resident))
        return native, resident

    def test_fork_with_partial_pages(self):
        for family in FAMILIES:
            for batch, bf16 in ((1, False), (2, True)):
                with self.subTest(family=family, batch=batch, bf16=bf16):
                    with example(family, batch, bf16) as (model, reader, x):
                        early = self.commit(model, reader, x[:, :13])
                        root = self.commit(model, reader, x[:, 13:49], early)
                        # Both children complete the same open page using different tokens.
                        left = self.commit(model, reader, x[:, 49:80], root)
                        other = (x[:, 49:95] + 7) % model.cfg.text_vocab
                        right = self.commit(model, reader, other, root)
                        self.check_prefix(model, reader, left)
                        # Extend the older child after the conflicting write and read back
                        # both ancestors and the untouched sibling.
                        self.commit(model, reader, x[:, 80:101], left)
                        for pair in (early, root, right):
                            self.check_prefix(model, reader, pair)

    def test_prompt_read_and_two_completions_at_capacity(self):
        for family in FAMILIES:
            for batch, bf16 in ((2, False), (1, True)):
                with self.subTest(family=family, batch=batch, bf16=bf16):
                    with example(family, batch, bf16) as (model, reader, x):
                        self.completions(model, reader, x)

    def completions(self, model, reader, x):
        # Leave 29 prompt tokens uncommitted. Generation must commit the last sample too.
        seeds = (102, 507)[: len(x)]
        a = inference.prefill(model, x[:, :125], seeds)
        b = inference.prefill(reader, x[:, :125], seeds)
        self.same((a.prefix, a.seeds, a.length), (b.prefix, b.seeds, b.length))
        self.same(a.state, reader.export(b.state))
        self.same(inference.read(model, a), inference.read(reader, b))
        self.same(a.state, reader.export(b.state))
        expected = inference.read(model, a, generate=True)
        observed = inference.read(reader, b, generate=True)
        self.same(expected[:4], observed[:4])
        self.same(expected[4], reader.export(observed[4]))
        self.same(a.state, reader.export(b.state))
        self.assertEqual(expected[4].length, 128)

        # A different prompt length on the original 96-token cache is a second branch.
        prefix = (x[:, 96:126] + 3) % model.cfg.text_vocab
        left, right = {}, {}
        options = dict(prefix=prefix, generate=True, return_state=True, seed=seeds)
        native = model.predict(a.state, diagnostics=left, **options)
        resident = reader.predict(b.state, diagnostics=right, **options)
        self.same(native[:4], resident[:4])
        self.same(left, right)
        self.same(native[4], reader.export(resident[4]))
        self.same(expected[4], reader.export(observed[4]))
        self.same(a.state, reader.export(b.state))
        self.same(inference.read(model, a), inference.read(reader, b))
