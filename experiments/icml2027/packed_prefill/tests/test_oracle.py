"""Native S17 commit and subsequent lexical reads on generated CPU prompts."""

import unittest

import torch

import architecture
from packed_prefill import prefill


def tiny():
    cfg = architecture.preset(
        "tiny",
        max_seq=16384,
        memory="additive",
        correction="surviving",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        decoder="diffusion",
        hierarchy=True,
        refinement="none",
        location="local",
        adjusted=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(3741)
        return architecture.build_model(cfg).eval()


def prompt(batch, length):
    """Only three pages contain the reserved IDs. Earlier matches tie on content."""
    ids = torch.randint(64, (batch, length), generator=torch.Generator().manual_seed(181))
    pages = ids.view(batch, -1, 16)
    choices = []
    for row in range(batch):
        near, far = pages.size(1) - 2 - row, 1 + row
        pattern = (64 + 8 * row + torch.arange(8)).repeat(2)
        pages[row, [far, near, -1]] = pattern
        choices.append([near, far])
    return ids, torch.tensor(choices)


class TestPackedOracle(unittest.TestCase):
    def same(self, native, packed):
        # Descend into Carry and Pages, including the actual chunk tuples and offsets.
        self.assertIs(type(packed), type(native))
        if isinstance(native, torch.Tensor):
            self.assertEqual(native.dtype, packed.dtype)
            self.assertFalse(packed.requires_grad)
            if not torch.equal(native, packed):
                torch.testing.assert_close(packed, native, rtol=0, atol=0)
        elif isinstance(native, tuple):
            self.assertEqual(len(native), len(packed))
            for expected, observed in zip(native, packed, strict=True):
                self.same(expected, observed)
        elif isinstance(native, dict):
            self.assertEqual(native.keys(), packed.keys())
            for key in native:
                self.same(native[key], packed[key])
        else:
            self.assertEqual(native, packed)

    def predict(self, model, native, packed, selected, **options):
        a, b = {}, {}
        expected = model.predict(native, diagnostics=a, **options)
        observed = model.predict(packed, diagnostics=b, **options)
        self.same(expected, observed)
        self.same(a, b)
        self.same(selected, observed[2])
        self.assertTrue(torch.isfinite(observed[0]).all())
        return expected, observed

    def check_prompt(self, model, batch, length, chunks):
        ids, selected = prompt(batch, length)
        seeds = (301, 509)[:batch]
        # One native call preserves its original 4096-token summation order.
        native = model.commit(ids, seeds=seeds)
        packed, _ = prefill(model, ids, seeds=seeds)
        self.same(native, packed)
        for store in (packed.keys, packed.values, packed.route, packed.copy_ids):
            self.assertEqual(tuple(t.size(1) for t in store.chunks), chunks)
        self.same(ids.int(), packed.copy_ids.dense().flatten(1))
        if batch == 2:
            self.predict(model, native, packed, selected, generate=False, seed=seeds)
            return

        # Fork one continuation by generating a block with a clamped prefix.
        prefix = ids.new_full((batch, 5), 7)
        a, b = self.predict(
            model, native, packed, selected, prefix=prefix, seed=seeds, return_state=True
        )
        self.same(prefix, b[1][:, :5])
        self.same(torch.cat((ids, b[1]), 1).int(), b[4].copy_ids.dense().flatten(1))

        # A different branch inserts another occurrence of the same page. Its two
        # eligible predecessors must be the old query and the old nearest match.
        suffix = torch.cat((torch.zeros_like(ids[:, :16]), ids[:, -16:]), 1)
        left = model.commit(suffix, native, seeds=seeds)
        right = model.commit(suffix, packed, seeds=seeds)
        self.same(left, right)
        next_ids = torch.tensor([[length // 16 - 1, selected[0, 0].item()]])
        self.predict(model, left, right, next_ids, generate=True, seed=seeds)
        self.same(a[4], b[4])
        self.same(native, packed)
        self.predict(model, native, packed, selected, generate=False, seed=seeds)

    @torch.no_grad()
    def test_native_commit_and_reusable_branches(self):
        self.assertEqual(torch.get_num_threads(), 1)
        model = tiny()
        for batch, length, bf16, chunks in (
            (2, 128, False, (8,)),
            (1, 4096 + 96, False, (256, 6)),
            (1, 8192 + 64, True, (512, 4)),
        ):
            with self.subTest(batch=batch, length=length, bf16=bf16):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
                    self.check_prompt(model, batch, length, chunks)
