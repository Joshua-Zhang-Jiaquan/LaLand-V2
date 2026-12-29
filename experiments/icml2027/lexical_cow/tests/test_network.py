"""Actual paired inference, with the synthetic adapter scoped to each trial."""

from functools import partial
from unittest.mock import patch

import pytest
import torch
from torch.utils._pytree import tree_flatten

from architecture import build_model, lexical, preset

from lexical_cow.adapter import lookup
from lexical_cow.index import PERIOD, Snapshot
from lexical_cow.striped import STEP, Striped


def assert_equal(left, right):
    xs, xt = tree_flatten(left)
    ys, yt = tree_flatten(right)
    assert xt == yt
    for x, y in zip(xs, ys, strict=True):
        if torch.is_tensor(x):
            assert x.dtype == y.dtype and torch.equal(x, y)
        else:
            assert x == y


def assert_carry(left, right):
    assert left.keys.size(1) == right.index.pages
    assert_equal(left, right._replace(index=right.index.dense()))


@pytest.mark.parametrize("store", [Snapshot, Striped])
@pytest.mark.parametrize(
    "decoder,location,refinement,bf16",
    [
        ("ar", "local", "none", True),
        ("diffusion", "persistent", "deterministic", False),
        ("diffusion", "persistent", "diffusion", True),
    ],
)
def test_corrected_generation_commits_and_immutable_forks(
    decoder, location, refinement, bf16, store
):
    isolated = partial(lookup, storage=store)
    torch.manual_seed(371)
    cfg = preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        memory="gated",
        decoder=decoder,
        location=location,
        refinement=refinement,
        rounds=1 if refinement == "none" else 2,
        encoder_layers=1,
        denoiser_layers=1,
    )
    m = build_model(cfg).eval()
    prompt = torch.randint(0, 30, (1, 128))
    data = torch.randint(0, 30, (PERIOD + 2, 1, 32))
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False),
    ):

        def commit(x, a, b, i):
            left = m.commit(x, a, seeds=i)
            with patch.object(lexical, "lookup", isolated):
                right = m.commit(x, b, seeds=i)
            return left, right

        def generate(a, b, start, seed):
            original = {}
            trial = {}
            prefix = data[0, :, :start]
            args = dict(prefix=prefix, seed=seed, return_state=True)
            x = m.predict(a, diagnostics=original, **args)
            with patch.object(lexical, "lookup", isolated):
                y = m.predict(b, diagnostics=trial, **args)
            # logits, selected IDs, generated tokens and mass all match exactly.
            assert_equal(x[:4], y[:4])
            for key in ("shortlist", "selected", "candidates", "regions"):
                assert_equal(original[key], trial[key])
            assert_carry(x[-1], y[-1])
            assert x[-1].keys.size(1) == (0 if a is None else a.keys.size(1)) + 2
            return x[-1], y[-1]

        generate(None, None, 0, 51)
        a, b = commit(prompt, None, None, 52)
        assert_carry(a, b)
        for i in range(PERIOD - 1):
            if i in (1, 16):
                a, b = generate(a, b, 13, 61 + i)
            else:
                a, b = commit(data[i], a, b, 61 + i)
        assert b.index.buffered == PERIOD - 1
        assert_carry(a, b)
        # A fork exactly on a compaction boundary must not contaminate its sibling.
        c, d = generate(a, b, 29, 112)
        e, f = commit(data[-1], a, b, 113)
        assert_carry(a, b)
        assert_carry(e, f)
        assert_carry(c, d)
        assert d.index.buffered == f.index.buffered == (PERIOD - STEP if store is Striped else 0)
        assert not torch.equal(d.index.dense(), f.index.dense())
        # Force pending deltas through the original parallel insertion fallback.
        u, v = commit(prompt, a, b, 114)
        assert_carry(u, v)
        assert_carry(a, b)


@pytest.mark.parametrize("store", [Snapshot, Striped])
def test_native_prefill_decode_and_native_resume(store):
    from lexical_cow.adapter import begin_decode, end_decode

    torch.manual_seed(388)
    m = build_model(
        preset(
            "tiny",
            retrieval="lexical",
            supervision="none",
            copy_dim=64,
            memory="gated",
            refinement="deterministic",
            location="persistent",
            rounds=2,
        )
    ).eval()
    words = torch.randint(96, (1, 256))
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        native = m.commit(words, seeds=317)
        converted = begin_decode(native, storage=store)
        assert_carry(native, converted)
        assert converted.keys is native.keys and converted.full is native.full
        baseline = native
        for seed in range(10):
            original = m.predict(baseline, return_state=True, seed=seed)
            with patch.object(lexical, "lookup", partial(lookup, storage=store)):
                candidate = m.predict(converted, return_state=True, seed=seed)
            assert_equal(original[:4], candidate[:4])
            baseline, converted = original[-1], candidate[-1]
        returned = end_decode(converted)
        assert_equal(baseline, returned)
        assert_equal(m.commit(words, baseline), m.commit(words, returned))
        # Re-export and mutate only the new index. Prior and converted snapshots survive.
        returned.index.fill_(-1)
        assert_carry(baseline, converted)
        assert_equal(native, m.commit(words, seeds=317))


def test_default_handoff_consumes_native_state_without_an_explicit_store():
    from lexical_cow.adapter import begin_decode, end_decode

    m = build_model(preset("tiny", retrieval="lexical", supervision="none")).eval()
    with torch.inference_mode():
        old = m.commit(torch.zeros(1, 64, dtype=torch.long))
        stored = begin_decode(old)
        with patch.object(lexical, "lookup", lookup):
            y = m.predict(stored, return_state=True)
        reference = m.predict(old, return_state=True)
        assert_equal(y[:4], reference[:4])
        assert_equal(end_decode(y[-1]), reference[-1])
