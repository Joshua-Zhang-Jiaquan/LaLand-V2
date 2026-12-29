"""Single-threaded synthetic checks of the isolated CPU reference."""

import json
from pathlib import Path

import pytest
import torch

from architecture import archive, build_model, lexical, preset
from evaluation import inference
from resource_audit import audit
from resource_audit.budget import Forest, account, archive_trial
from resource_audit.postings import PrivatePostings
from resource_audit.reuse import ProjectionCache, shared_continuation_nll


def test_frozen_receipt():
    expected = (Path(audit.__file__).parent / "receipt.json").read_text()
    assert json.dumps(audit.receipt(), sort_keys=True, indent=2) + "\n" == expected


@pytest.mark.parametrize(
    "batch,correction,hierarchy", [(1, "subtract", True), (2, "uncorrected", False)]
)
def test_arms(batch, correction, hierarchy):
    cfg = preset(
        "tiny",
        retrieval="indexed",
        correction=correction,
        hierarchy=hierarchy,
        refinement="deterministic",
        rounds=2,
        supervision="none",
    )
    assert audit.tiny(cfg, batch=batch, prompt=96, blocks=2)["strict_calls"] == 64


@pytest.mark.parametrize(
    "start,route,decoder",
    [
        (31, "lexical", "ar"),
        (7, "exhaustive", "diffusion"),
        (39, "indexed", "ar"),
        (66, "lexical", "diffusion"),
    ],
)
def test_partial_batched_seeded_persistent_continuations(start, route, decoder):
    # Partial prompts cover both an empty prefix state and prefixes after at least one write.
    torch.manual_seed(41)
    m = build_model(
        preset(
            "tiny",
            retrieval=route,
            supervision="none",
            memory="gated",
            decoder=decoder,
            refinement="diffusion",
            location="persistent",
            rounds=2,
            copy_dim=64,
        )
    ).eval()
    ids = torch.randint(96, (2, start + 36))
    for bf16 in (True, False):
        with (
            torch.inference_mode(),
            torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16, cache_enabled=False),
        ):
            cached = ProjectionCache(m) if bf16 else m
            ctx = inference.prefill(m, ids[:, :start], seeds=(731, 19))
            reference = inference.continuation_nll(m, ctx, ids[:, start:])
            y = shared_continuation_nll(cached, ctx, ids[:, start:])
            assert torch.equal(reference, y)
            changed = ids[:, start:].clone()
            changed[:, 7:] = (changed[:, 7:] + 1) % 96
            z = shared_continuation_nll(cached, ctx, changed)
            assert torch.equal(y[:, :7], z[:, :7])
            assert inference.generate(m, ctx, 35) == inference.generate(cached, ctx, 35)


def test_stale_or_untracked_source_rejected():
    m = build_model(preset("tiny")).eval()
    with pytest.raises(RuntimeError):
        ProjectionCache(m)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        x = torch.randn(1, m.cfg.d_model)
        cached = ProjectionCache(m)
        assert torch.equal(m.logits(x), cached.logits(x))
        m.table.weight[0].add_(1)
        with pytest.raises(RuntimeError):
            cached.logits(x)
        m.train()
        with pytest.raises(RuntimeError):
            ProjectionCache(m)
        with pytest.raises(ValueError):
            ProjectionCache(build_model(preset("tiny")).eval())


def test_private_lexical_updates_match_frozen_index_on_duplicates_and_collisions():
    g = torch.Generator().manual_seed(545)
    prior = ids = None
    private = PrivatePostings(2)
    for i in range(12):
        pages = torch.randint(0, 9, (2, 2, 16), generator=g, dtype=torch.int32)
        # Distinct pairs with the same hash (both multipliers are odd modulo 2**18).
        pages[0, 0, :2] = 0
        pages[0, 1, :2] = 1 << 17
        pages[1, 0] = 3
        if i == 5:
            before = prior.clone()
            frozen = prior
            private = PrivatePostings(2, prior=prior, offset=2 * i)
        ids = archive.Pages.append(ids, pages)
        _, prior = lexical._append(pages, 2 * i, prior, False)
        private.append(pages)
        assert torch.equal(prior, private.snapshot())
        reference = lexical.lookup(None, torch.tensor([2 * i + 2]), 2 * i + 2, prior, ids, 2)[0]
        assert torch.equal(reference, private.read(ids))
    assert torch.equal(before, frozen)
    private.snapshot().fill_(-1)
    assert torch.equal(prior, private.snapshot())


def test_reject_overflow_or_bad_pages_before_writes():
    private = PrivatePostings(1)
    ids = torch.zeros((1, 2, 16), dtype=torch.int32)
    with pytest.raises(ValueError):
        private.append(ids.long())
    with pytest.raises(ValueError):
        private.append(ids - 1)
    assert private.pages == 0
    private = PrivatePostings(1, prior=private.snapshot(), offset=32766)
    private.append(ids)
    assert private.pages == 32768
    with pytest.raises(ValueError):
        private.append(ids)


def test_binary_bound_and_dense_gradient_sum():
    for count in (1, 2, 4, 8, 128, 16384):
        f = Forest()
        for _ in range(count):
            f.push(2)
        assert f.parts == [2 * count]
        assert f.merged == 2 * count * (count.bit_length() - 1)
    for prior in (0, 64, 1024):
        expected = sum((prior + i * 128) * 512 for i in range(1, 9))
        assert (
            archive_trial(1024 + prior, 128, prior=prior)["original_backward_zero_bytes"]
            == expected
        )


def test_partial_scope_and_cost_contract():
    cfg = preset("200m", retrieval="lexical", memory="gated", supervision="none", copy_dim=64)
    with pytest.raises(ValueError):
        account(cfg, 13, 256)
    y = account(cfg, 524032, 256)
    z = account(cfg, 524032, 256, batch=2)
    assert y["weight_cast_values"] == z["weight_cast_values"]
    assert z["carry_bytes"] == 2 * y["carry_bytes"]
    assert y["table_casts"] == 40
    assert y["correction_macs"] == 8 * 32 * 2 * 128 * 65
    assert y["plan_calls"] == 8
    assert account(cfg, 0, 524288)["index_snapshot_bytes"] == 96 * 2**30


@pytest.mark.parametrize("p", [16, 8192, 16384 - 512])
def test_actual_branch_schedule_with_one_byte_per_page(p):
    import numpy as np
    from evaluation.long_context import _branches
    from resource_audit.budget import branch_budget

    width = 16384
    cfg = preset("200m", retrieval="lexical", supervision="none", memory="gated", copy_dim=64)
    plan = branch_budget(cfg, width, p)

    class ShapeModel:
        bos = torch.empty(0)
        cfg = None
        tokens = 0
        calls = 0

        def commit(self, ids, state, seeds):
            for x in ids.split(4096, 1):
                self.calls += 1
                self.tokens += x.size(1)
                state = archive.Pages.append(state, x[:, ::16].byte())
            return state

    m = ShapeModel()
    m.cfg = cfg
    prompts = np.zeros((5, width - 32), dtype="<u4")
    replay = _branches(m, prompts, p, p + 16 * ((width - 40 - p) // 32), 42)
    first = next(replay)
    live = [s for s in replay.gi_frame.f_locals.values() if isinstance(s, archive.Pages)]
    chunks = {id(t): t.numel() for s in live for t in s.chunks}
    assert plan["first_yield_states"] == len({id(s) for s in live})
    assert plan["first_yield_unique_pages"] == sum(chunks.values())
    assert first.length == width - 32 and len(list(replay)) == 4
    assert plan["commits"] == m.calls + 5
    assert plan["committed_tokens"] == m.tokens + 5 * 32
