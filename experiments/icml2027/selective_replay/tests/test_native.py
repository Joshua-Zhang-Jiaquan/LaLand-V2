"""Run the original training module without a proxy, counters or a dispatch mode."""

from contextlib import nullcontext

import pytest
import torch

from architecture import Model
from selective_replay import numerical, review
from selective_replay.policy import Policy
from stream_cast.candidate import Research
from training import objective
from transfer_qualify.fixture import SyntheticTargets


class Retained(Policy, Research):
    schedule = "both"


@pytest.mark.parametrize("decoder", review.DECODERS)
def test_tile_counts_on_actual_supervision(decoder):
    _, recipe, bundle = numerical.setup(decoder)
    rows, _, _ = objective.inputs(bundle, 0, list(range(16)), 1, torch.device("cpu"), recipe)
    active = rows[3].reshape(16, 4, 64).count_nonzero(-1)
    assert int(active.sum()) == review.predicted(decoder, "head", True)["ce"]
    assert int(active.clamp(max=26).sum()) == review.predicted(decoder, "ce2", True)["ce"]
    assert int(active.min()) == 0 and int(active.max()) > 26


def same(a, b):
    assert (a.dtype, a.shape) == (b.dtype, b.shape)
    assert torch.equal(
        a.detach().reshape(-1).contiguous().view(torch.uint8),
        b.detach().reshape(-1).contiguous().view(torch.uint8),
    )


@pytest.mark.parametrize("decoder,group", review.SMALL)
def test_plain_and_linked_against_clean_native(decoder, group):
    cfg, recipe, bundle = numerical.setup(decoder)
    batch = objective.Batch.from_rows(bundle.rows, 256)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(25076)
        native = Model(cfg).train()
        trial = Retained(cfg).train()
        trial.load_state_dict(native.state_dict(), strict=True)
    for linked in (False, True):
        i = next(i for i, r in enumerate(bundle.rows) if bool(r["answers"]) == linked)
        rows, flags, seeds = objective.inputs(bundle, 0, [i], 1, torch.device("cpu"), recipe)
        assert bool(flags.item()) == linked
        opts = SyntheticTargets(cfg, None)(bundle, [i], rows, seeds)

        def run(model):
            with nullcontext() if model is native else model.one_row():
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    result = model(*rows, segment=64, group=group, ck=True, policy=None, **opts)
                    loss, _ = objective.combine(result, flags, batch, recipe, 8)
                loss.backward()
            return result

        for a, b in zip(run(native), run(trial), strict=True):
            same(a, b)
        assert trial._lease is None
        for (k, a), (name, b) in zip(
            native.named_parameters(), trial.named_parameters(), strict=True
        ):
            assert k == name and a.requires_grad == b.requires_grad
            if a.requires_grad:
                same(a.grad, b.grad)
            else:
                assert a.grad is None and b.grad is None
