"""Private row scope, numerical parity and rejection checks with generated examples."""

from contextlib import nullcontext
from dataclasses import asdict

import pytest
import torch

import architecture
from architecture import lexical
from route_replay.plan import shortlists
from route_replay.runtime import Research
from stream_cast.replay import adam, exact, gradients, sample


def config(**opts):
    return architecture.preset(
        "tiny", retrieval="lexical", supervision="none", copy_dim=64, ce_chunk=37, **opts
    )


@pytest.mark.parametrize(
    "opts,segment,group,bf16",
    [
        ({}, 64, 2, True),
        (dict(hierarchy=False, decoder="ar"), 96, 16, True),
        (dict(refinement="deterministic", rounds=2), 128, 1, False),
        (
            dict(refinement="deterministic", rounds=2, location="persistent", memory="gated"),
            64,
            2,
            True,
        ),
        (
            dict(hierarchy=False, refinement="deterministic", rounds=2, decoder="ar"),
            4096,
            16,
            False,
        ),
    ],
)
def test_training_update(opts, segment, group, bf16, monkeypatch):
    torch.manual_seed(102)
    cfg = config(**opts)
    native, treatment = architecture.Model(cfg), Research(cfg)
    treatment.load_state_dict(native.state_dict(), strict=True)
    opts = [
        torch.optim.AdamW(m.parameters(), lr=0.0003, foreach=False) for m in (native, treatment)
    ]
    seen = []
    original = lexical.lookup

    def observe(*args, **kwargs):
        x = original(*args, **kwargs)
        seen.append(args[2])
        return x

    monkeypatch.setattr(lexical, "lookup", observe)
    for step in (1, 2):
        data = sample(cfg, 800 + step, step == 2)
        width = data[0].numel()
        cuts = (width + segment - 1) // segment
        records = []
        for j, (m, opt) in enumerate(zip((native, treatment), opts, strict=True)):
            seen.clear()
            opt.zero_grad(set_to_none=True)
            with m.route_row() if j else nullcontext() as counts:
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False, enabled=bf16):
                    z = m(*data, segment=segment, group=group)
                    loss = z[0].sum() / width + 0.05 * z[1].mean() + 0.01 * z[-1].mean()
                loss.backward()
            if not j:
                originals = len(seen)
            else:
                assert m._route is None
                assert seen == [0]  # one preparation tile for the entire tiny row
                assert counts.replay >= cuts
                assert asdict(counts) == dict(
                    builds=1, forward=cuts, replay=originals - cuts, bytes=width, backward=1
                )
            grads = gradients(m)
            opt.step()
            records.append((z, grads, adam(m, opt, step), m.state_dict()))
        exact(*records, "complete optimizer step")


def test_unscoped_is_native():
    torch.manual_seed(504)
    m = Research(config()).eval()
    q = architecture.Model(m.cfg).eval()
    q.load_state_dict(m.state_dict())
    data = sample(m.cfg, 38, False)
    with torch.no_grad():
        exact(m(*data, ck=False), q(*data, ck=False), "unused adapter")
        with pytest.raises(ValueError), m.route_row():
            pass


@pytest.mark.parametrize(
    "options", [dict(ck=False), dict(policy=(0, 64, 0)), dict(group=0), dict(segment=31)]
)
def test_invalid_scoped_execution(options):
    m = Research(config())
    with pytest.raises(ValueError), m.route_row():
        m(*sample(m.cfg, 66, False), **options)
    assert m._route is None


def test_profile_is_nonlearned_only():
    m = Research(architecture.preset("tiny", retrieval="indexed"))
    with pytest.raises(ValueError), m.route_row():
        pass


def test_scope_and_cleanup():
    m = Research(config())
    with pytest.raises(ValueError), m.route_row():
        with m.route_row():
            pass
    data = sample(m.cfg, 65, False)
    with pytest.raises(ValueError), m.route_row():
        m(*data, segment=64)
    with pytest.raises(ValueError), m.route_row():
        m(*data, segment=64)
        m(*data, segment=64)
    for mutate in (True, False):
        if mutate:
            with pytest.raises(ValueError, match="clean row"), m.route_row():
                z = m(*data, segment=64)
                data[0][0, 0] = 0
                z[0].sum().backward()
        else:
            with m.route_row():
                m(*data, segment=64)[0].sum().backward()
        assert m._route is None
        assert not m.table.weight._backward_hooks


def test_ranks_storage_and_bounds():
    x = torch.zeros((1, 64), dtype=torch.long)
    for wrong in (
        x.float(),
        x.int(),
        x.flatten(),
        x.expand(2, -1),
        x[:, :0],
        x[:, :33],
        x - 1,
        x + 32,
        x + 2**32,
        x.expand(1, 64).repeat(1, 8193),
    ):
        with pytest.raises(ValueError):
            shortlists(wrong, text_vocab=32)
    for bad in (0, True, 32.0, 31, 4097, 8192):
        with pytest.raises(ValueError):
            shortlists(x, text_vocab=32, tile=bad)
    for bad in (0, True, 1.1, 262145):
        with pytest.raises(ValueError):
            shortlists(x, text_vocab=bad)
    ids = torch.randint(0, 32, (1, 8192 + 64))[:, ::2]
    ranks = shortlists(ids, text_vocab=32)
    assert ranks.is_contiguous() and ranks.untyped_storage().nbytes() == ids.numel()
    assert torch.equal(ranks, shortlists(ids.contiguous(), text_vocab=32, tile=2048))
    ids.fill_(0)
    assert ranks.untyped_storage().data_ptr() != ids.untyped_storage().data_ptr()


@pytest.mark.parametrize("segment", (2048, 3072))
def test_forward_cuts_that_cross_preparation_tiles(segment):
    # The second case has a 4K precomputation boundary inside a model segment.
    torch.manual_seed(17)
    cfg = config(refinement="deterministic", rounds=2, location="persistent")
    native, treatment = architecture.Model(cfg), Research(cfg)
    treatment.load_state_dict(native.state_dict())
    ids = torch.randint(0, cfg.text_vocab, (1, 4192))
    active = torch.zeros_like(ids, dtype=torch.bool)
    active[:, -17:-13] = True
    data = (ids, *architecture.corruption(ids, active, 5, decoder=cfg.decoder))
    records = []
    for j, m in enumerate((native, treatment)):
        with m.route_row() if j else nullcontext() as counts:
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                z = m(*data, segment=segment, group=2)
            z[0].mean().backward()
        if j:
            assert counts.bytes == ids.numel() and counts.builds == 1
            assert counts.forward == (ids.numel() + segment - 1) // segment
        records.append((z, gradients(m)))
    exact(*records, "multitile lexical gradient")
