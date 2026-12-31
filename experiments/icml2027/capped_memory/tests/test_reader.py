from dataclasses import replace
import torch
import pytest
from cycle_three.model import Model
from cycle_four import model
from cycle_four.reader import ResidualReader
from cued_gate import reader as cue
from capped_memory import reader as m, forward


def make():
    cfg = replace(model.preset("F2", "tiny"), max_seq=65536)
    torch.manual_seed(42)
    net = Model(cfg)
    net.refiner = ResidualReader(net.refiner)
    return net.float().requires_grad_(False).eval()


@torch.inference_mode()
def test_causal_rehearsal_over_two_address_policies():
    net = make()
    selected = cue.view(net)
    pair = [(n, m.view(n)) for n in (net, selected)]
    gen = torch.Generator().manual_seed(42)
    changes = []
    for length in (4096, 16384, 36864):
        x = torch.randint(0, net.cfg.text_vocab, (1, length), generator=gen)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            past = net.commit(x[:, :-256])
            for source, trial in pair:
                cost, pages, reports = forward.policy(
                    source, trial, x, past, audit=True
                )
                assert cost.shape == (3, 2, 256) and pages.shape == (1, 8, 2)
                assert all(z["calls"] == 1 and z["mutated"] for z in reports)
                if length <= 16384:
                    assert torch.equal(cost[0], cost[1]) and torch.equal(
                        cost[0], cost[2]
                    )
                else:
                    changes.append(
                        [torch.count_nonzero(y - cost[0]).item() for y in cost[1:]]
                    )
                assert m.active.get() is None
    assert len(changes) == 2 and all(min(z) > 0 for z in changes)


def test_rejects_unsupported_view_or_training():
    net = make()
    with pytest.raises(ValueError, match="evaluation-mode"):
        m.view(net.train())
    with pytest.raises(ValueError, match="inference context"):
        with m.setting("capped"):
            pass
    other = model.make("H2", "tiny").eval()
    with pytest.raises(ValueError, match="evaluation-mode"):
        m.view(other)
    with torch.inference_mode(), pytest.raises(ValueError, match="single partition"):
        with m.setting("recent"):
            pass
    assert m.active.get() is None
