"""Check preflight execution against the actual trainer at every batch shape."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from state_loop.preflight import geometry
from state_loop.recipe import design, Recipe, ROSTER
from training import train


class SawForward(Exception):
    pass


class Probe:
    def no_sync(self):
        return nullcontext()

    def __call__(self, *args, **kwargs):
        raise SawForward(kwargs)


@pytest.mark.parametrize("arm", ROSTER)
def test_geometry_matches_update(arm, monkeypatch):
    cfg = Recipe(**design(arm))
    monkeypatch.setattr(train.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(train.dist, "barrier", lambda: None)
    monkeypatch.setattr(train, "inputs", lambda *args: ((), None, None))
    monkeypatch.setattr(
        train.Batch, "from_rows", lambda rows, n: SimpleNamespace(width=n)
    )
    for stage, width, batch in dict.fromkeys(train.STEPS):
        step = train.STEPS.index((stage, width, batch)) + 1
        bundle = SimpleNamespace(
            rows=[{"answers": int(i % 4 == 0)} for i in range(batch)]
        )
        opt = SimpleNamespace(zero_grad=lambda **kw: None)
        with pytest.raises(SawForward) as got:
            train.update(
                Probe(), opt, bundle, 0, width, batch, step, torch.device("cpu"), cfg
            )
        assert got.value.args[0] == geometry(cfg, width)
        assert (got.value.args[0]["policy"] is None) == (width != 16384)
    with pytest.raises(ValueError):
        geometry(cfg, 16000)
