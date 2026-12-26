"""Exercise the actual trainer restore interface with a small CPU model."""

from contextlib import nullcontext

import pytest
import torch
from laland.hl_config import recipe
from laland.hl_model import Pair
from laland.hl_objective import Objective, group_parameters
from laland.hl_recovery import local_shapes
from laland.hl_train import instance, state_rng, update
from precision import fp8_training
from screen import restore_options


@pytest.mark.parametrize("emulate", [False, True])
def test_restore_update(tmp_path, emulate):
    torch.manual_seed(42)
    config = recipe("tiny")
    config.update(defer_sync=True, activation_gib=0, ce_chunk=8)
    run = dict(
        config=config,
        seed=42,
        variant="iterative",
        history=True,
        velocity=False,
        layout=dict(accumulation=1, sharded=False),
        horizon=3815,
        branch=954,
    )
    cpu = torch.device("cpu")
    model = Pair(config, "iterative", True)
    groups = group_parameters(model)
    optimizer = torch.optim.AdamW(groups, lr=0.0, betas=(0.9, 0.999), eps=1e-8)
    samples = [
        dict(
            acc=0,
            ids=list(range(17)),
            active=[False] + [True] * 16,
            document="example",
            source="en_cc",
            offset=0,
        )
    ]
    objective = Objective(model)
    update(model, objective, optimizer, None, None, cpu, run, samples, 1250)
    torch.save(model.low.state_dict(), tmp_path / "L.pt")
    torch.save(model.high.state_dict(), tmp_path / "H.pt")
    saved = dict(
        cursor=160000,
        tokens=655360000,
        param_shapes=local_shapes(groups),
        optimizer=optimizer.state_dict(),
        rng=state_rng(cpu),
    )
    args = restore_options(tmp_path, run)
    pair, _, wrapped, opt, _, _, start, cursor, spent = instance(
        args, config, cpu, None, run, (dict(step=1250), saved)
    )
    assert (start, cursor, spent) == (1250, 160000, 655360000)
    assert all(
        torch.equal(x, y) for x, y in zip(model.parameters(), pair.parameters(), strict=True)
    )
    with fp8_training(pair, reference=True, min_rows=1) if emulate else nullcontext() as counts:
        metrics = update(pair, wrapped, opt, None, None, cpu, run, samples, start + 1)
        assert 0 < metrics["ce"] < float("inf")
        if emulate:
            assert counts["forward"] and counts["backward"]
    assert all(float(s["step"]) == 2 for s in opt.state.values())


def test_reject_other_variant(tmp_path):
    with pytest.raises(ValueError, match="variant"):
        restore_options(tmp_path, dict(variant="low", history=False))
