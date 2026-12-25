"""Check full forward equivalence and the explicit feedback bypass."""

import numpy as np
import torch
from laland.hl_config import recipe
from laland.hl_model import Pair
from laland.hl_objective import Objective
from laland.hl_train import batch_args
from score import score


@torch.no_grad()
def test_score():
    torch.manual_seed(42)
    config = recipe("tiny")
    pair = Pair(config, "iterative", True).eval()
    run = {"seed": 42, "config": config}
    rows = [
        dict(document=str(n), offset=n, ids=np.arange(n) % 12, active=np.arange(n) > 1)
        for n in (21, 11)
    ]
    dev = torch.device("cpu")
    got = score(pair, run, rows, dev, ["full", "zero_gate"])
    args = batch_args(rows, dev, run, 0)
    assert got["full"] == Objective(pair).eval()(*args)[0].tolist()
    assert got["full"] != got["zero_gate"]
    pair.gate_scale = 0
    assert got["zero_gate"] == Objective(pair).eval()(*args)[0].tolist()
    low = Pair(config, "low", False).eval()
    low.low.load_state_dict(pair.low.state_dict())
    assert score(low, run, rows, dev, ["low"])["low"] == got["zero_gate"]


if __name__ == "__main__":
    test_score()
    print("Full, explicit zero gate, zero multiplier and L-only checks passed")
