import pytest
import torch
from feedback import MODES, inspect_group
from laland.hl_config import recipe
from laland.hl_model import Pair


def test_feedback_mask_and_gate():
    torch.manual_seed(42)
    config = recipe("tiny")
    pair = Pair(config, "iterative", True).eval()
    run = dict(seed=42, config=config)
    group = [
        dict(
            ids=list(range(n)),
            active=[False] + [True] * (n - 2) + [False],
            source="en_cc",
            offset=0,
            document=str(n),
        )
        for n in (16, 11)
    ]
    score = inspect_group(pair, run, group)
    assert score["elements"] == (14 + 9) * config["low"][0]
    assert score["mid"] > 0 and score["projection"] > 0
    assert score["feedback"] / score["projection"] == pytest.approx(
        float(pair.high.gate.detach().tanh()) ** 2, rel=1e-5
    )
    pair.gate_scale = 0
    disabled = inspect_group(pair, run, group)
    assert disabled["feedback"] == 0
    for mode in MODES:
        assert disabled[mode] == pytest.approx(score["zero_gate"])
