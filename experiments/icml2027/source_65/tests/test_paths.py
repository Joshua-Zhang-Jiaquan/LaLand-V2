from dataclasses import replace

import numpy as np
import pytest
import torch
from confirmation_training.binding import bind
from cued_gate.reader import view
from cycle_four.model import make
from source_65 import run, score


def test_no_later_checkpoint():
    for step in (8834, 10883, 11394, 11778):
        with pytest.raises(ValueError, match="post-training"):
            run.attach(None, None, step, None, None)


def test_pair_codec():
    values = np.zeros((2, 8, 2, 256), np.float32)
    flags = np.zeros((2, 2, 8), np.bool_)
    packet = run.encode(1, values, flags, [[1, 3], [0, 2]])
    record = run.decode(1, packet)
    np.testing.assert_array_equal(record[0], values)
    np.testing.assert_array_equal(record[1], flags)
    assert record[2] == run.digest([[1, 3], [0, 2]])
    with pytest.raises(ValueError):
        run.decode(1, dict(packet, routes="xyz"))
    with pytest.raises(ValueError):
        run.decode(0, packet)
    with pytest.raises(ValueError):
        run.decode(1, dict(packet, likelihood="AA=="))


def test_independent_commits_and_swaps(monkeypatch):
    torch.manual_seed(42)
    width = 20480
    monkeypatch.setattr(score, "CROP", width)
    monkeypatch.setattr(score, "REMOTE", width - 4096)
    monkeypatch.setattr(score, "check_choice", bind(score.scalar_choice, WIDTH=width))
    model = make("F2", "tiny").eval()
    model.cfg = replace(model.cfg, max_seq=width)
    cued = view(model)
    src = torch.randint(0, 90, (2, width))
    src[0, -272:-256] = src[0, 16:32]
    examples = [x.numpy().astype("<u4").tobytes() for x in src]
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        losses, flags, routes = score.pair(model, cued, examples, verify=True)
        for i in range(2):
            swapped = torch.cat((src[1 - i, :-4096], src[i, -4096:]))[None]
            ids, reference, _ = score.individual(model, swapped)
            assert routes[i][5] == ids.reshape(8, 2).tolist()
            np.testing.assert_array_equal(reference.numpy(), losses[i, 5])
    assert flags.shape == (2, 2, 8)
