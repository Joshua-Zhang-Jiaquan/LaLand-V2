import base64
from copy import deepcopy
import hashlib

import numpy as np
import pytest
import torch

from cycle_four.model import make
from donor_65.score import read
from source_262 import capture, eligibility, observation


def verdict(arm, step):
    return dict(
        arm=arm,
        through=step,
        chain="a" * 64,
        passed=None if step == 128 else True,
        gates=[
            dict(
                step=s,
                width=w,
                primary=True,
                passed=True,
                probe_131072=True if s in (10882, 11650) else None,
            )
            for s, w in eligibility.WIDTHS.items()
            if s <= step
        ],
    )


def test_training_admission_is_per_arm_and_step():
    for arm in eligibility.ARMS:
        for step in (128, *eligibility.WIDTHS):
            row = verdict(arm, step)
            assert eligibility.validate(row, arm, step) == row["chain"]
            for key, val in (
                ("passed", False),
                ("chain", "broken"),
                ("arm", "H2"),
                ("through", 11778),
            ):
                with pytest.raises(ValueError):
                    eligibility.validate(dict(row, **{key: val}), arm, step)
            if step == 128:
                continue
            for i in range(len(row["gates"])):
                for key in ("width", "step", "primary", "passed", "probe_131072"):
                    wrong = deepcopy(row)
                    wrong["gates"][i][key] = False
                    with pytest.raises(ValueError):
                        eligibility.validate(wrong, arm, step)
    assert (
        hashlib.sha256((capture.HERE / "inputs.json").read_bytes()).hexdigest()
        == capture.INPUTS
    )
    assert len(capture.code()) == 64


def packet(i, reads):
    x = np.ones((2, 3, reads, 2, 256), dtype="<f4")
    return dict(
        pair=i,
        work=capture.work(i, reads),
        data=base64.b64encode(x.tobytes()).decode("ascii"),
        routes=[[[[2, 3] for _ in range(8)] for _ in range(3)] for _ in range(2)],
    )


@pytest.mark.parametrize("reads", [1, 2])
def test_packet_custody(reads):
    frame = packet(0, reads)
    assert capture.decode(frame, 0, reads).shape == (2, 3, reads, 2, 256)
    for key, v in (
        ("pair", False),
        ("pair", 1),
        ("work", {}),
        ("data", "AA=="),
        ("routes", []),
    ):
        with pytest.raises(ValueError):
            capture.decode(dict(frame, **{key: v}), 0, reads)
    for bad in ([1, 1], [2, 1.0], [1, -3], [True, 2], [1, (262144 - 256) // 16 - 1]):
        trial = deepcopy(frame)
        trial["routes"][0][0][0] = bad
        with pytest.raises(ValueError):
            capture.decode(trial, 0, reads)
    for invalid in (np.nan, np.inf, -0.03):
        y = capture.decode(frame, 0, reads).copy()
        y.flat[-1] = invalid
        frame2 = dict(frame, data=base64.b64encode(y.tobytes()).decode("ascii"))
        with pytest.raises(ValueError):
            capture.decode(frame2, 0, reads)
    with pytest.raises(ValueError):
        capture.decode(frame, 0, 3 - reads)


@pytest.mark.parametrize("arm,reads", [("F1", 1), ("F2", 2)])
def test_two_query_and_direct_prefill(arm, reads):
    torch.manual_seed(42)
    net = make(arm, "tiny").eval()
    x = torch.randint(0, 36, (1, 8192))
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        losses, routes, work = observation.measure(net, x, audit=True)
        assert work["committed"] == 2 * (8192 - 256)
        assert work["decodes"] == (7 if reads == 2 else 3)
        assert work["tiles"] == work["decodes"] * 4
        assert work["vocab_rows"] == work["decodes"] * 256
        assert losses.shape == (reads, 2, 256)
        pages, scores, _ = read(net, x, net.commit(x[:, :-256]))
        np.testing.assert_array_equal(scores.numpy(), losses[0])
        assert pages[0].tolist() == routes
        fresh, again, one = observation.measure(net, x)
        assert one["decodes"] == reads and one["committed"] == 8192 - 256
        np.testing.assert_array_equal(fresh, losses)
        assert again == routes
        with pytest.raises(ValueError):
            observation.measure(net, x[:, :-1])
        with pytest.raises(ValueError):
            observation.measure(net.train(), x)
