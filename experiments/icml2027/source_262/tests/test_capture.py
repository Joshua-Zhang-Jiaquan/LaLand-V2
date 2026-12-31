"""Exercise immutable private results, replay, ordered controls and aggregate signs."""

import base64
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from source_262 import capture, eligibility, paired


def info(arm):
    idx = 1 if arm == "F1" else 2
    return dict(
        arm=arm,
        step=11394,
        version="mock",
        inputs=capture.INPUTS,
        seed=42,
        split="training",
        eligible_for_selection=False,
        training_decision=dict(
            identity=dict(
                arm=arm,
                cycle=4,
                step=11394,
                seed=42,
                positions=2**32,
                checkpoint=str(idx) * 64,
            ),
            boundary=str(idx + 2) * 64,
            decisions=[str(idx + 4) * 64],
        ),
    )


def packet(index, reads):
    losses = np.zeros((2, 3, reads, 2, 256), dtype="<f4")
    losses[:, 0], losses[:, 1], losses[:, 2] = 4, 3, 5
    losses[:, :, 0] += reads
    return dict(
        pair=index,
        data=base64.b64encode(losses.tobytes()).decode("ascii"),
        work=capture.work(index, reads),
        routes=[[[[4, 5] for _ in range(8)] for _ in range(3)] for _ in range(2)],
    )


def test_archive_replay_and_single_pass(tmp_path, monkeypatch):
    def load(path, sha, width):
        assert width == 131072
        n = int(sha[0])
        return (
            SimpleNamespace(cfg=SimpleNamespace(rounds=n)),
            info(f"F{n}")["training_decision"]["identity"],
        )

    monkeypatch.setattr(
        capture, "attach", lambda root, pilot, arm, *args: (info(arm), list(range(4)))
    )
    monkeypatch.setattr(capture.parent, "load", load)
    monkeypatch.setattr(capture, "collect", lambda m, doc, i: packet(i, m.cfg.rounds))
    reports, scores, options = {}, {}, {}
    for arm in eligibility.ARMS:
        args = dict(
            root=tmp_path,
            pilot=tmp_path,
            private=tmp_path / arm,
            arm=arm,
            step=11394,
            boundary="a" * 64,
            chain="b" * 64,
        )
        options[arm] = args
        first, loss = capture.recover(**args)
        reports[arm], scores[arm] = first, loss
        replayed, values = capture.recover(
            **args, replay=True, receipt=first["receipt"]
        )
        assert first == replayed
        np.testing.assert_array_equal(loss, values)
        for receipt in (None, "f" * 64):
            with pytest.raises(ValueError):
                capture.recover(**args, replay=True, receipt=receipt)
        assert first["work"]["committed"] == 10 * sum(v - 256 for v in capture.SIZES)
        assert first["work"]["decodes"] == (36 if arm == "F1" else 78)
        assert first["work"]["vocab_rows"] == first["work"]["decodes"] * 256

    combined = paired.combine(reports, scores)
    assert combined["primary"] is False and combined["eligible_for_selection"] is False
    assert combined["observations"]["scores"]["on"]["F2"]["length"]["mean"] == 1.0
    for key, val in (
        ("seed", 43),
        ("arm", "H2"),
        ("eligible_for_selection", True),
        ("step", 11778),
    ):
        invalid = deepcopy(reports)
        invalid["F1"]["binding"][key] = val
        with pytest.raises(ValueError):
            paired.combine(invalid, scores)
    with pytest.raises(ValueError):
        paired.combine(dict(reversed(list(reports.items()))), scores)
    for arm, file, remove in (
        ("F1", "pair-01.json", True),
        ("F2", "pair-03.json", False),
    ):
        args = options[arm]
        path = args["private"] / file
        if remove:
            path.unlink()
        else:
            path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(ValueError):
            capture.recover(**args, receipt=reports[arm]["receipt"], replay=True)
