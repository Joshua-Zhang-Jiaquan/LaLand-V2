import json

import pytest
from shared_stages import capture as c
from shared_text import restart
from distant_sums.custody import emit, consume
import hashlib


def test_exact_identity():
    path = c.boundaries.HERE / "evidence/F2-10882.json"
    actual = json.loads(path.read_bytes())
    assert c.identity("F2", 10882, actual)["checkpoint"] == actual["checkpoint"]
    for k, v in [
        ("version", "untrusted"),
        ("arm", "F1"),
        ("step", 11394),
        ("width", 16384),
        ("seed", 1),
        ("reported_gate", False),
        ("protocol", "a" * 64),
        ("positions", 0),
        ("previous", 8834),
        ("previous_checkpoint", actual["checkpoint"]),
    ]:
        with pytest.raises(ValueError):
            c.identity("F2", 10882, dict(actual, **{k: v}))


def test_means_and_label_layout():
    d = dict(
        key="a",
        native=[1.0] * 256,
        pointer_off=[2.0] * 256,
        means=dict(native=1.0, pointer_off=2.0),
    )
    c.validate(d)
    for k, x in [
        ("native", [0.0] * 256),
        ("native", [1.0] * 255),
        ("pointer_off", [float("nan")] * 256),
        ("pointer_off", [-1.0] * 256),
        ("means", dict(native=2.0, pointer_off=1.0)),
    ]:
        with pytest.raises(ValueError):
            c.validate(dict(d, **{k: x}))


def test_replay_never_fills_missing_and_authenticates_order(tmp_path):
    sample = [({"index": i}, []) for i in range(16)]
    header = {"identity": {"step": 10882}}
    chain = hashlib.sha256()

    def persist(index, row):
        path = tmp_path / restart.NAMES[index]
        emit(path, row)
        consume(chain, path)

    persist(0, header)
    with pytest.raises(ValueError):
        c.recover(sample, tmp_path, header, None)
    for n, (meta, _) in enumerate(sample, 1):
        persist(
            n,
            dict(
                key=c.digest([header, meta, n]),
                native=[1.0] * 256,
                pointer_off=[2.0] * 256,
                means=dict(native=1.0, pointer_off=2.0),
            ),
        )
    result, _, receipt = c.recover(sample, tmp_path, header, chain.hexdigest())
    assert receipt == chain.hexdigest() and result["native"].shape == (16, 256)
    with pytest.raises(ValueError):
        c.recover(sample[::-1], tmp_path, header, receipt)
    with pytest.raises(ValueError):
        c.recover(sample, tmp_path, header, "a" * 64)
