import numpy as np
import pytest

from shared_stages import paired as test
from shared_overlay import paired


def views(offset):
    meta = [
        dict(domain=d, nbytes=n // 4 + int(i < n % 4))
        for d, n in paired.BYTES.items()
        for i in range(4)
    ]
    # Different byte denominators force draw-specific macro ratios.
    x = np.asarray([np.linspace(0.5 + i / 32, 0.6 + i / 32, 256) for i in range(16)])
    streams = {
        k: {
            r: x + (offset if k == "F2" else (offset + 0.3 if k == "F2_off" else 0.0))
            for r in paired.RULES
        }
        for k in paired.READERS
    }
    return paired._estimates(*paired._panel(meta, streams))


def test_pairing_and_denominators():
    first, second = views(0.30), views(0.20)
    diff = test.compare(first, second, "base")
    expected = np.mean([0.1 * 4 * 256 / (n * np.log(2)) for n in paired.BYTES.values()])
    assert diff["mean"] == pytest.approx(expected)
    assert diff["positive"] == 16 and diff["ci95"][0] > 0
    second["Qwen"]["base"] += 0.001
    with pytest.raises(ValueError, match="reference"):
        test.compare(first, second, "base")


def test_direction_and_completeness():
    scores = dict(F1=views(0.2), F2=views(0.1), H1=views(0.3), H2=views(0.4))
    diffs = test.cross(scores)
    assert diffs["F1_minus_F2"]["native"]["base"]["mean"] > 0
    assert diffs["H1_minus_H2"]["pointer_off"]["posterior"]["mean"] < 0
    scores.pop("H2")
    with pytest.raises(ValueError, match="four readers"):
        test.cross(scores)


def test_identity_requirements_before_data_read():
    for step, bs, records in [
        (11002, ["a" * 64], ["b" * 64]),
        (10882, ["a" * 64] * 3, ["b" * 64] * 3),
        (10882, ["a" * 64] * 4, ["b" * 64] * 4),
        (10882, ["f" * 64], ["X" * 64]),
    ]:
        with pytest.raises(ValueError, match="ordered receipts"):
            test.evaluate(None, None, None, None, None, step, bs, records)
