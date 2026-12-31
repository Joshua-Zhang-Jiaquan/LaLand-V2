"""Generated inputs and published aggregates only."""

from copy import deepcopy
import math

import numpy as np
import pytest

from shared_interruption import paired, score
from shared_text import BYTES, TARGET


def generated():
    # Deliberately unequal denominators inside every domain.
    meta = []
    for d, n in BYTES.items():
        for width in (60, 73, 51, n - 184):
            meta.append(dict(domain=d, nbytes=width))
    columns = {paired.REF: [1.0] * 16}
    for arm in score.ARMS:
        columns[arm] = [2.0] * 16
        columns[arm + "_off"] = [3.0] * 16
    other = deepcopy(columns)
    for i, r in enumerate(meta):
        unit = r["nbytes"] * math.log(2) / TARGET
        other["F2"][i] -= 0.1 * unit
        other["F2_off"][i] -= 0.03 * unit
    return meta, columns, other


def test_change_ratio_and_pointer_signs():
    meta, x, y = generated()
    result = paired.deltas(meta, x, y)
    for k, v in {
        "F1_gap_change": 0.0,
        "F2_gap_change": -0.1,
        "F2_off_change": -0.03,
        "F2_copy_gain_change": 0.07,
        "F2_minus_F1_gap_change": -0.1,
    }.items():
        assert result[k]["mean"] == pytest.approx(v)
        np.testing.assert_allclose(result[k]["ci95"], [v, v], atol=1e-12, rtol=0)
    assert result["F2_copy_gain_change"]["positive"] == 16
    a, b = (paired.original.estimate(meta, values) for values in (x, y))
    paired.verify_change(a, b, result)
    b["differences"]["F2_minus_F2_off"]["ci95"][0] += 0.01
    with pytest.raises(ValueError, match="copy effect"):
        paired.verify_change(a, b, result)


def test_reference_and_byte_totals_are_fixed():
    meta, x, y = generated()
    y[paired.REF][1] += 0.0001
    with pytest.raises(ValueError, match="reference"):
        paired.deltas(meta, x, y)
    meta, x, y = generated()
    meta[0]["nbytes"] += 1
    with pytest.raises(ValueError, match="byte totals"):
        paired.deltas(meta, x, y)


def test_step_and_selectors():
    saved = [score.identity(arm) for arm in score.ARMS]
    assert all(
        x["step"] == 9728 and x["seed"] == 42 and x["positions"] == 5568717824
        for x in saved
    )
    assert len({x["checkpoint"] for x in saved}) == 4
    with pytest.raises(ValueError, match="unknown"):
        score.identity("X")
