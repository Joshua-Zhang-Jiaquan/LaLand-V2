from copy import deepcopy
from math import log

import pytest

from shared_text.paired import estimate, NAMES, BYTES, REF, TARGET


def fake():
    rows = []
    for k, n in BYTES.items():
        for size in [1, 2, 3, n - 6]:
            rows.append({"domain": k, "nbytes": size})
    items = {
        k: [(i + 1) * row["nbytes"] * log(2) / TARGET for row in rows]
        for i, k in enumerate([REF, *NAMES, *(x + "_off" for x in NAMES)])
    }
    return rows, items


def test_resampling_respects_byte_denominator_and_pairing():
    rows, columns = fake()
    result = estimate(rows, columns)
    assert result["target_bytes"] == 15312
    assert result["models"][REF]["bpb"] == pytest.approx(1)
    assert result["differences"]["F2_minus_F1"]["ci95"] == pytest.approx([1, 1])
    assert result["differences"]["F2_minus_F2_off"]["lower"] == 16
    columns["F1"][0] += 7
    changed = estimate(rows, columns)
    assert changed["differences"]["F2_minus_F1"]["change"] == pytest.approx(
        1 - 7 * TARGET / log(2) / 4 / BYTES["english"]
    )
    assert changed["differences"]["F2_minus_F1"]["ci95"][0] < 0
    assert changed["differences"]["F2_minus_F1"]["ci95"][1] == pytest.approx(1)


def test_missing_and_nonfinite_rejected():
    m, x = fake()
    bad = deepcopy(m)
    bad[0]["nbytes"] += 1
    with pytest.raises(ValueError):
        estimate(bad, x)
    x["H2"][-1] = float("nan")
    with pytest.raises(ValueError):
        estimate(m, x)
