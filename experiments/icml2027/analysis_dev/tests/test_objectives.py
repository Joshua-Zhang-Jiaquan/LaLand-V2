import numpy as np
import pytest
from analysis_dev.objectives import DESIGN, DOMAINS, compare, paired_panel, rank


def sample():
    rows = [dict(domain=d, id=i, short=[2, 1], long=[3, 2]) for d in DOMAINS for i in range(64)]
    links = [
        dict(domain=d, id=i, nll=4, exact=0, removed=0, hit=0, region_hit=0, gap=40 + i)
        for d in DOMAINS[:2]
        for i in range(20)
    ]
    return rows, links


def test_ledger_requires_both_languages_and_every_id():
    rows, links = sample()
    values, gaps = paired_panel(rows[::-1], links[::-1])
    assert values["short_ce"].shape == (4, 64)
    assert gaps == list(range(40, 60)) * 2
    with pytest.raises(ValueError, match="inventory"):
        paired_panel(rows, links[1:] + links[-1:])
    with pytest.raises(ValueError, match="inventory"):
        paired_panel(rows[:-1], links)
    links[0]["exact"] = 2
    with pytest.raises(ValueError, match="invalid recovery"):
        paired_panel(rows, links)


def test_factorial_design_and_ordering():
    m = {k: paired_panel(*sample())[0] for k in DESIGN}
    for k, (a, r, _) in DESIGN.items():
        m[k]["block_start_nll"] += a + 2 * r + 4 * (a and r)
    m["a0r1"]["net"][0, 0] = 1
    m["a1r1"]["short_ce"][3, :] = 3
    m["a1r1"]["net"] += 1
    m["a1r0"]["linked_first_nll"] -= 1
    result = compare(m)
    assert result["objective"] == "a0r1"
    assert "a1r1" not in result["eligible_order"]
    assert result["eligible_order"][1:3] == ["a1r0", "a0r0"]
    for main, expect in (("answer_main", 3), ("router_main", 4), ("interaction", 4)):
        ci = result["contrasts"][main]["block_start_nll"]["ci95"]
        assert np.allclose(ci, [expect, expect])
    del m["a0r0"]
    with pytest.raises(ValueError, match="incomplete"):
        rank(m)
