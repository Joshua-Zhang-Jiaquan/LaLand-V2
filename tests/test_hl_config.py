import pytest

from laland.hl_audit import audit
from laland.hl_config import EXPECTED, check_counts, ownership, recipe
from laland.hl_model import Pair


@pytest.mark.parametrize("size", ["pilot", "full"])
def test_budget(size):
    d = audit(recipe(size))
    assert tuple(d["owners"].values()) == EXPECTED[size]
    if size == "full":
        assert d["refiner"] == 5662216 and d["total"] == 5498166905
        assert abs(d["projection_macs_per_token"] / 1e9 - 2.4747) < 0.0001
        assert d["schedule"][1] == (2000000000, 3815, 2000158720)
        inputs = d["fp32_layer_input_estimates"][-1]
        assert inputs["tokens"] == 1048576 and inputs["segments"] == 256
        assert inputs["unsegmented_bytes"] == 311 * 2**30
        assert inputs["segmented_bytes"] == inputs["unsegmented_bytes"] // 256


@pytest.mark.parametrize(
    "kw",
    [dict(stride=0), dict(rounds=-1), dict(head=3), dict(split=4), dict(topk=1025), dict(plan=0)],
)
def test_invalid(kw):
    with pytest.raises(ValueError):
        recipe("tiny", **kw)


def test_ownership():
    for bad in [dict(L=4 * 10**9, H=1), dict(L=1, H=2, X=3)]:
        with pytest.raises(ValueError):
            check_counts(bad)
    p = Pair(recipe("tiny"))
    p.high.duplicate = p.low.embed
    with pytest.raises(ValueError):
        ownership(p)
