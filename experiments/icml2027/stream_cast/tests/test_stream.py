import pytest
import torch

from stream_cast import traffic
from stream_cast.replay import CASES, exact, pair, replay, sample


@pytest.mark.parametrize("kind", CASES)
def test_update(kind):
    result = replay(kind, steps=1)
    assert result["bitwise_equal"] and len(result["rows"]) == 2
    for r in result["rows"]:
        assert r["casts"] == r["backward"] == 1
        assert r["candidate_casts"] == [1, 0]
        assert r["original_casts"][0] > 1 and r["original_casts"][1] > 0


def test_byte_comparison():
    with pytest.raises(ValueError, match="bytes"):
        exact(torch.tensor([-0.0]), torch.tensor([0.0]), "edge")
    for x in (torch.inf, torch.nan):
        with pytest.raises(ValueError):
            exact(torch.tensor([x]), torch.tensor([x]), "bad")
    with pytest.raises(ValueError, match="keys"):
        exact({"a": None}, {"b": None}, "bad")


def test_unwinds_on_error_and_nested_entry():
    _, m = pair("lexical")
    count = len(m.table.weight._backward_hooks or {})
    with pytest.raises(RuntimeError, match="interrupted"):
        with m.one_row():
            with pytest.raises(ValueError, match="idle"):
                with m.one_row():
                    pass
            raise RuntimeError("interrupted")
    assert m._lease is None and len(m.table.weight._backward_hooks or {}) == count
    with pytest.raises(ValueError, match="idle"):
        with m.eval().one_row():
            pass
    with pytest.raises(ValueError, match="missing"):
        with m.train().one_row():
            pass


@pytest.mark.parametrize("change", ["version", "replace", "eval"])
def test_stale_payload(change):
    _, m = pair("control")
    with pytest.raises(ValueError, match="master changed"):
        with m.one_row():
            with torch.no_grad():
                if change == "version":
                    m.table.weight.add_(0.0)
                elif change == "replace":
                    m.table.weight = torch.nn.Parameter(m.table.weight.detach())
                else:
                    m.eval()
    assert m._lease is None


def test_reject_no_backward_or_wrong_mode():
    _, m = pair("control")
    data = sample(m.cfg, 904, False)
    with pytest.raises(ValueError, match="missing"):
        with m.one_row(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            m(*data)
    with pytest.raises(ValueError, match="autocast"):
        with m.one_row():
            m(*data)
    with pytest.raises(ValueError, match="autocast"):
        with m.one_row(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
            m(*data)
    for invalid in (dict(ck=False), dict(policy=(1, 13, 0))):
        with pytest.raises(ValueError, match="one streamed"):
            with m.one_row():
                m(*data, **invalid)
    with pytest.raises(ValueError, match="one streamed"):
        with m.one_row(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            m(*data)
            m(*data)
    assert m._lease is None


@pytest.mark.parametrize("kind", ["control", "lexical"])
def test_packed_unchanged(kind):
    old, new = pair(kind)
    data = sample(old.cfg, 520, False)

    def run(m):
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            z = m(*data, policy=(0, 32, 0))
            loss = z[0].sum() + z[1].sum()
        loss.backward()
        return z, {k: v.grad for k, v in m.named_parameters()}

    exact(run(old), run(new), "packed")


def test_tails_and_traffic():
    v = traffic.row([0, 1, 256, 257], 256)
    assert v["calls"] == 5 and v["nonempty"] == 4 and v["targets"] == 514
    z = traffic.scenarios()["512"]["524288"]["diffusion_example"]
    assert z["nonempty"] == 1280 and z["retained_bytes"] == 248070 * 512 * 2
    assert z["logical_conversion_bytes_saved"] == 1279 * 248070 * 512 * 6
    for bad in ([], [-1], [False], [1.5]):
        with pytest.raises(ValueError):
            traffic.row(bad, 256)


def test_ordinary_long_projection():
    from confirmation import stages

    assert traffic.LONG == stages.PLAN[2:]
    r = traffic.schedule(512, 2560)
    assert (r["total_rows"], r["positions"], r["plain_rows"]) == (47104, 5368709120, 35328)
    assert r["nominal_ordinary_casts"] == 9830400
    assert r["logical_conversion_bytes_saved"] == (9830400 - 35328) * 248070 * 512 * 6
