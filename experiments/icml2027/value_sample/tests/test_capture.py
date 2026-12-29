"""Separate generated prefixes only. Include early nulls and rounded negative mass."""

import pytest
import torch
from architecture import build_model, preset
from shared_reader.route import Core

from value_sample.capture import ObservedCore, compare
from value_sample.measure import Audit, errors, summarize


def fixture():
    torch.manual_seed(7254)
    model = build_model(
        preset(
            "tiny",
            retrieval="lexical",
            supervision="none",
            memory="additive",
            correction="surviving",
            copy_dim=64,
            encoder_layers=1,
            denoiser_layers=1,
        )
    ).eval()
    x = torch.randint(5, 80, (2, 512))
    return model, x


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_generated_two_row_inventory(dtype):
    model, x = fixture()
    groups = {s: Audit() for s in ("native", "protected", "packed")}
    with torch.autocast(
        "cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16, cache_enabled=False
    ):
        counts = compare(model, x, groups)
    assert counts["suffix_queries"] == 16
    assert counts["lexical_disagreements"] == counts["first_page_changes"] == 0
    for k, obs in groups.items():
        data = obs.report()
        expected = 32 if k == "packed" else 16
        assert data["counts"]["queries"] == expected
        assert data["counts"]["empty"] == (4 if k == "packed" else 0)
        assert data["counts"]["nonpositive"] == 0
        for m in data["errors"].values():
            assert m["n"] == expected - data["counts"]["empty"]
            assert m["maximum"] < 1e-4


@pytest.mark.parametrize("route", ["native", "protected"])
@torch.inference_mode()
def test_observation_preserves_banks_and_counters(route):
    model, x = fixture()
    raw, observer = Core(model, route, len(x)), ObservedCore(model, route, len(x))

    def read(reader):
        past = reader.commit(x[:, :256])
        blocks = x[:, 256:].reshape(2, 8, 32)
        return reader.prepare(blocks, model.rotation(blocks, 256), False, False, past)

    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        a, b = read(raw), read(observer)
    assert raw.costs == observer.costs
    assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2])
    assert all(torch.equal(x, y) for x, y in zip(a[1][:5], b[1][:5], strict=True))
    assert observer.report.report()["counts"]["queries"] == 16


def test_nonpositive_and_empty_are_not_silent():
    a = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    b = a.double()
    other = a.clone()
    other[0, 0, -1] = 0.0
    row = Audit()
    row.observe(a * 0, b * 0, True, [False] * 4)
    row.observe(other, b, False, [False] * 4)
    row.observe(a * 2, b, False, [False] * 4)
    result = row.report()
    assert result["counts"]["empty"] == 1
    assert result["counts"]["nonpositive"] == result["counts"]["nonpositive_miss"] == 1
    assert result["errors"]["normalized_value"]["n"] == 1
    assert result["errors"]["normalized_value"]["maximum"] == 0.0
    assert result["errors"]["mass_relative"]["n"] == 2
    assert result["errors"]["mass_relative"]["maximum"] == 1.0
    with pytest.raises(ValueError, match="empty"):
        row.observe(a, b * 0, True, [False] * 4)


def test_exact_metric_definition_and_alarms():
    a = torch.tensor([[[2.0, 4.0], [8.0, 2.0]]])
    b = torch.tensor([[[3.0, 6.0], [1.0, 2.0]]], dtype=torch.float64)
    s = errors(a, b)
    assert s["mass_relative"] == pytest.approx(1 / 3)
    assert s["numerator_per_mass"] == s["normalized_value"] == 3.5
    assert s["state_l2"] == pytest.approx((54 / 50) ** 0.5)
    both = Audit()
    both.observe(a, b, False, [True, False, False, False])
    both.observe(a, b, False, [False, True, True, True])
    counts = both.report()["counts"]
    assert counts["exceed"] == 2 and counts["miss"] == counts["union"] == counts["stage_alarm"] == 1
    assert summarize(list(range(101))) == dict(n=101, median=50, p99=99, maximum=100)


def test_reject_wrong_precision_or_unusable_reference():
    a = torch.ones(1, 2, 2)
    with pytest.raises(ValueError):
        errors(a, a)
    with pytest.raises(ValueError):
        errors(a, -a.double())
    with pytest.raises(ValueError):
        errors(a * float("nan"), a.double())
