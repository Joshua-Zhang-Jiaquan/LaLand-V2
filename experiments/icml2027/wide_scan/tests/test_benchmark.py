import pytest
import torch
from positive_online import stream
from positive_tile import benchmark as original

from wide_scan import benchmark as b


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("route", ["recent", "uniform", "repeated"])
def test_small_timing(monkeypatch, gated, route):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.is_initialized() or torch.get_num_threads() != 1:
        pytest.skip("requires one CPU thread before torch import")
    record = b.compare(8, 8, gated, route, dim=4)
    assert record["route"] == route and set(record["arms"]) == set(b.ARMS)
    for arm in b.ARMS:
        d = record["arms"][arm]
        assert len(d["pairs_ns"]) == 8 and d["live_views"] > 0
        # No complete 16-page chunk. Batch reuses only the input views here.
        if arm == "batch":
            assert d["retained_bytes"] == 0
        else:
            assert d["retained_bytes"] > 0
        assert d["nonzero_when_empty"] == 0
        assert d["nonpositive_when_present"] == 0
        assert d["state_l2"] < 3e-5
        assert max(d["gradient_l2"]) < 3e-5


def test_native_and_positive_controls():
    data = stream.sample(16, 4, True)
    cuts = list(original.cuts(16, 8, "repeated"))
    probe = torch.randn((1, 8, 1, 8, 5), generator=torch.Generator().manual_seed(623))
    for m in ("batch", "native"):
        _, pred, grad = b.step(m, data, cuts, probe)
        _, out, ref = original.step(data, cuts, probe, m, 16, 32)
        assert all(torch.equal(x, y) for x, y in zip(pred, out, strict=True))
        assert all(torch.equal(x, y) for x, y in zip(grad, ref, strict=True))
        n = b.retained(m, data, cuts)
        old, _ = original.forward_storage(data, cuts, m, 16, 32)
        assert n["live_views"] == old["live_saved_views"]
        assert n["retained_bytes"] == old["non_io_saved_storage_bytes"]


def test_cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError):
        b.require_cpu()
    with pytest.raises(ValueError):
        b.run("missing", None, None)
