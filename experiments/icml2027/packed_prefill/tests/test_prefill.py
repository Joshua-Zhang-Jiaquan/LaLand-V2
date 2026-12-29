"""CPU-only native-path comparison and failure cases using generated tiny weights."""

from contextlib import nullcontext

import pytest
import torch

from architecture import build_model, preset
from packed_prefill import prefill
from packed_prefill.layout import estimate
from packed_prefill.reader import _PrivatePrior


def model(**options):
    config = dict(retrieval="lexical", supervision="none", copy_dim=64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(194)
        return build_model(preset("tiny", **(config | options))).eval()


def same(left, right):
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape
        if left.numel():
            assert torch.equal(
                left.flatten().contiguous().view(torch.uint8),
                right.flatten().contiguous().view(torch.uint8),
            )
    elif isinstance(left, tuple):
        for a, b in zip(left, right, strict=True):
            same(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("bf16", [False, True])
def test_mixed_groups_and_native_read(bf16):
    m = model()
    x = torch.arange(8224).view(1, -1) % 47
    x[:, 4080:4128] = 0
    x[:, -32:] = x[:, :32].clone()
    precision = torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)
    versions = [v._version for v in m.parameters()]
    start_rng = torch.random.get_rng_state()
    with torch.inference_mode(), precision if bf16 else nullcontext():
        expected = m.commit(x, seeds=(71,))
        actual, counts = prefill(m, x, seeds=(71,))
        same(expected, actual)
        assert counts == estimate(8224, 1, 2, 8, 2 if bf16 else 4)
        assert counts["index_reuses"] == 2
        assert counts["chunks"] == 2
        same(m.predict(expected, generate=False), m.predict(actual, generate=False))
        same(expected, actual)
    assert torch.equal(torch.random.get_rng_state(), start_rng)
    assert versions == [v._version for v in m.parameters()]


def test_prefix_and_input_remain_independent():
    m = model()
    ids = torch.arange(2 * 128).reshape(2, 128) % 67
    x = ids[:, :96]
    original = x.clone()
    a, _ = prefill(m, x, seeds=(1, 2))
    assert torch.equal(original, x)
    x.zero_()
    b, _ = prefill(m, x)
    assert a.index.data_ptr() != b.index.data_ptr()
    assert a.keys.chunks[0].data_ptr() != b.keys.chunks[0].data_ptr()
    reference = m.commit(original)
    same(a, reference)
    tail = ids[:, 96:]
    same(m.commit(tail, a), m.commit(tail, reference))
    same(a, reference)


def test_one_use_transfer_after_a_distinct_read():
    table = torch.arange(15, dtype=torch.int32).view(1, 5, 3)
    lease = _PrivatePrior(table)
    with pytest.raises(ValueError, match="transfer"):
        lease.clone()
    indices = torch.tensor([[[1, 1], [1, 1], [4, 4]]])
    old = lease.gather(1, indices)
    expected = table.gather(1, indices)
    out = lease.clone()
    assert out is table
    out.fill_(-1)
    assert torch.equal(old, expected)
    with pytest.raises(ValueError, match="transfer"):
        lease.clone()
    with pytest.raises(ValueError, match="read"):
        lease.gather(1, indices)


@pytest.mark.parametrize(
    "options",
    [
        dict(memory="gated"),
        dict(refinement="deterministic", location="persistent"),
        dict(decoder="ar"),
        dict(hierarchy=False),
        dict(retrieval="indexed"),
        dict(copy_dim=0),
    ],
)
def test_reject_other_paths(options):
    with pytest.raises(ValueError, match="S17"):
        prefill(model(**options), torch.zeros(1, 32, dtype=torch.long))


def test_no_training_hooks_or_invalid_prefix():
    m = model()
    ids = torch.zeros(1, 32, dtype=torch.long)
    with pytest.raises(ValueError, match="eval"):
        prefill(m.train(), ids)
    m.eval()
    seen = []
    handle = m.write_kv.register_forward_hook(lambda *_: seen.append(True))
    try:
        with pytest.raises(ValueError, match="hooks"):
            prefill(m, ids)
    finally:
        handle.remove()
    assert not seen
    for bad in (ids[0], ids.float(), ids[:, :-1], ids[:, :0], ids - 1, ids + m.cfg.mask_id):
        with pytest.raises(ValueError):
            prefill(m, bad)
    with pytest.raises(ValueError, match="seed"):
        prefill(m, ids, seeds=(1, 2))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        with pytest.raises(ValueError, match="uncached"):
            prefill(m, ids)
    same(m.commit(ids), prefill(m, ids)[0])
