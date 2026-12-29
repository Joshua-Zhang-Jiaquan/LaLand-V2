"""Storage identities and visible data on tiny synthetic inputs only."""

from collections import Counter

import pytest
import torch
from controls import Control, preset

from resident_cache import Reader
from resident_cache.storage import append


def source(family="dense"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(512)
        return Control(preset("tiny", family, layers=2)).eval()


@pytest.mark.parametrize("family", ["dense", "sparse", "hybrid"])
def test_growth_and_branches(family):
    m = source(family)
    reader = Reader(m, capacity=128)
    ids = (torch.arange(256) % m.cfg.text_vocab).view(2, -1)
    row = 2 * m.cfg.layers * m.cfg.kv_heads * m.cfg.dh * 2 * 4
    s = reader.commit(ids[:, :32])
    first = reader.export(s)
    s2 = reader.commit(ids[:, 32:64], s)
    s3 = reader.commit(ids[:, 64:96], s2)
    assert reader.counts == dict(allocations=4, allocated_bytes=128 * row, written_bytes=96 * row)
    a, b, c = (x.layers[0].keys for x in (s, s2, s3))
    assert a._buffer is b._buffer is c._buffer
    branch = reader.commit(ids[:, 32:96].flip(1), s)
    assert a._buffer is not branch.layers[0].keys._buffer
    assert reader.counts == dict(
        allocations=8,
        allocated_bytes=256 * row,
        written_bytes=160 * row,
        forks=4,
        fork_bytes=32 * row,
    )
    torch.testing.assert_close(first.last, reader.export(s).last, atol=0, rtol=0)
    old = reader.export(s).layers[0]

    def keys(layer):
        return layer.keys if family == "dense" else layer.keys.dense()

    assert torch.equal(keys(old), keys(first.layers[0]))
    old_value = keys(old)
    old_value.fill_(0)
    assert torch.equal(keys(reader.export(s).layers[0]), keys(first.layers[0]))
    assert not torch.equal(reader.export(s3).last, reader.export(branch).last)
    reader.commit(ids[:, 96:], s3)
    assert reader.counts["forks"] == 4
    assert reader.counts["written_bytes"] == 192 * row
    with pytest.raises(ValueError, match="capacity"):
        reader.commit(ids[:, :33], s3)


def test_unwritten_pages_are_invisible():
    x = torch.arange(64, dtype=torch.float32).reshape(1, 2, 1, 16, 2)
    with torch.no_grad():
        first = append(None, x, 1, 8, Counter())
        first._buffer.data[:, 2:].fill_(float("nan"))
        second = append(first, x + 11, 1, 8, Counter())
        got = first.token_read(torch.tensor([[[1, 2, 3, -1]]]))
        assert torch.equal(got[:, :, :, :16], x[:, 1:2])
        assert not got[:, :, :, 16:].count_nonzero()
        assert torch.equal(second.token_read(torch.tensor([[[2]]])), (x + 11)[:, :1])
        with pytest.raises(ValueError, match="capacity"):
            append(second, x.repeat(1, 3, 1, 1, 1), 1, 8, Counter())


def test_mutations_and_foreign_cache():
    x = torch.arange(32)[None]
    m = source("hybrid")
    reader = Reader(m, capacity=96)
    with torch.inference_mode():
        a = reader.commit(x[:, :7])
        b = reader.commit(x[:, 7:], a)
    reader.commit(x, b)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="precision"):
        reader.commit(x, a)
    other = Reader(m, capacity=96)
    with pytest.raises(ValueError, match="foreign"):
        other.predict(a, generate=False)
    with pytest.raises(ValueError, match="foreign"):
        reader.commit(x, m.commit(x))
    with torch.no_grad():
        m.table.weight[0, 0] += 1
    with pytest.raises(ValueError, match="changed"):
        reader.commit(x)
    with pytest.raises(ValueError, match="changed"), torch.no_grad():
        reader.hidden_causal(x, b)


def test_configuration_checks():
    x = torch.zeros((1, 32), dtype=torch.long)
    for family in ("window", "linear"):
        with pytest.raises(ValueError):
            Reader(source(family), capacity=32)
    m = source()
    for capacity in (True, 0, 1, 16, 16385):
        with pytest.raises(ValueError):
            Reader(m, capacity=capacity)
    reader = Reader(m, capacity=32)
    with pytest.raises(ValueError):
        reader.hidden_causal(x)
    s = reader.commit(x)
    with pytest.raises(ValueError, match="capacity"):
        reader.predict(s, generate=False)
    with pytest.raises(ValueError):
        reader.commit(x + m.cfg.text_vocab)
    with pytest.raises(ValueError):
        Reader(m.train(), capacity=32)
