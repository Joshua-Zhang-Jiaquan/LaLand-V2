"""Small generated CPU controls and short trajectories. No checkpoint or serving claim."""

from collections import Counter

import pytest
import torch

from architecture.archive import Pages
from controls import Control, meter, network, preset
from evaluation import inference
from replica_serving import Reader, storage


FAMILIES = ("dense", "sparse", "hybrid")


def example(family, capacity=96):
    assert torch.get_num_threads() == 1
    cfg = preset("tiny", family, max_seq=capacity, layers=2)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(581)
        model = Control(cfg).eval()
        ids = torch.randint(cfg.text_vocab, (2, capacity))
    return model, Reader(model, capacity), ids


def same(native, observed):
    if type(observed) is storage.Span:
        native = native.dense() if type(native) is Pages else native
        observed = observed._prefix()
    if torch.is_tensor(native):
        assert native.dtype == observed.dtype and native.shape == observed.shape
        assert torch.equal(
            native.contiguous().reshape(-1).view(torch.uint8),
            observed.contiguous().reshape(-1).view(torch.uint8),
        )
    elif isinstance(native, tuple):
        for a, b in zip(native, observed, strict=True):
            same(a, b)
    elif isinstance(native, dict):
        assert native.keys() == observed.keys()
        for k in native:
            same(native[k], observed[k])
    else:
        assert native == observed


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("bf16", [False, True])
def test_partial_and_complete_native_states(family, bf16):
    base, reader, ids = example(family)
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False),
    ):
        start = 0
        native = state = None
        for end in (1, 15, 16, 31, 32, 33, 65, 96):
            left, right = {}, {}
            x = ids[:, start:end]
            h, native = base.hidden_causal(x, native, diagnostics=left)
            actual, state = reader.hidden_causal(x, state, diagnostics=right)
            same(h, actual)
            same(left, right)
            same(native, network.State(*state[:5]))
            if end < 96:
                same(base.predict(native, generate=False), reader.predict(state, generate=False))
            start = end
        assert reader.counts["allocations"] == 2 * base.cfg.layers
        assert reader.counts["written_bytes"] == reader.counts["allocated_bytes"]
        assert reader.counts["committed_tokens"] == ids.numel()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("bf16", [False, True])
def test_full_then_independent_served_and_metered(family, bf16):
    base, reader, ids = example(family)
    b, n = ids.shape
    c = base.cfg
    unit = 2 * c.layers * c.kv_heads * c.dh * b * (2 if bf16 else 4)
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False),
    ):
        full = reader.commit(ids)
        same(base.commit(ids), network.State(*full[:5]))
        assert reader.counts["allocated_bytes"] == n * unit
        prompt = ids[:, :61]
        seeds = (521, 735)
        ctx = inference.prefill(base, prompt, seeds)
        target = inference.generate(base, ctx, n - 61)
        for recorded in (False, True):
            stats = {}
            m = meter.instrument(reader, stats).eval() if recorded else reader
            other = inference.prefill(m, prompt, seeds)
            assert other.state.layers[0].keys.data is not full.layers[0].keys.data
            kv = tuple((s.keys, s.values) for s in other.state.layers)
            assert meter._bytes(kv, kv) == {"host": n * unit, "device": 0}
            if recorded:
                assert stats["kv_host_bytes"] == n * unit
            assert inference.generate(m, other, n - 61) == target
            if recorded:
                assert stats["committed_tokens"] == ids.numel()
                assert stats["kv_device_bytes"] == 0
                extra = 0 if family == "dense" else 31
                assert stats["kv_host_bytes"] == (n + extra) * unit
                assert stats["state_host_bytes"] >= stats["kv_host_bytes"]
                if family != "dense":
                    assert stats["inserted_pages"] == b * n // 16
                    assert stats["index_host_bytes"] > 0
        assert reader.counts["requests"] == 3
        assert reader.counts["allocated_bytes"] == reader.counts["written_bytes"] == 3 * n * unit


@pytest.mark.parametrize("family", FAMILIES)
def test_foreign_fork_stale_and_invalid_inputs_do_not_append(family):
    base, reader, ids = example(family)
    other = Reader(base, 96)
    a = reader.commit(ids[:, :13])
    b = reader.commit(ids[:, 13:15], a)
    before = reader.counts.copy()
    with pytest.raises(ValueError, match="foreign"):
        other.commit(ids[:, :1], b)
    with pytest.raises(ValueError, match="stale"):
        reader.commit(ids[:, :1], a)
    with pytest.raises(ValueError, match="fork"):
        reader.commit(ids[:, :1], b._replace(length=15))
    with pytest.raises(ValueError, match="capacity"):
        reader.commit(ids, b)
    with pytest.raises(ValueError, match="rows"):
        reader.commit(ids[:1, :1], b)
    with pytest.raises(ValueError, match="rows"):
        reader.predict(b, prefix=ids[0, :1])
    with pytest.raises(ValueError, match="mode"):
        reader.predict(b, prefix=ids[:, :1], generate=False, return_state=True)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="precision"):
        reader.commit(ids[:, :1], b)
    assert reader.counts == before
    now = reader.commit(ids[:, 15:32], b)
    assert now.length == 32
    before = reader.counts.copy()
    last = now.layers[-1].values
    last.frontier.length -= 1
    with pytest.raises(ValueError, match="stale"):
        reader.commit(ids[:, 32:64], now)
    assert reader.counts == before
    last.frontier.length += 1
    assert reader.commit(ids[:, 32:], now).length == 96


def test_native_cut_and_preflight():
    # Exercise the actual 4096 cut with one tiny sparse layer and no dense score matrix.
    assert torch.get_num_threads() == 1
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(53)
        base = Control(preset("tiny", "sparse", layers=1, max_seq=4128)).eval()
    reader = Reader(base, 4128)
    ids = (torch.arange(4097) % base.cfg.text_vocab)[None]
    invalid = ids.clone()
    invalid[0, -1] = base.cfg.mask_id
    with pytest.raises(ValueError, match="clean IDs"):
        reader.commit(invalid)
    assert not reader.counts
    result = reader.commit(ids)
    assert reader.counts["segments"] == 2 and result.length == 4097
    same(base.commit(ids), network.State(*result[:5]))


def test_storage_visibility_and_frontier():
    counts = Counter()
    x = torch.arange(64, dtype=torch.float32).reshape(1, 2, 1, 16, 2)
    with torch.inference_mode():
        initial = storage.append(None, x, 1, 4, counts)
        initial.data[:, 2:].fill_(float("nan"))
    with torch.no_grad():
        final = storage.append(initial, x + 3, 1, 4, counts)
        assert initial.data is final.data
        assert not initial.token_read(torch.tensor([[[2, 3]]])).count_nonzero()
        same(x + 3, final._prefix()[:, 2:])
        before = counts.copy()
        with pytest.raises(ValueError, match="stale"):
            storage.append(initial, x, 1, 4, counts)
        with pytest.raises(ValueError, match="capacity"):
            storage.append(final, x, 1, 4, counts)
        assert counts == before
        same(x, initial._prefix())


def test_model_limits_and_weight_identity():
    base, reader, x = example("dense")
    for bad in (True, 0, 31, 128):
        with pytest.raises(ValueError):
            Reader(base, bad)
    with pytest.raises(ValueError):
        reader.hidden_causal(x)
    with pytest.raises(ValueError):
        Reader(base.train(), 96)
    base.eval()
    state = reader.commit(x[:, :32])
    with torch.no_grad():
        base.table.weight.add_(1)
    with pytest.raises(ValueError, match="changed"):
        reader.commit(x[:, 32:], state)


@pytest.mark.parametrize("family", ("sparse", "hybrid"))
def test_sixteen_k_four_native_prefill_cuts(family):
    """Compare complete two-row histories after four 4096-position appends."""
    assert torch.get_num_threads() == 1
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(223)
        cfg = preset("tiny", family, layers=1, d_model=16, n_heads=2, kv_heads=1, ffn=32)
        base = Control(cfg).eval()
        ids = torch.randint(cfg.text_vocab, (2, 16384))
    reader = Reader(base, 16384)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        expected = base.commit(ids)
        observed = reader.commit(ids)
        same(expected, network.State(*observed[:5]))
    assert reader.counts["segments"] == 4 and reader.counts["allocations"] == 2
    assert reader.counts["written_bytes"] == 2 * 2 * 16384 * 8 * 2
