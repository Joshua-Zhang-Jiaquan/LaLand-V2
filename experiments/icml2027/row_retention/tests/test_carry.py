"""Generated CPU metadata checks. No numerical model weights or input data."""

import json

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from architecture import Model, lexical, preset
from architecture.archive import Pages
from architecture.network import Carry
from row_retention.carry import Inspection, _widths
from selective_replay import meta


def _config(decoder="ar"):
    return preset(
        "tiny",
        decoder=decoder,
        hierarchy=decoder == "diffusion",
        ce_chunk=13,
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        refinement="deterministic",
        rounds=2,
    )


def _row(decoder, pieces, schedule):
    cfg = _config(decoder)
    witness = Inspection(cfg, 64, pieces)

    class Base(meta._Native):
        prepare = witness.prepare

    # Preserve the original zero-argument super() in the head and the policy.
    class Treatment(meta._Treatment, Base):
        pass

    with torch.random.fork_rng(devices=[]), FakeTensorMode(allow_fallback_kernels=False):
        model = Base(cfg) if schedule == "native" else Treatment(cfg)
        model.schedule = schedule
        trace = meta._Trace(model, 64, 64 if decoder == "ar" else 32)
        ids = torch.zeros(1, 64 * pieces, dtype=torch.long)
        mask = torch.zeros(1, 2 * pieces, 32, dtype=torch.bool)
        times = torch.ones(1, 2 * pieces, dtype=torch.long)
        if decoder == "diffusion":
            mask[:, :, ::2] = True
            times.fill_(2)
            weight = mask.float() * 2
        else:
            weight = torch.ones_like(mask, dtype=torch.float32)
        with trace:
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                result = model(ids, mask, times, weight, segment=64, group=16, ck=True)
                loss = sum(x.sum() for x in result)
            witness.finish_forward()
            trace.measure("after_forward")
            loss.backward()
        return witness.report(), dict(
            matrix_flops=trace.mm,
            dispatch_events=trace.events,
            storage_samples=trace.samples,
            sampled_peak_bytes=trace.high,
            sampled_peak_operator=trace.kind,
        )


def test_no_global_rebind_or_sampling_drift():
    before = Model.prepare, lexical.lookup, lexical._require
    original = meta.sample("diffusion", "native", size="tiny")
    row, trace = _row("diffusion", 1, "native")
    assert before == (Model.prepare, lexical.lookup, lexical._require)
    assert trace == {key: original[key] for key in trace}
    assert row["forward"] == row["backward"] == [0]
    assert row["forward_chunks"] == [[4]]


def test_flat_treatment_reverses_offsets_and_charges_final_archive_once():
    row, _ = _row("ar", 4, "both")
    assert json.loads(json.dumps(row, allow_nan=False)) == row
    assert row == dict(
        forward=[0, 64, 128, 192],
        backward=[192, 128, 64, 0],
        forward_chunks=[[4], [8], [8, 4], [16]],
        kv_bytes=2 * 256 * 2 * 8 * 2,
        raw_bytes=256 * 4,
        index_bytes=2**19 * 3 * 4,
    )


def test_dyadic_widths_for_each_append():
    chunks = []
    for n in range(1, 17):
        width = 256
        while chunks and chunks[-1] == width:
            width += chunks.pop()
        chunks.append(width)
        assert _widths(n * 4096, 4096) == tuple(chunks)


def test_missing_history_invalid_split_and_shape_only_replacement():
    witness = Inspection(_config(), 64, 4)
    with FakeTensorMode(allow_fallback_kernels=False):

        def pages(dtype, *tail):
            return Pages(tuple(torch.empty(1, n, *tail, dtype=dtype) for n in (8, 4)))

        state = torch.empty(1, 1, 2, 16, 9)
        carry = Carry(
            (),
            torch.empty(1, 1, 32, dtype=torch.bfloat16),
            state,
            state,
            pages(torch.bfloat16, 2, 16, 8),
            pages(torch.bfloat16, 2, 16, 8),
            pages(torch.bfloat16, 0),
            None,
            torch.empty(1, 2**19, 3, dtype=torch.int32),
            None,
            None,
            None,
            pages(torch.int32, 16),
        )
        identity, sizes = witness._state(carry, 192)
        assert sizes == (2 * 192 * 2 * 8 * 2, 192 * 4, 2**19 * 3 * 4)
        assert all(type(x) is int for x in identity)
        with pytest.raises(ValueError, match="fresh"):
            witness._begin(carry)
        for wrong in (
            None,
            carry._replace(index=None),
            carry._replace(full=state.double()),
            carry._replace(copy_ids=Pages(carry.copy_ids.chunks, 4)),
            carry._replace(keys=Pages(tuple(reversed(carry.keys.chunks)))),
            carry._replace(values=Pages((torch.cat(carry.values.chunks, 1),))),
        ):
            with pytest.raises(ValueError):
                witness._state(wrong, 192)
        witness._forward = [0, 64, 128]
        witness._previous = identity
        with pytest.raises(ValueError, match="replaced"):
            witness._begin(carry._replace(index=carry.index.clone()))


def test_reject_missing_visits_and_wrong_shape():
    for args in ((True, 1), (64, True), (64, 2), (4096, 4)):
        with pytest.raises(ValueError):
            Inspection(_config(), *args)
    witness = Inspection(_config(), 64, 1)
    with pytest.raises(ValueError, match="forward"):
        witness.finish_forward()
    with pytest.raises(ValueError, match="reverse"):
        witness.report()
