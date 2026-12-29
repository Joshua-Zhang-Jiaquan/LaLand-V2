"""Check rank parity, compaction, branch isolation, mutation guards and prefix safety."""

import pytest
import torch

from architecture import lexical, archive
from lexical_cow.adapter import lookup
from lexical_cow.index import PERIOD, POSTINGS, Snapshot
from lexical_cow.replay import expected, fixture, replay
from lexical_cow.striped import PARTS, STEP, Striped


def test_trace_and_costs():
    report = replay(2 * PERIOD + 1)
    assert report["complete_tables_compared"] == 3
    assert report["serial_geometry"]["compactions"] == 2
    assert report["predicted_and_observed_snapshot_bytes"] == expected(65)["new_snapshot_bytes"]
    assert expected(16384)["native_snapshot_bytes"] == 96 << 30
    assert expected(16384)["compacted_table_bytes"] == 3 << 30


def test_collisions_distinct_pages_and_repeated_ids():
    ids = torch.zeros((2, 2, 16), dtype=torch.int32)
    ids[0, 1, :] = 1 << 17
    ids[1, :, :] = lexical.BUCKETS - 1
    state = Snapshot.empty(2)
    codes = lexical._buckets(ids).flatten(1)
    target = None
    assert torch.all(state.read(codes) == -1)
    for i in range(2 * PERIOD + 3):
        _, target = lexical._append(ids, 2 * i, target, False)
        state = state.append(ids)
        assert torch.equal(state.read(codes), target.gather(1, codes[..., None].expand(-1, -1, 3)))
        assert state.buffered == (i + 1) % PERIOD
    assert torch.equal(state.dense(), target)
    assert state.read(torch.full((2, 1), lexical.BUCKETS))[0, 0].tolist() == [133, 132, 131]


def test_import_export_and_compaction_isolate_siblings():
    data = fixture(PERIOD + 4)
    _, base = lexical._append(data[:, :6], 0, None, False)
    old = Snapshot.import_dense(base, 6)
    reference = base.clone()
    base.zero_()
    old.dense().zero_()
    assert torch.equal(old.dense(), reference)
    for i in range(3, 3 + PERIOD - 1):
        x = data[:, 2 * i : 2 * i + 2]
        old = old.append(x)
        _, reference = lexical._append(x, 2 * i, reference, False)
    assert old.buffered == PERIOD - 1
    successors = []
    for token in (257, 193):
        x = torch.full((1, 2, 16), token, dtype=torch.int32)
        _, expected_base = lexical._append(x, old.pages, reference, False)
        newer = old.append(x)
        x.fill_(0)
        assert newer.buffered == 0
        assert torch.equal(newer.dense(), expected_base)
        successors.append(newer)
    assert torch.equal(old.dense(), reference)
    assert not torch.equal(successors[0].dense(), successors[1].dense())
    assert successors[0].read(torch.tensor([[257]])).tolist()[0][0][:2] == [69, 68]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("store", [Snapshot, Striped])
@torch.inference_mode()
def test_future_mutations_and_multiblock_fallback(batch, store):
    data = fixture(100, batch)
    actual = canonical = raw = None
    start = 0
    for count in (7, 1, 1, 1, 1, 11, 1):
        pos = torch.arange(start, start + count * 2, 2)
        new = data[:, start : start + 2 * count]
        archive_now = archive.Pages.append(raw, new)
        original, canonical = lexical.lookup(new, pos, start, canonical, archive_now, batch)
        ranked, after = lookup(new, pos, start, actual, archive_now, batch, storage=store)
        assert torch.equal(original, ranked)
        assert torch.equal(canonical, after.dense())
        changed = (new + 31) % lexical.BUCKETS
        other, _ = lookup(
            changed, pos, start, actual, archive.Pages.append(raw, changed), batch, storage=store
        )
        assert torch.equal(ranked[:, 0], other[:, 0])
        # Repeated read-only calls return the same exact object and same ranking.
        read, unchanged = lookup(None, pos[:1], start, actual, raw, batch, storage=store)
        assert unchanged is actual and torch.equal(read, ranked[:, :1])
        actual, raw = after, archive_now
        start += 2 * count


def test_last_page_and_rejections():
    last = torch.zeros((1, 2, 16), dtype=torch.int32)
    base = Snapshot.empty(1)
    table = base.dense()
    prior = Snapshot.import_dense(table, 32766)
    filled = prior.append(last)
    assert filled.pages == 32768
    assert filled.read(torch.zeros((1, 1), dtype=torch.long)).tolist() == [[[32767, 32766, -1]]]
    with pytest.raises(ValueError):
        filled.append(last)
    for invalid in (last.long(), last - 1, last + lexical.BUCKETS, last[:, :1]):
        with pytest.raises(ValueError):
            base.append(invalid)
    for invalid in (-1, POSTINGS):
        with pytest.raises(ValueError):
            filled.read(torch.tensor([[invalid]]))
    with torch.enable_grad(), pytest.raises(ValueError):
        lookup(None, torch.tensor([0]), 0, None, None, 1)
    with torch.no_grad(), pytest.raises(ValueError):
        lookup(None, torch.tensor([2]), 2, filled, None, 1)


def test_compaction_matches_search_reference_with_padding():
    from lexical_cow.index import _advance, _compact, _compact_search

    # Include absent, one, two and many preceding pages and different predecessor ranks.
    state = Snapshot.empty(2)
    pages = fixture(2 * PERIOD, 2)
    for i in range(0, pages.size(1), 2):
        new = pages[:, i : i + 2]
        if i in (0, 2, 6, 62, 64, 66, 88, 126):
            delta = _advance(state._delta, new, state.pages)
            assert torch.equal(_compact(state._base, delta), _compact_search(state._base, delta))
        state = state.append(new)


def test_striped_persistent_sharing_and_maximal_valid_capacity():
    # Distinct keys, repeats, full-vocabulary hashes, and heavy skew between stripes.
    g = torch.Generator().manual_seed(207)
    ids = torch.randint(0, 19, (2, 2 * PERIOD * 3, 16), dtype=torch.int32, generator=g)
    ids[0] = torch.randint(0, lexical.BUCKETS, ids[0].shape, dtype=torch.int32, generator=g)
    prior = Striped.empty(2)
    dense = None
    for offset in range(0, ids.size(1), 2):
        new = ids[:, offset : offset + 2]
        _, dense = lexical._append(new, offset, dense, False)
        current = prior.append(new)
        remapped = [i for i in range(PARTS) if current._parts[i] is not prior._parts[i]]
        if current.phase % STEP:
            assert not remapped
        else:
            assert remapped == [(current.phase // STEP - 1) % PARTS]
            assert current.buffered <= PERIOD - STEP
            assert torch.equal(current.dense(), dense)
        assert current.buffered < PERIOD
        prior = current
    check = prior.dense()
    imported = Striped.import_dense(check, prior.pages)
    check.zero_()
    imported.dense().zero_()
    assert torch.equal(imported.dense(), dense)
    assert len({p.untyped_storage().data_ptr() for p in imported._parts}) == PARTS


def test_striped_and_snapshot_trace_identical_final_digest():
    n = PERIOD + STEP + 1
    a = replay(n)
    b = replay(n, striped=True)
    assert a["final_table_sha256"] == b["final_table_sha256"]
    assert b["serial_geometry"]["compactions"] == n // STEP
    assert expected(16384, striped=True)["compacted_table_bytes"] == 3 << 30
