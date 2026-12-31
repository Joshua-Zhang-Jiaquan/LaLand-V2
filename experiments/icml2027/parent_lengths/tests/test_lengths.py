from array import array
from types import SimpleNamespace
import numpy as np
import pytest

from parent_lengths import collect, describe, lookup, validate_source, scan


def test_full_and_strict_threshold_capacity():
    x = describe(np.array([0, 262144, 262400, 262401, 524288]))
    assert x["sources_with_256_after_262144"] == 2
    assert x["disjoint_256_after_262144"] == 1 + 1023
    assert x["members"] == 4
    assert x["windows"]["524288"] == dict(members=1, complete=1, capacity=524288)
    assert x["windows"]["262144"]["complete"] == 5


def test_only_ordinary_sources_selected():
    entry = dict(
        task="plain",
        domain="qa",
        answers=[],
        annotations=[],
        members=[dict(source="qa_example", doc="2-1", take=16384)],
    )
    info = dict(width=16384, dev=None, count=2, tasks=dict(plain=1, linked=1))
    groups = {}
    assert collect(groups, [entry, dict(task="linked")], info) == 1
    assert groups[2][1].tolist() == [1, 16384, 7]
    with pytest.raises(ValueError, match="packet"):
        collect({}, [], dict(info, dev="yes"))


def test_join_matches_the_exact_offset_and_internal_length():
    a = array("Q", [60, 1024, 0, 20, 100, 1])
    labels, take, full, last = lookup(a, np.array([60, 20]), np.array([1024, 1050]))
    assert labels.tolist() == [0, 0] and last.tolist() == [0, 1]
    assert (full - take).tolist() == [0, 950]
    for offsets, lengths, msg in [
        ([60, 20], [1025, 1050], "truncation"),
        ([20, 20], [1024, 1050], "ambiguous"),
        ([60, 21], [1024, 1050], "missing"),
    ]:
        with pytest.raises(ValueError, match=msg):
            lookup(a, np.array(offsets), np.array(lengths))
    with pytest.raises(ValueError, match="duplicate"):
        lookup(a + a, np.array([60, 20]), np.array([1024, 1050]))


def test_group_checks_precede_any_column_read():
    def stats(x):
        return SimpleNamespace(has_min_max=True, min=x, max=x)

    fields = [stats("a"), None, stats(1024), stats(0), stats("s")]
    meta = SimpleNamespace(column=lambda j: SimpleNamespace(statistics=fields[j]))
    validate_source(meta, "s")
    hit = []
    db = SimpleNamespace(
        num_row_groups=1,
        schema=SimpleNamespace(
            names=["unit_dir", "offset", "length", "n_target", "source"]
        ),
        metadata=SimpleNamespace(row_group=lambda i: meta),
        read_row_group=lambda *a, **k: hit.append(a),
    )
    for target, source in ((1, "s"), (0, "other")):
        fields[3] = stats(target)
        with pytest.raises(ValueError, match="admission"):
            scan(db, {0: (source, array("Q", [1, 100, 1]))})
    assert not hit


def test_widest_first_keeps_one_window_per_record():
    from parent_lengths import TARGETS
    from parent_lengths.allocation import maximum

    slots = dict.fromkeys(TARGETS, 3)
    eligible = dict(zip(TARGETS, (8, 7, 4, 3), strict=True))
    out = maximum(slots, eligible)
    assert [out[str(k)]["distinct_rows"] for k in TARGETS] == [1, 3, 1, 3]
    assert sum(row["distinct_rows"] for row in out.values()) == 8
    with pytest.raises(ValueError, match="non-nested"):
        maximum(slots, {**eligible, 262144: 1})
