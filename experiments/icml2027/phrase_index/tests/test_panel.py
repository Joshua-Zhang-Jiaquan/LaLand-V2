"""Synthetic-only integrity tests for the fixed prefix triples."""

from dataclasses import asdict, replace
from hashlib import sha256
import json

import numpy as np
import pytest

from layout_transfer import panel as original
from phrase_index import panel


@pytest.fixture(scope="module")
def pins():
    return panel.commitments()


def _reference_fill(i, family):
    # Independent complement via set difference, including labels on missing layouts.
    all_ids = []
    for (short, _, _), y in family:
        all_ids.extend((short, np.array(y.answer + y.old + y.removed_foil, dtype=np.int32)))
    used = np.unique(np.concatenate(all_ids))
    free = np.setdiff1d(np.arange(248070), used, assume_unique=True)
    rng = np.random.default_rng([20261230, i, 768])
    return rng.choice(free, size=12288, replace=False)


def _check_family(i, family, pinned, short_pin):
    assert type(family) is list and len(family) == 315
    assert original._fingerprint((arrays[0], y) for arrays, y in family) == short_pin
    inserts = [x[4048:-16] for x in family[0][0][1:]]
    if i in (0, 15):
        np.testing.assert_array_equal(inserts[0], _reference_fill(i, family))
    neutral, crowded = inserts
    assert len(np.unique(neutral)) == 12288
    changed = np.flatnonzero(neutral != crowded)
    assert changed.tolist() == [p * 16 + j for p in (740, 741, 757, 758) for j in range(7)]
    shift = family[0][1].shift
    key = family[0][0][0][-16:][8 - shift : 16 - shift]
    assert not np.isin(neutral, key).any()
    assert np.array_equal(crowded[changed], np.r_[key[:-1], key[1:], key[:-1], key[1:]])
    windows = np.lib.stride_tricks.sliding_window_view(crowded, 8)
    assert not (windows == key).all(1).any()
    for a, b in zip(key[:-1], key[1:], strict=True):
        assert np.count_nonzero((crowded[:-1] == a) & (crowded[1:] == b)) >= 2

    h = sha256()
    for arrays, y in family:
        assert type(arrays) is tuple and len(arrays) == 3 and type(y) is original.Label
        short, neutral, crowded = arrays
        for view, length in zip(arrays, (4064, 16352, 16352), strict=True):
            assert view.shape == (length,) and view.dtype == np.dtype("<i4")
            assert not view.flags.writeable and type(view.base) is bytes
            h.update(view.tobytes())
        h.update(json.dumps(asdict(y), sort_keys=True, separators=(",", ":")).encode())
        assert np.array_equal(short[-16:][8 - y.shift : 16 - y.shift], key)
        for long, fill in zip((neutral, crowded), inserts, strict=True):
            assert np.array_equal(long[:4048], short[:4048])
            assert np.array_equal(long[4048:-16], fill)
            assert np.array_equal(long[-16:], short[-16:])
    assert h.hexdigest() == pinned


def test_exact_digests_registered_order_and_immutable_inputs(pins):
    assert len(pins) == len(set(pins)) == 16
    short = json.loads(original.MANIFEST.read_bytes())["commitments"]
    count = 0
    for i, family in enumerate(panel.families(pins)):
        _check_family(i, family, pins[i], short[i])
        for view in family[0][0]:
            with pytest.raises(ValueError):
                view.flags.writeable = True
        count += len(family)
        del family
    assert count == 5040


def test_preflight_rejects_missing_duplicate_and_wrong_last_digest(pins):
    for changed in (None, pins[:-1], pins[:-1] + [pins[0]], pins[:-1] + ["A" * 64]):
        with pytest.raises(ValueError, match="commitments"):
            next(panel.families(changed))
    # A failure in the final family must prevent even the first release.
    with pytest.raises(ValueError, match="unregistered"):
        next(panel.families(pins[:-1] + ["0" * 64]))


def test_recheck_after_preflight_and_frozen_source(monkeypatch, pins):
    # Simulate a change after a completed preflight. The materialized rows need a fresh check.
    monkeypatch.setattr(panel, "_digests", lambda _: pins)
    monkeypatch.setattr(panel, "_build", lambda *args: ("0" * 64, []))
    with pytest.raises(ValueError, match="after preflight"):
        next(panel.families(pins))
    monkeypatch.setattr(original, "PIN", "0" * 64)
    with pytest.raises(ValueError, match="manifest"):
        panel.commitments()


def test_no_answer_overlap_or_extra_crowding():
    cases = list(original._family(7))
    occupied, key = panel._audit(7, cases)
    neutral, crowded = panel._insertions(7, occupied, key)
    panel._verify(occupied, key, neutral, crowded)
    for role in ("answer", "old", "removed_foil"):
        value = next(getattr(y, role)[0] for _, y in cases if getattr(y, role))
        assert occupied[value]
        bad = neutral.copy()
        bad[0] = value
        with pytest.raises(ValueError, match="contaminated"):
            panel._verify(occupied, key, bad, crowded)
    bad = neutral.copy()
    bad[0] = bad[1]
    with pytest.raises(ValueError, match="nonunique"):
        panel._verify(occupied, key, bad, crowded)
    for pos in (0, 740 * 16 + 7, 758 * 16 + 6):
        bad = crowded.copy()
        bad[pos] = key[0]
        with pytest.raises(ValueError, match="partial-match"):
            panel._verify(occupied, key, neutral, bad)


def test_semantic_checks_reject_wrong_support_missing_leak_and_shift():
    cases = list(original._family(2))
    with pytest.raises(ValueError, match="incomplete"):
        panel._audit(2, cases[:-1] + [cases[0]])
    for condition in ("direct", "revision", "indirect", "missing", "missing_rival"):
        j = next(i for i, (_, y) in enumerate(cases) if y.condition == condition)
        x, y = cases[j]
        bad = x.copy()
        if condition in original.MISSING:
            bad[0] = y.answer[0]
        elif condition == "indirect":
            bad[16 * y.required[0] + 8] = y.answer[0]
        elif condition == "revision":
            bad[bad == y.old[0]] = y.answer[0]
        else:
            bad[-8 - y.shift] = y.answer[0]
        altered = list(cases)
        altered[j] = bad, y
        with pytest.raises(ValueError):
            panel._audit(2, altered)
        altered[j] = x, replace(y, required=(0, 1, 2))
        with pytest.raises(ValueError):
            panel._audit(2, altered)
