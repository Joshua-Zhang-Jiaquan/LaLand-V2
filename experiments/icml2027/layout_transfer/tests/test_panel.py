"""Paired layout checks. No corpus inputs."""

from collections import Counter
from hashlib import sha256

import numpy as np
import pytest

from layout_transfer import panel as p


def test_locked_families_are_balanced_unique_and_have_no_absent_target():
    assert sha256(p.MANIFEST.read_bytes()).hexdigest() == p.PIN
    assert p.registered()["trials"] == 5040
    seen = set()
    for family in p.families():
        assert len(family) == 315
        assert Counter((y.condition, y.offset, y.shift) for _, y in family) == Counter(p.DESIGN)
        for x, y in family:
            assert x.dtype == np.dtype("<i4") and x.shape == (4064,)
            seen.add(sha256(x.tobytes()).digest())
            positions = x.reshape(-1, p.PAGE)
            q = positions[-1, 8 - y.shift : 16 - y.shift]
            assert len(q) == 8 and not set(q).intersection(y.answer)
            if y.condition in p.MISSING:
                assert not y.required and not set(y.answer).intersection(x)
                assert set(y.removed_foil).issubset(x)
                continue
            reply = positions[y.required[-1], y.offset : y.offset + 12]
            assert tuple(reply[-4:]) == y.answer
            if y.condition == "indirect":
                anchor = positions[y.required[0]]
                np.testing.assert_array_equal(q, anchor[:8])
                np.testing.assert_array_equal(anchor[8:], reply[:8])
            else:
                np.testing.assert_array_equal(q, reply[:8])
            if y.old:
                old_positions = np.flatnonzero(x == y.old[0])
                assert len(old_positions) == 1
                start = int(old_positions[0]) - 8
                assert start // p.PAGE < y.required[-1]
                np.testing.assert_array_equal(x[start : start + 8], q)
                assert tuple(x[start + 8 : start + 12]) == y.old
    assert len(seen) == 5040


def test_permutations_preserve_page_contents_and_query_changes_only_recency():
    rows = {(r.condition, r.offset, r.shift): x.reshape(-1, p.PAGE) for x, r in p._family(3)}
    for c, o, q in p.DESIGN:
        x = rows[c, o, q]
        np.testing.assert_array_equal(x[:-1], rows[c, o, 0][:-1])
        np.testing.assert_array_equal(np.sort(x, axis=-1), np.sort(rows[c, 0, 0], axis=-1))
        for a, b in (
            ("direct", "missing"),
            ("rival", "missing_rival"),
            ("revision", "stale_first"),
            ("direct", "rival"),
        ):
            changed = rows[a, o, q] != rows[b, o, q]
            assert changed.any(axis=1).sum() == 1
            assert not changed[-1].any()


def test_changed_registration_fails_before_reader(monkeypatch):
    from layout_transfer import evaluate

    monkeypatch.setattr(p, "PIN", "0" * 64)
    with pytest.raises(ValueError, match="manifest"):
        evaluate(lambda _: pytest.fail("reader invoked early"), baseline="first")


def test_changed_case_rejected_before_reader(monkeypatch):
    from layout_transfer import evaluate

    original = p._family

    def altered(i):
        for x, y in original(i):
            x[0] ^= 1
            yield x, y

    monkeypatch.setattr(p, "_family", altered)
    with pytest.raises(ValueError, match="family"):
        evaluate(lambda _: pytest.fail("reader invoked early"), baseline="first")
