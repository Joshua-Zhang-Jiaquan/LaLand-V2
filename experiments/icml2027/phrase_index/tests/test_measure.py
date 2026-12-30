"""No private data, model inference or scheduler."""

from types import SimpleNamespace

import numpy as np
import pytest

from layout_transfer.panel import Label
from phrase_index import measure as m, reader as r


def make(*, ids=(20, 21, 22, 23), both=True, accept=True):
    route = SimpleNamespace(
        lexical=(7, 3),
        protected=(7, 9),
        bridge=(7, 9),
        candidates=(3, 7),
        work={key: 0 for key in r.METERS},
    )
    return r.Read(route, both, ids, accept)


def test_indirect_support_and_joint():
    label = Label("indirect", 0, 4, (20, 21, 22, 23), (7, 9), (), ())
    for accept in (True, False):
        outcome = m.measure(label, make(accept=accept))
        assert outcome["joint"] == outcome["bank_changed"] == outcome["accepted_exact"] == accept
        assert outcome["lexical"] == outcome["nominated"] == 0
        assert (
            outcome["reply_second"] == outcome["address_exact"] == outcome["support_complete"] == 1
        )
    d = m.measure(label, make(ids=(-1,) * 4, both=False, accept=False))
    assert d["abstain"] == d["discarded_support"] == 1
    assert d["wrong_address"] == d["accepted"] == 0


def test_missing_partial_and_stale():
    label = Label("missing", 2, 3, (80, 81, 82, 83), (), (), (20, 21, 22, 23))
    assert m.measure(label, make())["unsupported_accepted"] == 1
    assert m.measure(label, make(accept=False))["foil_address"] == 1
    assert m.measure(label, make(ids=(20, 21, 22, -1), accept=False))["partial"] == 1
    with pytest.raises(ValueError, match="ineligible"):
        m.measure(label, make(ids=(20, 21, -1, -1)))
    with pytest.raises(ValueError, match="hidden"):
        m.measure(label, make(ids=label.answer))
    stale = Label("revision", 2, 3, (80, 81, 82, 83), (9,), (20, 21, 22, 23), ())
    result = m.measure(stale, make())
    assert result["stale_accepted"] == result["stale_address"] == result["accepted_wrong"] == 1
    assert result["address_exact"] == 0


def test_primary_draws_and_unit():
    a = np.zeros((16, 45), dtype=np.int64)
    b = a.copy()
    a[:3, :] = 1
    b[3:, :] = 1
    t = m.primary(a, b)
    assert t["n"] == 720 and t["gains"] == 585 and t["losses"] == 135
    assert t["delta"] == 10 / 16
    assert t["ci95"][0] < t["delta"] < t["ci95"][1] <= 1
    assert all(x * 8 == round(x * 8) for x in t["ci95"])
    with pytest.raises(ValueError):
        m.primary(a[1:], b[1:])
    with pytest.raises(ValueError):
        m.paired(a, b + 1)


def test_original_by_layout_mandatory():
    reference = m.pinned()
    old = reference["methods"]["protected_selected"]["conditions"]
    current = m.new_table()
    for k, v in old.items():
        for name, grid in v["by_layout"].items():
            current[k]["short"]["P0R0"][name] = (
                np.arange(16)[:, None] < np.array(grid).reshape(1, 45)
            ).astype(int)
    m.verify_parent(current, reference)
    wrong = current["rival"]["short"]["P0R0"]["address_exact"]
    wrong[:] = np.roll(wrong, 1, axis=1)
    with pytest.raises(ValueError, match="short baseline"):
        m.verify_parent(current, reference)


def test_decision_filter_and_order():
    item = (np.arange(16), np.arange(32).reshape(2, 16), np.array([1, 2]))

    def feed(ids, both, decision):
        class Fixed:
            def __init__(self):
                self.traces = []

            def address(self, items):
                assert items[0] is item
                flag = SimpleNamespace(
                    eligible=True, seen=True, key=b"a", lookup=True, affine=False
                )
                self.traces.append(([flag],))
                return None, np.array([ids]), np.array([both])

        return r.support(Fixed(), lambda k, t: decision, [item])

    assert feed([1, 2, 3, 31], True, 2) == [(True, (1, 2, 3, 31), True)]
    with pytest.raises(ValueError, match="outside retained"):
        feed([1, 2, 3, 31], False, 2)
    with pytest.raises(ValueError, match="lookup mismatch"):
        feed([1, 2, 3, 31], True, 0)


def test_row_identity_and_no_double_counting():
    t = m.new_table()
    costs = m.work()
    label = Label("indirect", 0, 4, (20, 21, 22, 23), (7, 9), (), ())
    p = {arm: make() for arm in r.ARMS}
    m.record(t, costs, label, "short", p)
    assert t["indirect"]["short"]["P0R1"]["joint"][4] == 1
    assert costs["short"]["P0R1"]["cases"] == 1
    with pytest.raises(ValueError, match="repeated"):
        m.record(t, costs, label, "short", p)


def test_journal_resume(tmp_path):
    from phrase_index import worker as w

    path = (tmp_path / "res").resolve()
    rows, last = w.packets(path, "frozen", "single", None)
    assert rows == [] and last is None
    record = dict(source="frozen", family=0, mode="single", previous=None)
    first = path / "family-00.json"
    pin = w.fresh(first, record)
    assert w.packets(path, "frozen", "single", pin) == ([record], pin)
    with pytest.raises(FileExistsError):
        w.fresh(first, record)
    with pytest.raises(ValueError, match="unsealed"):
        w.packets(path, "frozen", "single", "wrong")
    with pytest.raises(ValueError, match="broken chain"):
        w.packets(path, "frozen", "stream", pin)
    second = path / "family-01.json"
    pin2 = w.fresh(second, dict(record, family=1, previous=pin))
    assert len(w.packets(path, "frozen", "single", pin2)[0]) == 2
    first.write_bytes(w.code(dict(record, noise=1)))
    with pytest.raises(ValueError, match="broken"):
        w.packets(path, "frozen", "single", pin2)
