"""Raw-ID support tests. All prefixes and frozen proposals are invented here."""

from collections import OrderedDict
from struct import pack
from types import SimpleNamespace

import numpy as np
import pytest

from phrase_index.reader import ARMS, Read
from phrase_transfer import support as s

KEY = tuple(range(10, 18))
GOLD = (31, 32, 33, 34)
OTHER = (31, 32, 33, 35)
FIELDS = (
    "key room eligible far ambiguous lexical protected support joint first four full exact "
    "accepted accepted_exact wrong_full wrong_ambiguous changed changed_joint changed_protected"
).split()


def blank(pages=6):
    x = np.full((pages, 16), 90, dtype="<i4")
    x[-1, 8:] = KEY
    return x


def frozen(x):
    return np.frombuffer(x.tobytes(), dtype="<i4")


def read(lexical=(0, 1), protected=None, ids=(-1,) * 4, *, use=True, accept=False):
    pair = lexical if protected is None else protected
    return Read(SimpleNamespace(lexical=lexical, protected=pair), use, ids, accept)


def score(x, gold=GOLD, **kw):
    return s.evaluate(frozen(x), gold, dict.fromkeys(ARMS, read(**kw)))["P0R0"]


def test_protected_selector_and_joint_are_distinct():
    x = blank()
    x[0, 4:] = KEY + OTHER
    x[1, :12] = KEY + GOLD
    x[3, 12:] = GOLD
    pred = OrderedDict(
        P0R0=read((0, 2), (0, 1), OTHER, use=False, accept=True),
        P0R1=read((0, 1), (0, 2), (31, 32, -1, 35)),
        P1R0=read((1, 0), (1, 3), GOLD, use=False),
        P1R1=read((0, 3), (0, 1), GOLD, accept=True),
    )
    result = s.evaluate(frozen(x), GOLD, pred)
    assert tuple(result) == ARMS
    for record in result.values():
        assert list(record) == FIELDS
        assert all(type(v) is int and v in (0, 1) for v in record.values())
    actual = {k: {field for field, yes in row.items() if yes} for k, row in result.items()}
    common = {"key", "room", "eligible", "ambiguous", "first"}
    assert actual == {
        "P0R0": common
        | {"protected", "joint", "full", "accepted", "wrong_full", "wrong_ambiguous"},
        "P0R1": common | {"lexical", "joint", "four", "changed", "changed_protected"},
        "P1R0": common
        | {
            "lexical",
            "protected",
            "support",
            "joint",
            "four",
            "full",
            "exact",
            "changed",
            "changed_joint",
            "changed_protected",
        },
        "P1R1": common
        | {
            "protected",
            "support",
            "joint",
            "four",
            "full",
            "exact",
            "accepted",
            "accepted_exact",
            "changed",
        },
    }


@pytest.mark.parametrize("offset", range(10))
def test_all_possible_key_starts_and_cross_page_exclusion(offset):
    x = blank()
    x.ravel()[16 + offset : 28 + offset] = KEY + GOLD
    row = score(x)
    assert row["key"] == int(offset <= 8)
    assert row["room"] == row["eligible"] == row["lexical"] == int(offset <= 4)
    assert row["far"] == row["ambiguous"] == 0


def test_query_page_never_supplies_evidence_and_four_cannot_cross_pages():
    x = blank()
    x[-1, :8] = KEY
    assert not any(score(x, KEY[:4]).values())
    x[0, -2:] = GOLD[:2]
    x[1, :2] = GOLD[2:]
    row = score(x, ids=GOLD, accept=True)
    assert row["first"] == row["exact"] == row["accepted_exact"] == 1
    assert row["four"] == row["eligible"] == row["support"] == 0


@pytest.mark.parametrize(
    "pages,index,far", [(240, 0, 0), (254, 0, 0), (1008, 767, 1), (1022, 768, 0)]
)
def test_last_four_k_boundary(pages, index, far):
    x = blank(pages)
    x[index, :12] = KEY + GOLD
    x[-2, :12] = KEY + GOLD
    row = score(x, lexical=(1, pages - 2))
    assert row["far"] == far and row["ambiguous"] == 0
    assert row["eligible"] == row["lexical"] == row["four"] == 1


def test_repetition_and_ambiguity_are_per_occurrence():
    x = blank()
    x[0, :12] = KEY + OTHER
    row = score(x, ids=OTHER)
    assert row["room"] == row["wrong_full"] == 1
    assert row["ambiguous"] == row["eligible"] == row["wrong_ambiguous"] == 0
    # Overlapping keys on one page have different continuations.
    x[0, :12] = 7
    x[-1, 8:] = 7
    row = score(x, (7,) * 4, ids=(7, 7, 7, 90))
    assert row["ambiguous"] == row["eligible"] == row["wrong_ambiguous"] == 1


def test_unaligned_byte_hits_and_page_identity_cross_check(monkeypatch):
    x = blank()
    x[0].view(np.uint8)[1:49] = np.frombuffer(pack("<12i", *KEY, *GOLD), dtype=np.uint8)
    assert score(x)["eligible"] == 0
    # Earlier unaligned byte hits overlap a true occurrence at byte offset four.
    x[0] = 0
    x[0, 0] = 1
    x[-1, 8:] = 0
    assert score(x, (0,) * 4)["eligible"] == 1
    monkeypatch.setattr(s, "_independent", lambda *args: {1})
    with pytest.raises(ValueError, match="disagree"):
        score(x, (0,) * 4)


def test_reject_unusable_inputs_and_predictions():
    x = blank()
    prefix = frozen(x)
    p = dict.fromkeys(ARMS, read())
    for bad in (x.ravel(), prefix.reshape(-1, 16), prefix.astype("<u4"), prefix[1:], prefix[:32]):
        with pytest.raises(ValueError):
            s.evaluate(bad, GOLD, p)
    for token in (-1, 248070):
        x[0, 0] = token
        with pytest.raises(ValueError):
            s.evaluate(frozen(x), GOLD, p)
    for bad in (list(GOLD), GOLD[:-1], (True, 1, 2, 3), (248070, 1, 2, 3), (-1, 1, 2, 3)):
        with pytest.raises(ValueError):
            s.evaluate(prefix, bad, p)
    with pytest.raises(ValueError, match="arm order"):
        s.evaluate(prefix, GOLD, dict(reversed(list(p.items()))))
    for invalid in (
        read((0, 0)),
        read((1, 5)),
        read((True, 1)),
        read((0, -1)),
        read((0, 1), (1, 0)),
        read(use=1),
        read(accept=0),
        read(ids=(90,) * 3),
        read(ids=(90, 90, -1, 90), accept=True),
        read(ids=(False, 90, 90, 90)),
        read(ids=(248070,) * 4),
        read(ids=(99,) * 4),
    ):
        with pytest.raises(ValueError):
            s.evaluate(prefix, GOLD, {**p, "P1R1": invalid})
    x = blank()
    x[2, :4] = GOLD
    with pytest.raises(ValueError, match="retained"):
        score(x, protected=(0, 2), ids=GOLD, use=False)
