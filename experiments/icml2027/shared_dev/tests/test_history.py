"""Exercise historical contrasts using synthetic receipts and panels only."""

from collections import Counter
from copy import deepcopy
import hashlib
import json

import pytest

from shared_dev import audit as a, history as h, protocol as p
from .test_audit import mock_generation, record


@pytest.mark.parametrize("kind", p.KINDS)
def test_pinned_bytes_only(tmp_path, kind):
    file = tmp_path / "private.json"
    file.write_bytes(b'{"example":1}')
    digest = p.sha(file)
    stamp = (
        {"predictions": digest} if kind == "generation" else {"hashes": {"private.json": digest}}
    )
    receipt = tmp_path / "complete.json"
    receipt.write_text(json.dumps(stamp))
    pin = hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert h.original(kind, tmp_path, pin) == {"example": 1}
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError, match="reference scores"):
        h.original(kind, tmp_path, pin)
    receipt.write_bytes(receipt.read_bytes() + b" ")
    with pytest.raises(ValueError, match="reference receipt"):
        h.original(kind, tmp_path, pin)


def sample():
    return dict(
        native_inactive=[224.0, 224.0],
        mass=dict(
            coordinates=4096, batches=1, nonfinite=0, nonpositive=0, flagged=0, eps_multiple=16
        ),
    )


def test_independent_counters():
    stats = Counter()
    result = {str(n): [] for n in p.SIZES}
    a.panel_fields(result, False)
    with pytest.raises(ValueError):
        a.panel_fields(result, True)
    result["independent"] = {str(n): sample() for n in p.SIZES}
    a.panel_fields(result, True)
    with pytest.raises(ValueError):
        a.panel_fields(result, False)
    for _ in range(4):
        a.independent(sample(), [record(), record()], stats)
    assert stats["independent_mass_coordinates"] == 16384
    assert stats["independent_mass_batches"] == 4
    assert stats["independent_inactive_tokens"] == 1792
    assert stats["independent_inactive_documents"] == 8
    assert stats["max_independent_sum_difference"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        dict(native_inactive=[224, 224.0]),
        dict(native_inactive=[225.0, 224.0]),
        dict(native_inactive=[224.0]),
        dict(native_inactive=[224.0, float("nan")]),
        dict(mass=None),
        dict(expanded=0),
        *[
            dict(mass=dict(sample()["mass"], **{k: v}))
            for k, v in [
                ("nonfinite", 1),
                ("eps_multiple", 32),
                ("batches", True),
                ("coordinates", 0),
                ("nonpositive", 1),
                ("flagged", 4097),
            ]
        ],
    ],
)
def test_independent_bad(fault):
    with pytest.raises(ValueError):
        a.independent(dict(sample(), **fault), [record(), record()], Counter())


def historical_generation():
    old = mock_generation()
    for group in old["linked"]:
        for query in group["answers"]:
            del query["precision"]
    for trial in old["single"]:
        for query in trial["scores"].values():
            del query["precision"]
    return old


def test_old_augmented_is_the_reference():
    old = historical_generation()
    lexical = deepcopy(old)
    shared = deepcopy(old)
    for data in (old, shared):
        data["linked"][0]["answers"][0]["changed_companion"] = 1
        data["single"][0]["scores"]["removed"]["changed_companion"] = 1
    shared["linked"][0]["answers"][0]["mixed"]["exact"] = 0
    shared["single"][0]["scores"]["removed"]["mixed"]["exact"] = 1
    out = h.generation(old, lexical, shared)
    assert out["identical_pairs"] == {"linked": 511, "single": 239}
    assert out["linked"]["overall"]["metrics"]["exact"]["estimate"] == pytest.approx(-1 / 512)
    assert out["linked"]["first_query"]["metrics"]["exact"]["estimate"] == pytest.approx(-1 / 32)
    assert out["single"]["net"]["metrics"]["net_exact"]["estimate"] == pytest.approx(-1 / 40)


def test_equal_pairs_protected():
    old = historical_generation()["linked"][0]["answers"][0]
    after = deepcopy(old)
    after["mixed"]["causal_nll"] += 0.01
    with pytest.raises(ValueError, match="identical pages"):
        h.query(old, old, after)
    with pytest.raises(ValueError, match="support"):
        h.query(old, old, dict(old, use_both=0))


def text():
    rows = {str(n): [record() for _ in range(256)] for n in p.SIZES}
    old = {
        k: [
            {q: x[q] for q in (*h.SUPPORT, "delta", "native_active", "supported_delta")}
            for x in group
        ]
        for k, group in rows.items()
    }
    return old, rows, deepcopy(rows)


def test_paired_text_decomposition():
    old, lexical, shared = text()
    for item in shared["4096"][:64]:
        item.update(
            changed_companion=1, delta=-2.0, native_nll=257.0, inactive_nll=225.0, mixed_nll=255.0
        )
    out = h.natural(old, lexical, shared)
    assert out["lengths"]["4096"]["identical_pair_sequences"] == 192
    assert out["lengths"]["16384"]["identical_pair_sequences"] == 256
    assert out["short_minus_full"] == dict(mean=-1 / 1024, interval95=[-1 / 1024] * 2)
    a, b, c = [data["16384"][0] for data in (old, lexical, shared)]
    for change in [
        dict(use_both=1),
        dict(mixed_nll=254.0),
        dict(native_active=31.0),
        dict(changed_companion=2, delta=-1.0),
    ]:
        with pytest.raises(ValueError):
            h.text_change(a, b, dict(c, **change))
