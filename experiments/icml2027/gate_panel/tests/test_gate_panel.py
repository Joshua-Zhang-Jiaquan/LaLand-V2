"""Synthetic examples with a known interaction and unequal linked answer lengths."""

from copy import deepcopy
import hashlib
import json

import pytest

from campaign.matrix import catalog
from factorial_dev.tests.test_effects import raw
from gate_panel import LABELS, PROTOCOL
from gate_panel.analysis import summarize
from gate_panel.verify import verify


def examples():
    rows = {k: raw() for k in LABELS}
    for key, value in zip(LABELS, (3, 4, 5, 9, 4, 11), strict=True):
        rows[key]["causal"] = value
        for row in rows[key]["rows"]:
            offset = (row["id"] - 31.5) / 64
            row["long"]["nll"] = value + offset
            row["short"]["nll"] = value + offset + int(key == "S11")
    rows["S09"]["trials"][0]["removed"] = 0
    link = rows["S11"]["linked"]
    first = link["records"][0]["answers"][0]
    first["learned"].update(exact=1, causal_nll=8)
    link["overall"]["learned"].update(exact=1 / 512, causal_nll=5 + 9 / 1999)
    return rows


@pytest.fixture(scope="module")
def effects():
    return summarize(examples())


def test_forget_write_and_count_adjustment(effects):
    first = effects["forget_write"]
    assert first["long_nll"]["forget"]["estimate"] == pytest.approx(2.5)
    assert first["long_nll"]["write"]["estimate"] == pytest.approx(3.5)
    assert first["long_nll"]["interaction"]["ci95"] == pytest.approx([3, 3])
    assert first["context_benefit"]["interaction"]["ci95"] == pytest.approx([1, 1])
    assert first["linked_nll"]["interaction"]["estimate"] == pytest.approx(9 / 1999)
    assert first["exact"]["interaction"]["estimate"] == pytest.approx(1 / 512)
    assert first["probe_net"]["interaction"]["estimate"] == pytest.approx(-1 / 40)
    second = effects["memory_adjustment"]["long_nll"]
    assert second["interaction"]["estimate"] == pytest.approx(1)
    assert second["disable_adjustment"]["estimate"] == pytest.approx(1.5)
    assert second["both_gates"]["estimate"] == pytest.approx(6.5)


def test_same_document_required_across_designs():
    rows = examples()
    rows["S13"]["rows"][0]["suffix"] = "unmatched"
    with pytest.raises(ValueError, match="unmatched"):
        summarize(rows)


def test_public_reconstruction_and_corruptions(effects, tmp_path):
    members = {}
    for slot, row in examples().items():
        name = f"s{LABELS[slot]}-s42"
        row.update(
            decoder="diffusion",
            metrics=dict(
                short=dict(nll=row["causal"] + int(slot == "S11")), long=dict(nll=row["causal"])
            ),
        )
        row["domains"] = {
            d: dict(exact=20, removed=20 - k, net=k)
            for d, k in (("english", int(slot == "S09")), ("chinese", 0))
        }
        row["linked"]["decoder"] = "diffusion"
        row["linked"]["overall"].update(queries=512, tokens=1999, required_pages=768)
        for k in ("rows", "trials"):
            del row[k]
        del row["linked"]["records"]
        checkpoint = hashlib.sha256(name.encode()).hexdigest()
        record = dict(
            recipe=dict(id=name, model="research", architecture=catalog()[LABELS[slot]]),
            status="complete",
            seed=42,
            step=512,
            positions=268435456,
            split="development",
            checkpoint=checkpoint,
            intervals=[dict(last=512, development=row)],
        )
        data = json.dumps(record).encode()
        (tmp_path / (name + ".json")).write_bytes(data)
        members[slot] = dict(checkpoint=checkpoint, report=hashlib.sha256(data).hexdigest())
    packet = dict(protocol=PROTOCOL, members=members, effects=effects)
    assert verify(packet, tmp_path) == dict(screens=6, point_estimates=84)
    for field, value in (("estimate", -5), ("ci95", [1, 0]), ("ci95", [0, float("nan")])):
        bad = deepcopy(packet)
        bad["effects"]["forget_write"]["linked_nll"]["interaction"][field] = value
        with pytest.raises(ValueError):
            verify(bad, tmp_path)
    members["S12"]["report"] = "0" * 64
    with pytest.raises(ValueError, match="changed report"):
        verify(packet, tmp_path)
