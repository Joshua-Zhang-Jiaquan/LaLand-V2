"""The evidence distance and answer identity are independently necessary."""

from copy import deepcopy

import pytest
from confirmation import contract
from evaluation.long_context import digest
from claim_audit import distance
from claim_audit import review as worker
from .synthetic import build, reader, wire


@pytest.fixture(scope="module")
def fixture():
    args, sections = build()
    packet = sections["packet"]
    manifest = contract.verify_panels(
        packet["comparisons"], args["lock"], inventory=packet["inventory"]
    )
    rows = distance.index(packet, manifest)
    return args, sections, manifest, rows


@pytest.mark.parametrize("field", distance.FIELDS)
def test_each_binary_outcome_is_reconstructed(fixture, field):
    _, sections, _, rows = fixture
    cp = next(iter(rows))
    source = next(iter(rows[cp]))
    row = rows[cp][source]
    forged = {cp: {source: {**row, field: 1 - row[field]}}}
    outputs = {cp: {source: sections["predictions"]["far"][cp][source]}}
    targets = {source: sections["targets"]["far"][source]}
    with pytest.raises(ValueError):
        distance.grade(forged, outputs, targets)


@pytest.mark.parametrize(
    "key",
    [
        "target",
        "first",
        "float",
        "shape",
        "changed",
        "condition",
        "duplicate",
        "model",
        "prompt",
        "gold_prompt",
        "missing",
        "outside_vocab",
        "key",
    ],
)
def test_malformed_blind_and_custody_streams(fixture, key):
    _, sections, _, rows = fixture
    cp = next(iter(rows))
    source = next(iter(rows[cp]))
    one = {cp: {source: rows[cp][source]}}
    o = deepcopy(sections["predictions"]["far"][cp][source])
    t = deepcopy(sections["targets"]["far"][source])
    outputs = {cp: {source: o}}
    targets = {source: t}
    if key == "target":
        t["answer"][0] = 123456
    elif key == "first":
        o["first"] = t["answer"][0]
    elif key == "float":
        o["first"] = 0.0
    elif key == "shape":
        o["generated"][1].append(0)
    elif key == "changed":
        o["generated"][0][0] = 0
    elif key == "condition":
        o["generated"].reverse()
    elif key == "duplicate":
        t["fixed"] = t["answer"]
    elif key == "model":
        outputs[digest("unrelated")] = {}
    elif key == "prompt":
        o["prompt"] = digest("other")
    elif key == "gold_prompt":
        t["prompt"] = digest("other")
    elif key == "missing":
        del targets[source]
    elif key == "outside_vocab":
        o["generated"][1][0] = 248070
    elif key == "key":
        o["answer"] = t["answer"]
    with pytest.raises(ValueError):
        distance.grade(one, outputs, targets)


def test_strict_boundary_and_checkpoint_reuse(fixture):
    _, sections, manifest, rows = fixture
    comparisons = sections["packet"]["comparisons"]
    pair = comparisons["positions"][0]
    memory = pair["candidate"]["memory"]
    i = next(i for i, r in enumerate(memory) if r["gap"] > 262144)
    for field, value in (
        ("gap", 262144),
        ("exact", True),
        ("seed", 1.0),
        ("first_nll", float("inf")),
        ("stale", 1),
    ):
        changed = memory.copy()
        changed[i] = {**memory[i], field: value}
        forged = dict(pair, candidate=dict(pair["candidate"], memory=changed))
        packet = dict(comparisons=dict(positions=[pair], gpu_hours=[forged]))
        with pytest.raises(ValueError):
            distance.index(packet, manifest)


def test_nonvacuous_preservation_only():
    rows = [dict.fromkeys(distance.FIELDS, 0)]
    assert distance._rates(rows)["unrelated_preserved"] is None


@pytest.mark.parametrize("part", ["packet", "predictions", "targets"])
def test_changed_section_stops_lazy_read(fixture, monkeypatch, part):
    args, sections, _, _ = fixture
    # The full expensive original reader runs in the end-to-end tests.
    monkeypatch.setattr(worker, "paired_review", lambda **kwargs: {})
    sections = {**sections, part: {}}
    calls = []
    with pytest.raises(ValueError, match="rejected"):
        worker.review(reader=reader(sections, calls), **args)
    order = ["packet", "predictions", "targets"]
    assert calls == order[: order.index(part) + 1]


def test_no_target_read_even_with_rehashed_malformed_predictions(fixture, monkeypatch):
    args, sections, _, _ = fixture
    args = deepcopy(args)
    sections = dict(sections, predictions=dict(sections["predictions"], far={}))
    wire(args, sections)
    monkeypatch.setattr(worker, "paired_review", lambda **kwargs: {})
    calls = []
    with pytest.raises(ValueError, match="rejected"):
        worker.review(reader=reader(sections, calls), **args)
    assert calls == ["packet", "predictions"]
